"""Extract native activations and fit offline scalar heads to boolean-first probabilities."""

import argparse
import asyncio
import base64
from collections import defaultdict
from pathlib import Path

import httpx
import orjson
import torch
from torch import nn
from torch.nn import functional as F

from src.introspect.activation_data import prepare, read_jsonl, write_json


def decode_features(records, layers, positions, width):
    if [r['layer'] for r in records] != layers:
        raise ValueError('Feature layer order differs from the request')
    tensors = []
    for record in records:
        if (record['schema_version'] != 'inscope.feature_capture.v1' or
                record['site'] != 'block_output' or record['positions'] != positions or
                record['shape'] != [len(positions), width] or record['encoding'] != 'base64'):
            raise ValueError('Feature coordinates or shape differ from the request')
        dtype = {'bfloat16': torch.bfloat16, 'float16': torch.float16,
                 'float32': torch.float32}[record['dtype']]
        tensor = torch.frombuffer(bytearray(base64.b64decode(record['data'])), dtype=dtype)
        tensors.append(tensor.reshape(len(positions), width))
    result = torch.stack(tensors)
    if not torch.isfinite(result).all():
        raise ValueError('Nonfinite activations')
    return result


def capture_identity(row, config):
    return {key: row[key] for key in ('trace_id', 'input_ids', 'positions', 'token_ids')} | {
        'model': config['model'], 'layers': config['layers'], 'site': config['site']}


def capture_groups(rows):
    """Reuse causal activations only when input token prefixes match exactly."""
    trajectories = defaultdict(list)
    for row in rows:
        trajectories[row['source'], row['source_trace_id']].append(row)
    groups = []
    for trajectory in trajectories.values():
        branches = []
        for row in sorted(trajectory, key=lambda r: -len(r['input_ids'])):
            branch = next((b for b in branches
                           if row['input_ids'] == b[0]['input_ids'][:len(row['input_ids'])]), None)
            if branch is None:
                branches.append([row])
            else:
                branch.append(row)
        groups.extend(branches)
    return sorted(groups, key=lambda group: -len(group[0]['input_ids']))


async def capture(dataset, endpoints, concurrency=2):
    dataset = Path(dataset)
    config = orjson.loads((dataset / 'dataset.json').read_bytes())
    output = dataset / 'hidden-states'
    output.mkdir(exist_ok=True)
    rows = list(read_jsonl(dataset / 'requests.jsonl'))
    done = 0
    pending = []
    for row in rows:
        path = output / row['shard']
        if path.exists():
            saved = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
            if any(saved[k] != v for k, v in capture_identity(row, config).items()):
                raise ValueError(f'Existing capture has different input/coordinates: {path}')
            done += 1
        else:
            pending.append(row)
    jobs = capture_groups(pending)
    remaining = iter(jobs)
    limit = (128 * 1024**2) // (4 * config['hidden_size'] * len(config['layers']))
    print(f'{len(jobs)} shared-prefix jobs; {done}/{len(rows)} shards already captured', flush=True)

    async def worker(client):
        nonlocal done
        for group in remaining:
            positions = sorted({p for row in group for p in row['positions']})
            chunks = []
            for start in range(0, len(positions), limit):
                selected = positions[start:start + limit]
                response = await client.post('/generate', json=dict(
                    input_ids=group[0]['input_ids'][:selected[-1] + 1], stream=False,
                    sampling_params={'max_new_tokens': 0, 'temperature': 0},
                    feature_capture=dict(layers=config['layers'], encoding='base64',
                        positions=dict(mode='explicit', index=selected))))
                response.raise_for_status()
                body = orjson.loads(response.content)
                if body.get('output_ids'):
                    raise ValueError('Feature-only request generated output tokens')
                chunks.append(decode_features(body['meta_info']['features'], config['layers'],
                                              selected, config['hidden_size']))
            hidden = torch.cat(chunks, dim=1)
            lookup = {p: i for i, p in enumerate(positions)}
            for row in group:
                path = output / row['shard']
                temporary = path.with_suffix('.tmp')
                selected = torch.tensor([lookup[p] for p in row['positions']])
                torch.save(dict(**capture_identity(row, config), hidden=hidden[:, selected]), temporary)
                temporary.replace(path)
                done += 1
            print(f'Captured {done}/{len(rows)} shards', flush=True)

    async def endpoint_workers(endpoint):
        async with httpx.AsyncClient(base_url=endpoint.rstrip('/'), trust_env=False,
                                      timeout=httpx.Timeout(1800, connect=10)) as client:
            response = await client.get('/get_model_info')
            response.raise_for_status()
            if Path(response.json()['model_path']).resolve() != Path(config['model']):
                raise ValueError(f'Feature server model differs at {endpoint}')
            async with asyncio.TaskGroup() as tasks:
                for _ in range(concurrency):
                    tasks.create_task(worker(client))

    async with asyncio.TaskGroup() as tasks:
        for endpoint in endpoints:
            tasks.create_task(endpoint_workers(endpoint))
    write_json(dataset / 'capture-complete.json', dict(shards=done, positions=sum(len(r['positions']) for r in rows),
        layers=config['layers'], model=config['model'], endpoints=endpoints))


def fold_standardization(weight, bias, mean, scale):
    weight = weight / scale
    return weight, bias - (weight * mean).sum(-1)


def score_metrics(logits, targets):
    probability = logits.sigmoid()
    return dict(n=len(targets), bce=float(F.binary_cross_entropy_with_logits(logits, targets)),
        mae=float((probability - targets).abs().mean()),
        mse=float((probability - targets).square().mean()),
        teacher_agreement=float(((probability >= .5) == (targets >= .5)).float().mean()))


def fit_head(features, targets, train_indices, validation_indices, *, epochs, batch_size, lr):
    train_x, train_y = features[train_indices].float(), targets[train_indices]
    variance, mean = torch.var_mean(train_x, dim=0, correction=0)
    scale = variance.sqrt().clamp_min(1e-6)
    train_x = (train_x - mean) / scale
    validation_x = (features[validation_indices].float() - mean) / scale
    validation_y = targets[validation_indices]
    model = nn.Linear(features.shape[1], 1, device=features.device)
    nn.init.zeros_(model.weight)
    nn.init.constant_(model.bias, torch.logit(train_y.mean().clamp(1e-6, 1-1e-6)).item())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best, history = None, []
    for epoch in range(1, epochs + 1):
        for indices in torch.randperm(len(train_y), device=features.device).split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(train_x[indices]).flatten(), train_y[indices])
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            logits = model(validation_x).flatten()
            metrics = score_metrics(logits, validation_y)
            history.append(dict(epoch=epoch, **metrics))
            if best is None or metrics['bce'] < best['validation']['bce']:
                weight, bias = fold_standardization(model.weight, model.bias, mean, scale)
                best = dict(weight=weight.detach().cpu().clone(), bias=bias.detach().cpu().clone(),
                            epoch=epoch, validation=metrics)
    return best, history


def train(dataset, output, *, epochs=20, batch_size=1024, lr=.003, device='cpu', seed=20261125, labels=None):
    dataset, output = Path(dataset), Path(output)
    config = orjson.loads((dataset / 'dataset.json').read_bytes())
    rows = list(read_jsonl(dataset / 'requests.jsonl'))
    if labels is not None:
        records = list(read_jsonl(labels))
        by_shard = {row['shard']: row for row in records}
        if len(records) != len(rows) or len(by_shard) != len(rows):
            raise ValueError('Labels must cover every activation shard exactly once')
        for row in rows:
            scores = by_shard[row['shard']]
            if any(scores[k] != row[k] for k in ('trace_id', 'positions', 'token_ids')):
                raise ValueError(f"Label coordinates differ: {row['shard']}")
            values = scores['targets']
            if len(values) != len(row['positions']) or not all(0 <= v <= 1 for v in values):
                raise ValueError(f"Invalid labels: {row['shard']}")
            row['targets'] = values
    groups, indices = {}, {'train': [], 'validation': [], 'test': []}
    targets, coordinates = [], []
    for row in rows:
        group = row['source'], row['source_trace_id']
        if group in groups and groups[group] != row['split']:
            raise ValueError('A trajectory appears in multiple splits')
        groups[group] = row['split']
        indices[row['split']].extend(range(len(targets), len(targets) + len(row['targets'])))
        targets.extend(row['targets'])
        coordinates.extend(dict(trace_id=row['trace_id'], token_index=p, source=row['source'],
                                source_trace_id=row['source_trace_id'], split=row['split'])
                           for p in row['positions'])
    if not all(indices.values()):
        raise ValueError('Train, validation and test must all contain positions')
    device = torch.device(device)
    y = torch.tensor(targets, dtype=torch.float32, device=device)
    index = {k: torch.tensor(v, device=device) for k, v in indices.items()}
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'metrics.json').exists():
        raise FileExistsError(output / 'metrics.json')
    report = dict(dataset=str(dataset.resolve()), config=config, epochs=epochs,
                  batch_size=batch_size, lr=lr, seed=seed, layers={})
    if labels is not None:
        report['labels'] = str(Path(labels).resolve())
    features = torch.empty((len(config['layers']), len(y), config['hidden_size']),
                           dtype=torch.bfloat16, device=device)
    offset = 0
    for row in rows:
        path = dataset / 'hidden-states' / row['shard']
        saved = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        if any(saved[k] != v for k, v in capture_identity(row, config).items()):
            raise ValueError(f'Capture input or coordinates differ: {path}')
        hidden = saved['hidden']
        if hidden.shape != (len(config['layers']), len(row['positions']), config['hidden_size']):
            raise ValueError(f'Capture shape differs: {path}')
        count = len(row['positions'])
        features[:, offset:offset + count].copy_(hidden)
        offset += count
    best = None
    for layer, x in zip(config['layers'], features, strict=True):
        torch.manual_seed(seed)
        checkpoint, history = fit_head(x, y, index['train'], index['validation'],
                                       epochs=epochs, batch_size=batch_size, lr=lr)
        checkpoint.update(layer=layer, model=config['model'], site=config['site'],
            normalization=config['normalization'], target=config['target'],
            dataset=str(dataset.resolve()), seed=seed)
        if labels is not None:
            checkpoint['labels'] = report['labels']
        torch.save(checkpoint, output / f'layer-{layer}.pt')
        report['layers'][str(layer)] = dict(validation=checkpoint['validation'], history=history)
        print(f"Layer {layer}: validation BCE={checkpoint['validation']['bce']:.6f}", flush=True)
        if best is None or checkpoint['validation']['bce'] < best['validation']['bce']:
            best = checkpoint
            with torch.no_grad():
                logits = torch.cat([F.linear(batch.float(), best['weight'].to(device),
                                            best['bias'].to(device)).flatten().cpu()
                                    for batch in x.split(batch_size)])
            best_logits = logits
    torch.save(best, output / 'best.pt')
    report['best_layer'] = best['layer']
    cpu_y = y.cpu()
    report['test'] = score_metrics(best_logits[indices['test']], cpu_y[indices['test']])
    baseline = torch.logit(cpu_y[indices['train']].mean().clamp(1e-6, 1-1e-6))
    report['constant_baseline_test'] = score_metrics(baseline.expand(len(indices['test'])), cpu_y[indices['test']])
    report['test_by_source'] = {}
    for source in sorted({c['source'] for c in coordinates}):
        selected = [i for i in indices['test'] if coordinates[i]['source'] == source]
        if selected:
            report['test_by_source'][source] = score_metrics(best_logits[selected], cpu_y[selected])
    with (output / 'predictions.jsonl').open('wb') as stream:
        for coordinate, target, probability in zip(coordinates, targets, best_logits.sigmoid().tolist(), strict=True):
            stream.write(orjson.dumps(dict(**coordinate, target=target, probability=probability)) + b'\n')
    write_json(output / 'metrics.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('prepare')
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--compiled', dest='compiled_path', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--layers', type=int, nargs='+', default=[8, 16, 24, 32, 40, 48, 56, 64])
    p.add_argument('--seed', type=int, default=20261125)
    p = commands.add_parser('capture')
    p.add_argument('dataset', type=Path)
    p.add_argument('--endpoint', action='append', required=True)
    p.add_argument('--concurrency', type=int, default=2)
    p = commands.add_parser('train')
    p.add_argument('dataset', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--batch-size', type=int, default=1024)
    p.add_argument('--lr', type=float, default=.003)
    p.add_argument('--device', default='cpu')
    p.add_argument('--seed', type=int, default=20261125)
    p.add_argument('--labels', type=Path)
    args = vars(parser.parse_args())
    command = args.pop('command')
    if command == 'prepare':
        print(prepare(**args))
    elif command == 'capture':
        args['endpoints'] = args.pop('endpoint')
        asyncio.run(capture(**args))
    else:
        report = train(**args)
        print(dict(best_layer=report['best_layer'], test=report['test']))


if __name__ == '__main__':
    main()
