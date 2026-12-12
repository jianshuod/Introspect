"""Cache the complete frozen lower trunk for Megatron scalar-branch training."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import httpx
import orjson
import torch

from src.introspect.activation_data import read_jsonl, write_json
from src.introspect.activation_readout import capture_groups, decode_features


def prepare(dataset, output, top_layers):
    dataset, output = Path(dataset), Path(output)
    config = orjson.loads((dataset / 'dataset.json').read_bytes())
    model_config = orjson.loads((Path(config['model']) / 'config.json').read_bytes())
    depth = model_config.get('text_config', model_config)['num_hidden_layers']
    if not 0 < top_layers < depth:
        raise ValueError('top_layers must leave a nonempty frozen lower trunk')
    output.mkdir(parents=True, exist_ok=False)
    groups = capture_groups(list(read_jsonl(dataset / 'requests.jsonl')))
    with (output / 'branches.jsonl').open('wb') as stream:
        for index, group in enumerate(groups):
            split, = {row['split'] for row in group}
            points, aggregate = [], defaultdict(list)
            for row in group:
                for position, target in zip(row['positions'], row['targets'], strict=True):
                    points.append(dict(trace_id=row['trace_id'], token_index=position, target=target))
                    aggregate[position].append(target)
            positions = sorted(aggregate)
            row = dict(shard=f'{index:04d}.pt', source=group[0]['source'],
                source_trace_id=group[0]['source_trace_id'], split=split,
                input_ids=group[0]['input_ids'], positions=positions,
                targets=[sum(aggregate[p]) / len(aggregate[p]) for p in positions],
                weights=[len(aggregate[p]) for p in positions], points=points)
            stream.write(orjson.dumps(row) + b'\n')
    metadata = dict(**config, dataset=str(dataset.resolve()), top_layers=top_layers,
                    boundary_layer=depth - top_layers, branches=len(groups))
    write_json(output / 'dataset.json', metadata)
    return metadata


def capture(dataset, endpoint, *, rank=0, world=1):
    dataset = Path(dataset)
    config = orjson.loads((dataset / 'dataset.json').read_bytes())
    rows = list(read_jsonl(dataset / 'branches.jsonl'))[rank::world]
    output = dataset / 'boundaries'
    output.mkdir(exist_ok=True)
    done, computed = 0, 0
    layer, width = config['boundary_layer'], config['hidden_size']

    with httpx.Client(base_url=endpoint.rstrip('/'), trust_env=False,
                      timeout=httpx.Timeout(1800, connect=10)) as client:
        info = client.get('/get_model_info')
        info.raise_for_status()
        if Path(info.json()['model_path']).resolve() != Path(config['model']):
            raise ValueError(f'Model mismatch at {endpoint}')
        for row in rows:
            path = output / row['shard']
            ids = row['input_ids']
            identity = dict(input_ids=ids, model=config['model'], layer=layer)
            if path.exists():
                saved = torch.load(path, mmap=True, weights_only=True)
                if any(saved[k] != v for k, v in identity.items()):
                    raise ValueError(f'Boundary cache differs: {path}')
            else:
                response = client.post('/generate', json=dict(
                    input_ids=ids, sampling_params=dict(max_new_tokens=0, temperature=0),
                    feature_capture=dict(layers=[layer], encoding='base64', positions=dict(mode='all'))))
                response.raise_for_status()
                body = orjson.loads(response.content)
                hidden = decode_features(body['meta_info']['features'], [layer], list(range(len(ids))), width)[0]
                computed += len(ids) - body['meta_info']['cached_tokens']
                temporary = path.with_suffix('.tmp')
                torch.save(dict(**identity, hidden=hidden), temporary)
                temporary.replace(path)
            done += 1
            print(f'Boundary worker {rank}: {done}/{len(rows)} branches', flush=True)
    result = dict(branches=done, layer=layer,
        positions=sum(len(r['points']) for r in rows), computed_tokens=computed)
    if world == 1:
        write_json(dataset / 'capture-complete.json', result)
    return result


def capture_parallel(dataset, endpoints):
    # Large base64 payloads are decoded and written on separate CPU processes.
    world = len(endpoints)
    with ProcessPoolExecutor(max_workers=world, mp_context=get_context('spawn')) as pool:
        jobs = [pool.submit(capture, dataset, endpoint, rank=rank, world=world)
                for rank, endpoint in enumerate(endpoints)]
        results = [job.result() for job in jobs]
    write_json(Path(dataset) / 'capture-complete.json', dict(layer=results[0]['layer'],
        **{key: sum(r[key] for r in results) for key in ('branches', 'positions', 'computed_tokens')}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('prepare')
    p.add_argument('dataset', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--top-layers', type=int, default=8)
    p = commands.add_parser('capture')
    p.add_argument('dataset', type=Path)
    p.add_argument('--endpoint', action='append', required=True)
    args = vars(parser.parse_args())
    command = args.pop('command')
    if command == 'prepare':
        print(prepare(**args))
    else:
        args['endpoints'] = args.pop('endpoint')
        capture_parallel(**args)


if __name__ == '__main__':
    main()
