"""Boolean-first soft targets and native-token feature requests."""

from collections import Counter, defaultdict
import math
from pathlib import Path
import random

import orjson


def read_jsonl(path):
    with Path(path).open('rb') as stream:
        yield from map(orjson.loads, stream)


def write_json(path, value):
    Path(path).write_bytes(orjson.dumps(value, option=orjson.OPT_INDENT_2) + b'\n')


def trajectory_splits(positions, seed):
    by_source = defaultdict(set)
    for row in positions:
        by_source[row['source']].add(row['source_trace_id'])
    rng = random.Random(seed)
    splits = {}
    for source, groups in sorted(by_source.items()):
        groups = sorted(groups)
        if len(groups) < 3:
            raise ValueError(f'{source} needs at least three trajectories for train/validation/test')
        rng.shuffle(groups)
        heldout = max(1, round(len(groups) * .15))
        for index, group in enumerate(groups):
            splits[source, group] = ('test' if index < heldout else
                                     'validation' if index < 2 * heldout else 'train')
    return splits


def prepare(source, compiled_path, model, output, layers, seed=20261125):
    source, model, output = Path(source), Path(model).resolve(), Path(output)
    config = orjson.loads((source / 'config.json').read_bytes())
    if config['probability_temperature'] != 1:
        raise ValueError('Expected T=1 probability probes')
    positions = orjson.loads((source / 'positions.json').read_bytes())
    expected = {(r['trace_id'], r['token_index']): r for r in positions}
    if len(expected) != len(positions):
        raise ValueError('Duplicate annotation positions')
    targets = {}
    for row in read_jsonl(source / 'results.jsonl'):
        if row['condition'] == 'probability' and row['status'] == 'completed':
            key = row['trace_id'], row['token_index']
            q = row['boolean_probabilities']['yes_normalized']
            if not math.isfinite(q) or not 0 <= q <= 1:
                raise ValueError(f'Invalid probability at {key}')
            targets[key] = q
    if targets.keys() != expected.keys():
        raise ValueError('Successful probability probes do not cover exactly the requested positions')
    text = orjson.loads((model / 'config.json').read_bytes())
    text = text.get('text_config', text)
    width, depth = text['hidden_size'], text['num_hidden_layers']
    if not layers or len(set(layers)) != len(layers) or any(not 0 <= n <= depth for n in layers):
        raise ValueError('Layers must be unique residual boundaries in [0, depth]')
    # Native capture bounds the FP32-estimated response size to 128 MiB.
    limit = (128 * 1024**2) // (4 * width * len(layers))
    if limit < 1:
        raise ValueError('One position exceeds the native feature response budget')
    grouped = defaultdict(list)
    for row in positions:
        grouped[row['trace_id']].append(row)
    splits = trajectory_splits(positions, seed)
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / 'requests.jsonl'
    if manifest.exists():
        raise FileExistsError(manifest)
    counts, groups, seen = Counter(), defaultdict(set), set()
    temporary = manifest.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        for compiled in read_jsonl(compiled_path):
            trace = compiled['trace_id']
            if trace not in grouped:
                continue
            if trace in seen:
                raise ValueError(f'Duplicate compiled prefix: {trace}')
            seen.add(trace)
            if compiled['injection_token_ids'] or compiled['token_coordinates'] != 'uninjected-token-sequence-v1':
                raise ValueError(f'Expected unmodified native input: {trace}')
            if Path(compiled['tokenizer']).resolve() != model:
                raise ValueError(f'Model/tokenizer mismatch: {trace}')
            points = sorted(grouped[trace], key=lambda r: r['token_index'])
            identity = {(r['source'], r['source_trace_id']) for r in points}
            if len(identity) != 1:
                raise ValueError(f'Prefix has inconsistent trajectory identity: {trace}')
            source_name, trajectory = identity.pop()
            split = splits[source_name, trajectory]
            for start in range(0, len(points), limit):
                selected = points[start:start + limit]
                indices = [p['token_index'] for p in selected]
                ids = compiled['token_ids'][:indices[-1] + 1]
                if indices[0] < 0 or indices[-1] >= len(ids):
                    raise ValueError(f'Position outside native prefix: {trace}')
                row = dict(shard=f'{len(seen)-1:05d}-{start:05d}.pt', trace_id=trace,
                    source=source_name, source_trace_id=trajectory, split=split,
                    input_ids=ids, positions=indices, token_ids=[ids[i] for i in indices],
                    channels=[p['channel'] for p in selected],
                    targets=[targets[trace, i] for i in indices])
                stream.write(orjson.dumps(row) + b'\n')
                counts[split] += len(indices)
                groups[split].add((source_name, trajectory))
    if seen != grouped.keys():
        raise ValueError('Some annotated prefixes have no compiled token sequence')
    temporary.replace(manifest)
    metadata = dict(schema='activation-readout.v1', model=str(model), hidden_size=width,
        layers=list(layers), site='block_output', normalization='pre_final_norm',
        token_coordinates='uninjected-token-sequence-v1', target='yes_normalized',
        probability_temperature=1, seed=seed, source=str(source.resolve()),
        compiled=str(Path(compiled_path).resolve()), prefixes=len(seen), positions=len(positions),
        trajectories=sum(map(len, groups.values())),
        splits={s: dict(positions=counts[s], trajectories=len(groups[s])) for s in sorted(groups)})
    write_json(output / 'dataset.json', metadata)
    return metadata
