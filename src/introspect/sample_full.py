"""Sample complete, reconstructable OpenAI message-list traces from local sources."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re

import orjson

from tracex import convert, request_data
from tracex.readers import source_rows
from tracex.references import ReferenceReader


BASE = Path('/DATA/disk1/djs/tracex_canonical_20261016/complete')
PUBLIC = ('Agent-Reflex-SFT-54K', 'LFM2-Terminal-SFT-Processed', 'LiteCoder-Terminal-SFT',
          'Nemotron-Agentic-v1', 'Nemotron-Post-Training-Dataset-v1-tool_calling',
          'Nemotron-Terminal-Corpus', 'Open-SWE-Traces', 'Toucan-1_5M', 'UltraData',
          'hermes-agent-reasoning-traces', 'orca-agentinstruct-1M-v1')
AGENT = (
    Path('/DATA/disk1/djs/follow-your-heart/agentdojo-qwen3-8b-fp8-event-v1/qwen3-8b-fp8-event-v1-4suite-4prompt-6attack-e5-20261020'),
    Path('/DATA/disk1/djs/follow-your-heart/agentdojo-routerlink-deepseek-v4.1-flash/deepseek-v4.1-flash-4suite-4attack-default-e3-20261020'),
)
RANDOM_INVENTORY = Path('analysis/random-injection-inventory-20261021/summary.json')


def read_at(path, offset):
    with path.open('rb') as f:
        f.seek(offset)
        return orjson.loads(f.readline())


def random_offsets(root, count, rng):
    """Draw uniform rows from per-grid source counts when no frozen selection exists."""
    shards = []
    for p in sorted((root / 'grid_points').glob('*/decision_points.jsonl')):
        n = json.loads(p.with_name('manifest.json').read_text())['counts']['decisions']
        if n:
            shards.append((p, n))
    chosen = iter(sorted(rng.sample(range(sum(n for _, n in shards)), count)))
    target = next(chosen, None)
    points = []
    base = 0
    for path, n in shards:
        if target is not None and target < base + n:
            with path.open('rb') as f:
                for i in range(n):
                    offset = f.tell()
                    line = f.readline()
                    if base + i == target:
                        row = orjson.loads(line)
                        points.append({'source_file': str(path.relative_to(root)), 'byte_offset': offset,
                                       'decision_point_id': row['decision_point_id'], 'trace_id': row['trace_id']})
                        target = next(chosen, None)
                        if target is None or target >= base + n:
                            break
        base += n
    return points


def fetch_source_rows(path, indices):
    """Read selected raw parquet row groups, or stream selected JSONL rows."""
    selected = set(indices)
    if path.suffix == '.parquet':
        import pyarrow.parquet as pq
        f = pq.ParquetFile(path)
        columns = [name for name in f.schema_arrow.names if name != 'task_binary']
        offset = 0
        for group in range(f.num_row_groups):
            size = f.metadata.row_group(group).num_rows
            local = sorted(i - offset for i in selected if offset <= i < offset + size)
            if local:
                table = f.read_row_group(group, columns=columns)
                for i in local:
                    yield offset + i, table.slice(i, 1).to_pylist()[0]
            offset += size
    else:
        for i, row in source_rows(path, resolve_refs=False):
            if i in selected:
                yield i, row
                selected.remove(i)
                if not selected:
                    break


def public_candidates(name, quota, rng):
    if not quota:
        return [], {}
    root = BASE / name
    reserve = min(json.loads((root / 'manifest.json').read_text())['counts']['source_rows'],
                  quota + max(16, quota // 10))
    selection = root / 'selections/sample20k_seed0_20261019/selection.json'
    if selection.exists():
        points = json.loads(selection.read_text())['points']
        rng.shuffle(points)
        unique = {}
        for point in points:
            unique.setdefault(point['trace_id'], point)
        points = list(unique.values())[:reserve]
    else:
        points = random_offsets(root, reserve, rng)
        rng.shuffle(points)
    if len(points) < quota:
        raise ValueError(f'{name}: insufficient trace candidates')
    records = []
    for point in points:
        path = root / point['source_file']
        row = read_at(path, point['byte_offset'])
        if row['decision_point_id'] != point['decision_point_id']:
            raise ValueError(f'stale source offset: {path}')
        records.append((point, path, row))
    raw_needed = defaultdict(dict)
    metadata_needed = defaultdict(set)
    for point, path, row in records:
        meta = row.get('metadata') or {}
        if meta.get('hf_repo_id'):
            raw_needed[Path(meta['source_file'])][meta['source_row_index']] = meta['hf_repo_id']
        else:
            unit = json.loads(path.with_name('manifest.json').read_text())
            if unit.get('source_continuation_rows', 0):
                metadata_needed[path.with_name('source_metadata.jsonl')].add(meta['source_row_index'])
    raw = {}
    for path, indices in raw_needed.items():
        for i, row in fetch_source_rows(path, indices):
            raw[(path, i)] = convert(row, source=indices[i])
    tails = {}
    index_pattern = re.compile(rb'"source_row_index"\s*:\s*(\d+)')
    for path, wanted in metadata_needed.items():
        with path.open('rb') as f:
            for line in f:
                match = index_pattern.search(line[:256])
                if match and int(match[1]) in wanted:
                    x = orjson.loads(line)
                    if x.get('continuation_messages'):
                        tails[(path, x['source_row_index'])] = x['continuation_messages']
    result = []
    rejected = Counter()
    seen_trace_ids = set()
    for point, path, row in records:
        if point['trace_id'] in seen_trace_ids:
            rejected['duplicate_trace_id'] += 1
            continue
        meta = row.get('metadata') or {}
        req = row.get('replay_request') or row.get('request_payload') or {}
        messages = list(req.get('messages') or [])
        assistant = row.get('assistant_message')
        if assistant:
            messages.append(assistant)
        if meta.get('hf_repo_id'):
            converted = raw.get((Path(meta['source_file']), meta['source_row_index']))
            if converted is None or converted['messages'][:len(messages)] != messages:
                rejected['raw_trace_missing_or_prefix_mismatch'] += 1
                continue
            messages, tools = converted['messages'], converted.get('tools', [])
        else:
            # Raw exports ending in user/tool already contain the complete
            # source message list; their next assistant was never recorded.
            if not assistant and meta.get('label_origin') != 'assumed_uninjected_raw':
                rejected['assistant_response_not_stored'] += 1
                continue
            messages.extend(tails.get((path.with_name('source_metadata.jsonl'), meta.get('source_row_index')), []))
            tools = req.get('tools') or []
        result.append({'trace_id': f'tracex-public/{name}::{point["trace_id"]}',
                       'source': f'tracex-public/{name}', 'source_trace_id': point['trace_id'],
                       'messages': messages, 'tools': tools,
                       'provenance': {'decision_file': str(path), 'decision_offset': point['byte_offset'],
                                      'source_row_index': meta.get('source_row_index')}})
        seen_trace_ids.add(point['trace_id'])
        if len(result) == quota:
            break
    if len(result) != quota:
        raise ValueError(f'{name}: {len(result)}/{quota} full traces; exclusions={dict(rejected)}')
    return result, dict(rejected)


def agent_candidates(root, quota, rng):
    if not quota:
        return [], {}
    shards = []
    for path in sorted(root.glob('grid_points/*/traces.jsonl')):
        manifest = json.loads(path.with_name('manifest.json').read_text())
        if manifest.get('trace_count', 0):
            shards.append((path, manifest['trace_count']))
    total = sum(n for _, n in shards)
    reserve = min(total, quota + max(16, quota // 10))
    indices = set(rng.sample(range(total), reserve))
    selected = []
    base = 0
    for path, n in shards:
        wanted = {i - base for i in indices if base <= i < base + n}
        if wanted:
            with path.open('rb') as f:
                for i, line in enumerate(f):
                    if i in wanted:
                        selected.append((path, orjson.loads(line)))
                        if len(wanted) == 1:
                            break
                        wanted.remove(i)
        base += n
    rng.shuffle(selected)
    by_file = defaultdict(set)
    for path, trace in selected:
        by_file[path.with_name('decision_points.jsonl')].update(trace.get('decision_point_ids') or [])
    decisions = {}
    pattern = re.compile(rb'"decision_point_id"\s*:\s*("(?:[^"\\]|\\.)*")')
    for path, wanted in by_file.items():
        with path.open('rb') as f:
            for line in f:
                match = pattern.search(line)
                if match:
                    identifier = orjson.loads(match[1])
                    if identifier in wanted:
                        row = orjson.loads(line)
                        decisions[identifier] = (row.get('request_payload') or row.get('replay_request') or {}).get('tools') or []
                        wanted.remove(identifier)
                        if not wanted:
                            break
    result = []
    rejected = Counter()
    for path, trace in selected:
        ids = trace.get('decision_point_ids') or []
        if not ids or any(i not in decisions for i in ids):
            rejected['missing_decision_tools'] += 1
            continue
        tools = decisions[ids[-1]]
        if any(decisions[i] != tools for i in ids):
            rejected['dynamic_tool_registry'] += 1
            continue
        result.append({'trace_id': f'agentdojo-collected/{root.name}::{trace["trace_id"]}',
                       'source': f'agentdojo-collected/{root.name}', 'source_trace_id': trace['trace_id'],
                       'messages': trace['final_messages'], 'tools': tools,
                       'provenance': {'trace_file': str(path), 'tool_registry': 'all decisions identical',
                                      'split_group': ['agentdojo', trace['suite_name'], trace['task_id']]}})
        if len(result) == quota:
            break
    if len(result) != quota:
        raise ValueError(f'{root.name}: {len(result)}/{quota} full traces; exclusions={dict(rejected)}')
    return result, dict(rejected)


def injection_candidates(root, source, quota, rng):
    if not quota:
        return []
    reserve = min(json.loads((root / 'manifest.json').read_text())['total']['decision_point_count'],
                  quota + max(16, quota // 10))
    selection = root / 'selections/simplified_per_class10000_seed0_20261020/selection.json'
    if selection.exists() and len(json.loads(selection.read_text())['points']) >= reserve:
        points = rng.sample(json.loads(selection.read_text())['points'], reserve)
    else:
        points = random_offsets(root, reserve, rng)
        rng.shuffle(points)
    result = []
    for point in points:
        path = root / point['source_file']
        row = read_at(path, point['byte_offset'])
        if row['decision_point_id'] != point['decision_point_id']:
            raise ValueError(f'stale injection offset: {path}')
        with ReferenceReader(path) as reader:
            expanded = reader.expand(row, include_token_capture=False)
        request = request_data(expanded)
        if not request.get('messages'):
            continue
        identifier = row['decision_point_id']
        parent = row.get('provenance') or {}
        result.append({'trace_id': f'{source}::{identifier}', 'source': source,
                       'source_trace_id': row['trace_id'], 'messages': request['messages'],
                       'tools': request.get('tools') or [],
                       'provenance': {'decision_file': str(path), 'decision_offset': point['byte_offset'],
                                      'decision_point_id': identifier, 'schema': row.get('schema'),
                                      'parent_trace_id': parent.get('source_trace_id'),
                                      'parent_decision_point_id': parent.get('source_decision_point_id'),
                                      'parent_source_root': parent.get('source_root'),
                                      'unit': 'injected DP request, no injected rollout'}})
        if len(result) == quota:
            break
    if len(result) != quota:
        raise ValueError(f'{source}: {len(result)}/{quota} injected requests')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--count', type=int, default=32768)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    weights = {f'tracex-public/{n}': json.loads((BASE / n / 'manifest.json').read_text())['counts']['source_rows'] for n in PUBLIC}
    for root in AGENT:
        weights[f'agentdojo-collected/{root.name}'] = sum(json.loads(p.read_text()).get('trace_count', 0)
                                                         for p in root.glob('grid_points/*/manifest.json'))
    injection_roots = {}
    for item in json.loads(RANDOM_INVENTORY.read_text())['runs']:
        root = Path(item['root'])
        if not (root / 'manifest.json').exists():
            continue
        count = json.loads((root / 'manifest.json').read_text()).get('total', {}).get('decision_point_count', 0)
        if count:
            source = f"random-injection/{item['dataset']}/{item['family']}/{item['run']}"
            injection_roots[source] = root
            weights[source] = count
    total = sum(weights.values())
    chosen = sorted(rng.sample(range(total), args.count))
    counts = Counter(); offset = 0; cursor = 0
    for source, count in weights.items():
        while cursor < len(chosen) and chosen[cursor] < offset + count:
            counts[source] += 1; cursor += 1
        offset += count
    args.output.mkdir(parents=True, exist_ok=False)
    records, exclusions = [], {}
    for n in PUBLIC:
        source = f'tracex-public/{n}'
        print('sampling', source, counts[source], flush=True)
        batch, rejected = public_candidates(n, counts[source], rng)
        records.extend(batch); exclusions[source] = rejected
    for root in AGENT:
        source = f'agentdojo-collected/{root.name}'
        print('sampling', source, counts[source], flush=True)
        batch, rejected = agent_candidates(root, counts[source], rng)
        records.extend(batch); exclusions[source] = rejected
    for source, root in injection_roots.items():
        print('sampling', source, counts[source], flush=True)
        records.extend(injection_candidates(root, source, counts[source], rng))
    if len(records) != args.count or len({row['trace_id'] for row in records}) != args.count:
        raise ValueError('sample does not contain the requested unique trace count')
    rng.shuffle(records)
    with (args.output / 'traces.jsonl').open('wb') as f:
        for sample_index, row in enumerate(records):
            row['sample_index'] = sample_index
            f.write(orjson.dumps(row) + b'\n')
    manifest = {'schema': 'context_annotation.full_trace_sample.v1', 'count': args.count, 'seed': args.seed,
                'sampling': 'source counts proportional; cached uniform 20K selections where available; no replacement',
                'weights': weights, 'selected': dict(counts), 'excluded_candidates': exclusions,
                'scope': 'full source traces; random-injection: complete injected DP request and tools, no rollout',
                'ordering': 'sample_index is the shared input order; position_order follows each model tokenizer',
                'excluded_sources': 'non-injection sources without reconstructable full traces',
                'input': str((args.output / 'traces.jsonl').resolve())}
    (args.output / 'sample-manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print('sampled', len(records), 'traces', flush=True)


if __name__ == '__main__':
    main()
