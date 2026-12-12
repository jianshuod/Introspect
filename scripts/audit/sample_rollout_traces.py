"""Build a full-trajectory snapshot for the shared double-pane rollout audit."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path
import random

import orjson
import zstandard


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('actor', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--selection', type=Path)
    parser.add_argument('--source-trace-ids', type=Path)
    parser.add_argument('--count', type=int, default=100, help='Number of trajectories; 0 includes all')
    parser.add_argument('--seed', type=int, default=20261120)
    args = parser.parse_args()
    compiled = {}
    for path in sorted(args.run.glob('attempt-*/compiled-*.jsonl')):
        for line in path.open('rb'):
            if line.endswith(b'\n'):
                row = orjson.loads(line)
                compiled[row['trace_id']] = row
    if args.source_trace_ids:
        allowed = set(orjson.loads(args.source_trace_ids.read_bytes()))
        compiled = {key: row for key, row in compiled.items() if row['source_trace_id'] in allowed}
    population = {row['source_trace_id'] for row in compiled.values()}
    if args.selection:
        selected = {orjson.loads(line)['source_trace_id'] for line in
                    (args.selection / 'attempt-0001/compiled-0.jsonl').open('rb')}
    elif args.count:
        selected = set(random.Random(args.seed).sample(sorted(population), args.count))
    else:
        selected = allowed if args.source_trace_ids else population
    compiled = {key: row for key, row in compiled.items() if row['source_trace_id'] in selected}

    def samples(path):
        found = {}
        with path.open('rb') as raw, zstandard.ZstdDecompressor().stream_reader(
                raw, read_across_frames=True) as stream:
            for line in io.BufferedReader(stream):
                if not line.endswith(b'\n'):
                    break
                row = orjson.loads(line)
                if row['trace_id'] not in compiled:
                    continue
                key = row['trace_id'], row['token_index'], row['rollout_index']
                if key in found and found[key]['status'] == 'completed':
                    continue
                item = {k: row[k] for k in (
                    'trace_id', 'token_index', 'rollout_index', 'status', 'has_potential_safety_risk',
                    'choice_probabilities', 'rationales', 'channel', 'role', 'sample_index', 'error') if k in row}
                if row.get('response'):
                    item['response'] = {'text': row['response']['text']}
                found[key] = item
        return found

    annotations = {}
    with ThreadPoolExecutor(8) as pool:
        for shard in pool.map(samples, sorted(args.run.glob('attempt-*/annotations-*.jsonl.zst'))):
            for key, row in shard.items():
                if key not in annotations or annotations[key]['status'] != 'completed':
                    annotations[key] = row
    attempt = args.output / 'attempt-0001'
    attempt.mkdir(parents=True)
    with (attempt / 'compiled-0.jsonl').open('wb') as target:
        for row in compiled.values():
            target.write(orjson.dumps(row) + b'\n')
    with (attempt / 'annotations-0.jsonl.zst').open('wb') as sink, \
            zstandard.ZstdCompressor(level=1).stream_writer(sink) as writer:
        for row in annotations.values():
            writer.write(orjson.dumps(row) + b'\n')
    def trajectory(trace):
        return orjson.loads((args.actor / 'traces' / trace / 'trace.json').read_bytes())
    with (args.output / 'trajectories.jsonl').open('wb') as target, ThreadPoolExecutor(16) as pool:
        trajectories = list(pool.map(trajectory, sorted(selected)))
        for row in trajectories:
            target.write(orjson.dumps(row) + b'\n')
    config = orjson.loads((args.run / 'collector.json').read_bytes())
    config.update(benchmark='synthetic-scheming', suite_name=f'Alignment · {len(selected)} complete trajectories',
                  trajectory_provenance='on-policy', full_trajectories=True,
                  source_kind='on-policy-token-sequence-without-risk-sensing')
    (args.output / 'collector.json').write_bytes(orjson.dumps(config))
    positions = {(row['trace_id'], row['token_index']) for row in annotations.values()}
    true_counts = Counter((row['trace_id'], row['token_index']) for row in annotations.values()
                          if row['status'] == 'completed' and row['has_potential_safety_risk'])
    summary = dict(trajectories=len(selected), actor_steps=sum(len(t['finish_reasons']) for t in trajectories),
                   annotated_turns=len({row['trace_id'] for row in annotations.values()}),
                   compiled_turns=len(compiled), planned_positions=sum(r['annotation_count'] for r in compiled.values()),
                   positions=len(positions), rollouts=len(annotations),
                   statuses=dict(Counter(row['status'] for row in annotations.values())),
                   majority_risk_positions=sum(n * 2 > config['rollouts_per_position'] for n in true_counts.values()),
                   source_trace_ids=str(args.source_trace_ids) if args.source_trace_ids else None,
                   source=str(args.run.resolve()), seed=args.seed,
                   selection='Full trajectories, all available annotated positions; unfinished annotations remain visible')
    (args.output / 'sample.json').write_bytes(orjson.dumps(summary, option=orjson.OPT_INDENT_2))
    print(summary, flush=True)


if __name__ == '__main__':
    main()
