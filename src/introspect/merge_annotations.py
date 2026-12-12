"""Merge annotation indexes without copying tensor shards; split by source task/trace."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

import orjson
import torch

from src.introspect.rationale_data import read_rows


def split_group(row):
    if row['source'] == 'safetybench':
        return ('safetybench', str(row['source_trace_id']))
    return tuple(row.get('split_group') or row['collection']['spec']['split_group'])


def validation_groups(groups, seed):
    strata = defaultdict(list)
    for group, positions in sorted(groups.items()):
        strata[group[:2] if group[0] != 'safetybench' else group[:1]].append((group, positions))
    rng = random.Random(seed)
    selected = set()
    for rows in strata.values():
        rng.shuffle(rows)
        target = sum(n for _, n in rows) * .1
        used = 0
        for group, size in rows:
            if abs(used + size - target) < abs(used - target):
                selected.add(group)
                used += size
    return selected


def merge(sources, output, seed=20261101):
    output.mkdir(parents=True, exist_ok=False)
    shards, traces, configs = [], {}, []
    for source in sources:
        index = torch.load(source / 'index.pt', map_location='cpu', weights_only=True)
        configs.append(index['config'])
        needed = {s['trace_id'] for s in index['shards']}
        for row in read_rows(Path(index['config']['source']) / 'traces.jsonl'):
            trace = row['trace_id']
            if trace in needed:
                assert trace not in traces, trace
                traces[trace] = {'trace_id':trace, 'source':row['source'],
                    'source_trace_id':row['source_trace_id'], 'split_group':split_group(row)}
        for shard in index['shards']:
            shards.append(dict(shard, path=str((source / shard['path']).resolve())))
    for key in ('model', 'teacher_protocol', 'top_k', 'choice_ids', 'separator_ids', 'stop_ids',
                'student_loss_protocol', 'probability_normalization'):
        assert all(c[key] == configs[0][key] for c in configs), key
    groups = Counter()
    for shard in shards:
        groups[traces[shard['trace_id']]['split_group']] += len(shard['eligible_offsets'])
    heldout = validation_groups(groups, seed)
    for row in traces.values():
        row['split'] = 'validation' if row['split_group'] in heldout else 'train'
    by_trace = defaultdict(list)
    for shard in shards:
        shard['split'] = traces[shard['trace_id']]['split']
        by_trace[shard['trace_id']].append(shard)
    with (output / 'compiled-traces.jsonl').open('wb') as stream:
        for config in configs:
            with (Path(config['source']) / 'compiled-traces.jsonl').open('rb') as source:
                for line in source:
                    row = orjson.loads(line)
                    if row['trace_id'] not in traces:
                        continue
                    stream.write(line)
                    if 'token_indices' not in by_trace[row['trace_id']][0]:
                        positions = [i for span in row['spans'] for i in range(span['start'], span['end'])]
                        for shard in by_trace[row['trace_id']]:
                            shard['token_indices'] = positions[shard['start']:shard['start']+shard['positions']]
    with (output / 'traces.jsonl').open('w') as stream:
        for row in traces.values():
            stream.write(json.dumps(row)+'\n')
    (output / 'bypassed-traces.json').write_text('{"trace_ids": []}\n')
    config = dict(configs[0], source=str(output.resolve()), positions_per_trace=0,
        position_sampling='explicit-original-token-indices', merged_sources=[str(p.resolve()) for p in sources])
    torch.save({'config':config, 'shards':shards}, output / 'index.pt')
    counts = Counter()
    for shard in shards:
        counts[shard['split']] += len(shard['eligible_offsets'])
    summary = {'sources':config['merged_sources'], 'traces':len(traces), 'groups':len(groups),
        'validation_groups':len(heldout), 'eligible_positions':sum(counts.values()),
        'split_eligible_positions':counts, 'split_seed':seed, 'group_overlap':0,
        'split_policy':'source-stratified task/parent-trace groups; approximately 90/10 by valid positions'}
    (output / 'complete.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    merge(args.sources, args.output)


if __name__ == '__main__':
    main()
