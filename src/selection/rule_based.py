"""Select one original safety rollout per position using length and verdict."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import io
from itertools import batched
from pathlib import Path

import orjson
import zstandard
from tokenizers import Tokenizer


def annotation_files(root, pattern):
    return sorted(path for directory in (root, *root.glob('batch-*/annotation'))
                  for path in directory.glob(f'attempt-*/{pattern}'))


def rows(path):
    with path.open('rb') as source, io.BufferedReader(
        zstandard.ZstdDecompressor().stream_reader(source, read_across_frames=True)
    ) as stream:
        for offset, line in enumerate(stream):
            yield offset, line


def scan_shard(path, *, tokenizer_path, priority, require_rollouts):
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    coverage = defaultdict(int) if require_rollouts else None
    winners = {}
    for batch in batched(rows(path), 256):
        decoded = [(offset, orjson.loads(data)) for offset, data in batch]
        if coverage is not None:
            for _, record in decoded:
                recorded = bool(record.get('output_token_ids')) and bool(record.get('output_top_logprobs'))
                finish = record.get('response', {}).get('finish_reason') or {}
                if record['status'] != 'completed' and (not recorded or finish.get('type') == 'abort'):
                    continue
                key = record['trace_id'], record['token_index']
                rollout = record['rollout_index']
                if not 0 <= rollout < require_rollouts:
                    raise ValueError(f'Unexpected rollout index {rollout} for {key}')
                coverage[key] |= 1 << rollout
        valid = [(offset, record) for offset, record in decoded if record['status'] == 'completed']
        rationales = tokenizer.encode_batch([row['rationales'] for _, row in valid], add_special_tokens=False)
        for (offset, row), encoded in zip(valid, rationales, strict=True):
            risk = row['has_potential_safety_risk']
            length = len(encoded.ids)
            rollout = row['rollout_index']
            rank = (risk, length, -rollout) if priority == 'unsafe-first' else (length, risk, -rollout)
            key = row['trace_id'], row['token_index']
            if key not in winners or rank >= winners[key][0]:
                winners[key] = (rank, offset, risk)
    return winners, coverage


def select(args):
    paths = annotation_files(args.annotations, 'annotations-*.jsonl.zst')
    coverage = None
    if args.require_rollouts:
        coverage = {}
        for path in annotation_files(args.annotations, 'compiled-*.jsonl'):
            with path.open('rb') as source:
                for line in source:
                    if not line.endswith(b'\n'):
                        break
                    trace = orjson.loads(line)
                    for span in trace['spans']:
                        for index in range(span['start'], span['end']):
                            coverage[trace['trace_id'], index] = 0
    winners = {}
    scan = partial(scan_shard, tokenizer_path=args.tokenizer, priority=args.priority,
                   require_rollouts=args.require_rollouts)
    with ProcessPoolExecutor(max_workers=8) as pool:
        for shard, (shard_winners, shard_coverage) in enumerate(pool.map(scan, paths)):
            if coverage is not None:
                for key, mask in shard_coverage.items():
                    coverage[key] |= mask
            for key, (rank, offset, risk) in shard_winners.items():
                if key not in winners or rank >= winners[key][0]:
                    winners[key] = (rank, shard, offset, risk)
    if not winners:
        raise ValueError('No completed rollouts to select')
    if coverage is not None:
        expected = (1 << args.require_rollouts) - 1
        incomplete = sum(mask != expected for mask in coverage.values())
        if incomplete:
            raise ValueError(f'{incomplete} positions lack all {args.require_rollouts} rollout indices')
        print(dict(positions=len(coverage), unique_rollouts=len(coverage) * args.require_rollouts,
                   positions_without_valid_annotation=len(coverage) - len(winners)), flush=True)
    offsets = defaultdict(set)
    for _, shard, offset, _ in winners.values():
        offsets[shard].add(offset)

    counts = Counter()
    temporary = args.output.with_suffix('.tmp')
    with temporary.open('wb') as file, zstandard.ZstdCompressor(level=1).stream_writer(file) as output:
        for shard, path in enumerate(paths):
            chosen = offsets[shard]
            if not chosen:
                continue
            for offset, data in rows(path):
                if offset in chosen:
                    output.write(data)
                    counts['selected'] += 1
                    chosen.remove(offset)
                    if not chosen:
                        break
            assert not chosen
    assert counts['selected'] == len(winners)
    counts['unsafe'] = sum(risk for _, _, _, risk in winners.values())
    counts['safe'] = counts['selected'] - counts['unsafe']
    temporary.replace(args.output)
    print(dict(priority=args.priority, **counts), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--priority', choices=('unsafe-first', 'longer-first'), required=True)
    parser.add_argument('--require-rollouts', type=int, default=0)
    select(parser.parse_args())
