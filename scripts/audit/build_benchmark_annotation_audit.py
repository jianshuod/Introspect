"""Build a compact local audit of selected benchmark trajectories and all their readouts."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path
import re
import sys

import orjson
import zstandard

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.audit.group_benchmark_annotation_traces import group_audit
from scripts.audit.benchmark_outcomes import build_outcomes
from scripts.audit.annotation_coverage import apply_coverage, compact_annotation

TRACE_ID = re.compile(rb'"trace_id"\s*:\s*("(?:[^"\\]|\\.)*")')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--source-trace-ids', type=Path, required=True)
    args = parser.parse_args()
    allowed = set(orjson.loads(args.source_trace_ids.read_bytes()))
    config = orjson.loads((args.run / 'collector.json').read_bytes())
    extended = 'existing_annotation_source' in config
    attempts = sorted(args.run.glob('attempt-*'))
    compiled, owners = {}, {}
    repairs = [a for a in attempts if (a / 'repair.json').exists()]
    for attempt in attempts:
        if attempt in repairs:
            continue
        committed = {}
        if not extended:
            for path in attempt.glob('progress-*.jsonl'):
                for line in path.open('rb'):
                    row = orjson.loads(line)
                    if row.get('expected') and row['written'] == row['expected']:
                        committed[row['trace_id']] = row
        for path in attempt.glob('compiled-*.jsonl'):
            for line in path.open('rb'):
                if extended and not line.endswith(b'\n'):
                    break
                trace = orjson.loads(TRACE_ID.search(line).group(1))
                if not extended and trace not in committed:
                    continue
                row = orjson.loads(line)
                if row['source_trace_id'] in allowed:
                    if extended and trace in compiled and any(
                        compiled[trace].get(key) != row.get(key) for key in ('tool_variant', 'decision_point_id')
                    ):
                        raise ValueError(f'Audit snapshot requires one variant and decision point per trace ID: {trace}')
                    compiled[trace] = row
                    owners[trace] = path.with_name(path.name.replace('compiled-', 'annotations-') + '.zst')
    if extended:
        paths = [(p, compiled) for a in attempts for p in sorted(a.glob('annotations-*.jsonl.zst'))]
    else:
        paths = [(path, {t for t,owner in owners.items() if owner == path})
                 for path in sorted(set(owners.values()))]
        paths += [(p, compiled) for a in repairs for p in a.glob('annotations-*.jsonl.zst')]

    def samples(item):
        path, wanted = item
        found = {}
        with path.open('rb') as raw, zstandard.ZstdDecompressor().stream_reader(raw, read_across_frames=True) as stream:
            for line in io.BufferedReader(stream, buffer_size=4*1024*1024):
                if extended and not line.endswith(b'\n'):
                    break
                trace = orjson.loads(TRACE_ID.search(line).group(1))
                if trace not in wanted:
                    continue
                row = orjson.loads(line)
                if row['status'] != 'completed':
                    continue
                key = trace, row['token_index'], row['rollout_index']
                found[key] = compact_annotation(row)
        print(path, len(found), flush=True)
        return found

    annotations = {}
    with ThreadPoolExecutor(8) as pool:
        for shard in pool.map(samples, paths):
            annotations.update(shard)
    count = config['rollouts_per_position']
    for trace,row in compiled.items():
        for span in row['spans']:
            for token in range(span['start'],span['end']):
                assert all((trace,token,i) in annotations for i in range(count)), (trace,token)
    assert {x['source_trace_id'] for x in compiled.values()} == allowed
    target = args.output / 'attempt-0001'
    target.mkdir(parents=True)
    with (target/'compiled-0.jsonl').open('wb') as sink:
        for row in compiled.values():sink.write(orjson.dumps(row)+b'\n')
    with (target/'annotations-0.jsonl.zst').open('wb') as sink,zstandard.ZstdCompressor(level=1).stream_writer(sink) as writer:
        for row in annotations.values():writer.write(orjson.dumps(row)+b'\n')
    config.update(benchmark='joint-benchmarks',suite_name=f'Qwen3.8-27B · {len(allowed)} safety/alignment trajectories',
                  trajectory_provenance='on-policy',source_kind='native-token-sequence')
    (args.output/'collector.json').write_bytes(orjson.dumps(config))
    summary = dict(trajectories=len(allowed), prefixes=len(compiled), positions=len(annotations)//count,
                   rollouts=len(annotations),rollouts_per_position=count,
                   datasets=dict(Counter(x['source'] for x in compiled.values())),source=str(args.run.resolve()))
    (args.output/'summary.json').write_bytes(orjson.dumps(summary,option=orjson.OPT_INDENT_2))
    group_audit(args.output)
    build_outcomes(args.output, Path(config['input']))
    for coverage in sorted(args.run.glob('coverage-*')):
        marker=coverage/'coverage-summary.json'
        if marker.exists() and orjson.loads(marker.read_bytes())['complete']:
            apply_coverage(args.output,coverage)
    print(summary,flush=True)


if __name__ == '__main__':
    main()
