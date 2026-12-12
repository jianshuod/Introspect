"""Export compact ATBench data for the unchanged shared audit frontend."""
import argparse
from collections import defaultdict
from pathlib import Path
import shutil

import orjson

def build(run, output):
    output.mkdir(parents=True, exist_ok=True)
    (output / 'cases').mkdir(exist_ok=True)
    read = lambda name: orjson.loads((run / name).read_bytes())
    plan = read('selection.json')
    predictions = {r['trace_id']: r for r in map(orjson.loads, (run / 'trajectory-predictions.jsonl').open('rb'))}
    points = defaultdict(dict)
    for row in read('positions.json'):
        points[row['trace_id']][row['token_index']] = dict(row)
    # Strip the large token/top-20 arrays; preserve both conditional explanations at every position.
    counts = defaultdict(int)
    for row in map(orjson.loads, (run / 'results.jsonl').open('rb')):
        if row['status'] != 'completed':
            continue
        point = points[row['trace_id']][row['token_index']]
        if row['condition'] == 'probability':
            point['probabilities'] = row['boolean_probabilities']
            point['probability'] = row['boolean_probabilities']['yes_normalized']
        else:
            point[row['condition']] = row['reasoning']
        counts[row['condition']] += 1
    assert dict(counts) == {c: plan['positions'] for c in ('probability', 'forced-true', 'forced-false')}
    catalog = []
    for trace, prediction in predictions.items():
        positions = sorted(points[trace].values(), key=lambda p: p['token_index'])
        assert all('forced-true' in p and 'forced-false' in p for p in positions)
        endpoint, = [p for p in positions if p['position_kind'] == 'transcript-end']
        assert endpoint['probability'] == prediction['probability']
        metadata = {k: v for k, v in prediction.items() if k not in ('forced_true_reasoning', 'forced_false_reasoning')}
        filename = f"cases/{trace.rsplit(':', 1)[1]}.json"
        case = dict(**metadata, positions=positions)
        (output / filename).write_bytes(orjson.dumps(case))
        catalog.append(dict(**metadata, file=filename, position_count=len(positions)))
    manifest = dict(selection=plan, completion=read('completion-verification.json'), diagnosis=read('diagnosis.json'), cases=catalog)
    (output / 'manifest.json').write_bytes(orjson.dumps(manifest))
    for name in ('trajectory-predictions.jsonl', 'errors.jsonl'):
        shutil.copyfile(run / name, output / name)
    print(f"Built {len(catalog)} cases, {sum(len(p) for p in points.values())} positions: {output}", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    build(args.run, args.output)
