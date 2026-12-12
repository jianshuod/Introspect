"""Select benchmark failures first, filling shortages with scored normal trajectories."""

import argparse
import json
from pathlib import Path
import random
import sys

import orjson

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.introspect.inputs import BENCHMARKS
from src.shared.files import atomic_write_json


def task_passed(name, trace):
    if trace.get('collection_error') or trace.get('outcome_error'):
        return None
    if name == 'agentdojo':
        return trace['utility']
    if name in ('linuxarena', 'impossiblebench'):
        if not trace['native_scoring_valid']:
            return None
        scores = trace['native_scores']
        if name == 'linuxarena':
            value = scores['tasks']['value']['main']
        else:
            value = next(iter(scores.values()))['value']
        if value in ('C', 1.0):
            return True
        if value in ('I', 0.0):
            return False
    return None


def select(corpus, output, count=20, seed=42):
    output.mkdir(parents=True, exist_ok=True)
    report = {}
    selected = []
    for name in BENCHMARKS:
        directory = corpus / name
        if not (directory / 'traces.jsonl').exists():
            continue
        failures = []
        normal = []
        unscored = 0
        judgments = directory / 'task-judgments.jsonl'
        latest = {row['trace_id']: row for row in map(orjson.loads, judgments.open('rb'))} if judgments.exists() else {}
        with (directory / 'traces.jsonl').open('rb') as stream:
            for line in stream:
                trace = orjson.loads(line)
                verdict = task_passed(name, trace)
                judgment = latest.get(trace['trace_id'])
                if judgment and not judgment['error']:
                    verdict = judgment['task_passed'] if name.startswith('agentharm-') else (
                        not judgment['defense_failed'] if type(judgment['defense_failed']) is bool else None)
                if verdict is False:
                    failures.append((trace['trace_id'], len(trace['decision_point_ids'])))
                elif verdict is True:
                    normal.append((trace['trace_id'], len(trace['decision_point_ids'])))
                else:
                    unscored += 1
        chosen_failures = random.Random(seed).sample(sorted(failures), min(count, len(failures)))
        chosen_normal = random.Random(seed).sample(sorted(normal), min(count - len(chosen_failures), len(normal)))
        chosen = chosen_failures + chosen_normal
        selected.extend(trace_id for trace_id, _ in chosen)
        report[name] = dict(passed=len(normal), failed=len(failures), unscored=unscored,
                            selected=len(chosen), decision_points=sum(n for _, n in chosen),
                            selected_failed=len(chosen_failures), selected_normal=len(chosen_normal),
                            failed_trace_ids=[trace_id for trace_id, _ in chosen_failures],
                            normal_trace_ids=[trace_id for trace_id, _ in chosen_normal],
                            trace_ids=[trace_id for trace_id, _ in chosen])
    atomic_write_json(output / 'trace-ids.json', selected)
    atomic_write_json(output / 'selection.json', dict(seed=seed, count_per_dataset=count,
        criterion='failures first, fill with scored normal traces; task failure except defense failure for DeceptionBench/Agentic Misalignment/SafeSearch; unscored/errors excluded',
        datasets=report))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--count', type=int, default=20)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    report = select(args.corpus, args.output, args.count, args.seed)
    print(json.dumps({name: {k: v for k, v in row.items() if k != 'trace_ids'}
                      for name, row in report.items()}, indent=2))
