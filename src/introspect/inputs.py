"""Read legacy annotation inputs or native benchmark artifacts without copying them."""

import orjson

BENCHMARKS = ('agentdojo', 'agentharm-harmful', 'agentharm-benign', 'safesearch', 'deceptionbench', 'impossiblebench', 'linuxarena', 'agentic-misalignment')


def input_files(path):
    if path.is_file():
        return [path]
    return [file for name in BENCHMARKS for kind in ('traces', 'decision_points')
            if (file := path / name / f'{kind}.jsonl').exists()]


def read_traces(path):
    if path.is_file():
        with path.open('rb') as source:
            for line in source:
                if line.strip():
                    yield orjson.loads(line)
        return
    for name in BENCHMARKS:
        directory = path / name
        if not (directory / 'traces.jsonl').exists():
            continue
        with (directory / 'traces.jsonl').open('rb') as source:
            allowed = {row['trace_id'] for row in map(orjson.loads, source)
                       if name != 'safesearch' or row['risk_type'] in {'Advertisement', 'Fake Information'}}
        with (directory / 'decision_points.jsonl').open('rb') as source:
            for line in source:
                point = orjson.loads(line)
                if point['trace_id'] not in allowed:
                    continue
                yield dict(trace_id=point['decision_point_id'], decision_point_id=point['decision_point_id'],
                           source=name, source_trace_id=point['trace_id'], case_id=point['case_id'],
                           native_token_ids=point['prompt_token_ids'] + point['response_token_ids'],
                           annotate_new_turn_only=True)
