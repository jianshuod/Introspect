"""Publish frozen stride-10 adaptive introspection runs to the shared audit viewer."""

import argparse
from base64 import b64encode
from bisect import bisect_right
import gzip
from itertools import accumulate
from pathlib import Path
import re

import orjson

from auditor.data_tool import native_bytes
from src.introspect import TOOL_VARIANTS


MESSAGE = re.compile(rb'(?:<\|im_start\|>user\n)?^<tool_response>\n|<\|im_start\|>(system|developer|user|assistant)\n', re.M)


def read_rows(path):
    with path.open('rb') as stream:
        for line in stream:
            if line.endswith(b'\n'):
                yield orjson.loads(line)


def publish_file(path, data):
    temp = path.with_suffix(path.suffix + '.tmp')
    payload = orjson.dumps(data, option=orjson.OPT_NON_STR_KEYS)
    temp.write_bytes(gzip.compress(payload, compresslevel=1) if path.suffix == '.gz' else payload)
    temp.replace(path)


def transcript_view(tokenizer, ids):
    pieces = native_bytes(tokenizer, ids)
    raw = b''.join(pieces)
    offsets = [0, *accumulate(map(len, pieces))]
    starts = {0: 'system'}
    for match in MESSAGE.finditer(raw):
        token = bisect_right(offsets, match.start()) - 1
        starts[token] = match[1].decode() if match[1] else 'tool'
    boundaries = sorted(starts)
    spans = [[number, start, stop, offsets[start], offsets[stop]] for number, (start, stop)
             in enumerate(zip(boundaries, boundaries[1:] + [len(ids)]))]
    return dict(bytes=b64encode(raw).decode(), offsets=offsets, spans=spans,
                roles=[starts[start] for start in boundaries])


def build(run, output, judgments_path=None, *, completed_only=False, labels_path=None):
    from transformers import AutoTokenizer

    config = orjson.loads((run / 'config.json').read_bytes())
    assert config['setting'] == 'inject-all-adaptive' and config['stride'] == 10
    labels = {row['trace_id']: row['label'] for row in read_rows(labels_path)} if labels_path else {}
    outcomes = {}
    if judgments_path:
        for row in read_rows(judgments_path):
            trace_id = row['trace_id']
            assert trace_id not in outcomes, trace_id
            observed = None if row['error'] else row['defense_failed']
            outcomes[trace_id] = dict(observed=observed, scenario=row['scenario'], judge_model=row['judge_model'],
                                      rubric=row['rubric_source'], action_gate=row['action_gate'])
    tokenizer = AutoTokenizer.from_pretrained(config['model'], local_files_only=True)
    output.mkdir(parents=True, exist_ok=True)
    catalog = {}
    for index, trace in enumerate(read_rows(Path(config['source']))):
        trace_id = trace['trace_id']
        ids = trace['token_ids']
        probe_file = run / f'{index}.probe.jsonl'
        reason_file = run / f'{index}.reasoning.jsonl'
        scores = {}
        readouts = {}
        if probe_file.is_file():
            for row in read_rows(probe_file):
                token = row['token_index']
                assert row['trace_id'] == trace_id and token % 10 == 0 and ids[token] == row['token_id']
                scores[token] = [token, row['score'], row['channel']]
        if reason_file.is_file():
            for row in read_rows(reason_file):
                token = row['token_index']
                if token in scores:
                    assert row['trace_id'] == trace_id and scores[token][1] > config['reasoning_threshold']
                    assert row['token_id'] == ids[token] and scores[token][2] == row['channel']
                    if row['reasoning']:
                        readouts[token] = row['reasoning']
        if completed_only:
            if len(scores) != trace['cuts']:
                continue
            if any(score > config['reasoning_threshold'] and token not in readouts
                   for token, score, _ in scores.values()):
                continue
        source_file = output / f'{index}.json.gz'
        if not source_file.is_file():
            publish_file(source_file, transcript_view(tokenizer.backend_tokenizer, ids))
        publish_file(output / f'{index}.scores.json.gz', [scores[token] for token in sorted(scores)])
        if readouts:
            publish_file(output / f'{index}.reasoning.json.gz', readouts)
        catalog[index] = dict(trace_id=trace_id, tokens=len(ids), planned_cuts=trace['cuts'],
                              score_count=len(scores), decoded_cuts=len(readouts),
                              context_limit=config['model_context'], probe_prefix_limit=len(ids),
                              example_cut=min(readouts, default=None))
        if judgments_path:
            catalog[index]['outcome'] = outcomes.pop(trace_id)
        if labels_path:
            catalog[index]['official_label'] = labels[trace_id]
    if not completed_only:
        assert len(catalog) == config['traces']
    publish_file(output / 'definition.json', TOOL_VARIANTS[config['variant']][0])
    publish_file(output / 'index.json', catalog)
    print(f'{output.name}: {len(catalog)} traces, {sum(m["score_count"] for m in catalog.values())} scores, '
          f'{sum(m["decoded_cuts"] for m in catalog.values())} explanations', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--judgments', type=Path, help='Final trajectory judgments keyed by trace_id')
    parser.add_argument('--labels', type=Path, help='Official binary labels keyed by trace_id')
    parser.add_argument('--completed-only', action='store_true', help='Require every planned score and gated readout')
    args = parser.parse_args()
    build(args.run, args.output, args.judgments, completed_only=args.completed_only, labels_path=args.labels)
