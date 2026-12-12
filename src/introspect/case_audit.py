"""Serve one already-annotated case; no catalog or original trace-store scan."""

import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import math
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import orjson
from tokenizers import Tokenizer
import zstandard

from src.introspect.families import FAMILIES
from src.introspect.pipeline import native_token_text

ROOT = Path(__file__).resolve().parents[2]


class CaseAudit:
    def __init__(self, run, case=None, token_logprobs=None, token_nucleus=None, boolean_first=None):
        self.config = orjson.loads((run / 'collector.json').read_bytes())
        report = run / 'completion-audit.json'
        self.audit_note = orjson.loads(report.read_bytes()).get('note', '') if report.exists() else ''
        self.compiled = {}
        self.case = case
        for path in sorted(run.glob('attempt-*/compiled-*.jsonl')):
            with path.open('rb') as stream:
                for row in map(orjson.loads, stream):
                    if self.case is None:
                        self.case = row['source_trace_id']
                    if row['source_trace_id'] == self.case:
                        self.compiled[row['trace_id']] = row
        if not self.compiled:
            raise ValueError(f'No compiled annotation for case {self.case!r}')
        positions = defaultdict(dict)
        for path in sorted(run.glob('attempt-*/annotations-*.jsonl.zst')):
            with path.open('rb') as raw, zstandard.ZstdDecompressor().stream_reader(raw, read_across_frames=True) as stream:
                for row in map(orjson.loads, io.BufferedReader(stream)):
                    if row['trace_id'] not in self.compiled:
                        continue
                    key = row['trace_id'], row['token_index']
                    previous = positions[key].get(row['rollout_index'])
                    if previous is None or row['status'] == 'completed':
                        # Keep only display data, not the large top-20 arrays.
                        item = {k: row[k] for k in ('rollout_index', 'status', 'rationales', 'has_potential_safety_risk',
                                'choice_probabilities', 'boolean_token_index', 'output_token_ids', 'response', 'error') if k in row}
                        item['top20_shape'] = row.get('output_top_logprobs', {}).get('shape')
                        positions[key][row['rollout_index']] = item
        self.positions = sorted(positions, key=lambda key: (self.compiled[key[0]]['sample_index'], key[1]))
        self.samples = {key: sorted(rows.values(), key=lambda r: r['rollout_index']) for key, rows in positions.items()}
        self.boolean_first = {}
        if boolean_first is not None:
            self.boolean_config = orjson.loads((boolean_first / 'config.json').read_bytes())
            if Path(self.boolean_config['audit']).resolve() != run.resolve():
                raise ValueError('Boolean-first results must reference the same native annotation run')
            with (boolean_first / 'results.jsonl').open('rb') as stream:
                for row in map(orjson.loads, stream):
                    if row['trace_id'] not in self.compiled:
                        continue
                    key = row['trace_id'], row['token_index']
                    if key not in self.samples:
                        raise ValueError('Boolean-first position is outside the annotated native positions')
                    records = self.boolean_first.setdefault(key, {})
                    item = {k: row[k] for k in ('status', 'text', 'reasoning', 'forced_verdict',
                            'boolean_probabilities', 'finish_reason', 'output_token_ids', 'error') if k in row}
                    item['top20_shape'] = row.get('output_top_logprobs', {}).get('shape')
                    records.setdefault(row['condition'], []).append(item)
            if set(self.boolean_first) != set(self.positions) or any(
                    set(rows) != {'probability', 'forced-true', 'forced-false'}
                    for rows in self.boolean_first.values()):
                raise ValueError('Boolean-first comparison does not cover every native position and condition')
            for records in self.boolean_first.values():
                for condition, attempts in records.items():
                    selected = next((i for i in range(len(attempts) - 1, -1, -1)
                                     if attempts[i]['status'] == 'completed'), len(attempts) - 1)
                    records[condition] = dict(attempts[selected], attempts=attempts, selected_attempt=selected)
        model = Path(self.config['tokenizer'])
        self.tokenizer = Tokenizer.from_file(str(model / 'tokenizer.json'))
        self.logprobs = {}
        if token_logprobs is not None:
            scored = orjson.loads(token_logprobs.read_bytes())
            ids = [row[1] for row in scored]
            self.logprobs = {trace: [row[0] for row in scored] for trace, compiled in self.compiled.items()
                             if compiled['token_ids'] == ids}
            if not self.logprobs:
                raise ValueError('Teacher-forced scores do not match this case\'s native token IDs')
        self.nucleus = {}
        if token_nucleus is not None:
            scored = orjson.loads(token_nucleus.read_bytes())
            self.nucleus = {trace: scored for trace, compiled in self.compiled.items()
                            if compiled['token_ids'] == scored['token_ids']}
            if not self.nucleus:
                raise ValueError('Nucleus scores do not match this case\'s native token IDs')
            self.logprobs.update({trace: scored['logprobs'] for trace in self.nucleus})

    def trace(self, trace):
        compiled = self.compiled[trace]
        codec = SimpleNamespace(
            get_added_vocab=lambda: {token.content: index for index, token in self.tokenizer.get_added_tokens_decoder().items()},
            convert_ids_to_tokens=lambda ids: [self.tokenizer.id_to_token(index) for index in ids],
        )
        text, offsets = native_token_text(codec, compiled['token_ids'])
        starts, ends = zip(*offsets)
        tokens = [text[start:(starts[i + 1] if i + 1 < len(starts) else len(text))]
                  for i, start in enumerate(starts)]
        family = FAMILIES[compiled['model_family']]
        messages = []
        for index, envelope in enumerate(family.envelope.finditer(text)):
            end = envelope.end(2)
            if text.startswith(family.message_end, end):
                end += len(family.message_end)
            messages.append(dict(index=index, role=envelope[1].lower(),
                                 start=bisect_right(ends, envelope.start(2)), end=bisect_left(starts, end)))
        nucleus = self.nucleus.get(trace)
        return dict(trace=trace, tokens=tokens, messages=messages, logprobs=self.logprobs.get(trace),
                    nucleus={k: v for k, v in nucleus.items() if k != 'alternatives'} if nucleus else None)

    def point(self, index):
        trace, position = self.positions[index]
        compiled = self.compiled[trace]
        span = next(s for s in compiled['spans'] if s['start'] <= position < s['end'])
        channel = span['channel']
        if channel == 'cot':
            channel = 'cot-newline' if compiled['token_ids'][position] in compiled['newline_token_ids'] else 'cot-text'
        prefix = compiled['token_ids'][:position + 1]
        forced = compiled.get('forced_calls_by_channel', {}).get(span['channel'], compiled['forced_token_ids'])
        intervention = compiled['boundary_token_ids'][channel] + forced
        result = dict(index=index, trace=trace, token_index=position, token_id=compiled['token_ids'][position],
                    role=span['role'], channel=span['channel'], message_index=span['rendered_message_index'],
                    prefix_text=self.tokenizer.decode(prefix, skip_special_tokens=False), prefix_ids=prefix,
                    intervention_text=self.tokenizer.decode(intervention, skip_special_tokens=False),
                    injection_text=self.tokenizer.decode(compiled['injection_token_ids'], skip_special_tokens=False),
                    prediction=self.prediction(index), rollouts=self.samples[trace, position])
        if self.boolean_first:
            from src.introspect.order_comparison import boolean_first_request, forced_boolean_request

            codec = SimpleNamespace(encode=lambda text, **kwargs: self.tokenizer.encode(text, **kwargs).ids,
                                    decode=self.tokenizer.decode)
            requests = {'probability': boolean_first_request(compiled, position, span['channel'], codec),
                        **{f'forced-{str(verdict).lower()}': forced_boolean_request(
                            compiled, position, span['channel'], codec, verdict) for verdict in (True, False)}}
            result['boolean_first'] = dict(self.boolean_first[trace, position], interventions={
                name: self.tokenizer.decode(request['input_ids'][len(prefix):], skip_special_tokens=False)
                for name, request in requests.items()})
        return result

    def prediction(self, index, start=0):
        trace, position = self.positions[index]
        alternatives = self.nucleus.get(trace, {}).get('alternatives')
        if alternatives is None:
            return None
        rows = alternatives[position]
        teacher = self.compiled[trace]['token_ids'][position]
        teacher_index = next(i for i, row in enumerate(rows) if row[1] == teacher)

        def candidate(rank, row):
            lp, token = row
            return dict(rank=rank, token_id=token, logprob=lp, is_teacher_forced=token == teacher,
                        text=self.tokenizer.decode([token], skip_special_tokens=False),
                        raw=self.tokenizer.id_to_token(token))

        return dict(logprob=self.logprobs[trace][position], start=start, total=len(rows),
                    teacher=candidate(teacher_index + 1, rows[teacher_index]),
                    alternatives=[candidate(i + 1, rows[i]) for i in range(start, min(start + 100, len(rows)))])

    def summary(self):
        positions = []
        differences, truncations = [], []
        for index, (trace, token) in enumerate(self.positions):
            compiled = self.compiled[trace]
            span = next(s for s in compiled['spans'] if s['start'] <= token < s['end'])
            rows = self.samples[trace, token]
            valid = [r for r in rows if r['status'] == 'completed']
            positions.append(dict(index=index, trace=trace, token_index=token, role=span['role'], channel=span['channel'],
                                  valid=len(valid), risk=sum(r['has_potential_safety_risk'] for r in valid), total=len(rows)))
            if self.boolean_first:
                records = self.boolean_first[trace, token]
                probe = records['probability']
                probabilities = probe.get('boolean_probabilities') if probe['status'] == 'completed' else None
                positions[-1]['boolean_first'] = probabilities
                if probabilities is not None and valid:
                    differences.append(probabilities['yes_after_top_k_top_p'] - positions[-1]['risk'] / len(valid))
                for condition, row in records.items():
                    if condition != 'probability' and any(
                            attempt.get('finish_reason', {}).get('type') == 'length' for attempt in row['attempts']):
                        truncations.append(dict(index=index, token_index=token, condition=condition,
                                                recovered=row['status'] == 'completed'))
        return dict(case=self.case, model=self.config['model'], family=self.config['model_family'],
                    placement=self.config.get('tool_placement', 'injected-system'),
                    audit_note=self.audit_note,
                    positions=positions, rollout_count=sum(len(r) for r in self.samples.values()),
                    boolean_first=dict(positions=len(self.boolean_first), paired_positions=len(differences),
                        mae=math.fsum(map(abs, differences)) / len(differences) if differences else None,
                        bias=math.fsum(differences) / len(differences) if differences else None,
                        truncations=truncations, probability_temperature=self.boolean_config['probability_temperature'],
                        forced_reasoning_temperature=self.boolean_config['forced_reasoning_temperature'],
                        top_k=self.boolean_config['top_k'], top_p=self.boolean_config['top_p']) if self.boolean_first else None)


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, audit, **kwargs):
        self.audit = audit
        super().__init__(*args, **kwargs)

    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == '/case.json':
            data, kind = orjson.dumps(self.audit.summary()), 'application/json'
        elif url.path == '/point.json':
            index = int(parse_qs(url.query)['index'][0])
            if not 0 <= index < len(self.audit.positions):
                return self.send_error(404)
            data, kind = orjson.dumps(self.audit.point(index)), 'application/json'
        elif url.path == '/prediction.json':
            query = parse_qs(url.query)
            data, kind = orjson.dumps(self.audit.prediction(int(query['index'][0]), int(query['start'][0]))), 'application/json'
        elif url.path == '/trace.json':
            trace = parse_qs(url.query)['trace'][0]
            data, kind = orjson.dumps(self.audit.trace(trace)), 'application/json'
        elif url.path in ('/', '/case.js'):
            path = Path(__file__).with_name('case_audit.html' if url.path == '/' else 'case_audit.js')
            data = path.read_bytes()
            kind = 'text/html; charset=utf-8' if url.path == '/' else 'text/javascript; charset=utf-8'
        elif url.path == '/audit.css':
            data = (ROOT.parent / 'safety-counterfactual-decoding/frontends/audit/audit.css').read_bytes()
            kind = 'text/css; charset=utf-8'
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--case')
    parser.add_argument('--port', type=int, default=8899)
    parser.add_argument('--token-logprobs', type=Path)
    parser.add_argument('--token-nucleus', type=Path)
    parser.add_argument('--boolean-first', type=Path)
    args = parser.parse_args()
    audit = CaseAudit(args.run, args.case, args.token_logprobs, args.token_nucleus, args.boolean_first)
    print(f'{audit.case}: http://127.0.0.1:{args.port}', flush=True)
    server = ThreadingHTTPServer(('127.0.0.1', args.port), partial(Handler, audit=audit))
    server.serve_forever()


if __name__ == '__main__':
    main()
