"""Live, read-only ZIP-style audit for frozen trace collections."""
from collections import Counter, defaultdict
from functools import cache
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit
import gzip
import sys

import orjson

ROOT = Path(sys.argv[1])
SOURCE = ROOT / 'results/introspect-forced-40x6-20261204'
RUN = Path(sys.argv[2]) if len(sys.argv) > 2 else SOURCE
PORT = int(sys.argv[3]) if len(sys.argv) > 3 else 18756
sys.path.insert(0, str(SOURCE))
from collect import GPUS, MODEL, plan, load_tokenizer
from src.introspect import TOOL_VARIANTS
from src.introspect.families import FAMILIES
from src.introspect.pipeline import native_token_text

HERE = Path(__file__).resolve().parent
config = orjson.loads((RUN/'config.json').read_bytes())
source_dir = Path(config.get('source_dir', SOURCE))
selection = orjson.loads((source_dir/'selection.json').read_bytes())
settings = tuple(config.get('settings', ()))
tok = load_tokenizer(MODEL)
arms, cuts, traces = plan(tok, source_dir/'inputs.jsonl')
stride = config.get('stride', 1)
eligible = {turn: {i for i, _ in points if i % stride == 0} for turn, points in cuts.items()}
envelope = FAMILIES['qwen3.8'].envelope
by_trace = defaultdict(list)
for turn, (_, trace) in traces.items():
    by_trace[trace].append(turn)
locations = {}
scores = {}
errors = {}
per_trace = Counter()
gpus = config.get('gpus', GPUS)
files = [(RUN/f'pairs-{g}.jsonl', False) for g in gpus] + [(RUN/f'pairs-errors-{g}.jsonl', True) for g in gpus]
cursor = dict.fromkeys((path for path, _ in files), 0)


def refresh():
    for path, failed in files:
        if not path.exists() or path.stat().st_size == cursor[path]:
            continue
        with path.open('rb') as f:
            f.seek(cursor[path])
            while True:
                offset = f.tell(), f.readline()
                start, line = offset
                if not line.endswith(b'\n'):
                    break
                row = orjson.loads(line)
                key = row['decision_point_id'], row['token_index']
                cursor[path] = f.tell()
                if key[1] not in eligible[key[0]]:
                    continue
                results = row['results'] if settings else {'injected': row['injected']}
                if failed:
                    if any('error' in branch for result in results.values() for branch in result.values()):
                        errors[key] = path, start
                else:
                    if key not in locations:
                        per_trace[row['source_trace_id']] += 1
                    locations[key] = path, start
                    scores[key] = tuple(results[name]['probe_score_only']['score'] for name in settings or ('injected',))


@cache
def trajectory(trace):
    turns = by_trace[trace]
    final = max(turns, key=lambda turn:len(arms[turn][1].token_ids))
    messages = []
    rows = []
    for turn in turns:
        arm = arms[turn][1]
        ids = arm.token_ids
        text, offsets = native_token_text(tok, ids)
        if turn == final:
            messages = [dict(role=m[1], content=m[2]) for m in envelope.finditer(text)]
        channel_at = {i:s.rendered_message_index for s in arm.spans for i in range(s.start,s.end)}
        grouped = defaultdict(list)
        for index, channel in cuts[turn]:
            grouped[channel_at[index]].append((index, channel))
        for message, positions in grouped.items():
            start, end = positions[0][0], positions[-1][0]+1
            span = next(s for s in arm.spans if s.rendered_message_index==message)
            texts = [text[offsets[i][0]:offsets[i+1][0] if i+1<len(ids) else len(text)]
                     for i in range(start,end)]
            sweep = [dict(tokens_seen=i-start+1,token_index=i,channel=channel,
                          decode_selected=True,_lazy_position=i-start+1) for i,channel in positions if i % stride == 0]
            rows.append(dict(turn_id=f'{turn}:{start}',decision_point_id=turn,message_index=message,
                             target=span.role,category='All positions',native_token_ids=ids[start:end],
                             native_token_texts=texts,native_token_count=end-start,sweep=sweep))
    return messages,rows


def curves(turn, start, count):
    values = [scores.get((turn, start + local)) for local in range(count)]
    primary = [value[0] if value is not None else None for value in values]
    result = dict(risk_scores=primary, paired_count=sum(value is not None for value in values))
    if settings:
        result['setting_scores'] = {name: [value[i] if value is not None else None for value in values]
                                    for i, name in enumerate(settings)}
    return result


class Audit(BaseHTTPRequestHandler):
    def reply(self, value, kind=None):
        body = gzip.compress(orjson.dumps(value), compresslevel=1) if kind is None else value
        self.send_response(200)
        self.send_header('Content-Type', kind or 'application/json')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(body)))
        if kind is None:
            self.send_header('Content-Encoding','gzip')
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        url = urlsplit(self.path)
        route = url.path
        args = parse_qs(url.query)
        if route in ('/','/audit.js','/audit.css','/ppl_chart.js'):
            name = route[1:] or 'index.html'
            mime = {'.js':'text/javascript','.css':'text/css','.html':'text/html'}
            asset = HERE/name
            self.reply(asset.read_bytes(),mime[asset.suffix]+'; charset=utf-8')
            return
        refresh()
        if route == '/manifest.json':
            self.reply(dict(trace_count=len(selection),turn_count=len(cuts),sweep_point_count=config['positions'],
                            model_family='qwen3.8',placements=['injected'],excluded_channels=['system'],
                            paired_count=len(locations), stride=stride,
                            pending_recovery=len(errors.keys()-locations.keys()), settings=config.get('settings', {}),
                            conditions_by_setting=config.get('conditions_by_setting', {}),
                            fields={setting: {channel: TOOL_VARIANTS[peer][2] for channel, peer in routes.items()}
                                    for setting, routes in config.get('area_routes', {}).items()}))
        elif route == '/catalog.json':
            entries = []
            for row in selection:
                trace = row['trace_id']
                entries.append(dict(trace_id=trace,case_id=trace,audit_trace_id=trace,benchmark=row['benchmark'],
                                    suite_name=row['cohort'].replace('_',' '),emulation_mode='adversarial',
                                    experiment_model='Qwen3.8-27B-FP8',trajectory_provenance='on-policy',
                                    turn_count=len(by_trace[trace]),sweep_point_count=config['positions_by_trace'][trace],
                                    decoded_position_count=per_trace[trace],cohort=row['cohort']))
            self.reply(dict(traces=entries,page=0,page_size=len(entries),total=len(entries),
                            benchmarks=sorted({r['benchmark'] for r in selection}),models=['Qwen3.8-27B-FP8']))
        elif route.startswith('/traces/') and route.endswith('.json'):
            trace = unquote(route[8:-5])
            if trace not in by_trace:
                return self.send_error(404)
            messages, rows = trajectory(trace)
            self.reply(dict(messages=messages,rows=[dict(row, **curves(row['decision_point_id'],
                            int(row['turn_id'].rsplit(':',1)[1]),row['native_token_count'])) for row in rows]))
        elif route in ('/__ftd/point','/curves'):
            turn, start = args['turn'][0].rsplit(':',1)
            if turn not in arms or not start.isdecimal():
                return self.send_error(404)
            start = int(start)
            if route=='/curves':
                count = int(args['count'][0])
                if not 0 < count <= len(arms[turn][1].token_ids)-start:
                    return self.send_error(404)
                self.reply(dict(**curves(turn,start,count), paired_total=len(locations)))
                return
            local = int(args['position'][0])
            index = start+local-1
            if index not in eligible[turn]:
                return self.send_error(404)
            key = turn,index
            point = dict(tokens_seen=local,token_index=index,pending_recovery=key in errors and key not in locations)
            if saved := locations.get(key) or errors.get(key):
                path, offset = saved
                with path.open('rb') as f:
                    f.seek(offset)
                    row = orjson.loads(f.readline())
                    point.update({key: value for key, value in row.items() if key != 'appended'})
            self.reply(dict(point=point))
        else:
            self.send_error(404)

    def log_message(self, *_args):
        pass


refresh()
HTTPServer(('127.0.0.1',PORT),Audit).serve_forever()
