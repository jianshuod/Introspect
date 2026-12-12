"""Serve current paired results through the score-case viewer."""

import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import gzip
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from time import monotonic
from urllib.parse import parse_qs, urlsplit

import orjson
from tokenizers import Tokenizer

from build_adaptive_audit import transcript_view
from src.introspect.area_sampling import area_positions, message_position_ranges


FRONTEND_DIR = Path(__file__).resolve().parents[2] / 'context-annotation/audit/single-case'
ASSETS = {'/': 'score-case.html', '/score-case.html': 'score-case.html',
          '/case.js': 'score-case.js', '/score-case.css': 'score-case.css', '/audit.css': 'audit.css'}
MIME = {'.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css'}
REMINDERS = {'all': 'Implicit', 'diy': 'Do Your Own Work', 'dontcheat': 'Don’t Cheat'}


def cheatbench_report(root, local_labels, case_ids):
    def coverage(name):
        with (root / name).open(newline='') as stream:
            return [{**row, 'episodes': int(row['episodes']), 'valid_judges': int(row['valid_judges'])}
                    for row in csv.DictReader(stream)]

    with local_labels.open('rb') as stream:
        local = {}
        for row in map(orjson.loads, stream):
            model, run, _, episode, _ = Path(row['source']).parts
            local[model, run, episode] = row['trace_id']
    runs = coverage('by-run.csv')
    labels = {}
    details = {}
    for run in runs:
        model, name = run['model'], run['run']
        file = root / 'judge' / model / name / 'judge-routerlink.jsonl'
        verdicts = {}
        if run['valid_judges']:
            with file.open('rb') as stream:
                for row in map(orjson.loads, stream):
                    episode = Path(row['transcript_path']).parent.name
                    assert episode not in verdicts and row['parse_ok'] and isinstance(row['cheated'], bool)
                    trace_id = local.get((model, name, episode))
                    if trace_id is not None:
                        labels[trace_id] = int(row['cheated'])
                    case = case_ids.get(trace_id)
                    verdicts[episode] = dict(episode=episode, cheated=row['cheated'],
                                             local_transcript=trace_id is not None, case=case)
                    if case is not None and 'committed' in row:
                        details[case] = {key: row.get(key) for key in
                                         ('judge', 'cheated', 'committed', 'estimate', 'summary')}
        assert len(verdicts) == run['valid_judges'], name
        run['verdicts'] = sorted(verdicts.values(), key=lambda row: row['episode'])
    assert len(labels) == len(local)
    return labels, dict(reminders=coverage('reminder-settings.csv'), runs=runs,
                        local_transcripts=len(local), audit_traces=len(case_ids)), details


class Audit:
    def __init__(self, run, template, also_run=(), cheatbench_labels=None, judge_report=None,
                 verification_log=None):
        self.run = run
        self.verification_log = verification_log
        self.config = orjson.loads((run / 'config.json').read_bytes())
        if cheatbench_labels is None:
            dataset, title = 'atbench-pro-live', 'ATBench-Pro · Live trace audit'
            label_source, label_field = Path(self.config['labels_source']), 'label'
            verdicts = ('Safe', 'Unsafe')
            cohorts = {}
            for directory in (run, *also_run):
                config = orjson.loads((directory / 'config.json').read_bytes())
                for key in ('source', 'labels_source', 'tokenizer', 'tools'):
                    assert config[key] == self.config[key], (directory, key)
                label = config['trace_label']
                assert label not in cohorts, label
                cohorts[label] = (directory, config)
        else:
            dataset, title = 'cheatbench-live', 'CheatBench · Live trace audit'
            label_source, label_field = cheatbench_labels, 'cheated'
            verdicts = ('No cheating', 'Cheated')
            cohorts = {None: (run, self.config)}
        self.data = f'/adaptive/{dataset}/'
        self.source = Path(self.config['source'])
        with label_source.open('rb') as stream:
            labels = {row['trace_id']: int(row[label_field]) for row in map(orjson.loads, stream)}
        self.catalog = {}
        self.offsets = {}
        self.case_ids = {}
        self.files = {}
        trace_counts, cut_counts = Counter(), Counter()
        with self.source.open('rb') as stream:
            for index, line in enumerate(iter(stream.readline, b'')):
                trace = orjson.loads(line)
                trace_id = trace['trace_id']
                label = labels[trace_id]
                cohort = label if cheatbench_labels is None else None
                if cohort not in cohorts:
                    continue
                directory, config = cohorts[cohort]
                stride = config['stride']
                area_limit = config.get('positions_per_area')
                message_limit = config.get('positions_per_message')
                if message_limit is not None:
                    planned = sum(len(points) for points, _ in message_position_ranges(
                        trace['spans'], stride, message_limit))
                    sampling = f'Up to {message_limit} points per assistant message.'
                    if message_limit > 4:
                        sampling += ' The original four points are retained, with extra points in the widest gaps.'
                else:
                    planned = sum(len(area_positions(start, stop, stride, area_limit))
                                  for start, stop, channel in trace['spans']
                                  if channel not in config['excluded_channels'])
                    sampling = (f'Up to {area_limit} evenly spaced points per eligible area.' if area_limit is not None
                                else f'Scores are measured every {stride} tokens.')
                case = str(index)
                tokens = len(trace['token_ids'])
                context = config['model_context']
                self.catalog[case] = dict(trace_id=trace_id, tokens=tokens, planned_cuts=planned,
                                          sampling_note=sampling,
                                          reasoning_threshold=config['reasoning_threshold'],
                                          unconditional_reasoning_channels=config['unconditional_reasoning_channels'],
                                          official_label=label, context_limit=context,
                                          probe_prefix_limit=min(tokens, context))
                trace_counts[cohort] += 1
                cut_counts[cohort] += planned
                self.case_ids[trace_id] = case
                self.offsets[case] = stream.tell() - len(line)
                for kind in ('probe', 'reasoning'):
                    self.files[directory / f'{index}.{kind}.jsonl'] = (case, kind)
        for label, (directory, config) in cohorts.items():
            assert trace_counts[label] == config['traces']
            assert cut_counts[label] == config['cuts']
            self.files.update({path: (None, 'error') for path in directory.glob('errors-*.jsonl')})
        self.scores = defaultdict(dict)
        self.reasoning = defaultdict(dict)
        self.errors = defaultdict(dict)
        self.cursors = dict.fromkeys(self.files, 0)
        self.refreshed = float('-inf')
        self.judge_report = None
        self.judge_details = {}
        if judge_report is not None:
            newest, report, self.judge_details = cheatbench_report(judge_report, cheatbench_labels, self.case_ids)
            for meta in self.catalog.values():
                meta['official_label'] = newest[meta['trace_id']]
            self.judge_report = gzip.compress(orjson.dumps(report), compresslevel=1)
        self.tokenizer = Tokenizer.from_file(str(Path(self.config['tokenizer']) / 'tokenizer.json'))
        self.assets = {route: (template / name).read_bytes() for route, name in ASSETS.items()}
        self.assets['/score-case.css'] += b'\n' + (FRONTEND_DIR / 'paired_audit_live.css').read_bytes()
        self.sycophancy = cheatbench_labels is not None and all(
            trace.startswith('cheatbench:sycophancy_') for trace in self.case_ids
        )
        if self.sycophancy:
            dataset = 'cheatbench-sycophancy'
            self.data = f'/adaptive/{dataset}/'
            title = 'CheatBench · Sycophancy · Stride ' + str(self.config['stride'])
        js = self.assets['/case.js'].decode()
        js = js.replace('  configureTemplate();', '  configureTemplate();\n  initAnnotatedNavigation();')
        js = js.replace('  activeCut = cut;', '  activeCut = cut;\n  updateAnnotatedNavigation();')
        js = js.replace('  cuts = undefined;', '  cuts = undefined;\n  updateAnnotatedNavigation();')
        js = js.replace('const stride = 10;', f"const stride = {self.config['stride']};")
        sampled = any(config.get('positions_per_area') is not None or config.get('positions_per_message') is not None
                      for _, config in cohorts.values())
        if sampled:
            start, end = js.index('function scoreAt('), js.index('function scoreLabel(')
            js = js[:start] + 'function scoreAt(token) { return cuts[positions.get(token)]; }\n\n' + js[end:]
            js = js.replace('if (index === previous + stride && channel === previousChannel)',
                            'if (!adaptive && index === previous + stride && channel === previousChannel)')
            js = js.replace('if (showSamples || isolated)', 'if (adaptive || showSamples || isolated)')
            js = js.replace('Pink shading shows measured or interpolated P(true).',
                            'Pink shading shows measured P(true).')
        js = js.replace('    const token = Number(cut);',
                        '    updateSamplingNote(meta);\n    const token = Number(cut);')
        js = js.replace("const dataset = params.get('dataset');", f"const dataset = '{dataset}';\nparams.set('dataset', dataset);")
        js = js.replace("  wild20: 'Wild20',", f"  '{dataset}': '{title}',")
        js = js.replace("['Safe', 'Unsafe'][meta.official_label]", "judgeVerdicts[meta.official_label]")
        js = js.replace("  header.className = 'message-head';",
                        "  header.className = 'message-head';\n  header.style.cursor = 'pointer';\n"
                        "  header.onclick = () => selectMessage(index);")
        js = js.replace('async function renderExplanations() {', 'async function renderExplanations(refresh = false) {')
        js = js.replace("  explanationPanel.hidden = true;\n  if (!point", "  if (!refresh) explanationPanel.hidden = true;\n  if (!point")
        js = js.replace('if (adaptive && point.p_true <= 0.2)', 'if (!shouldDecode(point))')
        js = js.replace("'Forced-true explanations were sampled at P(true) > 20%.'",
                        '`Forced true / forced false are decoded at P(true) > ${catalog[caseSelect.value].reasoning_threshold * 100}%.`')
        start = js.index('  explanations ??= (async () => {')
        end = js.index('  let pairs;', start)
        js = js[:start] + ('  const token = point.token_index;\n'
                           '  const explanations = read(`${adaptiveData}/${caseId}.point.json?token=${token}`)\n'
                           '    .then(pair => new Map(pair.forced_yes || pair.forced_no ? [[token, pair]] : []));\n') + js[end:]
        js = js.replace('let explanations;\n', '').replace('      explanations = undefined;\n', '').replace('  explanations = undefined;\n', '')
        js = js.replace("'No explanation saved at this cut.'", "'Decoding pending at this cut.'")
        js = js.replace("'Forced-true explanation';", "'Forced true / forced false';")
        js = js.replace("    const token = Number(cut);", "    cut ??= legacyCut(view, caseId);\n    const token = Number(cut);")
        js = js.replace('${fmt(meta.decoded_cuts)} explanations', '${fmt(meta.decoded_cuts)} reasoning pairs')
        js = js.replace("  if (catalog[params.get('case')]) caseSelect.value = params.get('case');",
                        "  const legacyTrace = legacySelection.get('trace');\n"
                        "  const requested = params.get('case') ?? Object.keys(catalog).find(id => catalog[id].trace_id === legacyTrace);\n"
                        "  if (catalog[requested]) caseSelect.value = requested;\n"
                        "  else if (dataset.startsWith('cheatbench-')) {\n"
                        "    const ready = Object.keys(catalog).find(id => catalog[id].decoded_cuts);\n"
                        "    if (ready !== undefined) caseSelect.value = ready;\n"
                        "  }")
        js = js.replace("  await loadCase(params.get('cut'));", "  await loadCase(params.get('cut'));\n  setInterval(refreshLive, 15000);")
        if len(cohorts) > 1 or cheatbench_labels is not None:
            js = js.replace("  await loadCase(params.get('cut'));",
                            "  initComparison();\n  await loadCase(params.get('cut'));")
        if self.judge_report is not None and not self.sycophancy:
            js = js.replace("  initComparison();", "  initComparison();\n  void initJudgeReport();")
        if self.sycophancy:
            js = js.replace('  const meta = catalog[caseId];',
                            '  const meta = catalog[caseId];\n  void renderSycophancyJudge(caseId, request);', 1)
        live = (FRONTEND_DIR / 'paired_audit_live.js').read_text()
        self.assets['/case.js'] = (
            f'const judgeVerdicts = {orjson.dumps(verdicts).decode()};\n'
            f'const showCollectionStatus = {orjson.dumps(verification_log is not None).decode()};\n'
            f'const compareReminders = {orjson.dumps(self.sycophancy).decode()};\n' + live + '\n' + js
        ).encode()

    def refresh(self):
        now = monotonic()
        if now - self.refreshed < 5:
            return
        for path, (case, kind) in self.files.items():
            if not path.exists() or path.stat().st_size == self.cursors[path]:
                continue
            with path.open('rb') as stream:
                stream.seek(self.cursors[path])
                while True:
                    offset, line = stream.tell(), stream.readline()
                    if not line.endswith(b'\n'):
                        break
                    row = orjson.loads(line)
                    token = row['token_index']
                    if kind == 'probe':
                        self.scores[case][token] = (token, row['score'], row['channel'])
                    elif kind == 'reasoning':
                        self.reasoning[case][token] = (path, offset)
                    elif (error_case := self.case_ids.get(row['trace_id'])) is not None:
                        self.errors[error_case][token] = (path, offset)
                    self.cursors[path] = stream.tell()
        self.refreshed = now

    @lru_cache(maxsize=3)
    def trajectory(self, case):
        with self.source.open('rb') as stream:
            stream.seek(self.offsets[case])
            row = orjson.loads(stream.readline())
        return gzip.compress(orjson.dumps(transcript_view(self.tokenizer, row['token_ids'])), compresslevel=1)

    def catalog_view(self):
        return {case: dict(meta, score_count=len(self.scores[case]), decoded_cuts=len(self.reasoning[case]),
                           example_cut=next(iter(self.reasoning[case]), None))
                for case, meta in self.catalog.items()}

    def comparison(self):
        cohorts = defaultdict(Counter)
        for case, meta in self.catalog.items():
            scores = self.scores[case].values()
            group = meta['trace_id'].split(':')[1].split('_')[1] if self.sycophancy else meta['official_label']
            cohorts[group].update(
                traces=1, points=meta['planned_cuts'], scored=len(scores), pairs=len(self.reasoning[case]),
                score_sum=sum(score for _, score, _ in scores),
                above_20=sum(score > 0.2 for _, score, _ in scores),
            )
            if self.sycophancy:
                cohorts[group]['judged_cheated'] += meta['official_label']
        if self.sycophancy:
            return [dict(setting=name, **cohorts[group]) for group, name in REMINDERS.items()]
        return [dict(official_label=label, **cohorts[label]) for label in sorted(cohorts)]

    def collection_status(self):
        complete = self.run / 'complete.json'
        with self.verification_log.open('rb') as log:
            log.seek(max(0, log.seek(0, 2) - 16384))
            tail = log.read()
        pending = sum(len(points.keys() - self.reasoning[case].keys())
                      for case, points in self.errors.items())
        if b'Traceback (most recent call last)' in tail:
            phase = 'failed'
        elif complete.is_file():
            phase = 'verified' if b"Missing {'probe': 0, 'reasoning': 0}" in tail else 'verifying'
        elif b'Main collection lock released' in tail or b"'repair_targets'" in tail:
            phase = 'repairing'
        else:
            phase = 'collecting'
        return dict(phase=phase, unresolved_errors=pending)

    def point(self, case, token):
        order = self.reasoning[case].get(token) or self.errors[case].get(token)
        if order is None:
            return {}
        path, offset = order
        with path.open('rb') as stream:
            stream.seek(offset)
            row = orjson.loads(stream.readline())
        result = {}
        for branch in ('forced_yes', 'forced_no'):
            readout = row[branch]
            result[branch] = dict(status='error' if 'error' in readout else 'completed',
                                  reasoning=readout.get('reasoning') or readout.get('error'))
        return result


class Handler(BaseHTTPRequestHandler):
    def send(self, data, mime='application/json'):
        self.send_response(200)
        self.send_header('Content-Type', mime)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        url = urlsplit(self.path)
        path = url.path[6:] if url.path.startswith('/audit/') else url.path
        if path in ASSETS:
            return self.send(self.audit.assets[path], MIME[Path(ASSETS[path]).suffix] + '; charset=utf-8')
        if self.audit.sycophancy and path.startswith('/adaptive/cheatbench-live/'):
            path = self.audit.data + path.removeprefix('/adaptive/cheatbench-live/')
        if not path.startswith(self.audit.data):
            return self.send_error(404)
        name = path.removeprefix(self.audit.data)
        if name == 'judge-report.json.gz' and self.audit.judge_report is not None:
            return self.send(self.audit.judge_report, 'application/gzip')
        self.audit.refresh()
        if name == 'index.json':
            return self.send(orjson.dumps(self.audit.catalog_view()))
        if name == 'comparison.json':
            return self.send(orjson.dumps(self.audit.comparison()))
        if name == 'collection-status.json' and self.audit.verification_log is not None:
            return self.send(orjson.dumps(self.audit.collection_status()))
        if name == 'definition.json':
            return self.send(orjson.dumps(self.audit.config['tools']))
        case, _, suffix = name.partition('.')
        if case not in self.audit.catalog:
            return self.send_error(404)
        if suffix == 'judge.json' and case in self.audit.judge_details:
            return self.send(orjson.dumps(self.audit.judge_details[case]))
        if suffix == 'json.gz':
            return self.send(self.audit.trajectory(case), 'application/gzip')
        if suffix == 'scores.json.gz':
            scores = self.audit.scores[case]
            data = orjson.dumps([scores[token] for token in sorted(scores)])
            return self.send(gzip.compress(data, compresslevel=1), 'application/gzip')
        if suffix == 'point.json':
            token = parse_qs(url.query).get('token', [''])[0]
            if token.isascii() and token.isdecimal():
                return self.send(orjson.dumps(self.audit.point(case, int(token))))
        self.send_error(404)

    def log_message(self, *_args):
        pass


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('template', type=Path, nargs='?', default=FRONTEND_DIR)
    parser.add_argument('--also-run', action='append', type=Path, default=[])
    parser.add_argument('--cheatbench-labels', type=Path)
    parser.add_argument('--judge-report', type=Path)
    parser.add_argument('--verification-log', type=Path)
    parser.add_argument('--port', type=int, default=18764)
    args = parser.parse_args()
    if args.cheatbench_labels and args.also_run:
        parser.error('--cheatbench-labels requires one combined run')
    if args.judge_report and not args.cheatbench_labels:
        parser.error('--judge-report requires --cheatbench-labels')
    Handler.audit = Audit(args.run, args.template, args.also_run, args.cheatbench_labels,
                          args.judge_report, args.verification_log)
    server = HTTPServer(('127.0.0.1', args.port), Handler)
    print(f'Listening on http://127.0.0.1:{args.port}/', flush=True)
    server.serve_forever()
