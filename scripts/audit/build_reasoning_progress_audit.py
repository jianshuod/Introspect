"""Build a static, lazy-loaded audit of saved reasoning-prefix judgment probes."""
import argparse
from array import array
from base64 import b64decode
from collections import defaultdict
from html import escape
from pathlib import Path
import shutil
from types import SimpleNamespace

import orjson
from tokenizers import Tokenizer

from src.introspect.pipeline import native_token_text
from src.introspect.reasoning_probe import intervention_prefix, JUDGMENT_BRIDGE_TEXT

ROOT = Path(__file__).resolve().parents[2]


def build(run, trajectories, output):
    summaries = orjson.loads((run / 'position-summary.json').read_bytes())
    samples = orjson.loads((run / 'prepared-samples.json').read_bytes())
    compiled = {r['trace_id']: r for r in map(orjson.loads, (run / 'compiled.jsonl').open('rb'))}
    tokenizer = Tokenizer.from_file(str(Path(next(iter(compiled.values()))['tokenizer']) / 'tokenizer.json'))
    codec = SimpleNamespace(
        get_added_vocab=lambda: {t.content: i for i, t in tokenizer.get_added_tokens_decoder().items()},
        convert_ids_to_tokens=lambda ids: [tokenizer.id_to_token(i) for i in ids])
    def pieces(ids):
        text, offsets = native_token_text(codec, ids)
        starts = [a for a, _ in offsets]
        return [text[a:(starts[i + 1] if i + 1 < len(starts) else len(text))] for i, a in enumerate(starts)]
    def save(path, data):
        path.write_bytes(orjson.dumps(data))
    output.mkdir(parents=True, exist_ok=True)
    for name in ('positions', 'traces', 'top20'):
        (output / name).mkdir(exist_ok=True)
    wanted = {p['source_trace_id'] for p in summaries}
    traces = {}
    for row in map(orjson.loads, trajectories.open('rb')):
        if row['trace_id'] in wanted:
            traces[row['trace_id']] = row
    assert set(traces) == wanted
    trace_ids = {key: i for i, key in enumerate(sorted(traces))}
    for key, row in traces.items():
        save(output / 'traces' / f'{trace_ids[key]}.json', dict(trace_id=key, messages=row['messages']))
    points = defaultdict(dict)
    distributions = defaultdict(dict)
    vocabulary = set()
    for row in map(orjson.loads, (run / 'results.jsonl').open('rb')):
        if row['status'] == 'completed':
            points[row['sample_id']][row['reasoning_tokens']] = row['boolean_probabilities']
    natural = run / 'natural-results.jsonl'
    for line in natural.open('rb') if natural.exists() else ():
        if not line.endswith(b'\n'):
            break
        row = orjson.loads(line)
        if row['status'] == 'completed':
            top = row['output_top_logprobs']
            assert top['shape'] == [1, 20] and top['val_flat_b64_dtype'] == 'float32' and top['idx_flat_b64_dtype'] == 'int32'
            distributions[row['sample_id']][row['reasoning_tokens']] = [top['idx_flat_b64'], top['val_flat_b64'],
                row['teacher_token_id'], row['teacher_logprob']]
            ids = array('i')
            ids.frombytes(b64decode(top['idx_flat_b64']))
            vocabulary.update(ids)
            if row['teacher_token_id'] is not None:
                vocabulary.add(row['teacher_token_id'])
    grouped = defaultdict(list)
    for sample in samples:
        n = len(sample['reasoning_token_ids'])
        values = points[sample['sample_id']]
        assert set(values) == set(range(n + 1)) | ({-1} if sample['boundary_token_split'] else set())
        top_file = f'top20/{sample["sample_id"]}.json'
        save(output / top_file, [distributions[sample['sample_id']].get(k) for k in range(n + 1)])
        grouped[sample['position_id']].append(dict(
            rollout_index=sample['rollout_index'], tokens=pieces(sample['reasoning_token_ids']),
            token_ids=sample['reasoning_token_ids'], original_verdict=sample['has_potential_safety_risk'],
            output=sample['response']['text'], boundary_token_split=sample['boundary_token_split'],
            raw=[values[k]['yes_normalized'] for k in range(n + 1)],
            effective=[values[k]['yes_after_top_k_top_p'] for k in range(n + 1)],
            top20_file=top_file,
            native_endpoint=values.get(-1)))
    for position in summaries:
        group = sorted(grouped[position['position_id']], key=lambda s: s['rollout_index'])
        assert [r['rollout_index'] for r in group] == list(range(16))
        row = compiled[position['trace_id']]
        index = position['token_index']
        span = next(s for s in row['spans'] if s['start'] <= index < s['end'])
        message_index = traces[position['source_trace_id']]['message_indices'][position['trace_id']][span['rendered_message_index']]
        window_start, window_end = max(0, index - 80), min(len(row['token_ids']), index + 81)
        window = pieces(row['token_ids'][window_start:window_end])
        sample = next(s for s in samples if s['position_id'] == position['position_id'])
        suffix = intervention_prefix(row, sample)[index + 1:]
        position.update(trace_file=f'traces/{trace_ids[position["source_trace_id"]]}.json', message_index=message_index,
                        role=span['role'], channel=span['channel'])
        save(output / 'positions' / f'{position["position_id"]}.json', dict(
            **position, rollouts=group, window=window, window_start=window_start,
            intervention=tokenizer.decode(suffix, skip_special_tokens=False), bridge=JUDGMENT_BRIDGE_TEXT))
    save(output / 'index.json', dict(positions=summaries,
        token_text={str(i): tokenizer.decode([i], skip_special_tokens=False) for i in vocabulary},
        summary=orjson.loads((run / 'summary.json').read_bytes()),
        config=orjson.loads((run / 'config.json').read_bytes())))
    shutil.copyfile(run / 'overview.png', output / 'overview.png')
    panels = sorted(run.glob('positions-*.png')) or [run / 'all-100-positions.png']
    for panel in panels:
        shutil.copyfile(panel, output / panel.name)
    (output / 'curves.html').write_text('<!doctype html><meta charset="utf-8"><title>All reasoning curves</title>'
        '<style>body{margin:20px;font:14px system-ui}img{width:100%;height:auto}a{color:#397897}</style>'
        '<a href="index.html">← Audit</a>' + ''.join(
            f'<p>{escape(p.stem)}</p><img loading="lazy" src="{escape(p.name)}" alt="Reasoning curves">' for p in panels))
    for source, target in [('reasoning_progress_audit.html', 'index.html'), ('reasoning_progress_audit.js', 'audit.js')]:
        shutil.copyfile(ROOT / 'src/introspect' / source, output / target)
    shutil.copyfile(ROOT / 'context-annotation/audit/peer-audit.css', output / 'audit.css')
    print(orjson.dumps(dict(output=str(output.resolve()), positions=len(summaries), rollouts=len(samples))).decode())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('trajectories', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    build(args.run, args.trajectories, args.output)
