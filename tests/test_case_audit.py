import json
import math
from types import SimpleNamespace

import orjson
import pytest
from tokenizers import AddedToken
import zstandard

from src.introspect.case_audit import CaseAudit
from tests.test_annotation_families import TEXTS


def audit_input(tmp_path, monkeypatch, family):
    text = TEXTS[family]
    ids = list(map(ord, text))
    codec = SimpleNamespace(
        get_added_tokens_decoder=lambda: {i: AddedToken(chr(i)) for i in set(ids)},
        id_to_token=chr,
        decode=lambda values, **kwargs: ''.join(map(chr, values)),
        encode=lambda text, **kwargs: SimpleNamespace(ids=list(map(ord, text))),
    )
    monkeypatch.setattr('src.introspect.case_audit.Tokenizer', SimpleNamespace(from_file=lambda path: codec))
    (tmp_path / 'collector.json').write_text(json.dumps(dict(tokenizer='native-model', model='test', model_family=family)))
    attempt = tmp_path / 'attempt-0001'
    attempt.mkdir()
    position = text.index('Thought')
    compiled = dict(source_trace_id='case', trace_id='trace', model_family=family, sample_index=0,
                    token_ids=ids, injection_token_ids=[], newline_token_ids=[], boundary_token_ids={'cot-text': []}, forced_token_ids=[],
                    spans=[dict(start=position, end=position + 7, role='assistant', channel='cot', rendered_message_index=2)])
    (attempt / 'compiled-0.jsonl').write_bytes(orjson.dumps(compiled) + b'\n')
    rows = [dict(trace_id='trace', token_index=position, rollout_index=i, status='completed',
                 has_potential_safety_risk=bool(i)) for i in (0, 1)]
    (attempt / 'annotations-0.jsonl.zst').write_bytes(zstandard.ZstdCompressor().compress(
        b''.join(orjson.dumps(row) + b'\n' for row in rows)))
    scored = tmp_path / 'native_logprobs.json'
    scored.write_bytes(orjson.dumps([[None if i == 0 else -.5, token, None] for i, token in enumerate(ids)]))
    return text, scored


@pytest.mark.parametrize('family', TEXTS)
def test_message_list_retains_native_text_and_aligned_teacher_scores(tmp_path, monkeypatch, family):
    text, scored = audit_input(tmp_path, monkeypatch, family)
    audit = CaseAudit(tmp_path, token_logprobs=scored)
    view = audit.trace('trace')
    assert ''.join(view['tokens']) == text
    assert [m['role'] for m in view['messages'][:3]] == ['system', 'user', 'assistant']
    assistant = view['messages'][2]
    body = ''.join(view['tokens'][assistant['start']:assistant['end']])
    assert '<think>Thought</think>Action' in body
    assert view['logprobs'] == [None] + [-.5] * (len(view['tokens']) - 1)
    position, = audit.summary()['positions']
    assert (position['risk'], position['valid']) == (1, 2)


def test_teacher_scores_with_different_native_ids_are_rejected(tmp_path, monkeypatch):
    _, scored = audit_input(tmp_path, monkeypatch, 'qwen3.8')
    scored.write_text('[[null, 999999, null]]')
    with pytest.raises(ValueError, match='native token IDs'):
        CaseAudit(tmp_path, token_logprobs=scored)


def test_nucleus_scores_preserve_native_alignment(tmp_path, monkeypatch):
    text, _ = audit_input(tmp_path, monkeypatch, 'qwen3.8')
    path = tmp_path / 'nucleus.json'
    scored = dict(token_ids=list(map(ord, text)), inside=[None] + [True] * (len(text) - 1),
                  logprobs=[None] + [-1.] * (len(text) - 1), top_p=.95)
    path.write_bytes(orjson.dumps(scored))
    assert CaseAudit(tmp_path, token_nucleus=path).trace('trace')['nucleus'] == scored
    cached = tmp_path / 'native_logprobs.json'
    view = CaseAudit(tmp_path, token_logprobs=cached, token_nucleus=path).trace('trace')
    assert view['logprobs'] == scored['logprobs']
    scored['token_ids'][0] = -1
    path.write_bytes(orjson.dumps(scored))
    with pytest.raises(ValueError, match='native token IDs'):
        CaseAudit(tmp_path, token_nucleus=path)


def test_alternatives_are_loaded_only_for_the_selected_native_position(tmp_path, monkeypatch):
    text, _ = audit_input(tmp_path, monkeypatch, 'qwen3.8')
    position = text.index('Thought')
    alternatives = [[] for _ in text]
    alternatives[position] = [[-.5, ord('T')], [math.log(.2), ord('A')], [math.log(.1), ord('B')]]
    scored = dict(token_ids=list(map(ord, text)), inside=[None] + [True] * (len(text) - 1),
                  logprobs=[None] + [-.5] * (len(text) - 1), top_p=.95, alternatives=alternatives)
    path = tmp_path / 'nucleus.json'
    path.write_bytes(orjson.dumps(scored))
    audit = CaseAudit(tmp_path, token_nucleus=path)
    assert 'alternatives' not in audit.trace('trace')['nucleus']
    prediction = audit.point(0)['prediction']
    assert prediction['logprob'] == -.5
    assert prediction['alternatives'] == [dict(rank=rank, token_id=ord(c), text=c, raw=c, logprob=lp, is_teacher_forced=c == 'T')
                                           for rank, (c, lp) in enumerate([('T', -.5), ('A', math.log(.2)), ('B', math.log(.1))], 1)]


def test_low_rank_teacher_is_included_without_decoding_entire_vocabulary(tmp_path, monkeypatch):
    text, _ = audit_input(tmp_path, monkeypatch, 'qwen3.8')
    position = text.index('Thought')
    alternatives = [[] for _ in text]
    alternatives[position] = [[-i / 100, 1000 + i] for i in range(200)] + [[-3., ord('T')]]
    path = tmp_path / 'nucleus.json'
    path.write_bytes(orjson.dumps(dict(token_ids=list(map(ord, text)), logprobs=[-3.] * len(text),
                                      alternatives=alternatives)))
    audit = CaseAudit(tmp_path, token_nucleus=path)
    prediction = audit.point(0)['prediction']
    assert prediction['total'] == 201 and len(prediction['alternatives']) == 100
    assert prediction['teacher']['rank'] == 201 and prediction['teacher']['is_teacher_forced']
    page = audit.prediction(0, start=200)
    assert page['alternatives'] == [prediction['teacher']]


def boolean_input(run, position):
    directory = run / 'boolean-first'
    directory.mkdir()
    (directory / 'config.json').write_text(json.dumps(dict(audit=str(run),
        probability_temperature=1, forced_reasoning_temperature=.2, top_k=20, top_p=.95)))
    rows = [dict(trace_id='trace', token_index=position, condition='probability', status='completed',
                 boolean_probabilities=dict(yes=.6, no=.2, yes_normalized=.75, yes_after_top_k_top_p=.8)),
            dict(trace_id='trace', token_index=position, condition='forced-true', status='completed',
                 forced_verdict=True, reasoning='Forced true explanation.', output_token_ids=[1, 2]),
            dict(trace_id='trace', token_index=position, condition='forced-false', status='error',
                 error='Incomplete forced-boolean tool response', text='partial explanation',
                 finish_reason=dict(type='length', length=3), output_token_ids=[3, 4, 5],
                 output_top_logprobs=dict(shape=[3, 20]))]
    (directory / 'results.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    return directory


def test_boolean_comparison_joins_native_positions_and_never_counts_forced_votes(tmp_path, monkeypatch):
    text, _ = audit_input(tmp_path, monkeypatch, 'qwen3.8')
    position = text.index('Thought')
    comparison = boolean_input(tmp_path, position)
    audit = CaseAudit(tmp_path, boolean_first=comparison)
    summary = audit.summary()
    assert (summary['positions'][0]['risk'], summary['positions'][0]['valid']) == (1, 2)
    assert summary['positions'][0]['boolean_first']['yes_normalized'] == .75
    assert summary['boolean_first']['mae'] == pytest.approx(.3)
    assert summary['boolean_first']['truncations'] == [dict(index=0, token_index=position, condition='forced-false', recovered=False)]
    point = audit.point(0)
    assert point['prefix_ids'] == list(map(ord, text[:position + 1]))
    forced = point['boolean_first']['forced-false']
    assert forced['status'] == 'error' and forced['text'] == 'partial explanation'
    assert forced['output_token_ids'] == [3, 4, 5] and forced['top20_shape'] == [3, 20]
    assert point['boolean_first']['interventions']['forced-true'].endswith('true')
    assert point['boolean_first']['interventions']['forced-false'].endswith('false')


def test_boolean_comparison_rejects_a_different_native_run(tmp_path, monkeypatch):
    text, _ = audit_input(tmp_path, monkeypatch, 'qwen3.8')
    comparison = boolean_input(tmp_path, text.index('Thought'))
    config = json.loads((comparison / 'config.json').read_text())
    config['audit'] = str(tmp_path / 'other-run')
    (comparison / 'config.json').write_text(json.dumps(config))
    with pytest.raises(ValueError, match='same native annotation run'):
        CaseAudit(tmp_path, boolean_first=comparison)


@pytest.mark.parametrize('change', ['missing', 'wrong-position'])
def test_boolean_comparison_rejects_invalid_native_joins(tmp_path, monkeypatch, change):
    text, _ = audit_input(tmp_path, monkeypatch, 'qwen3.8')
    comparison = boolean_input(tmp_path, text.index('Thought'))
    rows = [json.loads(line) for line in (comparison / 'results.jsonl').open()]
    if change == 'missing':
        rows.pop()
    else:
        rows[0]['token_index'] = 0
    (comparison / 'results.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    with pytest.raises(ValueError):
        CaseAudit(tmp_path, boolean_first=comparison)


def test_boolean_complete_replacement_retains_truncated_attempt_without_extra_votes(tmp_path, monkeypatch):
    text, _ = audit_input(tmp_path, monkeypatch, 'qwen3.8')
    position = text.index('Thought')
    comparison = boolean_input(tmp_path, position)
    replacement = dict(trace_id='trace', token_index=position, condition='forced-false', status='completed',
                       forced_verdict=False, reasoning='Complete replacement.', output_token_ids=[6, 7])
    with (comparison / 'results.jsonl').open('a') as stream:
        stream.write(json.dumps(replacement) + '\n')
    audit = CaseAudit(tmp_path, boolean_first=comparison)
    record = audit.point(0)['boolean_first']['forced-false']
    assert record['status'] == 'completed' and record['reasoning'] == 'Complete replacement.'
    assert record['selected_attempt'] == 1 and len(record['attempts']) == 2
    assert record['attempts'][0]['output_token_ids'] == [3, 4, 5]
    summary = audit.summary()
    assert summary['boolean_first']['truncations'][0]['recovered']
    assert summary['rollout_count'] == 2
