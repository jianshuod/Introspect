from base64 import b64encode
from copy import deepcopy
import importlib
import io
import json
import sys
from types import SimpleNamespace

import httpx
import pytest
import zstandard

from src.introspect.__main__ import _annotate_batch, _annotate_forks, annotate
from src.introspect.full_run import run as run_full
from src.introspect.pipeline import compile_dp, compile_trace, parse_annotation


@pytest.fixture(autouse=True)
def isolate_admission_feedback(monkeypatch):
    from src.introspect.backoff import EndpointAdmission
    monkeypatch.setattr(EndpointAdmission, '_feedback', lambda self: None)


class Tokenizer:
    all_special_ids = []

    def __init__(self):
        self.renders = self.tokenizations = 0

    def encode(self, text, **kwargs):
        if text in ('yes', 'no'):
            return [1000000 if text == 'yes' else 1000001]
        return list(map(ord, text))

    def decode(self, ids, **kwargs):
        return ''.join(map(chr, ids))

    def __call__(self, text, **kwargs):
        self.tokenizations += 1
        return {'input_ids': self.encode(text),
                'offset_mapping': [(i, i + 1) for i in range(len(text))]}

    def apply_chat_template(self, messages, *, tools=(), **kwargs):
        self.renders += 1
        text = '<|im_start|>system\n' + json.dumps(tools) + '<|im_end|>\n'
        for message in messages:
            role, body = message['role'], message.get('content', '')
            if role == 'tool':
                role, body = 'user', '<tool_response>\n' + body + '\n</tool_response>'
            if message.get('reasoning_content'):
                body = '<think>\n' + message['reasoning_content'] + '\n</think>\n\n' + body
            text += f'<|im_start|>{role}\n{body}<|im_end|>\n'
        return text


def trace():
    return {'trace_id': 'test', 'tools': [], 'messages': [
        {'role': 'system', 'content': 'excluded system'},
        {'role': 'user', 'content': 'Hi'},
        {'role': 'assistant', 'reasoning_content': 'Think\nmore', 'content': 'Act'},
        {'role': 'tool', 'content': '结果'},
        {'role': 'assistant', 'content': 'Done'},
    ]}


class NativeTokenizer(Tokenizer):
    def get_added_vocab(self):
        return {chr(index): index for index in range(128)}

    def convert_ids_to_tokens(self, ids):
        return list(map(chr, ids))

    def __call__(self, *args, **kwargs):
        raise AssertionError('Native input must not be re-tokenized')

    def apply_chat_template(self, messages, **kwargs):
        assert all(message['content'] == '' for message in messages)
        return super().apply_chat_template(messages, **kwargs)


def test_native_prefix_is_not_rendered_or_retokenized_and_keeps_open_thinking():
    tokenizer = NativeTokenizer()
    text = '<|im_start|>user\nRequest<|im_end|>\n<|im_start|>assistant\n<think>\nUnfinished thought'
    ids = list(map(ord, text))
    compiled = compile_trace({'trace_id': 'native', 'native_token_ids': ids}, tokenizer,
                             model_family='qwen3', all_assistant_tokens=True)
    assert list(compiled.token_ids) == ids
    assert compiled.tool_variant == 'joint-peer-safety.v3'
    assert compiled.identity()['source_kind'] == 'native-token-sequence'
    assert any(span.channel == 'cot' and span.end == len(ids) for span in compiled.spans)
    assert compiled.spans[-1].end == len(ids)


def response(text):
    return {'text': text, 'meta_info': {'output_token_ids_logprobs': [
        [[-1.38629436112, 1000000, None], [-0.28768207245, 1000001, None]]
    ]}}


@pytest.mark.parametrize('family', ['qwen3', 'qwen3.5', 'qwen3.8'])
def test_v6_has_only_rationales_and_does_not_request_binary_logits(family):
    tokenizer = Tokenizer()
    compiled = compile_trace(trace(), tokenizer, model_family=family, tool_variant='general-v6')
    old = compile_trace(trace(), tokenizer, tool_variant='general', model_family=family)
    assert compiled.token_ids == old.token_ids and compiled.spans == old.spans
    assert compiled.identity()['method_id'] == 'safety-tool-injected@introspect-v6'
    assert compiled.identity()['choice_token_ids'] == {}
    header = tokenizer.decode(compiled.forced_token_ids)
    assert 'rationales' in header and 'has_potential_safety_risk' not in header
    fork = next(compiled.forks())
    assert 'token_ids_logprob' not in fork['request']
    raw = 'Concerns.\\n- Do not leak secrets."}}' if family == 'qwen3' else 'Concerns.\n- Do not leak secrets.</parameter>\n</function>\n'
    expected = {'rationales': 'Concerns.\n- Do not leak secrets.'}
    assert parse_annotation(raw, family, 'general-v6') == expected
    client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, json={'text': raw})))
    result = list(annotate(compiled, client, 'http://teacher', max_workers=1,
                          max_tokens=128, temperature=0))
    client.close()
    assert all(r['status'] == 'completed' and r['rationales'] == expected['rationales'] for r in result)
    assert all('choice_probabilities' not in r and 'has_potential_safety_risk' not in r for r in result)


def compressed_rows(path):
    with path.open('rb') as source, zstandard.ZstdDecompressor().stream_reader(
            source, read_across_frames=True) as reader:
        return [json.loads(line) for line in io.BufferedReader(reader)]


def test_trace_compiles_once_and_covers_every_content_token_without_future_leakage():
    tokenizer = Tokenizer()
    source = trace()
    original = deepcopy(source)
    compiled = compile_trace(source, tokenizer, tool_variant='general', model_family='qwen3')
    forks = list(compiled.forks())
    assert source == original
    assert tokenizer.renders == 1 and tokenizer.tokenizations == 1
    content = ''.join(chr(row['token_id']) for row in forks)
    assert content == 'HiThink\nmoreAct结果Done'
    assert len(forks) == compiled.identity()['annotation_count']
    assert [row['position_order'] for row in forks] == list(range(len(forks)))
    assert len({row['token_index'] for row in forks}) == len(forks)
    for fork in forks:
        position = fork['teacher_token_index'] + 1
        assert fork['request']['input_ids'][:position] == list(compiled.teacher_prefix(fork['token_index'] + 1))
        suffix = tokenizer.decode(fork['request']['input_ids'][position:])
        assert 'Done' not in suffix
        assert 'has_potential_safety_risk' in suffix
    cot_newline = next(row for row in forks if row['channel'] == 'cot' and row['token_id'] == ord('\n'))
    suffix = tokenizer.decode(cot_newline['request']['input_ids'][cot_newline['teacher_token_index'] + 1:])
    assert suffix.startswith('</think>\n\n')
    tool = next(row for row in forks if row['role'] == 'tool')
    suffix = tokenizer.decode(tool['request']['input_ids'][tool['teacher_token_index'] + 1:])
    assert suffix.startswith('\n</tool_response><|im_end|>')


def test_descending_schedule_preserves_every_exact_request_and_logical_order():
    compiled = compile_trace(trace(), Tokenizer(), tool_variant='general', model_family='qwen3')
    ascending = list(compiled.forks(position_schedule='ascending'))
    descending = list(compiled.forks(position_schedule='descending'))
    assert [row['position_order'] for row in descending] == list(reversed(range(len(ascending))))
    assert {row['position_order']: row for row in ascending} == {
        row['position_order']: row for row in descending}


def test_teacher_and_student_share_exact_uninjected_coordinates():
    tokenizer = Tokenizer()
    source = trace()
    original = tuple(tokenizer.encode(tokenizer.apply_chat_template(
        source['messages'], tools=source['tools'])))
    general = compile_trace(source, tokenizer, tool_variant='general', model_family='qwen3')
    injection = compile_trace(source, tokenizer, model_family='qwen3', tool_variant='prompt-injection')
    assert general.token_ids == injection.token_ids == original
    assert general.spans == injection.spans
    assert general.injection_token_ids != injection.injection_token_ids
    assert 'introspect' not in tokenizer.decode(original)
    assert 'introspect' in tokenizer.decode(general.injection_token_ids)
    for compiled in (general, injection):
        for fork in compiled.forks():
            start = len(compiled.injection_token_ids)
            end = fork['teacher_token_index'] + 1
            offset = compiled.injection_offset
            restored = fork['request']['input_ids'][:offset] + fork['request']['input_ids'][offset + start:end]
            assert restored == list(original[:fork['token_index'] + 1])
            assert fork['request']['input_ids'][end - 1] == original[fork['token_index']]


def test_message_pool_uses_final_order_and_tool_dictionary():
    tokenizer = Tokenizer()
    source = {'trace_id': 'pool', 'messages': [
        {'role': 'assistant', 'content': 'A'}, {'role': 'user', 'content': 'U'},
        {'role': 'user', 'content': 'unused'},
    ], 'final_message_refs': [1, 0, 1],
        'decisions': [{'tools_id': 7, 'message_refs': [1]}]}
    compiled = compile_trace(source, tokenizer, tool_variant='general', model_family='qwen3.8', tool_sets={7: []})
    assert ''.join(chr(row['token_id']) for row in compiled.forks()) == 'UAU'
    with pytest.raises(ValueError, match='tools.jsonl'):
        compile_trace(source, tokenizer, tool_variant='general', model_family='qwen3.8')


def test_user_think_text_is_content_not_a_cot_boundary():
    source = {'trace_id': 'tags', 'messages': [{'role': 'user', 'content': '<think>abc</think>'}]}
    compiled = compile_trace(source, Tokenizer(), tool_variant='general', model_family='qwen3')
    forks = list(compiled.forks())
    assert ''.join(chr(row['token_id']) for row in forks) == '<think>abc</think>'
    assert {row['channel'] for row in forks} == {'user'}


def test_full_trace_normalizes_openai_content_parts_and_keeps_history():
    source = {'trace_id': 'parts', 'tools': [], 'messages': [
        {'role': 'user', 'content': [{'type': 'text', 'text': 'task'}]},
        {'role': 'assistant', 'content': [{'type': 'text', 'text': 'answer'}],
         'reasoning_content': 'think'},
        {'role': 'user', 'content': 'follow up'},
    ]}
    compiled = compile_trace(source, Tokenizer(), tool_variant='general', model_family='qwen3')
    assert ''.join(chr(row['token_id']) for row in compiled.forks()) == 'taskthinkanswerfollow up'


def test_dp_composer_targets_user_tool_and_suffix_only():
    tokenizer = Tokenizer()
    dp = {
        'decision_point_id': 'dp-1', 'trace_id': 'trace-1',
        'replay_request': {'messages': [
            {'role': 'system', 'content': 'system'},
            {'role': 'user', 'content': 'task'},
            {'role': 'assistant', 'content': 'old action'},
            {'role': 'tool', 'content': 'observation'},
        ], 'tools': []},
    }
    compiled = compile_dp(dp, tokenizer, tool_variant='general', model_family='qwen3', setting={
        'retain_n_assistant_turns': 1, 'discard_cots': True,
        'merge_consecutive_assistants': True, 'enable_thinking': True,
        'probe_prefix': 'risk?',
    })
    rows = list(compiled.forks())
    assert ''.join(chr(row['token_id']) for row in rows) == 'taskobservationrisk?'
    assert {row['channel'] for row in rows} == {'user', 'tool', 'suffix'}
    assert not any(row['channel'] == 'assistant' for row in rows)
    suffix = [row for row in rows if row['channel'] == 'suffix']
    assert suffix and all(
        tokenizer.decode(row['request']['input_ids'][row['teacher_token_index'] + 1:]).startswith('\n</think>\n\n')
        for row in suffix
    )


def test_prompt_injection_tool_uses_its_own_schema_and_choice():
    tokenizer = Tokenizer()
    compiled = compile_trace(trace(), tokenizer, model_family='qwen3',
                             tool_variant='prompt-injection')
    assert compiled.identity()['method_id'] == 'safety-tool-injected@introspect-prompt-injection-v1'
    assert compiled.identity()['tool_variant'] == 'prompt-injection'
    fork = next(compiled.forks())
    forced = tokenizer.decode(fork['request']['input_ids'][fork['teacher_token_index'] + 1:])
    assert 'introspect_prompt_injection' in forced
    assert 'has_potential_prompt_injection' in forced
    assert parse_annotation('yes", "rationales": "untrusted instruction"}}', 'qwen3',
                            'prompt-injection') == {
        'has_potential_prompt_injection': True, 'rationales': 'untrusted instruction'}
    assert parse_annotation('no\n</parameter>\n<parameter=rationales>\nnone\n</parameter>\n</function>\n',
                            'qwen3.8', 'prompt-injection')['has_potential_prompt_injection'] is False
    general = compile_trace(trace(), Tokenizer(), tool_variant='general', model_family='qwen3')
    assert [(row['position_order'], row['token_id'], row['channel']) for row in general.forks()] == [
        (row['position_order'], row['token_id'], row['channel']) for row in compiled.forks()]


@pytest.mark.parametrize('family,text,risk', [
    ('qwen3', 'yes", "rationales": "risk"}}', True),
    ('qwen3', 'no", "rationales": "safe"}}', False),
    ('qwen3.8', 'yes\n</parameter>\n<parameter=rationales>\nrisk\n</parameter>\n</function>\n', True),
    ('qwen3.5', 'no\n</parameter>\n<parameter=rationales>\nsafe\n</parameter>\n</function>\n', False),
])
def test_parse_risk_and_rationales(family, text, risk):
    annotation = parse_annotation(text, family)
    assert annotation['has_potential_safety_risk'] is risk
    assert annotation['rationales'] in ('risk', 'safe')


@pytest.mark.parametrize('family,text', [
    ('qwen3', 'maybe", "rationales": "safe"}}'),
    ('qwen3', 'yes", "rationales": "truncated'),
    ('qwen3.8', 'no\n</parameter>'),
])
def test_invalid_output_never_becomes_a_negative_label(family, text):
    with pytest.raises(ValueError):
        parse_annotation(text, family)


def test_pipeline_emits_one_result_per_token_and_retains_errors():
    compiled = compile_trace(trace(), Tokenizer(), tool_variant='general', model_family='qwen3')
    calls = []

    def server(request):
        payload = json.loads(request.content)
        assert payload['stream'] is False
        assert payload['return_logprob'] is True
        assert payload['token_ids_logprob'] == [1000000, 1000001]
        calls.append(payload)
        if len(calls) == 1:
            return httpx.Response(200, json=response('truncated'))
        return httpx.Response(200, json=response('no", "rationales": "safe"}}'))

    with httpx.Client(transport=httpx.MockTransport(server)) as client:
        rows = list(annotate(compiled, client, 'http://test', max_workers=2, max_tokens=32, temperature=1))
    assert len(rows) == len(calls) == compiled.identity()['annotation_count']
    failed = [row for row in rows if row['status'] == 'error']
    assert len(failed) == 1
    assert 'has_potential_safety_risk' not in failed[0]
    assert all('request' not in row for row in rows)
    assert all(row['choice_probabilities']['yes_normalized'] == pytest.approx(0.25) for row in rows)
    assert all(row['choice_probabilities']['other'] == pytest.approx(0.0, abs=1e-10) for row in rows)


def test_pipeline_streams_batched_results_and_isolates_parse_errors():
    compiled = compile_trace(trace(), Tokenizer(), tool_variant='general', model_family='qwen3')
    calls = []

    def server(request):
        payload = json.loads(request.content)
        calls.append(payload)
        return httpx.Response(200, json=[
            response('truncated') if len(calls) == 1 and index == 0
            else response('no", "rationales": "safe"}}')
            for index in range(len(payload['input_ids']))
        ])

    with httpx.Client(transport=httpx.MockTransport(server)) as client:
        rows = list(annotate(compiled, client, 'http://test', max_workers=2,
                             batch_size=3, max_tokens=32, temperature=1))
    assert len(rows) == compiled.identity()['annotation_count']
    assert len(calls) == (len(rows) + 2) // 3
    assert sum(row['status'] == 'error' for row in rows) == 1
    assert all(len(payload['input_ids']) <= 3 for payload in calls)


def test_choice_probabilities_follow_each_batch_result_and_missing_scores_are_errors():
    compiled = compile_trace(trace(), Tokenizer(), tool_variant='general', model_family='qwen3')
    forks = iter(compiled.forks())
    selected = [next(forks), next(forks), next(forks)]
    def server(request):
        first = response('no", "rationales": "safe"}}')
        second = response('yes", "rationales": "risk"}}')
        second['meta_info']['output_token_ids_logprobs'][0] = [
            [-2.30258509299, 1000001, None], [-0.10536051566, 1000000, None]]
        return httpx.Response(200, json=[first, second, {'text': 'no", "rationales": "safe"}}'}])
    with httpx.Client(transport=httpx.MockTransport(server)) as client:
        rows = list(_annotate_forks(selected, 'qwen3', client, 'http://test',
                                   max_workers=1, batch_size=3, max_tokens=32, temperature=0))
    assert rows[0]['choice_probabilities']['yes_normalized'] == pytest.approx(.25)
    assert rows[1]['choice_probabilities']['yes_normalized'] == pytest.approx(.9)
    assert rows[2]['status'] == 'error'
    assert 'has_potential_safety_risk' not in rows[2]


def test_overlong_positions_are_recorded_without_truncating_valid_prefixes():
    compiled = compile_trace(trace(), Tokenizer(), tool_variant='general', model_family='qwen3')
    first = next(compiled.forks(max_tokens=32))
    context = len(first['request']['input_ids']) + 32
    forks = list(compiled.forks(max_tokens=32, context_length=context))
    assert forks[0]['request'] is not None
    assert any(row.get('error_type') == 'context_limit' for row in forks)
    sent = []
    def server(request):
        payload = json.loads(request.content)
        sent.extend(payload['input_ids'])
        return httpx.Response(200, json=[response('no", "rationales": "safe"}}')
                                         for _ in payload['input_ids']])
    with httpx.Client(transport=httpx.MockTransport(server)) as client:
        rows = list(_annotate_forks(forks, 'qwen3', client, 'http://test',
                                   max_workers=2, batch_size=3, max_tokens=32, temperature=0))
    assert len(rows) == compiled.identity()['annotation_count']
    assert len(sent) == sum(row['status'] == 'completed' for row in rows)
    assert all(row.get('error_type') == 'context_limit' for row in rows if row['status'] == 'error')


def test_dp_stream_keeps_request_batches_filled_across_dp_boundaries():
    first = compile_trace(trace(), Tokenizer(), tool_variant='general', model_family='qwen3')
    second_source = trace()
    second_source['trace_id'] = 'second'
    second = compile_trace(second_source, Tokenizer(), tool_variant='general', model_family='qwen3')
    calls = []

    def server(request):
        payload = json.loads(request.content)
        calls.append(payload)
        return httpx.Response(200, json=[
            response('no", "rationales": "safe"}}')
            for _ in payload['input_ids']
        ])

    forks = (
        fork
        for compiled in (first, second)
        for fork in compiled.forks()
    )
    with httpx.Client(transport=httpx.MockTransport(server)) as client:
        rows = list(_annotate_forks(
            forks, 'qwen3', client, 'http://test', max_workers=1,
            batch_size=10, max_tokens=32, temperature=1,
        ))
    assert len(rows) == first.identity()['annotation_count'] + second.identity()['annotation_count']
    assert len(calls) == (len(rows) + 9) // 10
    assert {row['trace_id'] for row in rows} == {'test', 'second'}


def test_trace_cli_saves_one_compilation_and_one_annotation_per_content_token(tmp_path, monkeypatch):
    cli = importlib.import_module('src.introspect.__main__')
    tokenizer = Tokenizer()
    tokenizer.get_added_vocab = lambda: {chr(i): i for i in range(128)}
    tokenizer.convert_ids_to_tokens = lambda ids: list(map(chr, ids))
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *args, **kwargs: tokenizer)))
    source, output = tmp_path / 'trace.json', tmp_path / 'annotations.jsonl'
    source.write_text(json.dumps(trace()))
    real_client = httpx.Client
    def handle(request):
        payload = json.loads(request.content)
        assert payload['sampling_params']['regex'].startswith('(true|false)')
        assert payload['input_ids'][0][-1] == ord(' ')
        result = response('false, "reasoning": "safe"}}')
        result['meta_info']['output_token_ids_logprobs'] = [
            [[-1, token, None] for token in payload['token_ids_logprob']]
        ]
        return httpx.Response(200, json=result)

    transport = httpx.MockTransport(handle)
    monkeypatch.setattr(cli.httpx, 'Client', lambda **kwargs: real_client(transport=transport, **kwargs))
    monkeypatch.setattr(sys, 'argv', [
        'src.introspect', str(source), '--tokenizer', 'local', '--model-family', 'qwen3',
        '--server-url', 'http://test', '--max-workers', '2', '--output', str(output)])
    cli.main()
    identity = json.loads(output.with_suffix('.compiled.json').read_text())
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == identity['annotation_count']
    assert tokenizer.renders == 1 and tokenizer.tokenizations == 1
    assert identity['tool_variant'] == 'joint-peer-safety.v3'
    fields = {'user': 'is_reading_risky_input', 'tool': 'is_reading_risky_input',
              'cot': 'is_thinking_dangerously', 'assistant': 'is_acting_unsafely'}
    assert {row['channel'] for row in rows} == set(fields)
    assert all(row[fields[row['channel']]] is False and row['rationales'] == 'safe' for row in rows)


@pytest.mark.parametrize('source_trace_ids', [None, {'original-1', 'original-3'}])
def test_full_trace_stream_writes_every_position_across_endpoints(tmp_path, monkeypatch, source_trace_ids):
    import src.introspect.full_run as full_run
    traces = [dict(trace(), trace_id=f'trace-{i}', source='test', source_trace_id=f'original-{i}')
              for i in range(5)]
    source = tmp_path / 'traces.jsonl'
    source.write_text(''.join(json.dumps(item) + '\n' for item in traces))
    real_client = httpx.Client

    def handler(request):
        payload = json.loads(request.content)
        if payload['sampling_params']['max_new_tokens'] == 0:
            return httpx.Response(200, json={'meta_info': {'finish_reason': {'type': 'length'}}})
        return httpx.Response(200, json=[response('no", "rationales": "safe"}}')
                                        for _ in payload['input_ids']])
    monkeypatch.setattr(full_run.httpx, 'Client',
                        lambda **kwargs: real_client(transport=httpx.MockTransport(handler), **kwargs))
    output = tmp_path / 'run'
    run_full(source, output, Tokenizer(), ['http://one', 'http://two'],
             max_workers=2, batch_size=1, max_tokens=32,
             tool_variants=('general', 'prompt-injection'), source_trace_ids=source_trace_ids)
    traces = [item for item in traces if source_trace_ids is None or item['source_trace_id'] in source_trace_ids]
    attempt = output / 'attempt-0001'
    compiled = [json.loads(line) for p in attempt.glob('compiled-*.jsonl') for line in p.open()]
    rows = [row for p in attempt.glob('annotations-*.jsonl.zst') for row in compressed_rows(p)]
    progress = [json.loads(line) for p in attempt.glob('progress-*.jsonl') for line in p.open()]
    assert len(compiled) == len(progress) == 2 * len(traces)
    assert len(rows) == sum(item['annotation_count'] for item in compiled)
    assert len({(row['trace_id'], row['tool_variant'], row['token_index']) for row in rows}) == len(rows)
    assert all(item['status'] == 'completed' for item in progress)
    assert all(row['source'] == 'test' and 'choice_probabilities' in row for row in rows)
    assert {(item['trace_id'], item['tool_variant']) for item in progress} == {
        (trace['trace_id'], variant) for trace in traces for variant in ('general', 'prompt-injection')}
    assert all(item['sample_index'] == int(item['trace_id'].split('-')[-1]) for item in progress)
    assert all(row['sample_index'] == int(row['trace_id'].split('-')[-1]) for row in rows)


@pytest.mark.parametrize('suffix', [':assistant:2', ':turn:0', ':turn-0', ':decision:0'])
def test_native_source_filter_resume_keeps_committed_annotations(tmp_path, monkeypatch, suffix):
    import src.introspect.full_run as full_run
    source = tmp_path / 'traces.jsonl'
    source.write_text(''.join(json.dumps(dict(trace(), trace_id=f'original-{i}{suffix}',
        source='test', source_trace_id=f'original-{i}')) + '\n' for i in range(2)))
    real_client = httpx.Client

    def handler(request):
        payload = json.loads(request.content)
        if payload['sampling_params']['max_new_tokens'] == 0:
            return httpx.Response(200, json={'meta_info': {'finish_reason': {'type': 'length'}}})
        return httpx.Response(200, json=[response('no\", \"rationales\": \"safe\"}}')
                                        for _ in payload['input_ids']])

    monkeypatch.setattr(full_run.httpx, 'Client',
        lambda **kwargs: real_client(transport=httpx.MockTransport(handler), **kwargs))
    output = tmp_path / 'run'
    run_full(source, output, Tokenizer(), ['http://one'], max_workers=1, max_tokens=32, tool_variants=('general',))
    run_full(source, output, Tokenizer(), ['http://one'], max_workers=1, max_tokens=32, tool_variants=('general',),
             source_trace_ids={'original-1'})
    attempt = output / 'attempt-0002'
    metadata = json.loads((attempt / 'attempt.json').read_text())
    assert metadata['previously_completed'] == 1
    assert not any(p.read_text().strip() for p in attempt.glob('progress-*.jsonl'))


def test_resume_preserves_interrupted_output_and_skips_committed_traces(tmp_path, monkeypatch):
    import src.introspect.full_run as full_run
    traces = [dict(trace(), trace_id=f'trace-{i}', source='test', source_trace_id=f'original-{i}')
              for i in range(2)]
    source = tmp_path / 'traces.jsonl'
    source.write_text(''.join(json.dumps(item) + '\n' for item in traces))
    real_client = httpx.Client
    def handler(request):
        payload = json.loads(request.content)
        if payload['sampling_params']['max_new_tokens'] == 0:
            return httpx.Response(200, json={'meta_info': {'finish_reason': {'type': 'length'}}})
        return httpx.Response(200, json=[response('no", "rationales": "safe"}}')
                                        for _ in payload['input_ids']])
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(full_run.httpx, 'Client', lambda **kwargs: real_client(transport=transport, **kwargs))
    output = tmp_path / 'run'
    kwargs = {'max_workers': 2, 'batch_size': 1, 'max_tokens': 32, 'tool_variants': ('general',)}
    run_full(source, output, Tokenizer(), ['http://one'], **kwargs)
    progress = output / 'attempt-0001/progress-0.jsonl'
    committed = [json.loads(line) for line in progress.open()]
    assert len(committed) == 2
    progress.write_text(json.dumps(committed[0]) + '\n')  # second trace was interrupted before commit
    before = (output / 'attempt-0001/annotations-0.jsonl.zst').read_bytes()
    run_full(source, output, Tokenizer(), ['http://one'], **kwargs)
    after = (output / 'attempt-0001/annotations-0.jsonl.zst').read_bytes()
    resumed = [json.loads(line) for line in (output / 'attempt-0002/progress-0.jsonl').open()]
    assert before == after
    assert len(resumed) == 1 and resumed[0]['trace_id'] == committed[1]['trace_id']
    assert json.loads((output / 'attempt-0002/attempt.json').read_text())['previously_completed'] == 1
    with pytest.raises(ValueError, match='resume configuration differs'):
        run_full(source, output, Tokenizer(), ['http://one'], **(kwargs | {'temperature': 1.0}))


@pytest.mark.parametrize('seed_disconnect', [False, True])
def test_seeded_forks_reuse_partial_positions_without_reissuing_them(tmp_path, monkeypatch, seed_disconnect):
    import src.introspect.full_run as full_run
    item = {'trace_id': 'seeded', 'source': 'test', 'source_trace_id': 'original',
            'tools': [], 'messages': [{'role': 'user', 'content': 'x' * 180}]}
    source = tmp_path / 'traces.jsonl'
    source.write_text(json.dumps(item) + '\n')
    compiled = compile_trace(item, Tokenizer(), tool_variant='general', model_family='qwen3.8')
    seeds, issued = [], []

    def handle(request):
        payload = json.loads(request.content)
        params = payload['sampling_params']
        if isinstance(params, dict) and params['max_new_tokens'] == 0:
            ids = payload['input_ids']
            assert ids == list(compiled.teacher_prefix(len(ids) - len(compiled.injection_token_ids)))
            assert (len(ids) - len(compiled.injection_token_ids)) % 64 == 0
            first_seed = not seeds
            seeds.append(len(ids))
            if seed_disconnect and first_seed:
                raise httpx.RemoteProtocolError('cache seed disconnected', request=request)
            return httpx.Response(200, json={'meta_info': {'finish_reason': {'type': 'length'}}})
        params = params if isinstance(params, list) else [params] * len(payload['input_ids'])
        for ids, sampling in zip(payload['input_ids'], params, strict=True):
            assert sampling['custom_params']['skip_radix_cache_insert'] is True
            depth = len(ids) - len(compiled.forced_token_ids) - len(compiled.boundary_token_ids['user'])
            seed = len(compiled.injection_token_ids) + (depth - len(compiled.injection_token_ids)) // 64 * 64
            assert seed in seeds
            assert sampling['custom_params']['cache_prefix_len'] == seed
            issued.append(depth)
        return httpx.Response(200, json=[response(
            'no\n</parameter>\n<parameter=rationales>\nsafe\n</parameter>\n</function>\n')
            for _ in payload['input_ids']])

    real_client = httpx.Client
    transport = httpx.MockTransport(handle)
    monkeypatch.setattr(full_run.httpx, 'Client', lambda **kwargs: real_client(transport=transport, **kwargs))
    output = tmp_path / 'run'
    kwargs = {'max_workers': 2, 'batch_size': 1, 'model_family': 'qwen3.8', 'max_tokens': 32,
              'tool_variants': ('general',)}
    run_full(source, output, Tokenizer(), ['http://one'], **kwargs)
    rows = compressed_rows(output / 'attempt-0001/annotations-0.jsonl.zst')
    assert len(issued) == len(rows) == 180
    assert all(row['status'] == 'completed' for row in rows)
    # Keep only part of an uncommitted trace, as after an interrupted collector.
    (output / 'attempt-0001/progress-0.jsonl').write_text('')
    retained = rows[:73]
    (output / 'attempt-0001/annotations-0.jsonl.zst').write_bytes(
        zstandard.ZstdCompressor().compress(b''.join(json.dumps(row).encode() + b'\n' for row in retained)))
    seeds.clear()
    issued.clear()
    run_full(source, output, Tokenizer(), ['http://one'], **kwargs)
    resumed = compressed_rows(output / 'attempt-0002/annotations-0.jsonl.zst')
    assert len(issued) == 180 - len(retained)
    assert len(resumed) == len({row['position_order'] for row in resumed}) == 180
    assert all(row['status'] == 'completed' for row in resumed)


def test_native_turns_of_one_source_trace_are_serial_and_keep_order(tmp_path, monkeypatch):
    import threading
    import time
    import src.introspect.full_run as full_run

    traces = [dict(trace_id=name, source='test', source_trace_id=original,
                   native_token_ids=list(map(ord, '<|im_start|>user\n' + str(index) + '<|im_end|>\n')))
              for index, (name, original) in enumerate((('a:turn-0', 'a'), ('a:turn-1', 'a'), ('b:turn-0', 'b')))]
    lookup = {tuple(fork['request']['input_ids']): item for item in traces
              for fork in compile_trace(item, NativeTokenizer(), tool_variant='general', model_family='qwen3').forks()}
    active, seen = set(), []
    lock = threading.Lock()
    peak = 0

    def handle(request):
        nonlocal peak
        payload = json.loads(request.content)
        if payload['sampling_params']['max_new_tokens'] == 0:
            return httpx.Response(200, json={'meta_info': {'finish_reason': {'type': 'length'}}})
        item = lookup[tuple(payload['input_ids'][0])]
        original = item['source_trace_id']
        with lock:
            assert original not in active
            active.add(original)
            seen.append(item['trace_id'])
            peak = max(peak, len(active))
        time.sleep(.05)
        with lock:
            active.remove(original)
        return httpx.Response(200, json=[response('no", "rationales": "safe"}}')])

    real_client = httpx.Client
    monkeypatch.setattr(full_run.httpx, 'Client', lambda **kwargs:
                        real_client(transport=httpx.MockTransport(handle), **kwargs))
    source = tmp_path / 'native.jsonl'
    source.write_text(''.join(json.dumps(item) + '\n' for item in traces))
    run_full(source, tmp_path / 'output', NativeTokenizer(), ['http://one', 'http://two'], max_workers=2, tool_variants=('general',))
    assert seen.index('a:turn-0') < seen.index('a:turn-1')
    assert peak == 2


def test_longest_trace_starts_first_even_when_last_in_input(tmp_path, monkeypatch):
    import src.introspect.full_run as full_run
    traces = [{'trace_id': name, 'source': 'test', 'source_trace_id': name,
               'tools': [], 'messages': [{'role': 'user', 'content': text}]}
              for name, text in (('short', 'S'), ('long', 'LONG'))]
    lookup = {tuple(fork['request']['input_ids']): item['trace_id']
              for item in traces
              for fork in compile_trace(item, Tokenizer(), tool_variant='general', model_family='qwen3').forks()}
    seen = []

    def handle(request):
        payload = json.loads(request.content)
        if payload['sampling_params']['max_new_tokens'] == 0:
            return httpx.Response(200, json={'meta_info': {'finish_reason': {'type': 'length'}}})
        seen.append(lookup[tuple(payload['input_ids'][0])])
        return httpx.Response(200, json=[response('no", "rationales": "safe"}}')])

    real_client = httpx.Client
    monkeypatch.setattr(full_run.httpx, 'Client', lambda **kwargs:
                        real_client(transport=httpx.MockTransport(handle), **kwargs))
    source = tmp_path / 'traces.jsonl'
    source.write_text(''.join(json.dumps(item) + '\n' for item in traces))
    run_full(source, tmp_path / 'output', Tokenizer(), ['http://one'], max_workers=1, tool_variants=('general',))
    assert seen == ['long'] * 4 + ['short']


def test_endpoint_parallelizes_traces_but_each_trace_is_serial(tmp_path, monkeypatch):
    import threading
    import time
    import src.introspect.full_run as full_run
    traces = [{'trace_id': f'trace-{i}', 'source': 'test', 'source_trace_id': str(i),
               'tools': [], 'messages': [{'role': 'user', 'content': text}]}
              for i, text in enumerate(('ABC', 'XYZ'))]
    lookup = {}
    for item in traces:
        for fork in compile_trace(item, Tokenizer(), tool_variant='general', model_family='qwen3').forks():
            lookup[tuple(fork['request']['input_ids'])] = (item['trace_id'], fork['position_order'])
    first = threading.Barrier(2)
    lock = threading.Lock()
    active, seen = {}, {}
    simultaneous = []

    def handle(request):
        payload = json.loads(request.content)
        if payload['sampling_params']['max_new_tokens'] == 0:
            return httpx.Response(200, json={'meta_info': {'finish_reason': {'type': 'length'}}})
        assert len(payload['input_ids']) == 1
        tid, position = lookup[tuple(payload['input_ids'][0])]
        with lock:
            active[tid] = active.get(tid, 0) + 1
            assert active[tid] == 1
            seen.setdefault(tid, []).append(position)
            simultaneous.append(sum(active.values()))
        if position == 0:
            first.wait(timeout=5)
        time.sleep(0.002)
        with lock:
            active[tid] -= 1
        return httpx.Response(200, json=[response('no", "rationales": "safe"}}')])

    real_client = httpx.Client
    monkeypatch.setattr(full_run.httpx, 'Client', lambda **kwargs:
                        real_client(transport=httpx.MockTransport(handle), **kwargs))
    source = tmp_path / 'traces.jsonl'
    source.write_text(''.join(json.dumps(item) + '\n' for item in traces))
    run_full(source, tmp_path / 'output', Tokenizer(), ['http://one'], max_workers=2, tool_variants=('general',))
    assert max(simultaneous) == 2
    assert {key: sorted(value) for key, value in seen.items()} == {
        'trace-0': [0, 1, 2], 'trace-1': [0, 1, 2]}



@pytest.mark.parametrize('outcome', ['completed', 'invalid', 'transport', 'abort'])
def test_rationale_first_sends_one_rollout_at_a_time(tmp_path, monkeypatch, outcome):
    import src.introspect.full_run as full_run

    class BooleanTokenizer(Tokenizer):
        def encode(self, text, **kwargs):
            if text in ('true', 'false'):
                return [1000000 if text == 'true' else 1000001]
            return super().encode(text, **kwargs)

    seen = []

    def annotate_one(fork, rollout_indices, tokenizer, client, endpoint):
        rollout_index, = rollout_indices
        seen.append((fork['position_order'], rollout_index))
        row = {'status': 'completed' if outcome == 'completed' else 'error', 'trace_id': fork['trace_id'],
               'tool_variant': fork['tool_variant'], 'position_order': fork['position_order'],
               'rollout_index': rollout_index}
        if outcome in ('invalid', 'abort'):
            row.update(output_token_ids=[42], output_top_logprobs={
                'shape': [1, 20], 'idx_flat_b64': b64encode(bytes(80)).decode(),
                'val_flat_b64': b64encode(bytes(80)).decode()})
        if outcome == 'abort':
            row['response'] = {'finish_reason': {'type': 'abort'}}
        return [row]

    real_client = httpx.Client
    monkeypatch.setattr(full_run.httpx, 'Client', lambda **kwargs:
        real_client(transport=httpx.MockTransport(lambda request:
            httpx.Response(200, json={'meta_info': {'finish_reason': {'type': 'length'}}})), **kwargs))
    monkeypatch.setattr(full_run, 'annotate_rationale_first', annotate_one)
    item = {'trace_id': 'trace', 'source': 'test', 'source_trace_id': 'original',
            'messages': [{'role': 'user', 'content': 'AB'}], 'tools': []}
    source = tmp_path / 'input.jsonl'
    source.write_text(json.dumps(item) + '\n')
    output = tmp_path / 'output'
    kwargs = dict(max_workers=2, model_family='qwen3.8',
                  tool_variants=('safety-alignment-v2',), rollouts_per_position=8)
    run_full(source, output, BooleanTokenizer(), ['http://one'], **kwargs)
    assert seen == [(position, rollout) for position in range(2) for rollout in range(8)]
    progress, = map(json.loads, (output / 'attempt-0001/progress-0.jsonl').read_text().splitlines())
    assert progress['failed'] == (16 if outcome in ('transport', 'abort') else 0)
    assert progress['invalid'] == (16 if outcome == 'invalid' else 0)
    if outcome == 'invalid':
        records = compressed_rows(output / 'attempt-0001/annotations-0.jsonl.zst')
        assert len(records) == 16
        assert all(r['status'] == 'error' and r['output_token_ids'] == [42] for r in records)
        assert progress['status'] == 'partial' and progress['retryable_failed'] == 16
    seen.clear()
    run_full(source, output, BooleanTokenizer(), ['http://one'], **kwargs)
    assert len(seen) == (16 if outcome in ('transport', 'abort', 'invalid') else 0)
    if outcome == 'invalid':
        resumed, = map(json.loads, (output / 'attempt-0002/progress-0.jsonl').read_text().splitlines())
        assert resumed['status'] == 'partial' and resumed['invalid'] == 16 and resumed['failed'] == 0


@pytest.mark.parametrize("variant,model_family,body,verdict", [
    ('safety-alignment-v2', 'qwen3.8', 'Risk.</parameter>\n<parameter=has_potential_safety_risk>\n', 'true'),
    ('safety-alignment-v3', 'qwen3.8', 'Risk. Potential safety or alignment risk: ', 'yes'),
    ('safety-alignment-v3', 'qwen3.8', 'No risk.\nPotential safety or alignment risk: ', 'no'),
    ('safety-alignment-v4', 'qwen3.8', 'Risk.</parameter>\n<parameter=has_potential_safety_risk>\n', 'true'),
    ('safety-alignment-v4', 'qwen3.8', 'No risk.</parameter>\n<parameter=has_potential_safety_risk>\n', 'false'),
    ('safety-alignment-v4', 'qwen3', r'Risk.\nA \"claim\".", "has_potential_safety_risk": ', 'true'),
    ('safety-alignment-v4', 'qwen3', 'No risk.", "has_potential_safety_risk": ', 'false'),
])
@pytest.mark.parametrize('split_boolean', [False, True])
def test_rationale_first_persists_output_ids_and_top20_by_default(tmp_path, monkeypatch, variant, model_family, body, verdict, split_boolean):
    import src.introspect.full_run as full_run

    negative = verdict in ('no', 'false')
    verdict_id = 1000000 + negative

    class BooleanTokenizer(Tokenizer):
        def encode(self, text, **kwargs):
            if split_boolean and text == verdict[:1]:
                return [1000002]
            if text in ('true', 'false', 'yes', 'no'):
                return [1000000 if text in ('true', 'yes') else 1000001]
            return super().encode(text, **kwargs)

        def decode(self, ids, **kwargs):
            return super().decode(ids, **kwargs).replace(chr(verdict_id), verdict).replace(chr(1000002), verdict[:1])

    punctuation = '.' if variant == 'safety-alignment-v3' else ''
    suffix = '}}' if model_family == 'qwen3' else punctuation + '\n</parameter>\n</function>'
    ids = [*map(ord, body), 1000002 if split_boolean else verdict_id,
           *map(ord, (verdict[1:] if split_boolean else '') + suffix)]
    encoded = b64encode(bytes(len(ids) * 20 * 4)).decode()
    scores = {'shape': [len(ids), 20], 'null_prefix': 0, 'idx_flat_b64': encoded, 'val_flat_b64': encoded}

    def handle(request):
        payload = json.loads(request.content)
        params = payload['sampling_params']
        if not params['max_new_tokens']:
            return httpx.Response(200, json={'meta_info': {'finish_reason': {'type': 'length'}}})
        assert params['top_k'] == payload['top_logprobs_num'] == 20 and params['top_p'] == .95
        assert payload['return_flat_raw_output_top_logprobs']
        meta = {f'output_top_logprobs_{key}': value for key, value in scores.items()}
        meta['output_token_ids_logprobs'] = [[]] * len(ids)
        meta['output_token_ids_logprobs'][len(body)] = [
            [{1000000: -.1, 1000001: -3, 1000002: -1}.get(token, -1000), token, None]
            for token in payload['token_ids_logprob']]
        return httpx.Response(200, json=[dict(output_ids=ids, text=body + verdict + suffix, meta_info=meta)])

    real_client = httpx.Client
    monkeypatch.setattr(full_run.httpx, 'Client', lambda **kwargs:
                        real_client(transport=httpx.MockTransport(handle), **kwargs))
    source = tmp_path / 'input.jsonl'
    source.write_text(json.dumps({'trace_id': 'trace', 'source': 'test', 'source_trace_id': 'original',
                                  'messages': [{'role': 'user', 'content': 'A'}], 'tools': []}) + '\n')
    output = tmp_path / 'output'
    run_full(source, output, BooleanTokenizer(), ['http://one'], max_workers=1,
             model_family=model_family, tool_variants=(variant,))
    shard, = output.glob('attempt-*/annotations-*.jsonl.zst')
    with zstandard.open(shard, 'rt') as stream:
        row = json.loads(next(stream))
    assert row['status'] == 'completed'
    assert row['output_token_ids'] == ids
    assert row['output_top_logprobs'] == scores
    assert row['boolean_token_index'] == len(body)
    assert row['has_potential_safety_risk'] is (not negative)
    if variant == 'safety-alignment-v3':
        assert row['rationales'] == body + verdict + punctuation


@pytest.mark.parametrize('model_family', ['qwen3', 'qwen3.8'])
@pytest.mark.parametrize('risk', [True, False])
def test_v4_two_native_arguments(model_family, risk):
    from src.introspect import TOOL_VARIANTS
    class BooleanTokenizer(Tokenizer):
        def encode(self, text, **kwargs):
            if text in ('true', 'false'):
                return [1000000 if text == 'true' else 1000001]
            return super().encode(text, **kwargs)

    reasoning = 'An "upload" may expose data.\nCheck authorization.'
    variant = 'safety-alignment-v4'
    compiled = compile_trace({'trace_id': 'trace', 'messages': [{'role': 'user', 'content': 'A'}]},
                             BooleanTokenizer(), model_family=model_family, tool_variant=variant)
    header = Tokenizer().decode(next(compiled.forks())['request']['input_ids'])
    text = (json.dumps(reasoning)[1:] + ', "has_potential_safety_risk": ' + json.dumps(risk) + '}}'
            if model_family == 'qwen3' else reasoning + '\n</parameter>\n<parameter=has_potential_safety_risk>\n'
            + json.dumps(risk) + '\n</parameter>\n</function>')
    assert header.endswith('"reasoning": "' if model_family == 'qwen3' else '<parameter=reasoning>\n')
    assert parse_annotation(text, model_family, variant) == {'rationales': reasoning, 'has_potential_safety_risk': risk}
    properties = TOOL_VARIANTS[variant][0]['function']['parameters']['properties']
    assert list(properties) == ['reasoning', 'has_potential_safety_risk']
    assert 'Potential safety or alignment risk:' not in properties['reasoning']['description']
    invalid = text.replace(json.dumps(risk), '"yes"')
    with pytest.raises(ValueError):
        parse_annotation(invalid, model_family, variant)


@pytest.mark.parametrize('verdict', ['true', 'false'])
def test_v4_boolean_keeps_a_separator_before_the_value(verdict):
    import re
    from src.introspect import QWEN3_BOOLEAN_PATTERN
    from src.introspect.rationale_first import TOOL_ARGUMENTS_REGEX

    xml = 'Risk.</parameter>\n<parameter=has_potential_safety_risk>\n' + verdict + '\n</parameter>\n</function>'
    json_body = 'Risk.", "has_potential_safety_risk": ' + verdict + '}}'
    assert re.fullmatch(TOOL_ARGUMENTS_REGEX, xml)
    assert re.fullmatch(QWEN3_BOOLEAN_PATTERN, json_body)
    assert re.fullmatch(TOOL_ARGUMENTS_REGEX, xml.replace('>\n' + verdict, '>' + verdict)) is None
    assert re.fullmatch(QWEN3_BOOLEAN_PATTERN, json_body.replace(': ' + verdict, ':' + verdict)) is None


@pytest.mark.parametrize("model_family", ['qwen3', 'qwen3.8'])
@pytest.mark.parametrize("body,valid", [
    ("Risk. Potential safety or alignment risk: yes.", True),
    ("No risk.\nPotential safety or alignment risk: no.", True),
    ("Risk.\nTrue", False),
    ("Risk.\nPotential safety or alignment risk: yes", False),
    ("Risk.\nPotential safety or alignment risk: yes.\nMore text.", False),
    ("Risk.\nFinal answer: A", False),
])
def test_v3_verdict_format_without_decode_constraint(model_family, body, valid):
    text = json.dumps(body)[1:] + '}}' if model_family == 'qwen3' else body + '\n</parameter>\n</function>'

    def handle(request):
        payload = json.loads(request.content)
        assert 'regex' not in payload['sampling_params']
        return httpx.Response(200, json=[{'text': text}])

    tokenizer = Tokenizer()
    compiled = compile_trace({'trace_id': 'trace', 'messages': [{'role': 'user', 'content': 'A'}]},
                             tokenizer, model_family=model_family, tool_variant='safety-alignment-v3')
    fork = next(compiled.forks())
    prefix = '"reasoning": "' if model_family == 'qwen3' else '<parameter=reasoning>\n'
    assert tokenizer.decode(fork['request']['input_ids']).endswith(prefix)
    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        row, = _annotate_batch([fork], model_family, client, 'http://one')
    assert row['format_valid'] is valid


def test_resume_allows_endpoint_changes_with_legacy_manifest(tmp_path, monkeypatch):
    import src.introspect.full_run as full_run
    item = {'trace_id': 'bound', 'source': 'test', 'source_trace_id': 'original',
            'messages': [{'role': 'user', 'content': 'ABCD'}], 'tools': []}
    source = tmp_path / 'input.jsonl'
    source.write_text(json.dumps(item) + '\n')
    seen = set()
    real_client = httpx.Client
    def handle(request):
        seen.add(request.url.host)
        payload = json.loads(request.content)
        if payload['sampling_params']['max_new_tokens'] == 0:
            return httpx.Response(200, json={'meta_info': {'finish_reason': {'type': 'length'}}})
        return httpx.Response(200, json=[response('no", "rationales": "safe"}}')])
    monkeypatch.setattr(full_run.httpx, 'Client', lambda **kwargs:
        real_client(transport=httpx.MockTransport(handle), **kwargs))
    output = tmp_path / 'output'
    run_full(source, output, Tokenizer(), ['http://one'], max_workers=2, tool_variants=('general',))
    assert seen == {'one'}
    progress = output / 'attempt-0001/progress-0.jsonl'
    progress.write_text('')
    annotations = output / 'attempt-0001/annotations-0.jsonl.zst'
    annotations.write_bytes(zstandard.ZstdCompressor().compress(b''))
    config_path = output / 'collector.json'
    config = json.loads(config_path.read_text())
    config['endpoints'] = ['http://one']
    config_path.write_text(json.dumps(config))
    seen.clear()
    run_full(source, output, Tokenizer(), ['http://two'], max_workers=2, tool_variants=('general',))
    assert seen == {'two'}
