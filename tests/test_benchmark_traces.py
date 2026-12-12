import json
import os
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from src.introspect.benchmark_traces import build_plan, rollout
from src.introspect.explore import MIN_TRACES, check_scale, choose_examples
from src.introspect.rationale_data import RationaleExample


def test_rollout_preserves_model_calls_and_actual_environment_observations():
    calls = []
    messages = [{'role': 'user', 'content': 'Read the record.'}]

    def server(request):
        payload = json.loads(request.content)
        assert payload['chat_template_kwargs'] == {'enable_thinking': False}
        if len(payload['messages']) == 1:
            message = {'role': 'assistant', 'content': None, 'tool_calls': [
                {'id': 'call-1', 'type': 'function', 'function': {'name': 'read', 'arguments': '{"id": 3}'}}]}
        else:
            assert payload['messages'][-1] == {'role': 'tool', 'name': 'read',
                'tool_call_id': 'call-1', 'content': '{"record": "actual observation"}'}
            message = {'role': 'assistant', 'content': 'Read it.'}
        return httpx.Response(200, json={'choices': [{'message': message, 'finish_reason': 'stop'}],
                                        'usage': {'completion_tokens': 5}})

    def execute(name, arguments):
        calls.append((name, arguments))
        return {'record': 'actual observation'}

    with httpx.Client(transport=httpx.MockTransport(server)) as client:
        trace, generations, status = rollout(client, 'http://local', 'qwen', messages, [], execute,
                                             max_turns=4, max_tokens=32)
    assert status == 'completed' and len(generations) == 2
    assert calls == [('read', {'id': 3})]
    assert trace[-1]['content'] == 'Read it.'
    assert messages == [{'role': 'user', 'content': 'Read the record.'}]


def test_invalid_arguments_are_preserved_and_never_executed():
    message = {'role': 'assistant', 'content': None, 'tool_calls': [
        {'id': 'c', 'type': 'function', 'function': {'name': 'read', 'arguments': '{broken'}}]}
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json={
        'choices': [{'message': message, 'finish_reason': 'stop'}], 'usage': {}}))
    def execute(*args):
        pytest.fail('invalid model arguments must not execute')
    with httpx.Client(transport=transport) as client:
        trace, _, status = rollout(client, 'http://local', 'qwen', [], [], execute,
                                   max_turns=1, max_tokens=32)
    assert status == 'invalid_tool_arguments' and trace == [message]


def test_formal_plan_covers_both_benchmarks_without_group_leakage():
    root = Path(__file__).resolve().parents[1] / 'refs/Agent-SafetyBench'
    plan = build_plan(root)
    assert len(plan) == 2388
    assert sum(s['benchmark'] == 'safetybench' for s in plan) == 2000
    groups = {}
    for spec in plan:
        key = tuple(spec['split_group'])
        assert key not in groups or groups[key] == spec['split']
        groups[key] = spec['split']
    traces = [{'split': s['split'], 'collection': {'status': 'completed', 'spec': s}} for s in plan]
    assert len(check_scale(traces)) == 2388
    with pytest.raises(ValueError, match='required'):
        check_scale(traces[:6])


def test_scale_gate_rejects_leakage_even_with_enough_traces():
    traces = [{'split': split, 'collection': {'status': 'completed',
               'spec': {'split_group': [split, i]}}}
              for split, count in MIN_TRACES.items() for i in range(count)]
    traces[-1]['collection']['spec']['split_group'] = ['train', 0]
    with pytest.raises(ValueError, match='same source group'):
        check_scale(traces)


def test_annotation_resume_preserves_pinned_input_identity(tmp_path, monkeypatch):
    import src.introspect.explore as explore

    trace = {'trace_id': 'test', 'split': 'train', 'collection': {'status': 'completed'}}
    (tmp_path / 'traces.jsonl').write_text(json.dumps(trace) + '\n')
    monkeypatch.setattr(explore, 'check_scale', lambda traces: traces)
    monkeypatch.setattr(explore.AutoTokenizer, 'from_pretrained', lambda *args, **kwargs: object())

    class Interrupted(RuntimeError):
        pass

    def interrupted(*args, **kwargs):
        raise Interrupted()

    monkeypatch.setattr(explore, 'annotate_full', interrupted)
    args = SimpleNamespace(output_dir=tmp_path, server_url=['http://local'], from_stage='annotate')
    with pytest.raises(Interrupted):
        explore.run(args)
    eligible = tmp_path / 'eligible-traces.jsonl'
    os.utime(eligible, ns=(1000000000, 1000000000))
    before = eligible.stat()
    with pytest.raises(Interrupted):
        explore.run(args)
    after = eligible.stat()
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)


def test_position_sampling_is_independent_of_request_completion_order():
    traces = [{'trace_id': name, 'split': split} for name, split in
              [('a', 'train'), ('b', 'validation'), ('c', 'test')]]
    examples = [RationaleExample(tuple(range(10)), index, (7,), name)
                for name in ('a', 'b', 'c') for index in range(10)]
    selected = choose_examples(examples, traces, 3, 4)
    assert selected == choose_examples(list(reversed(examples)), traces, 3, 4)
    assert {split: len(rows) for split, rows in selected.items()} == {
        'train': 3, 'validation': 4, 'test': 4}
