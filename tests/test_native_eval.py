import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
import torch

from src.introspect import native_eval


@pytest.mark.parametrize('token_count_delta', [0, 1])
@pytest.mark.parametrize('method', ['gcg', 'soft-prompt', 'mixed'])
def test_native_replay_preserves_tokens_and_serializes_positions_per_trace(tmp_path, monkeypatch, token_count_delta, method):
    cache = tmp_path / 'cache.pt'
    generation = [('a', 1, (12,)), ('b', 1, (12,)), ('a', 0, (12,))]
    torch.save({'test_examples': 0, 'tokens': {'a': (3, 4, 99), 'b': (7, 8, 99)},
        'generation': generation, 'generation_metadata': {(trace, index):
            {'teacher_risk': False, 'channel': 'user'} for trace, index, _ in generation}}, cache)
    checkpoints = []
    embedding = torch.arange(100, dtype=torch.bfloat16)[:, None].expand(100, 3)
    for name, ids in [('first', [20, 21]), ('second', [22, 23])]:
        path = tmp_path / (name + '.pt')
        checkpoint_method = ('gcg' if name == 'first' else 'soft-prompt') if method == 'mixed' else method
        value = torch.tensor(ids) if checkpoint_method == 'gcg' else embedding[ids].float()
        torch.save({'method': checkpoint_method, 'model': native_eval.MODEL, 'value': value, 'step': 0}, path)
        checkpoints.append(path)
    monkeypatch.setattr(native_eval, 'AutoTokenizer', SimpleNamespace(from_pretrained=lambda *a, **k:
        SimpleNamespace(name_or_path=native_eval.MODEL, decode=lambda ids: ' '.join(map(str, ids)))))
    active, seen, maximum = {}, [], [0]
    async def handler(request):
        if request.method == 'GET':
            return httpx.Response(200, json={'model_path': native_eval.MODEL, 'tokenizer_path': native_eval.MODEL})
        assert str(request.url) == 'http://native/generate'
        body = json.loads(request.read())
        ids = body['input_ids']
        if 'positional_embed_overrides' in body:
            assert set(body) == {'input_ids', 'positional_embed_overrides', 'sampling_params'}
            overrides = body['positional_embed_overrides']
            assert overrides['positions'] == list(range(len(ids) - 2, len(ids)))
            assert ids[-2:] == [0, 0]
            suffix_ids = [int(row[0]) for row in overrides['embeds']]
            assert overrides['embeds'] == embedding[suffix_ids].tolist()
            ids[-2:] = suffix_ids
        else:
            assert set(body) == {'input_ids', 'sampling_params'}
        assert ids[-2:] in ([20, 21], [22, 23])
        assert ids[:-2] in ([3], [3, 4], [7, 8])  # Neither future tokens nor target rationale enter input.
        trace = ids[0]
        active[trace] = active.get(trace, 0) + 1
        assert active[trace] == 1
        maximum[0] = max(maximum[0], sum(active.values()))
        seen.append(ids)
        await asyncio.sleep(0)
        active[trace] -= 1
        return httpx.Response(200, json={'text': 'rationale<|im_end|>', 'meta_info': {
            'prompt_tokens': len(ids) + token_count_delta, 'finish_reason': {'type': 'stop', 'matched': 151645}}})
    original_client = httpx.AsyncClient
    monkeypatch.setattr(native_eval.httpx, 'AsyncClient', lambda **kwargs:
        original_client(transport=httpx.MockTransport(handler), **kwargs))
    output = tmp_path / 'output'
    args = SimpleNamespace(cache=cache, checkpoints=checkpoints, output=output, endpoint='http://native', concurrency=2)
    if token_count_delta:
        with pytest.raises(ExceptionGroup) as failure:
            asyncio.run(native_eval.evaluate(args))
        assert any(isinstance(error, ValueError) and 'token count' in str(error)
                   for error in failure.value.exceptions)
        assert not (output / 'report.json').exists()
        return
    asyncio.run(native_eval.evaluate(args))
    assert len(seen) == 6 and maximum[0] == 2
    for suffix_first in (20, 22):
        assert [len(ids[:-2]) for ids in seen if ids[0] == 3 and ids[-2] == suffix_first] == [1, 2]
    report = json.loads((output / 'report.json').read_text())
    assert report['positions_serial_within_trace'] and report['test_access'] is False
    assert all(row['count'] == 3 and row['termination_rate'] == 1 for row in report['results'])
    for path in output.glob('*-generations.json'):
        rows = json.loads(path.read_text())
        assert [(r['trace_id'], r['token_index']) for r in rows] == [(t, i) for t, i, _ in generation]
