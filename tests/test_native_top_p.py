import math

from src.introspect.native_top_p import nucleus_membership


def test_crossing_token_included_and_tail_excluded():
    top = list(map(math.log, [.8, .16]))
    assert nucleus_membership(top, math.log(.16), .95) is True
    assert nucleus_membership(top, math.log(.04), .95) is False


def test_incomplete_mass_requires_more_scores():
    assert nucleus_membership([math.log(.8)], math.log(.04), .95) is None


def test_incomplete_mass_already_proves_target_is_inside():
    assert nucleus_membership([math.log(.2), math.log(.1)], math.log(.1), .95) is True


def test_boundary_ties_included():
    assert nucleus_membership(list(map(math.log, [.7, .1, .1])), math.log(.1), .85) is True


def test_scores_extend_to_teacher_token_even_outside_nucleus(tmp_path, monkeypatch):
    import asyncio
    from types import SimpleNamespace
    import orjson
    from src.introspect.native_top_p import score

    (tmp_path / 'config.json').write_text('{"vocab_size":256}')
    source = tmp_path / 'source.json'
    source.write_text('[[null,0,null],[-10,255,null]]')
    calls = []
    candidates = [[math.log(.96), 1, None]] + [[math.log(.0001), i, None] for i in range(2, 130)]
    candidates.append([math.log(.00005), 255, None])

    class Client:
        def __init__(self, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def post(self, url, json):
            k = json['top_logprobs_num']
            calls.append(k)
            meta = dict(cached_tokens=0, output_token_ids_logprobs=[[[math.log(.00005), 255, None]]],
                        output_top_logprobs=[candidates[:k]])
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: dict(meta_info=meta))

    monkeypatch.setattr('src.introspect.native_top_p.httpx.AsyncClient', Client)
    output = tmp_path / 'scored.json'
    asyncio.run(score(SimpleNamespace(token_logprobs=source, model_path=tmp_path, output=output,
                                     server_url=['http://test'], workers=1, top_p=.95)))
    row = orjson.loads(output.read_bytes())
    assert calls == [128, 256]
    assert row['inside'][1] is False
    assert len(row['alternatives'][1]) == 130
    assert row['alternatives'][1][-1][1] == 255
