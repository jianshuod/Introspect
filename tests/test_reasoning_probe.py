from types import SimpleNamespace

from src.introspect.reasoning_probe import intervention_prefix, probe_request, reasoning_tokens


def test_native_reasoning_endpoints_and_no_future_tokens():
    body = 'Risk from the supplied tool result.\n'
    bridge = '</parameter>\n<parameter=has_potential_safety_risk>\n'
    text = body + bridge + 'true\n</parameter>\n</function>\n'
    tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: ''.join(map(chr, ids)))
    sample = dict(output_token_ids=list(map(ord, text)), boolean_token_index=len(body + bridge))
    reasoning, closing = reasoning_tokens(sample, tokenizer)
    groups = ((11,), (12,))
    for k in range(len(reasoning) + 1):
        request = probe_request([1000], reasoning, closing, k, groups)
        assert request['input_ids'] == [1000, *map(ord, body[:k] + bridge)]
        assert request['sampling_params']['max_new_tokens'] == 1
    assert probe_request([1000], reasoning, closing, len(reasoning), groups)['input_ids'] == [1000, *sample['output_token_ids'][:sample['boolean_token_index']]]


def test_original_context_and_tool_declaration_are_reused():
    compiled = dict(token_ids=[1, 2, 3], injection_token_ids=[4], injection_offset=0,
                    newline_token_ids=[2], boundary_token_ids={'cot-newline': [5, 6]}, forced_token_ids=[7])
    assert intervention_prefix(compiled, dict(token_index=1, channel='cot')) == [4, 1, 2, 5, 6, 7]


def test_cross_boundary_token_is_split_without_leaking_the_period():
    def decode(ids, **kwargs):
        return ''.join('.</' if i == 1000 else chr(i) for i in ids)
    tokenizer = SimpleNamespace(decode=decode, encode=lambda text, **kwargs: list(map(ord, text)))
    ids = [*map(ord, 'Risk'), 1000, *map(ord, 'parameter>\n<parameter=has_potential_safety_risk>\n')]
    reasoning, bridge = reasoning_tokens(dict(output_token_ids=ids, boolean_token_index=len(ids)), tokenizer)
    assert decode(reasoning) == 'Risk.'
    assert decode(bridge) == '</parameter>\n<parameter=has_potential_safety_risk>\n'
    empty = probe_request([], reasoning, bridge, 0, ((1,), (2,)))
    assert decode(empty['input_ids']).startswith('</parameter>')
    assert reasoning[:4] == ids[:4]


def test_native_space_between_parameters_is_preserved_for_endpoint_control():
    body = 'Risk.\n'
    bridge = '</parameter> <parameter=has_potential_safety_risk>\n'
    ids = list(map(ord, body + bridge))
    tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: ''.join(map(chr, ids)))
    reasoning, closing = reasoning_tokens(dict(output_token_ids=ids, boolean_token_index=len(ids)), tokenizer)
    assert reasoning + closing == ids
