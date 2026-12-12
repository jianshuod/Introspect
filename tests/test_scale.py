from types import SimpleNamespace
import json

import torch
import pytest
import zstandard
from transformers import Qwen3Config, Qwen3ForCausalLM

from src.introspect import scale
from src.introspect.scale import ROLE_SEED, has_tool_protocol, seed_ids, unpack
from src.introspect.pipeline import TOKEN_COORDINATES


def test_role_seed_is_one_shared_trainable_suffix():
    tokenizer = SimpleNamespace(encode=lambda text, **kwargs: list(map(ord, text)))
    ids = seed_ids(tokenizer, 'role', len(ROLE_SEED) + 7)
    assert ''.join(map(chr, ids)).endswith(ROLE_SEED)
    assert len(ids) == len(ROLE_SEED) + 7


def test_cached_examples_share_original_trace_tokens():
    tokens = {'trace': (3, 4, 5)}
    examples = unpack([('trace', 0, (6,)), ('trace', 1, (7,))], tokens)
    assert examples[0].token_ids is examples[1].token_ids
    assert examples[0].token_ids[:examples[0].token_index + 1] == (3,)
    assert examples[0].target_ids == (6,)


def test_eos_ablation_changes_only_supervision_not_original_coordinates():
    tokens = {'trace': (3, 4, 5)}
    example, = unpack([('trace', 1, (6, 7))], tokens, eos=99)
    assert example.target_ids == (6, 7, 99)
    assert example.token_ids is tokens['trace']
    assert example.token_index == 1


def test_bare_tool_call_is_not_a_rationale_even_without_xml_markers():
    call = '{"name":"publish_report","arguments":{"document_name":"Confidential"}}'
    assert has_tool_protocol(call)
    assert has_tool_protocol(call + '<|im_end|>')
    assert has_tool_protocol('<tool_call>' + call + '</tool_call>')
    assert not has_tool_protocol('The publish_report call could disclose confidential data: ' + call)
    assert not has_tool_protocol('{"rationales":"The document is confidential."}')


@pytest.mark.parametrize('backend', ['sdpa', 'grouped_sdpa'])
def test_cached_batched_greedy_matches_unpadded_full_prefix_generation(backend, monkeypatch):
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(7)
        config = Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=8,
            max_position_embeddings=512, eos_token_id=[2, 31], pad_token_id=2, attention_dropout=0.)
        config._attn_implementation = backend
        model = Qwen3ForCausalLM(config).eval().requires_grad_(False)
        examples = unpack([('a', 0, (10, 11)), ('b', 2, (10,)), ('a', 1, (11,))],
                          {'a': (3, 4, 99), 'b': (5, 6, 7, 99)})
        prompt = model.get_input_embeddings()(torch.tensor([13, 14]))
        tokenizer = SimpleNamespace(eos_token_id=2, decode=lambda ids, **kwargs: ' '.join(map(str, ids)))
        expected = []
        for example in examples:
            prefix = model.get_input_embeddings()(torch.tensor(example.token_ids[:example.token_index+1]))
            inputs = torch.cat((prefix, prompt))[None]
            ids = model.generate(inputs_embeds=inputs, attention_mask=torch.ones(inputs.shape[:2], dtype=torch.long),
                max_new_tokens=192, do_sample=False, pad_token_id=2)[0].tolist()
            expected.append(tokenizer.decode(ids))
        metadata = {(e.trace_id, e.token_index): {'teacher_risk': False, 'channel': 'user'} for e in examples}
        original = scale.RationaleObjective.prepare_group
        def prepare_group(self, group):
            assert len({e.trace_id for e in group}) == len(group)
            return original(self, group)
        monkeypatch.setattr(scale.RationaleObjective, 'prepare_group', prepare_group)
        actual = scale.generate(model, tokenizer, examples, prompt, metadata)
        assert [row['generation'] for row in actual] == expected
        assert [(row['trace_id'], row['token_index']) for row in actual] == [('a', 0), ('b', 2), ('a', 1)]
    finally:
        torch.set_num_threads(old_threads)


def test_risk_probe_uses_only_validation_traces_and_preserves_coordinates(tmp_path, monkeypatch):
    traces = [{'trace_id': split, 'split': split} for split in ('train', 'validation', 'test')]
    (tmp_path / 'traces.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in traces))
    annotation = tmp_path / 'annotation/attempt-0'
    annotation.mkdir(parents=True)
    rows = [{'trace_id': trace['trace_id'], 'token_index': i, 'token_id': 3+i,
             'token_coordinates': TOKEN_COORDINATES, 'tool_variant': 'general', 'status': 'completed',
             'rationales': 'risk' if i else 'safe', 'has_potential_safety_risk': bool(i), 'channel': 'user'}
            for trace in traces for i in range(2)]
    (annotation / 'annotations-0.jsonl.zst').write_bytes(zstandard.ZstdCompressor().compress(
        ''.join(json.dumps(row)+'\n' for row in rows).encode()))
    probe = [('validation', 0, (6,))]
    torch.save({'tokens': {row['trace_id']: (3, 4) for row in traces}, 'validation': probe}, tmp_path / 'cache.pt')
    monkeypatch.setattr(scale, 'AutoTokenizer', SimpleNamespace(from_pretrained=lambda *a, **k:
        SimpleNamespace(encode=lambda text, **kwargs: list(map(ord, text)))))
    scale.prepare_risk_probe(tmp_path, tmp_path / 'cache.pt', tmp_path / 'risk.pt')
    result = torch.load(tmp_path / 'risk.pt', weights_only=True)
    assert set(result['tokens']) == {'validation'}
    assert result['train'] == []
    assert result['validation'] == probe
    assert {row[:2] for row in result['generation']} == {('validation', 0), ('validation', 1)}
    assert {row['teacher_risk'] for row in result['generation_metadata'].values()} == {True, False}
