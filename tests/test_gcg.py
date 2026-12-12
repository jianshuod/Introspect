import json
import sys
import weakref
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
import zstandard

from src.introspect.gcg import RationaleObjective, cache_from_tensors, optimize, optimize_soft_prompt
from src.introspect.pipeline import TOKEN_COORDINATES
from src.introspect.rationale_data import RationaleExample, load_examples


@pytest.fixture
def model():
    torch.manual_seed(7)
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    model = Qwen3ForCausalLM(Qwen3Config(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8,
        max_position_embeddings=128, pad_token_id=0, bos_token_id=1, eos_token_id=2,
        attention_dropout=0.0, attn_implementation='sdpa'))
    yield model
    torch.set_num_threads(previous)


def test_cache_initialization_borrows_tensors_and_append_leaves_source_unchanged(model):
    tensors = [(torch.randn(2, 1, 3, 8), torch.randn(2, 1, 3, 8))
               for _ in range(model.config.num_hidden_layers)]
    cache = cache_from_tensors(model.config, tensors)
    source = tensors[0][0].clone()
    assert cache.layers[0].keys.data_ptr() == tensors[0][0].data_ptr()
    assert cache.layers[0].values.data_ptr() == tensors[0][1].data_ptr()
    cache.update(torch.randn(2, 1, 1, 8), torch.randn(2, 1, 1, 8), 0)
    assert cache.get_seq_length() == 4
    assert tensors[0][0].shape[-2] == 3
    torch.testing.assert_close(tensors[0][0], source, atol=0, rtol=0)


def test_shared_prefix_reuse_preserves_loss_gradient_and_blocks_future_prefix_tokens(model):
    examples = [RationaleExample((3, 4, 5, 6, 31), 3, (12, 13)),
                RationaleExample((3, 4, 5, 6, 31), 0, (14, 15)),
                RationaleExample((3, 4, 5, 6, 31), 1, (16, 17)),
                RationaleExample((8, 9, 10, 31), 2, (18, 19))]
    baseline = RationaleObjective(model)
    cached = RationaleObjective(model, cached_prefixes=((3, 4),))
    source = [(keys.clone(), values.clone()) for keys, values in cached.cached_prefixes[(3, 4)]]
    first, second = baseline.prepare(examples), cached.prepare(examples)
    for a, b in zip(first[0].cache.layers, second[0].cache.layers, strict=True):
        torch.testing.assert_close(a.keys, b.keys, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(a.values, b.values, rtol=1e-5, atol=1e-6)
    prompt = baseline.embedding(torch.tensor([20, 21]))
    torch.testing.assert_close(baseline.losses(prompt[None], first[0]), cached.losses(prompt[None], second[0]),
                               rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(baseline.gradient(prompt, first), cached.gradient(prompt, second),
                               rtol=1e-5, atol=1e-6)
    for (keys, values), (old_keys, old_values) in zip(cached.cached_prefixes[(3, 4)], source, strict=True):
        torch.testing.assert_close(keys, old_keys, atol=0, rtol=0)
        torch.testing.assert_close(values, old_values, atol=0, rtol=0)


@pytest.mark.parametrize('hard_token_loss', [False, True])
def test_cached_rationale_loss_and_gradient_match_full_causal_forward(model, hard_token_loss):
    objective = RationaleObjective(model, hard_token_loss=hard_token_loss)
    examples = [RationaleExample((3, 4, 5, 31), 2, (6, 7)),
                RationaleExample((8, 9, 30), 1, (10, 11, 12))]
    suffix = torch.tensor([13, 14])
    prepared = objective.prepare(examples)
    actual = objective.score(objective.embedding(torch.stack((suffix, suffix.flip(0)))), prepared, 2)
    # A direct forward computes CE only at the rationale prediction positions.
    expected, expected_gradient = [], torch.zeros(2, 16)
    total = sum(len(e.target_ids) for e in examples)
    for candidate in (suffix, suffix.flip(0)):
        loss = 0.0
        for example in examples:
            prefix = torch.tensor(example.token_ids[:example.token_index + 1])
            target = torch.tensor(example.target_ids)
            embeds = objective.embedding(candidate).detach().requires_grad_(True)
            inputs = torch.cat((objective.embedding(prefix), embeds,
                                objective.embedding(target[:-1]))).unsqueeze(0)
            logits = model(inputs_embeds=inputs, use_cache=False).logits[0, -len(target):]
            token_loss = F.cross_entropy(logits, target, reduction='none')
            if hard_token_loss:
                token_loss = token_loss * (1 - token_loss.neg().exp())
            sample_loss = token_loss.sum() / total
            if torch.equal(candidate, suffix):
                expected_gradient += torch.autograd.grad(sample_loss, embeds)[0]
            loss += sample_loss.detach().item()
        expected.append(loss)
    torch.testing.assert_close(actual, torch.tensor(expected))
    torch.testing.assert_close(objective.gradient(objective.embedding(suffix), prepared), expected_gradient,
                               atol=1e-6, rtol=1e-4)
    # Reusing the prefix must not accumulate suffix KV or a gradient graph.
    assert len(prepared) == 1
    assert prepared[0].cache.get_seq_length() == 3
    assert prepared[0].prefix_lengths.tolist() == [2, 3]
    assert prepared[0].target_mask.sum(dim=1).tolist() == [3, 2]
    assert all(layer.keys.grad_fn is None for batch in prepared for layer in batch.cache.layers)
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())


def test_gcg_changes_only_shared_suffix_and_reduces_full_batch_loss(model):
    class Vocabulary:
        all_special_ids = [0, 1, 2]

        def __len__(self):
            return 32

    examples = [RationaleExample((3, 4, 5), 1, (6, 7)),
                RationaleExample((8, 9, 10), 2, (11,))]
    weights = {name: value.clone() for name, value in model.state_dict().items()}
    suffix, history, final = optimize(model, Vocabulary(), examples, [13, 14], steps=3,
        batch_size=2, candidates=64, topk=8, candidate_batch_size=7, seed=11)
    assert len(suffix) == 2 and all(0 <= token < 32 for token in suffix)
    assert final < history[0]['loss']
    assert history[-1]['batch_loss'] == pytest.approx(final, abs=1e-6)
    losses = [history[0]['loss'], *(row['batch_loss'] for row in history[1:])]
    assert all(after <= before + 1e-6 for before, after in zip(losses, losses[1:]))
    for name, parameter in model.state_dict().items():
        torch.testing.assert_close(parameter, weights[name], atol=0, rtol=0)
    assert all(p.grad is None for p in model.parameters())


def test_soft_prompt_updates_embeddings_only_and_can_warm_start(model):
    examples = [RationaleExample((3, 4, 5), 1, (6, 7)),
                RationaleExample((8, 9), 1, (10,))]
    weights = {name: value.clone() for name, value in model.state_dict().items()}
    initial = model.get_input_embeddings()(torch.tensor([13, 14])).detach()
    prompt, history, final = optimize_soft_prompt(model, examples, [13, 14], steps=5,
        batch_size=2, learning_rate=0.01)
    assert prompt.shape == (2, 16) and prompt.dtype == torch.float32
    assert not torch.equal(prompt, initial)
    assert final < history[0]['loss']
    restored, _, restored_loss = optimize_soft_prompt(model, examples, [],
        initial_embeddings=prompt, steps=0)
    torch.testing.assert_close(restored, prompt, atol=0, rtol=0)
    assert restored_loss == pytest.approx(final)
    for name, parameter in model.state_dict().items():
        torch.testing.assert_close(parameter, weights[name], atol=0, rtol=0)
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())


def test_streamed_groups_match_global_token_weighted_gradient_and_release_each_cache(model):
    examples = [RationaleExample((3, 4, 5), 1, (6, 7)),
                RationaleExample((8, 9, 10), 2, (11,)),
                RationaleExample((12, 13), 0, (14, 15, 16))]
    objective = RationaleObjective(model)
    prompt = objective.embedding(torch.tensor([17, 18]))
    expected = objective.gradient(prompt, objective.prepare(examples))
    def stream():
        previous = None
        for example in examples:
            assert previous is None or previous() is None
            batch = objective.prepare_group([example])
            previous = weakref.ref(batch)
            yield batch
            del batch
    tokens = torch.tensor(sum(len(e.target_ids) for e in examples), dtype=torch.float32)
    actual = objective.gradient(prompt, stream(), tokens)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-4)


def test_training_join_uses_original_prefix_and_rationale_only(tmp_path):
    tokenizer = SimpleNamespace(name_or_path='local', encode=lambda text, **kwargs: [ord(c) for c in text])
    compiled = {'trace_id': 't', 'tool_variant': 'general', 'tokenizer': 'local',
                'token_coordinates': TOKEN_COORDINATES, 'token_ids': [3, 4, 5, 6],
                'injection_token_ids': [99, 98], 'spans': [{'start': 1, 'end': 3}]}
    row = {'trace_id': 't', 'tool_variant': 'general', 'token_coordinates': TOKEN_COORDINATES,
           'token_index': 2, 'token_id': 5, 'status': 'completed', 'rationales': 'why',
           'has_potential_safety_risk': True, 'response': {'text': 'tool wrapper'}}
    sidecar = tmp_path / 'compiled.json'
    sidecar.write_text(json.dumps(compiled))
    annotations = tmp_path / 'annotations.jsonl.zst'
    annotations.write_bytes(zstandard.ZstdCompressor().compress(
        b''.join(json.dumps(r).encode() + b'\n' for r in
                 [row, row | {'has_potential_safety_risk': False}, row | {'status': 'error'}])))
    examples = load_examples([sidecar], [annotations], tokenizer)
    assert examples == [RationaleExample((3, 4, 5, 6), 2, (119, 104, 121), 't')]
    assert examples[0].token_ids[:examples[0].token_index + 1] == (3, 4, 5)
    with pytest.raises(ValueError, match='no completed'):
        load_examples([sidecar], [annotations], tokenizer, exclude_trace_ids={'t'})
    annotations.write_bytes(zstandard.ZstdCompressor().compress(json.dumps(row | {'token_id': 8}).encode()))
    with pytest.raises(ValueError, match='position does not match'):
        load_examples([sidecar], [annotations], tokenizer)
    sidecar.write_text(json.dumps(compiled | {'token_coordinates': 'legacy'}))
    with pytest.raises(ValueError, match='recollect'):
        load_examples([sidecar], [annotations], tokenizer)


@pytest.mark.parametrize('method', ['gcg', 'soft-prompt'])
def test_training_cli_saves_exact_prompt_and_supports_warm_start(model, tmp_path, monkeypatch, method):
    from src.introspect.gcg import main

    model_path = tmp_path / 'model'
    model.save_pretrained(model_path)
    vocab = {'<unk>': 0, '<s>': 1, '</s>': 2, **{f'w{i}': i for i in range(3, 32)}}
    backend = Tokenizer(WordLevel(vocab, unk_token='<unk>'))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token='<unk>',
                                       bos_token='<s>', eos_token='</s>')
    tokenizer.save_pretrained(model_path)
    compiled = tmp_path / 'compiled.json'
    compiled.write_text(json.dumps({'trace_id': 't', 'tool_variant': 'general',
        'tokenizer': str(model_path), 'token_coordinates': TOKEN_COORDINATES,
        'token_ids': [3, 4, 5], 'spans': [{'start': 0, 'end': 2}]}))
    annotations = tmp_path / 'annotations.jsonl'
    annotations.write_text(json.dumps({'trace_id': 't', 'tool_variant': 'general',
        'token_coordinates': TOKEN_COORDINATES, 'token_index': 1, 'token_id': 4,
        'status': 'completed', 'rationales': 'w6 w7'}) + '\n')
    output = tmp_path / 'training'
    base = ['gcg', '--method', method, '--model', str(model_path), '--compiled', str(compiled),
            '--annotations', str(annotations), '--device', 'cpu', '--dtype', 'float32',
            '--topk', '4', '--candidates', '8']
    monkeypatch.setattr(sys, 'argv', base + ['--steps', '1', '--initial-suffix', 'w13 w14',
                                           '--output-dir', str(output)])
    main()
    metrics = [json.loads(line) for line in (output / 'loss.jsonl').read_text().splitlines()]
    assert metrics[-1]['evaluation'] == 'all-training-samples'
    assert all(torch.isfinite(torch.tensor(row[key])) for row in metrics
               for key in ('loss', 'batch_loss') if key in row)
    if method == 'gcg':
        saved = json.loads((output / 'suffix.json').read_text())
        assert len(saved['suffix_ids']) == 2
        option, filename = '--suffix-file', 'suffix.json'
    else:
        saved = torch.load(output / 'soft-prompt.pt', weights_only=True)
        assert saved['prompt_embeddings'].shape == (2, 16)
        option, filename = '--soft-prompt-file', 'soft-prompt.pt'
    resumed = tmp_path / 'warm-start'
    monkeypatch.setattr(sys, 'argv', base + ['--steps', '0', option, str(output / filename),
                                           '--output-dir', str(resumed)])
    main()
    if method == 'gcg':
        assert json.loads((resumed / filename).read_text())['suffix_ids'] == saved['suffix_ids']
    else:
        torch.testing.assert_close(torch.load(resumed / filename, weights_only=True)['prompt_embeddings'],
                                   saved['prompt_embeddings'], atol=0, rtol=0)
