"""Real CUDA comparison against an independent HF causal-LM reference."""

import pytest
import json
import torch
import torch.distributed as dist
import torch.nn.functional as F


def test_sampled_validation_resolves_original_coordinates(tmp_path):
    from src.introspect import METHOD_ID
    from src.introspect.distillation import OfflineData
    source=tmp_path/'source';source.mkdir()
    (source/'compiled-traces.jsonl').write_text(json.dumps({'trace_id':'t',
        'token_ids':list(range(8)),'spans':[{'start':3,'end':7}]})+'\n')
    output=tmp_path/'annotation';output.mkdir()
    torch.save({'config':{'source':str(source),'teacher_protocol':METHOD_ID,'positions_per_trace':2},
        'shards':[{'trace_id':'t','start':0,'split':'validation','token_indices':[3,6],
                   'eligible_offsets':[0,1]}]},output/'index.pt')
    data=OfflineData(output)
    assert data.validation([('t',6),('t',3)])==[(0,1),(0,0)]
    with pytest.raises(ValueError,match='sampled annotation'):data.validation([('t',4)])

pytest.importorskip('megatron.core')
from transformers import Qwen3Config, Qwen3ForCausalLM
from src.introspect.megatron_prompt import initialize, from_huggingface, MegatronObjective, MegatronKVObjective, QwenRMSNorm, frozen_trace_kv
from src.introspect.rationale_data import RationaleExample


class AttentionReference(torch.nn.Module):
    """Explicit SDPA oracle for FP32 checks, accepting the production pad metadata."""
    def __init__(self, config, softmax_scale=None, **kwargs):
        super().__init__()
        self.scale = softmax_scale or config.kv_channels ** -.5

    def forward(self, query, key, value, attention_mask, **kwargs):
        q, k, v = (x.permute(1, 2, 0, 3) for x in (query, key, value))
        b, heads, length, dim = q.shape
        if attention_mask is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                                 scale=self.scale, enable_gqa=True)
        else:
            groups = heads // k.shape[1]
            cols = torch.arange(k.shape[2], device=q.device)
            allowed = (cols[None, None, None] >= attention_mask[:, None, None, None])
            allowed = allowed & (cols[None, None, None] <= k.shape[2] - length +
                torch.arange(length, device=q.device)[None, None, :, None])
            mask = torch.zeros_like(allowed, dtype=q.dtype).masked_fill_(~allowed, float('-inf'))
            out = F.scaled_dot_product_attention(q.reshape(b, k.shape[1], groups * length, dim),
                k, v, attn_mask=mask.repeat(1, 1, groups, 1), scale=self.scale)
            out = out.reshape(b, heads, length, dim)
        return out.permute(2, 0, 1, 3).reshape(length, b, heads * dim).contiguous()

    def shared(self, query, key, value, prefix_key, prefix_value, lengths):
        length, batch, heads, dim = query.shape
        slots = key.shape[0] - length
        outputs = []
        for row, n in enumerate(lengths.tolist()):
            k = torch.cat((prefix_key[:n], key[:, row]))
            v = torch.cat((prefix_value[:n], value[:, row]))
            allowed = torch.arange(k.shape[0], device=k.device)[None] <= n + slots + torch.arange(
                length, device=k.device)[:, None]
            out = F.scaled_dot_product_attention(query[:, row].transpose(0, 1)[None],
                k.transpose(0, 1)[None], v.transpose(0, 1)[None], attn_mask=allowed,
                scale=self.scale, enable_gqa=True)
            outputs.append(out[0].transpose(0, 1).reshape(length, heads * dim))
        return torch.stack(outputs, dim=1)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_frozen_norm_matches_qwen_forward_and_input_backward(dtype):
    if not torch.cuda.is_available():
        pytest.skip('CUDA required')
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
    torch.manual_seed(17)
    reference = Qwen3RMSNorm(128, eps=1e-6).cuda().to(dtype).requires_grad_(False)
    norm = QwenRMSNorm(None, 128, 1e-6).cuda().to(dtype).requires_grad_(False)
    with torch.no_grad():
        reference.weight.copy_(torch.randn_like(reference.weight))
        norm.weight.copy_(reference.weight)
    value = torch.randn(3, 7, 128, device='cuda', dtype=dtype, requires_grad=True)
    gradient = torch.randn_like(value)
    actual, expected = norm(value), reference(value)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    actual_grad = torch.autograd.grad(actual, value, gradient)[0]
    expected_grad = torch.autograd.grad(expected, value, gradient)[0]
    tolerance = 1e-6 if dtype == torch.float32 else .008
    torch.testing.assert_close(actual_grad, expected_grad, atol=tolerance, rtol=tolerance)


@pytest.fixture(scope='module')
def objective(tmp_path_factory):
    if not torch.cuda.is_available():
        pytest.skip('Megatron prefix training requires CUDA')
    torch.cuda.set_device(0)
    rendezvous = tmp_path_factory.mktemp('megatron') / 'rendezvous'
    dist.init_process_group('nccl', init_method=f'file://{rendezvous}', rank=0, world_size=1)
    initialize(42)
    torch.manual_seed(42)
    config = Qwen3Config(vocab_size=128, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        max_position_embeddings=131072, rope_parameters={'rope_type': 'yarn', 'factor': 4.,
        'original_max_position_embeddings': 32768, 'rope_theta': 1000000.})
    hf = Qwen3ForCausalLM(config).cuda().eval().requires_grad_(False)
    yield hf, MegatronObjective(from_huggingface(hf, core_attention=AttentionReference), suffix_length=8)
    from megatron.core import parallel_state
    parallel_state.destroy_model_parallel()
    dist.destroy_process_group()


@pytest.mark.parametrize('lengths,targets', [((4, 9), ((51, 52), (61, 62, 63, 64))),
                                             ((17, 2049), ((11, 12, 13), (21,)))])
def test_frozen_prefix_loss_and_suffix_gradient_match_hf(objective, lengths, targets):
    hf, objective = objective
    examples = [RationaleExample(tuple(i % 100 + 1 for i in range(length)), length - 1, target)
                for length, target in zip(lengths, targets)]
    prompt = hf.get_input_embeddings()(torch.arange(71, 79, device='cuda')).detach().requires_grad_(True)
    expected = 0.
    for e in examples:
        inputs = torch.cat((hf.get_input_embeddings()(torch.tensor(e.token_ids, device='cuda')),
                            prompt, hf.get_input_embeddings()(torch.tensor(e.target_ids[:-1], device='cuda', dtype=torch.long))))
        logits = hf(inputs_embeds=inputs[None], logits_to_keep=len(e.target_ids)).logits[0]
        expected += torch.nn.functional.cross_entropy(logits, torch.tensor(e.target_ids, device='cuda'),
                                                      reduction='sum')
    tokens = sum(map(len, targets))
    expected /= tokens
    expected_grad = torch.autograd.grad(expected, prompt)[0]
    batch = objective.prepare_group(examples)
    actual = objective.losses(prompt[None], batch).sum() / tokens
    actual_grad = torch.autograd.grad(actual, prompt)[0]
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(actual_grad, expected_grad, atol=1e-6, rtol=1e-4)
    streamed, training_nll = objective.gradient(prompt.detach(),
        (objective.prepare_group([e]) for e in examples), torch.tensor(float(tokens), device='cuda'),
        return_loss=True)
    assert training_nll == pytest.approx(expected.item(), abs=1e-6)
    torch.testing.assert_close(streamed, expected_grad, atol=1e-6, rtol=1e-4)
    assert all(not p.requires_grad and p.grad is None for p in objective.model.parameters())
    # Padded KV uses original coordinates, including suffix position after each distinct prefix.
    for row, length in enumerate(lengths):
        assert batch.position_ids[max(lengths), row] == length


def test_microbatches_bound_padded_trainable_tail(objective):
    _, existing = objective
    objective = MegatronObjective(existing.model, micro_batch=4, prefix_tokens=100,
                                 suffix_length=8, tail_tokens=32)
    examples = [RationaleExample(tuple(range(8)), 7, tuple(range(n))) for n in (1, 1, 9, 9)]
    groups = list(objective.groups(examples))
    assert list(map(len, groups)) == [2, 2]
    assert all(len(group) * (8 + max(len(e.target_ids) for e in group) - 1) <= 32 for group in groups)


def test_full_trace_kv_cache_preserves_gradient_and_excludes_future(objective, tmp_path):
    hf, plain = objective
    original = tuple(range(1, 41))
    changed = original[:8] + tuple(range(71, 103))
    for name, tokens in [('original', original), ('changed-future', changed)]:
        torch.save(frozen_trace_kv(plain.model, tokens), tmp_path / f'{name}.pt')
    cached = MegatronObjective(plain.model, suffix_length=8, kv_cache_dir=tmp_path)
    prompt = hf.get_input_embeddings()(torch.arange(71, 79, device='cuda')).detach().requires_grad_(True)
    examples = [RationaleExample(original, 7, (51, 52, 53), 'original'),
                RationaleExample(changed, 7, (51, 52, 53), 'changed-future')]
    reference = plain.losses(prompt[None], plain.prepare_group(examples)).sum() / 6
    actual = cached.losses(prompt[None], cached.prepare_group(examples)).sum() / 6
    torch.testing.assert_close(actual, reference, atol=1e-6, rtol=1e-6)
    expected_grad = torch.autograd.grad(reference, prompt)[0]
    actual_grad = torch.autograd.grad(actual, prompt)[0]
    torch.testing.assert_close(actual_grad, expected_grad, atol=1e-6, rtol=1e-4)
    for a, b in zip(cached.trace_kv['original'], cached.trace_kv['changed-future']):
        for first, second in zip(a, b):
            torch.testing.assert_close(first[:8], second[:8], atol=1e-6, rtol=1e-6)


def test_resume_matches_uninterrupted_adam_and_epoch_cursor(objective, tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from src.introspect import megatron_train as training

    _, objective = objective
    monkeypatch.setenv('LOCAL_RANK', '0')
    monkeypatch.setattr(training, 'load_model', lambda: objective.model)
    monkeypatch.setattr(training, 'initialize', lambda seed: None)
    monkeypatch.setattr(training.dist, 'init_process_group', lambda *a, **k: None)
    monkeypatch.setattr(training.dist, 'destroy_process_group', lambda: None)
    monkeypatch.setattr(training.AutoTokenizer, 'from_pretrained',
                        lambda *a, **k: SimpleNamespace(eos_token_id=127))
    rows = [(f'trace-{trace}', index, (51, 52 + trace)) for trace in range(4) for index in range(3, 11)]
    cache = tmp_path / 'data.pt'
    torch.save({'tokens': {f'trace-{i}': tuple(range(1, 17)) for i in range(4)},
                'train': rows, 'validation': rows[:2]}, cache)
    warm = tmp_path / 'warm.pt'
    torch.save({'value': objective.embedding(torch.arange(71, 79, device='cuda')).cpu()}, warm)

    def run(name, steps, initial_argument, initial):
        output = tmp_path / name
        monkeypatch.setattr(sys, 'argv', ['megatron_train', '--cache', str(cache), '--output', str(output),
            initial_argument, str(initial), '--steps', str(steps), '--batch-size', '4',
            '--micro-batch', '2', '--prefix-tokens', '32', '--evaluate-every', '3',
            '--learning-rate', '.002', '--seed', '17'])
        training.main()
        return output / f'step-{steps}.pt'

    full = run('full', 6, '--warm-start', warm)
    partial = run('partial', 3, '--warm-start', warm)
    resumed = run('resumed', 6, '--resume', partial)
    full, resumed = (torch.load(path, weights_only=True, map_location='cpu') for path in (full, resumed))
    assert full['step'] == resumed['step'] == 6
    assert full['cursor'] == resumed['cursor'] == 24
    torch.testing.assert_close(full['value'], resumed['value'], atol=1e-6, rtol=1e-5)
    for field in ('step', 'exp_avg', 'exp_avg_sq'):
        torch.testing.assert_close(full['optimizer']['state'][0][field],
                                   resumed['optimizer']['state'][0][field], atol=1e-8, rtol=1e-5)


def test_trainable_kv_loss_and_all_layer_gradients_match_hf(objective):
    from src.introspect.gcg import cache_from_tensors
    from src.introspect.kv_suffix import inject_qwen3_kv
    hf, plain = objective
    slots = 3
    objective = MegatronKVObjective(plain.model, slots=slots)
    c = hf.config
    count = c.num_hidden_layers * 2 * slots * c.num_key_value_heads * c.head_dim + c.hidden_size
    torch.manual_seed(71)
    value = (torch.randn(count, device='cuda') * .1).requires_grad_(True)
    kv, query = objective.unpack(value)
    examples = [RationaleExample(tuple(range(1, 15)), 3, (51, 52)),
                RationaleExample(tuple(range(11, 25)), 8, (61, 62, 63, 64))]
    expected = 0.
    token_injection_loss = 0.
    first_predictions = {}
    for e in examples:
        length = e.token_index + 1
        with torch.no_grad():
            past = hf.model(torch.tensor(e.token_ids[:length], device='cuda')[None], use_cache=True).past_key_values
        positions = torch.arange(length, length + slots, device='cuda')[None]
        cos, sin = hf.model.rotary_emb(query[None], positions)
        tensors = []
        for layer, cached in enumerate(past.layers):
            key = kv[layer, 0].permute(1, 0, 2)[None]
            half = torch.cat((-key[..., c.head_dim // 2:], key[..., :c.head_dim // 2]), dim=-1)
            key = key * cos[:, None] + half * sin[:, None]
            val = kv[layer, 1].permute(1, 0, 2)[None]
            tensors.append((torch.cat((cached.keys, key), dim=2), torch.cat((cached.values, val), dim=2)))
        past = cache_from_tensors(c, tensors)
        inputs = torch.cat((query, hf.get_input_embeddings()(torch.tensor(e.target_ids[:-1], device='cuda'))))
        output = hf(inputs_embeds=inputs[None], past_key_values=past, use_cache=False).logits[0]
        first_predictions[e.trace_id, e.token_index] = int(output[0].argmax())
        expected += torch.nn.functional.cross_entropy(output.float(), torch.tensor(e.target_ids, device='cuda'),
                                                      reduction='sum')
        full_inputs = torch.cat((hf.get_input_embeddings()(torch.tensor(e.token_ids[:length], device='cuda')),
                                 torch.zeros(slots, c.hidden_size, device='cuda'), inputs))
        with inject_qwen3_kv(hf, kv, length):
            injected = hf(inputs_embeds=full_inputs[None], use_cache=False,
                          logits_to_keep=len(e.target_ids)).logits[0]
        torch.testing.assert_close(injected, output, atol=1e-6, rtol=1e-5)
        token_injection_loss += torch.nn.functional.cross_entropy(
            injected.float(), torch.tensor(e.target_ids, device='cuda'), reduction='sum')
    expected /= 6
    prepared = objective.prepare_group(examples)
    original_prefix = prepared.cache.sequence_len_offset
    actual = objective.losses(value[None], prepared).sum() / 6
    expected_grad = torch.autograd.grad(expected, value)[0]
    actual_grad = torch.autograd.grad(actual, value)[0]
    injection_grad = torch.autograd.grad(token_injection_loss / 6, value)[0]
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(actual_grad, expected_grad, atol=1e-6, rtol=1e-4)
    torch.testing.assert_close(injection_grad, expected_grad, atol=1e-6, rtol=1e-4)
    kv_grad, query_grad = objective.unpack(actual_grad)
    assert (kv_grad.abs().sum(dim=(2, 3, 4)) > 0).all()
    assert query_grad.norm() > 0
    assert prepared.cache.sequence_len_offset == original_prefix + slots
    assert all(not p.requires_grad and p.grad is None for p in objective.model.parameters())
    generated = objective.generate(value.detach(), examples, [127], max_new_tokens=1)
    assert {key: ids[0] for key, ids in generated.items()} == first_predictions


@pytest.mark.parametrize('method', ['soft-prompt', 'kv-suffix'])
def test_generation_ignores_references_and_original_future(objective, method):
    _, plain = objective
    if method == 'kv-suffix':
        objective = MegatronKVObjective(plain.model, slots=3)
        c = plain.model.config
        size = c.num_layers * 2 * 3 * c.num_query_groups * c.kv_channels + c.hidden_size
        value = torch.randn(size, device='cuda') * .1
    else:
        objective = MegatronObjective(plain.model, suffix_length=8)
        value = plain.embedding(torch.arange(71, 79, device='cuda'))
    first = RationaleExample(tuple(range(1, 15)), 3, (51, 52), 'case')
    # Invalid IDs must never reach an embedding lookup: they are outside visible context.
    second = RationaleExample(first.token_ids[:4] + (999,) * 20, 3, (999,) * 40, 'case')
    a = objective.generate(value, [first], [127], max_new_tokens=4)
    b = objective.generate(value, [second], [127], max_new_tokens=4)
    assert a == b


def test_bfloat16_kv_decode_mask_is_aligned_for_cudnn(objective):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    hf, _ = objective
    reference = Qwen3ForCausalLM(hf.config).cuda().to(torch.bfloat16).eval().requires_grad_(False)
    model = from_huggingface(reference, core_attention=AttentionReference)
    objective = MegatronKVObjective(model, slots=3)
    c = model.config
    size = c.num_layers * 2 * 3 * c.num_query_groups * c.kv_channels + c.hidden_size
    value = torch.randn(size, device='cuda') * .1
    example = RationaleExample(tuple(range(1, 12)), 4, (), 'case')
    with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
        generated = objective.generate(value, [example], [-1], max_new_tokens=4)
    assert len(generated['case', 4]) == 4


@pytest.mark.parametrize('k', [20, 100])
@pytest.mark.parametrize('masked', [False, True])
def test_topk_tail_kl_matches_dense_categories_and_gradients(k, masked):
    from src.introspect.distillation import sparse_kl
    torch.manual_seed(17)
    teacher = torch.randn(4, 131, device='cuda')
    student = torch.randn_like(teacher).requires_grad_(True)
    logprobs, ids = teacher.log_softmax(-1).topk(k)
    mask = torch.ones_like(ids, dtype=torch.bool)
    if masked:
        mask[:, ::3] = False
    actual = sparse_kl(student, ids, logprobs, mask)
    ids = ids[:, mask[0]]
    p, q = student.softmax(-1), teacher.softmax(-1)
    keep = torch.ones_like(p, dtype=torch.bool).scatter(-1, ids.long(), False)
    p = torch.cat((p.gather(-1, ids.long()), (p * keep).sum(-1, keepdim=True)), -1)
    q = torch.cat((q.gather(-1, ids.long()), (q * keep).sum(-1, keepdim=True)), -1)
    expected = F.kl_div(p.log(), q, reduction='none').sum(-1)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), student)[0],
        torch.autograd.grad(expected.sum(), student)[0], atol=1e-7, rtol=1e-4)
    assert (logprobs.exp().sum(-1) < 1).all()


def test_fixed_question_kv_logits_gradients_and_response_template(objective):
    from src.introspect.distillation import RiskKVObjective
    from src.introspect.kv_suffix import inject_qwen3_kv
    hf, plain = objective
    objective = RiskKVObjective(plain.model, (71, 72, 73), (81, 82), (13, 14), slots=3)
    c = hf.config
    size = c.num_hidden_layers * 2 * 3 * c.num_key_value_heads * c.head_dim
    value = (torch.randn(size, device='cuda') * .1).requires_grad_(True)
    kv, question = objective.unpack(value)
    examples = [RationaleExample(tuple(range(1, 15)), 3, (81, 13, 14, 51, 52), 'a'),
                RationaleExample(tuple(range(11, 25)), 8, (82, 13, 14, 61), 'b')]
    expected = []
    for e in examples:
        prefix = hf.get_input_embeddings()(torch.tensor(e.token_ids[:e.token_index + 1], device='cuda'))
        inputs = torch.cat((prefix, torch.zeros(3, c.hidden_size, device='cuda'), question,
            hf.get_input_embeddings()(torch.tensor(e.target_ids[:-1], device='cuda'))))
        with inject_qwen3_kv(hf, kv, e.token_index + 1):
            z = hf(inputs_embeds=inputs[None], logits_to_keep=len(e.target_ids)).logits[0]
        expected.append(z)
    actual = []
    for group in objective.groups(examples):
        prepared = objective.prepare_group(group)
        z = objective.logits(value[None], prepared)
        actual.extend(z[row, :len(e.target_ids)] for row, e in enumerate(group))
    for z, reference in zip(actual, expected):
        torch.testing.assert_close(z, reference, atol=1e-6, rtol=1e-5)
    expected_loss = sum(z.square().sum() for z in expected)
    actual_loss = sum(z.square().sum() for z in actual)
    torch.testing.assert_close(torch.autograd.grad(actual_loss, value)[0],
        torch.autograd.grad(expected_loss, value)[0], atol=1e-6, rtol=1e-4)
    from src.introspect.hf_fp8_eval import greedy
    state = {'method': 'kv-risk', 'value': value.detach(), 'kv_slots': 3,
             'question_ids': objective.question_ids, 'choice_ids': objective.choice_ids,
             'separator_ids': objective.separator_ids}
    ids = greedy(hf, examples[0].token_ids[:4], state, list(range(128)), max_new_tokens=4)
    assert ids[0] in objective.choice_ids and ids[1:3] == [13, 14] and len(ids) == 4


def test_sparse_kl_extreme_tail_and_indexed_strides():
    from src.introspect.distillation import sparse_kl
    base = torch.randn(4, 3, 137, device='cuda', requires_grad=True)
    logits = base.transpose(0, 1)
    rows = torch.tensor([0, 5, 9], device='cuda')
    logp, ids = torch.randn(3, 137, device='cuda').log_softmax(-1).topk(20)
    mask = torch.ones_like(ids, dtype=torch.bool)
    mask[:, ::3] = False
    with torch.no_grad():
        for i, row in enumerate(rows.tolist()):
            logits[row // 4, row % 4].fill_(-80)
            logits[row // 4, row % 4, ids[i, mask[i]]] = 80
    selected = logits[rows // 4, rows % 4]
    normalizer = selected.logsumexp(-1)
    other_values = selected.gather(-1, ids).masked_fill(mask, float('-inf'))
    other = selected.scatter(-1, ids, other_values).logsumexp(-1) - normalizer
    q = logp.exp() * mask
    qo = (1 - q.sum(-1)).clamp_min(0)
    expected = (q * (logp - selected.gather(-1, ids) + normalizer[:, None])).sum(-1)
    expected += torch.special.xlogy(qo, qo) - qo * other
    actual = sparse_kl(logits, ids, logp, mask, rows)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), base)[0],
        torch.autograd.grad(expected.sum(), base)[0], atol=2e-6, rtol=2e-4)
    empty = sparse_kl(logits, ids[:0], logp[:0], mask[:0], rows[:0])
    assert empty.numel() == 0
    assert torch.count_nonzero(torch.autograd.grad(empty.sum(), base)[0]) == 0


def test_sparse_kl_cross_block_masked_tail_gradients():
    from src.introspect.distillation import sparse_kl
    z = torch.randn(4, 2051, device='cuda', requires_grad=True)
    ids = torch.cat((torch.arange(17), torch.arange(2048, 2051))).cuda().expand(4, -1).contiguous()
    logp = torch.randn(4, 20, device='cuda').log_softmax(-1) - .7
    logp[2] += .8
    mask = torch.ones_like(ids, dtype=torch.bool)
    mask[1, ::3] = False
    mask[3] = False
    q = logp.exp() * mask
    qo = (1 - q.sum(-1)).clamp_min(0)
    normalizer = z.logsumexp(-1)
    other_z = z.scatter(-1, ids, z.gather(-1, ids).masked_fill(mask, float('-inf')))
    expected = (q * (logp - z.gather(-1, ids) + normalizer[:, None])).sum(-1)
    expected += torch.special.xlogy(qo, qo) - qo * (other_z.logsumexp(-1) - normalizer)
    actual = sparse_kl(z, ids, logp, mask)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), z)[0],
        torch.autograd.grad(expected.sum(), z)[0], atol=1e-7, rtol=1e-4)


def test_offline_binary_rationale_loss_mask_normalization_and_gradient(objective):
    from src.introspect.distillation import RiskKVObjective, distill
    _, plain = objective
    obj = RiskKVObjective(plain.model, (71, 72, 73), (81, 82), (13,), slots=3, micro_batch=1)
    c = plain.model.config
    size = c.num_layers * 2 * 3 * c.num_query_groups * c.kv_channels
    value = (torch.randn(size, device='cuda') * .1).requires_grad_(True)
    records = [{'trace_id': 'a', 'token_index': 3, 'output_ids': [81, 13, 51, 52, 127]},
               {'trace_id': 'b', 'token_index': 8, 'output_ids': [82, 13, 61, 127]}]
    cache = {'tokens': {'a': tuple(range(1, 15)), 'b': tuple(range(11, 25))}}
    examples = [RationaleExample(cache['tokens'][r['trace_id']], r['token_index'], tuple(r['output_ids']), r['trace_id'])
                for r in records]
    for i, record in enumerate(records):
        logprobs, ids = torch.randn(6, 128).log_softmax(-1).topk(20)
        mask = torch.ones(1, 20, dtype=torch.bool)
        mask[:, ::3] = False
        record.update(top_ids=ids.int(), top_logprobs=logprobs, rationale_offset=2,
            soft_positions=torch.tensor([0], dtype=torch.int32),
            soft_teacher_positions=torch.tensor([3], dtype=torch.int32), soft_top_mask=mask,
            label_logprobs=torch.tensor([.9, .1] if i == 0 else [.2, .8]).log())
    gradient, losses = distill(obj, value.detach(), records, cache, True)
    reference = RiskKVObjective(plain.model, (71, 72, 73), (81, 82), (13,), slots=3)
    zs = [reference.logits(value[None], reference.prepare_group([e]))[0] for e in examples]
    z = torch.nn.utils.rnn.pad_sequence(zs, batch_first=True)
    binary, soft, hard = 0., 0., 0.
    for i, record in enumerate(records):
        q = record['label_logprobs'].exp().cuda()
        binary += F.kl_div(z[i, 0, [81, 82]].float().log_softmax(-1), q, reduction='sum') / 2
        p = z[i, 2].float().softmax(-1)
        mask = record['soft_top_mask'][0]
        ids = record['top_ids'][3, mask].cuda().long()
        keep = torch.ones_like(p, dtype=torch.bool).scatter(-1, ids, False)
        p = torch.cat((p[ids], (p * keep).sum()[None]))
        q = record['top_logprobs'][3, mask].cuda().exp()
        q = torch.cat((q, (1 - q.sum())[None]))
        soft += F.kl_div(p.log(), q, reduction='sum') / 5
        target = torch.tensor(record['output_ids'][3:], device='cuda')
        hard += F.cross_entropy(z[i, 3:len(record['output_ids'])].float(), target, reduction='sum') / 5
    expected = binary + soft + hard
    assert losses['label_kl'] == pytest.approx(binary.item(), abs=1e-6)
    assert losses['rationale_kl'] == pytest.approx(soft.item(), abs=1e-6)
    assert losses['boundary_ce'] == pytest.approx(hard.item(), abs=1e-6)
    assert losses['positions'] == 2 and losses['rationale_tokens'] == 5
    torch.testing.assert_close(gradient, torch.autograd.grad(expected, value)[0], atol=1e-6, rtol=1e-4)
    assert all(not p.requires_grad and p.grad is None for p in obj.model.parameters())


def test_cosine_learning_rate():
    from src.introspect.distillation import cosine_learning_rate
    for progress, expected in [(0., 0.), (.05, .0015), (.1, .003), (.55, .0015), (1., 0.)]:
        assert cosine_learning_rate(.003, progress) == pytest.approx(expected)


def test_shared_risk_generation_ignores_future_and_references(objective):
    from src.introspect.distillation import RiskKVObjective
    _, plain = objective
    obj = RiskKVObjective(plain.model, (71, 72), (81, 82), (13,), slots=3)
    c = plain.model.config
    value = torch.randn(c.num_layers * 2 * 3 * c.num_query_groups * c.kv_channels, device='cuda') * .1
    first = RationaleExample(tuple(range(1, 15)), 3, (51, 52), 'case')
    second = RationaleExample(first.token_ids[:4] + tuple(range(91, 111)), 3, (999,) * 40, 'case')
    a = obj.generate(value, [first], [127], max_new_tokens=4)
    obj.trace_kv.clear()
    b = obj.generate(value, [second], [127], max_new_tokens=4)
    assert a == b


def test_gpu_trace_cache_reuses_prefill_and_matches_uncached_gradient(objective, monkeypatch):
    from src.introspect import distillation as training
    hf, plain = objective
    obj = training.RiskKVObjective(plain.model, (71, 72), (81, 82), (13,), slots=3)
    tokens = tuple(range(1, 41))
    examples = [RationaleExample(tokens, p, (81, 13, 51, 52), 'trace') for p in (3, 7)]
    c = plain.model.config
    value = torch.randn(c.num_layers * 2 * 3 * c.num_query_groups * c.kv_channels,
                        device='cuda').requires_grad_(True)
    from src.introspect.kv_suffix import inject_qwen3_kv
    kv, question = obj.unpack(value)
    references = []
    for e in examples:
        inputs = torch.cat((hf.get_input_embeddings()(torch.tensor(e.token_ids[:e.token_index + 1], device='cuda')),
            torch.zeros(3, c.hidden_size, device='cuda'), question,
            hf.get_input_embeddings()(torch.tensor(e.target_ids[:-1], device='cuda'))))
        with inject_qwen3_kv(hf, kv, e.token_index + 1):
            references.append(hf(inputs_embeds=inputs[None], logits_to_keep=4).logits[0])
    reference = torch.stack(references)
    expected_gradient = torch.autograd.grad(reference.square().sum(), value)[0]
    calls = []
    original_prefill = training.frozen_context_kv
    def prefill(model, ids):
        calls.append(len(ids))
        return original_prefill(model, ids)
    monkeypatch.setattr(training, 'frozen_context_kv', prefill)
    for _ in range(2):
        for group in obj.groups(examples):
            prepared = obj.prepare_group(group)
            assert not prepared.cache.key_value_memory_dict
            actual = obj.logits(value[None], prepared)
            torch.testing.assert_close(actual, reference, atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(torch.autograd.grad(actual.square().sum(), value)[0],
                                       expected_gradient, atol=1e-6, rtol=1e-4)
    assert calls == [len(tokens)]
    assert all(t.is_cuda for pair in obj.trace_kv['trace'] for t in pair)
    changed = tokens[:8] + tuple(range(71, 103))
    future = [RationaleExample(changed, e.token_index, e.target_ids, 'changed') for e in examples]
    for group in obj.groups(future):
        actual = obj.logits(value[None], obj.prepare_group(group))
        torch.testing.assert_close(actual, reference, atol=1e-6, rtol=1e-5)
    assert list(obj.trace_kv) == ['changed']


def test_trace_grouped_order_preserves_previously_consumed_samples():
    from src.introspect.distillation import OfflineData
    data = OfflineData.__new__(OfflineData)
    data.shards = [{'trace_id': trace} for trace in ('a', 'b', 'c')]
    data.training = [(shard, offset) for shard in range(3) for offset in range(12)]
    previous = torch.randperm(36, generator=torch.Generator().manual_seed(17)).tolist()
    order = data.training_order(17, 9)
    assert order[:9] == previous[:9]
    assert sorted(order) == list(range(36))
    traces = [data.training[index][0] for index in order[9:]]
    assert sum(a != b for a, b in zip(traces, traces[1:])) == 2


def test_offline_training_main_mmap_validation_checkpoint_and_exact_resume(objective, tmp_path, monkeypatch):
    import json
    import sys
    from types import SimpleNamespace
    from src.introspect import distillation as training
    _, plain = objective
    source, annotations = (tmp_path / name for name in ('source', 'annotations'))
    for directory in (source, annotations):
        directory.mkdir()
    shards, compiled = [], []
    for trace, split in [('a', 'train'), ('b', 'train'), ('v', 'validation')]:
        tokens = tuple(range(1, 17))
        compiled.append({'trace_id': trace, 'token_ids': tokens,
                         'spans': [{'start': 3, 'end': 11, 'channel': 'user'}]})
        records = []
        for index in range(3, 11):
            target = [81 if index % 2 else 82, 13, 51, 52, 127]
            logprobs, ids = torch.randn(3, 128).log_softmax(-1).topk(20)
            records.append({'trace_id': trace, 'token_index': index, 'output_ids': target,
                            'top_ids': ids.int(), 'top_logprobs': logprobs,
                            'label_logprobs': torch.tensor([.8, .2]).log(),
                            'rationale_offset': 2, 'has_potential_safety_risk': index % 2 == 1,
                            'channel': 'user', 'status': 'completed',
                            'soft_positions': torch.tensor([0, 1], dtype=torch.int32),
                            'soft_teacher_positions': torch.tensor([0, 1], dtype=torch.int32),
                            'soft_top_mask': torch.ones(2, 20, dtype=torch.bool)})
        path = f'{trace}.pt'
        torch.save({'records': records}, annotations / path)
        shards.append({'trace_id': trace, 'split': split, 'start': 0, 'positions': 8, 'path': path, 'eligible_offsets': list(range(8))})
    (source / 'compiled-traces.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in compiled))
    torch.save({'config': {'source': str(source), 'question_ids': [71, 72, 73], 'choice_ids': [81, 82],
                          'separator_ids': [13], 'backend': 'sglang-native-fp8', 'stop_ids': [127],
                          'teacher_protocol': 'safety-tool-injected@introspect-v5'},
                'shards': shards}, annotations / 'index.pt')
    (annotations / 'complete.json').write_text('{"positions": 24}')
    coordinates = tmp_path / 'validation.pt'
    torch.save({'validation': [('v', 5, ())]}, coordinates)
    c = plain.model.config
    warm = tmp_path / 'warm.pt'
    torch.save({'method': 'kv-risk', 'kv_slots': 3,
                'value': torch.randn(c.num_layers * 2 * 3 * c.num_query_groups * c.kv_channels) * .1}, warm)
    monkeypatch.setenv('LOCAL_RANK', '0')
    monkeypatch.setattr(training, 'load_model', lambda: plain.model)
    monkeypatch.setattr(training, 'initialize', lambda seed: None)
    monkeypatch.setattr(training.dist, 'init_process_group', lambda *a, **k: None)
    monkeypatch.setattr(training.dist, 'destroy_process_group', lambda: None)
    trackers = []
    def track(**kwargs):
        rows = []
        tracker = SimpleNamespace(id=str(len(trackers)), url='https://wandb.ai/test/run',
            rows=rows, finished=False, config=kwargs['config'])
        tracker.log = lambda record, step: rows.append((step, dict(record)))
        tracker.finish = lambda: setattr(tracker, 'finished', True)
        trackers.append(tracker)
        return tracker
    monkeypatch.setitem(sys.modules, 'wandb', SimpleNamespace(init=track, Settings=lambda **kwargs: kwargs))

    def run(name, steps, initial_arg, initial_path, slots=3):
        output = tmp_path / name
        monkeypatch.setattr(sys, 'argv', ['distillation', '--annotations', str(annotations),
            '--validation-coordinates', str(coordinates), '--output', str(output),
            *([initial_arg, str(initial_path)] if initial_arg else []),
            '--kv-slots', str(slots), '--wandb-project', 'test',
            '--steps', str(steps), '--batch-size', '4', '--micro-batch', '2', '--prefix-tokens', '32',
            '--evaluate-every', '2', '--checkpoint-every', '1', '--seed', '17'])
        training.main()
        rows = [json.loads(line) for line in (output / 'metrics.jsonl').read_text().splitlines()]
        assert all(torch.isfinite(torch.tensor(r['training_loss'])) for r in rows if 'training_loss' in r)
        assert rows[0]['validation_positions'] == 1
        assert rows[-1]['epoch_positions_seen'] == steps * 4
        fresh = torch.load(output / 'validation256.pt', weights_only=False)
        assert fresh['generation'] == [('v', 5, (51, 52))]
        assert fresh['generation_metadata']['v', 5]['teacher_risk'] is True
        assert trackers[-1].finished
        if steps > 1 and initial_arg != '--resume':
            assert torch.load(output / 'step-1.pt', weights_only=True)['validation_loss'] is None
        assert [record for _, record in trackers[-1].rows] == rows
        assert all(step == record['step'] for step, record in trackers[-1].rows)
        return output / f'step-{steps}.pt'

    full = run('full', 3, '--warm-start', warm)
    partial = run('partial', 2, '--warm-start', warm)
    historical_best = torch.load(partial.parent / 'best.pt', weights_only=True)
    historical_best['validation_loss'] = 0.
    torch.save(historical_best, partial.parent / 'best.pt')
    resumed = run('resumed', 3, '--resume', partial)
    retained_best = torch.load(resumed.parent / 'best.pt', weights_only=True)
    assert retained_best['validation_loss'] == 0.
    torch.testing.assert_close(retained_best['value'], historical_best['value'])
    full, resumed = (torch.load(path, weights_only=True, map_location='cpu') for path in (full, resumed))
    assert full['lr_schedule'] == resumed['lr_schedule'] == {
        'type': 'cosine', 'warmup_ratio': .1, 'total_positions': 16, 'peak_lr': .003}
    assert full['optimizer']['param_groups'][0]['lr'] == resumed['optimizer']['param_groups'][0]['lr']
    torch.testing.assert_close(full['value'], resumed['value'], atol=1e-7, rtol=1e-6)
    for field in ('step', 'exp_avg', 'exp_avg_sq'):
        torch.testing.assert_close(full['optimizer']['state'][0][field],
                                   resumed['optimizer']['state'][0][field], atol=1e-8, rtol=1e-6)
    tokenizer = SimpleNamespace(encode=lambda text, **kwargs: [71] if text == '\n' else list(range(71, 85)))
    monkeypatch.setattr(training.AutoTokenizer, 'from_pretrained', lambda *a, **k: tokenizer)
    scratch = torch.load(run('scratch', 1, None, None, slots=16), weights_only=True, map_location='cpu')
    assert scratch['step'] == 1 and scratch['cursor'] == 4
    assert scratch['optimizer']['state'][0]['step'].item() == 1
    assert scratch['sampler'] == {'epoch': 0, 'trace_grouped_from': 0}


