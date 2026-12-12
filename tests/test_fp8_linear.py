"""Native FP8 forward, frozen-weight input gradients, and Megatron KV integration."""
import pytest
import torch
import torch.nn.functional as F

from src.introspect.fp8_linear import FrozenFP8Linear, linear


def quantize(weight):
    n, k = weight.shape
    blocks = weight.float().reshape(n // 128, 128, k // 128, 128)
    scales = blocks.abs().amax((1, 3)).clamp_min(1e-10) / 448
    quantized = (blocks / scales[:, None, :, None]).reshape(n, k).to(torch.float8_e4m3fn)
    return quantized, scales


def test_native_fp8_forward_and_input_gradient():
    from sglang.srt.layers.quantization.fp8_utils import per_token_group_quant_fp8
    torch.manual_seed(17)
    weight = torch.randn(256, 384, device='cuda', dtype=torch.bfloat16) * .02
    q, scales = quantize(weight)
    layer = FrozenFP8Linear(q, scales)
    x = torch.randn(3, 7, 384, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    y, bias = layer(x)
    qx, scale_x = per_token_group_quant_fp8(x.detach().reshape(-1, 384), 128,
                                           column_major_scales=False)
    xq = (qx.float().reshape(-1, 3, 128) * scale_x[:, :, None]).reshape_as(x)
    dequantized = (q.float().reshape(2, 128, 3, 128) * scales[:, None, :, None]).reshape_as(weight)
    reference = F.linear(xq, dequantized).to(y.dtype)
    torch.testing.assert_close(y, reference, atol=.004, rtol=.02)
    gradient = torch.randn_like(y)
    actual = torch.autograd.grad(y, x, gradient)[0].float()
    expected = F.linear(gradient.float(), dequantized.t())
    assert F.cosine_similarity(actual.flatten(), expected.flatten(), dim=0) > .999
    assert (actual - expected).norm() / expected.norm() < .05
    assert bias is None and not list(layer.parameters())
    assert all(t.dtype == torch.float8_e4m3fn for t in (layer.weight, layer.weight_t))


@pytest.mark.parametrize('slots', [3, 128])
def test_native_fp8_megatron_mapping_and_kv_gradient(tmp_path, slots):
    import torch.distributed as dist
    from megatron.core import parallel_state
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from src.introspect.megatron_prompt import initialize, from_huggingface
    from src.introspect.distillation import RiskKVObjective
    from src.introspect.rationale_data import RationaleExample
    from src.introspect.kv_suffix import inject_qwen3_kv
    from torch.nn.attention import SDPBackend, sdpa_kernel

    class DenseSTE(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, weight, scale):
            n, k = weight.shape
            dense = (weight.float().reshape(n // 128, 128, k // 128, 128)
                     * scale[:, None, :, None]).reshape(n, k)
            ctx.save_for_backward(dense)
            return linear(x, weight, scale)

        @staticmethod
        def backward(ctx, gradient):
            dense, = ctx.saved_tensors
            return F.linear(gradient.float(), dense.t()).to(gradient.dtype), None, None

    class HFLinear(FrozenFP8Linear):
        def forward(self, x):
            return DenseSTE.apply(x, self.weight, self.weight_scale_inv)

    dist.init_process_group('nccl', init_method=f'file://{tmp_path}/rendezvous', rank=0, world_size=1)
    initialize(17)
    torch.manual_seed(17)
    config = Qwen3Config(vocab_size=256, hidden_size=512, intermediate_size=512,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=128,
        max_position_embeddings=1024, rope_parameters={'rope_type': 'yarn', 'factor': 4.,
        'original_max_position_embeddings': 256, 'rope_theta': 1000000.})
    hf = Qwen3ForCausalLM(config).cuda().bfloat16().eval().requires_grad_(False)
    # Model-wide casting rounds RoPE frequencies; recreate the FP32 positional oracle.
    hf.model.rotary_emb = type(hf.model.rotary_emb)(config, device='cuda')
    for layer in hf.model.layers:
        for module, names in [(layer.self_attn, ('q', 'k', 'v', 'o')),
                              (layer.mlp, ('gate', 'up', 'down'))]:
            for name in names:
                key = name + '_proj'
                q, scales = quantize(getattr(module, key).weight)
                setattr(module, key, HFLinear(q, scales))
    model = from_huggingface(hf)
    assert sum(isinstance(m, FrozenFP8Linear) for m in model.modules()) == 8
    obj = RiskKVObjective(model, (71, 72), (81, 82), (13,), slots=slots)
    value = (torch.randn(2 * 2 * slots * 2 * 128, device='cuda') * .02).requires_grad_(True)
    example = RationaleExample(tuple(range(1, 13)), 5, (81, 13, 51, 52), 'trace')
    kv, question = obj.unpack(value)
    embeds = hf.get_input_embeddings()
    inputs = torch.cat((embeds(torch.tensor(example.token_ids[:6], device='cuda')),
        torch.zeros(slots, 512, device='cuda', dtype=torch.bfloat16), question,
        embeds(torch.tensor(example.target_ids[:-1], device='cuda'))))
    backends = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
    with sdpa_kernel(backends), inject_qwen3_kv(hf, kv, 6):
        reference = hf(inputs_embeds=inputs[None], logits_to_keep=4).logits
    with sdpa_kernel(backends):
        for group in obj.groups([example]):
            actual = obj.logits(value[None], obj.prepare_group(group))
    assert F.cosine_similarity(actual.float().flatten(), reference.float().flatten(), dim=0) > .995
    assert (actual.float() - reference.float()).norm() / reference.float().norm() < .05
    gradient = torch.autograd.grad(actual.float().square().mean(), value)[0]
    expected = torch.autograd.grad(reference.float().square().mean(), value)[0]
    assert torch.isfinite(gradient).all() and gradient.norm() > 0
    for g, r in zip(gradient.reshape(2, -1), expected.reshape(2, -1)):
        assert F.cosine_similarity(g, r, dim=0) > .995
        assert (g - r).norm() / r.norm() < .1
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    parallel_state.destroy_model_parallel()
    dist.destroy_process_group()


@pytest.mark.parametrize('inputs,outputs',[(128,24576),(24576,128)])
def test_large_prefill_offsets_do_not_overflow_int32(inputs,outputs):
    # Cross 2^31 elements in the activation or output with a small contraction.
    value=torch.ones((90000,inputs),device='cuda',dtype=torch.bfloat16)
    weight=torch.ones((outputs,inputs),device='cuda',dtype=torch.float8_e4m3fn)
    scale=torch.ones((outputs//128,inputs//128),device='cuda',dtype=torch.float32)
    result=linear(value,weight,scale)
    torch.cuda.synchronize()
    actual=result[[0,87380,87381,87382,89999]][:,[0,outputs-1]]
    torch.testing.assert_close(actual,torch.full_like(actual,inputs),atol=0,rtol=0)
