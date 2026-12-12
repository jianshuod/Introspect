"""Hopper GQA visibility and gradients against an independent FP32 attention."""
from types import SimpleNamespace
import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from src.introspect.megatron_prompt import PrefixAttention


@pytest.mark.parametrize('query_length,key_length', [(1, 39), (9, 25), (17, 513)])
def test_flash_prefix_attention_gradient_and_visibility(query_length, key_length):
    torch.manual_seed(17)
    q = torch.randn(query_length, 2, 32, 128, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(key_length, 2, 8, 128, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn_like(k, requires_grad=True)
    pad = torch.tensor([2, 6], device='cuda', dtype=torch.int32)
    core = PrefixAttention(SimpleNamespace(kv_channels=128))
    actual = core(q, k, v, pad)
    columns = torch.arange(key_length, device='cuda')
    allowed = columns[None, None, :] >= pad[:, None, None]
    allowed = allowed & (columns[None, None, :] <= key_length - query_length +
                        torch.arange(query_length, device='cuda')[None, :, None])
    rq, rk, rv = [x.detach().float().requires_grad_(True) for x in (q, k, v)]
    with sdpa_kernel([SDPBackend.MATH]):
        reference = F.scaled_dot_product_attention(rq.permute(1, 2, 0, 3),
            rk.permute(1, 2, 0, 3), rv.permute(1, 2, 0, 3),
            attn_mask=allowed[:, None], enable_gqa=True).permute(2, 0, 1, 3).reshape_as(actual)
    assert (actual.float() - reference).norm() / reference.norm() < .01
    upstream = torch.randn_like(actual)
    grads = torch.autograd.grad(actual, (q, k, v), upstream)
    expected = torch.autograd.grad(reference, (rq, rk, rv), upstream.float())
    for g, r in zip(grads, expected):
        assert F.cosine_similarity(g.float().flatten(), r.flatten(), dim=0) > .999
        assert (g.float() - r).norm() / r.norm() < .02
    with torch.no_grad():
        kp, vp = k.clone(), v.clone()
        for row, count in enumerate([2, 6]):
            kp[:count, row] = 100
            vp[:count, row] = -100
    torch.testing.assert_close(core(q, kp, vp, pad), actual, atol=0, rtol=0)
    with torch.no_grad():
        kp[key_length - query_length + 1:] = 100
        vp[key_length - query_length + 1:] = -100
    torch.testing.assert_close(core(q, kp, vp, pad)[0], actual[0], atol=0, rtol=0)
    with torch.no_grad():
        evaluated = core(q, k, v, pad)
        assert (evaluated.float() - reference).norm() / reference.norm() < .01
        torch.testing.assert_close(core(q, kp, vp, pad)[0], evaluated[0], atol=0, rtol=0)
