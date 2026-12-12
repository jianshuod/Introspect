"""Shared-prefix attention against independent FP32 full attention."""
import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from src.introspect.shared_attention import SharedAttention


@pytest.mark.parametrize('query_length,prefix_length,slots', [(1, 97, 32), (11, 257, 3), (129, 263, 32), (5, 6, 128)])
def test_shared_prefix_gradients_and_isolation(query_length, prefix_length, slots):
    torch.manual_seed(17)
    b, h, hk, d = 2, 32, 8, 128
    q = torch.randn(b, query_length, h, d, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    kt = torch.randn(b, slots + query_length, hk, d, device='cuda', dtype=torch.bfloat16, requires_grad=True)
    vt = torch.randn_like(kt, requires_grad=True)
    kp = torch.randn(prefix_length, hk, d, device='cuda', dtype=torch.bfloat16)
    vp = torch.randn_like(kp)
    lengths = torch.tensor([1, prefix_length], device='cuda', dtype=torch.int32)
    actual = SharedAttention.apply(q, kt, vt, kp, vp, lengths, d ** -.5)
    rq, rk, rv = [x.detach().float().requires_grad_(True) for x in (q, kt, vt)]
    refs = []
    for row, n in enumerate([1, prefix_length]):
        k = torch.cat((kp[:n].float(), rk[row]))[None]
        v = torch.cat((vp[:n].float(), rv[row]))[None]
        allowed = torch.arange(n + slots + query_length, device='cuda')[None] <= n + slots + torch.arange(
            query_length, device='cuda')[:, None]
        with sdpa_kernel([SDPBackend.MATH]):
            refs.append(F.scaled_dot_product_attention(rq[row:row + 1].transpose(1, 2),
                k.transpose(1, 2), v.transpose(1, 2), attn_mask=allowed,
                enable_gqa=True).transpose(1, 2)[0])
    reference = torch.stack(refs)
    assert (actual.float() - reference).norm() / reference.norm() < .01
    upstream = torch.randn_like(actual)
    grads = torch.autograd.grad(actual, (q, kt, vt), upstream)
    expected = torch.autograd.grad(reference, (rq, rk, rv), upstream.float())
    for g, r in zip(grads, expected):
        assert F.cosine_similarity(g.float().flatten(), r.flatten(), dim=0) > .999
        assert (g.float() - r).norm() / r.norm() < .02
    with torch.no_grad():
        changed_k, changed_v = kp.clone(), vp.clone()
        changed_k[1:] = 100; changed_v[1:] = -100
        changed = SharedAttention.apply(q, kt, vt, changed_k, changed_v, lengths, d ** -.5)
        torch.testing.assert_close(changed[0], actual[0], atol=0, rtol=0)
        tk, tv = kt.clone(), vt.clone()
        tk[:, slots + 1:] = 100; tv[:, slots + 1:] = -100
        changed = SharedAttention.apply(q, tk, tv, kp, vp, lengths, d ** -.5)
        torch.testing.assert_close(changed[:, 0], actual[:, 0], atol=0, rtol=0)
