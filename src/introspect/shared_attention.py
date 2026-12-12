"""Shared immutable prefix attention; exact global softmax and prefix dQ only."""
from flash_attn.cute.interface import _flash_attn_bwd
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T', 'P', 'S'])
def shared_forward(Q, KP, VP, KT, VT, Lengths, OUT, LSE, T, P, S,
                   HQ: tl.constexpr, HK: tl.constexpr, D: tl.constexpr,
                   SCALE: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    block, batch, head = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    rows = block * BM + tl.arange(0, BM)
    dims = tl.arange(0, D)
    q_offsets = ((batch * T + rows[:, None]) * HQ + head) * D + dims[None, :]
    q = tl.load(Q + q_offsets, rows[:, None] < T, 0)
    length = tl.load(Lengths + batch)
    left = P - length
    slots = S - T
    kv_head = head // (HQ // HK)
    maximum = tl.full((BM,), float('-inf'), tl.float32)
    denominator = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, D), tl.float32)
    end = tl.cdiv(P + slots + tl.minimum((block + 1) * BM, T), BN)
    for block_k in range(left // BN, end):
        cols = block_k * BN + tl.arange(0, BN)
        prefix_mask = (cols >= left) & (cols < P)
        tail_mask = (cols >= P) & (cols < P + S)
        prefix_offsets = ((cols[None, :] - left) * HK + kv_head) * D + dims[:, None]
        tail_offsets = ((batch * S + cols[None, :] - P) * HK + kv_head) * D + dims[:, None]
        k = tl.load(KP + prefix_offsets, prefix_mask[None, :], 0) + tl.load(KT + tail_offsets, tail_mask[None, :], 0)
        v = tl.load(VP + prefix_offsets, prefix_mask[None, :], 0) + tl.load(VT + tail_offsets, tail_mask[None, :], 0)
        visible = ((rows[:, None] < T) & (cols[None, :] >= left) &
                   (cols[None, :] <= P + slots + rows[:, None]) & (cols[None, :] < P + S))
        scores = tl.where(visible, tl.dot(q, k) * SCALE, float('-inf'))
        new_max = tl.maximum(maximum, tl.max(scores, 1))
        safe_max = tl.where(new_max == float('-inf'), 0, new_max)
        alpha = tl.exp(maximum - safe_max)
        probabilities = tl.exp(tl.where(visible, scores - safe_max[:, None], float('-inf')))
        denominator = denominator * alpha + tl.sum(probabilities, 1)
        acc = acc * alpha[:, None]
        acc = tl.dot(probabilities.to(q.dtype), tl.trans(v), acc)
        maximum = new_max
    tl.store(OUT + q_offsets, acc / denominator[:, None], rows[:, None] < T)
    tl.store(LSE + (batch * HQ + head) * T + rows,
             maximum + tl.log(denominator), rows < T)


@triton.jit(do_not_specialize=['T'])
def prefix_dq(Q, K, V, DO, OUT, LSE, Lengths, DQ, T,
              HQ: tl.constexpr, HK: tl.constexpr, D: tl.constexpr,
              SCALE: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    block, batch, head = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    rows = block * BM + tl.arange(0, BM)
    dims = tl.arange(0, D)
    offsets = ((batch * T + rows[:, None]) * HQ + head) * D + dims[None, :]
    q = tl.load(Q + offsets, rows[:, None] < T, 0)
    do = tl.load(DO + offsets, rows[:, None] < T, 0)
    out = tl.load(OUT + offsets, rows[:, None] < T, 0)
    delta = tl.sum(do.to(tl.float32) * out.to(tl.float32), 1)
    lse = tl.load(LSE + (batch * HQ + head) * T + rows, rows < T, 0)
    length = tl.load(Lengths + batch)
    kv_head = head // (HQ // HK)
    dq = tl.zeros((BM, D), tl.float32)
    for block_k in range(tl.cdiv(length, BN)):
        cols = block_k * BN + tl.arange(0, BN)
        k_offsets = (cols[None, :] * HK + kv_head) * D + dims[:, None]
        k = tl.load(K + k_offsets, cols[None, :] < length, 0)
        v = tl.load(V + k_offsets, cols[None, :] < length, 0)
        scores = tl.dot(q, k) * SCALE
        p = tl.exp(tl.where((rows[:, None] < T) & (cols[None, :] < length),
                           scores - lse[:, None], float('-inf')))
        dp = tl.dot(do, v)
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(q.dtype), tl.trans(k))
    tl.store(DQ + offsets, dq * SCALE, rows[:, None] < T)


class SharedAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, kt, vt, kp, vp, lengths, scale):
        b, t, h, d = q.shape
        out = torch.empty_like(q)
        lse = torch.empty((b, h, t), device=q.device, dtype=torch.float32)
        shared_forward[(triton.cdiv(t, 64), b, h)](q, kp, vp, kt, vt, lengths,
            out, lse, t, kp.shape[0], kt.shape[1], h, kp.shape[1], d, scale, 64, 128, num_stages=1)
        ctx.save_for_backward(q, kt, vt, kp, vp, lengths, out, lse)
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, dout):
        q, kt, vt, kp, vp, lengths, out, lse = ctx.saved_tensors
        dout = dout.contiguous()
        # Global O/LSE make this the tail's contribution to the global softmax derivative.
        dq_tail, dk, dv = _flash_attn_bwd(q, kt, vt, out, dout, lse,
                                         softmax_scale=ctx.scale, causal=True)
        b, t, h, d = q.shape
        dq_prefix = torch.empty(q.shape, device=q.device, dtype=torch.float32)
        prefix_dq[(triton.cdiv(t, 64), b, h)](q, kp, vp, dout, out, lse, lengths, dq_prefix,
            t, h, kp.shape[1], d, ctx.scale, 64, 128)
        return (dq_prefix + dq_tail.float()).to(q.dtype), dk, dv, None, None, None, None


