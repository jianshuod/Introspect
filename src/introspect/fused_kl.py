"""Exact top-k/other KL without dense FP32 logits or masked-logit copies."""
import torch
import triton
import triton.language as tl


@triton.jit
def _partials(Z, Rows, Ids, Mask, All, Other, V: tl.constexpr, T: tl.constexpr,
              S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr,
              K: tl.constexpr, C: tl.constexpr, BLOCK: tl.constexpr):
    r, block = tl.program_id(0), tl.program_id(1)
    index = tl.load(Rows + r)
    base = (index // T) * S0 + (index % T) * S1
    cols = block * BLOCK + tl.arange(0, BLOCK)
    valid = cols < V
    z = tl.load(Z + base + cols * S2, valid, float('-inf')).to(tl.float32)
    keep = valid
    for k in range(K):
        token = tl.load(Ids + r * K + k)
        selected = tl.load(Mask + r * K + k)
        keep = keep & ~((cols == token) & selected)
    m = tl.max(z, 0)
    all_lse = m + tl.log(tl.sum(tl.exp(z - m), 0))
    other_z = tl.where(keep, z, float('-inf'))
    om = tl.max(other_z, 0)
    other_lse = om + tl.log(tl.sum(tl.exp(tl.where(keep, z - om, float('-inf'))), 0))
    tl.store(All + r * C + block, all_lse)
    tl.store(Other + r * C + block, other_lse)


@triton.jit
def _loss(Z, Rows, Ids, Logp, Mask, All, Other, Stats, Loss,
          T: tl.constexpr, S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr,
          K: tl.constexpr, C: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    blocks = tl.arange(0, BLOCK)
    a = tl.load(All + r * C + blocks, blocks < C, float('-inf'))
    b = tl.load(Other + r * C + blocks, blocks < C, float('-inf'))
    am, bm = tl.max(a, 0), tl.max(b, 0)
    normalizer = am + tl.log(tl.sum(tl.exp(a - am), 0))
    other = bm + tl.log(tl.sum(tl.exp(tl.where(b > float('-inf'), b - bm, float('-inf'))), 0))
    index = tl.load(Rows + r)
    base = (index // T) * S0 + (index % T) * S1
    qsum = tl.full((), 0, tl.float32)
    loss = tl.full((), 0, tl.float32)
    for k in range(K):
        token = tl.load(Ids + r * K + k)
        active = tl.load(Mask + r * K + k)
        lp = tl.load(Logp + r * K + k)
        q = tl.where(active, tl.exp(lp), 0)
        z = tl.load(Z + base + token * S2).to(tl.float32)
        qsum += q
        loss += tl.where(active, q * (lp - z + normalizer), 0)
    qo = tl.maximum(1 - qsum, 0)
    loss += tl.where(qo > 0, qo * (tl.log(qo) - other + normalizer), 0)
    tl.store(Stats + r * 4, normalizer)
    tl.store(Stats + r * 4 + 1, other)
    tl.store(Stats + r * 4 + 2, qo)
    tl.store(Stats + r * 4 + 3, qsum + qo)
    tl.store(Loss + r, loss)


@triton.jit
def _backward(Z, Rows, Ids, Logp, Mask, Stats, Upstream, Grad,
              V: tl.constexpr, T: tl.constexpr, S0: tl.constexpr,
              S1: tl.constexpr, S2: tl.constexpr, G0: tl.constexpr,
              G1: tl.constexpr, G2: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
    r, block = tl.program_id(0), tl.program_id(1)
    index = tl.load(Rows + r)
    batch, token_position = index // T, index % T
    cols = block * BLOCK + tl.arange(0, BLOCK)
    valid = cols < V
    z = tl.load(Z + batch * S0 + token_position * S1 + cols * S2,
                valid, float('-inf')).to(tl.float32)
    norm, other = tl.load(Stats + r * 4), tl.load(Stats + r * 4 + 1)
    qo, total = tl.load(Stats + r * 4 + 2), tl.load(Stats + r * 4 + 3)
    p = tl.exp(z - norm)
    grad = p * total - tl.where(qo > 0, qo * tl.exp(z - other), 0)
    for k in range(K):
        token = tl.load(Ids + r * K + k)
        active = tl.load(Mask + r * K + k)
        q = tl.exp(tl.load(Logp + r * K + k))
        grad = tl.where((cols == token) & active, p * total - q, grad)
    grad *= tl.load(Upstream + r)
    tl.store(Grad + batch * G0 + token_position * G1 + cols * G2, grad, valid)


class _SparseKL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, ids, logp, mask, rows):
        n, k = ids.shape
        c = triton.cdiv(logits.shape[-1], 1024)
        all_lse = torch.empty((n, c), device=logits.device, dtype=torch.float32)
        other_lse = torch.empty_like(all_lse)
        stats = torch.empty((n, 4), device=logits.device, dtype=torch.float32)
        result = torch.empty(n, device=logits.device, dtype=torch.float32)
        _partials[(n, c)](logits, rows, ids, mask, all_lse, other_lse,
            logits.shape[-1], logits.shape[1], *logits.stride(), k, c, 1024)
        _loss[(n,)](logits, rows, ids, logp, mask, all_lse, other_lse, stats,
            result, logits.shape[1], *logits.stride(), k, c, triton.next_power_of_2(c))
        ctx.save_for_backward(logits, ids, logp, mask, rows, stats)
        return result

    @staticmethod
    def backward(ctx, upstream):
        logits, ids, logp, mask, rows, stats = ctx.saved_tensors
        grad = torch.zeros_like(logits)
        _backward[(len(ids), triton.cdiv(logits.shape[-1], 1024))](
            logits, rows, ids, logp, mask, stats, upstream.contiguous(), grad,
            logits.shape[-1], logits.shape[1], *logits.stride(), *grad.stride(), ids.shape[1], 1024)
        return grad, None, None, None, None


def sparse_kl(logits, ids, logp, mask, rows=None):
    if logits.ndim == 2:
        logits = logits[:, None, :]
    if not len(ids):
        return logits[:0, 0, 0].float()
    if rows is None:
        rows = torch.arange(len(ids), device=logits.device)
    return _SparseKL.apply(logits, ids, logp, mask, rows)
