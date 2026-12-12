"""Hopper attention with left padding and explicit bottom-right causality."""
import cutlass.cute as cute
from flash_attn.cute.interface import flash_attn_func


@cute.jit
def prefix_mask(batch, head, query, key, info, aux):
    return ((key >= aux[0][batch[0]]) &
            (key <= query + info.seqlen_k - info.seqlen_q))
