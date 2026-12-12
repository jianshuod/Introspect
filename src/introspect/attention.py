"""Masked GQA without retaining expanded prefix KV for every decoder layer."""

import torch.nn.functional as F
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS


def grouped_sdpa(module, query, key, value, attention_mask, dropout=0., scaling=None, **kwargs):
    if attention_mask is None:
        return sdpa_attention_forward(module, query, key, value, attention_mask,
                                      dropout=dropout, scaling=scaling, **kwargs)
    batch, heads, length, dim = query.shape
    kv_heads = key.shape[1]
    groups = heads // kv_heads
    # For each KV head, concatenate the query sequences from its associated heads.
    # Each sequence keeps the original causal/padding mask; keys/values stay shared.
    packed = query.reshape(batch, kv_heads, groups * length, dim)
    mask = attention_mask.repeat(1, 1, groups, 1)
    output = F.scaled_dot_product_attention(packed, key, value, attn_mask=mask,
        dropout_p=dropout, scale=scaling, is_causal=False)
    return output.reshape(batch, heads, length, dim).transpose(1, 2).contiguous(), None


ALL_ATTENTION_FUNCTIONS.register('grouped_sdpa', grouped_sdpa)
ALL_MASK_ATTENTION_FUNCTIONS.register('grouped_sdpa', ALL_MASK_ATTENTION_FUNCTIONS['sdpa'])
