"""Shared KV parameter layout and Qwen3 token-level inference injection."""

from contextlib import contextmanager


def unpack_kv_suffix(value, shape, hidden_size):
    return value[:-hidden_size].view(shape), value[-hidden_size:].view(1, hidden_size)


@contextmanager
def inject_qwen3_kv(model, kv, prefix_length):
    """Replace virtual-token K/V after normalization and before RoPE/cache writes.

    Slots occupy prefix_length..prefix_length+slots-1. Their queries are unused;
    replacing K/V at every layer makes this equivalent to direct cached slots.
    """
    slots = kv.shape[2]

    def replace(layer, component):
        def hook(module, inputs, output):
            output = output.clone()
            source = kv[layer, component]
            if component == 1:
                source = source.flatten(1)
            output[:, prefix_length:prefix_length + slots] = source[None].to(output.dtype)
            return output
        return hook

    handles = []
    for i, layer in enumerate(model.model.layers):
        handles.append(layer.self_attn.k_norm.register_forward_hook(replace(i, 0)))
        handles.append(layer.self_attn.v_proj.register_forward_hook(replace(i, 1)))
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()
