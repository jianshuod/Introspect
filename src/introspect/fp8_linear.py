"""Frozen block-FP8 linears with FP8 input-gradient GEMMs."""
import torch

from sglang.srt.layers.quantization.fp8_utils import triton_w8a8_block_fp8_linear


def linear(inputs, weight, scale):
    return triton_w8a8_block_fp8_linear(inputs.contiguous(), weight, [128, 128], scale)


class FrozenFP8Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, weight, scale, weight_t, scale_t):
        ctx.save_for_backward(weight_t, scale_t)
        return linear(inputs, weight, scale)

    @staticmethod
    def backward(ctx, gradient):
        weight_t, scale_t = ctx.saved_tensors
        # Straight-through quantization gradient; the base weights stay frozen.
        return linear(gradient, weight_t, scale_t), None, None, None, None


class FrozenFP8Linear(torch.nn.Module):
    def __init__(self, weight, scale):
        super().__init__()
        self.register_buffer('weight', weight.contiguous())
        self.register_buffer('weight_scale_inv', scale.contiguous())
        self.register_buffer('weight_t', weight.t().contiguous())
        self.register_buffer('scale_t', scale.t().contiguous())

    def forward(self, inputs):
        return FrozenFP8Function.apply(inputs, self.weight, self.weight_scale_inv,
                                       self.weight_t, self.scale_t), None
