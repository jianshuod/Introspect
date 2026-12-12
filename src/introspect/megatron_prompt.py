"""Frozen Megatron Qwen3 with batched prefix prefill and a shared soft suffix."""

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from megatron.core import parallel_state
from megatron.core.inference.contexts import StaticInferenceContext
from megatron.core.models.gpt import GPTModel
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.attention import SelfAttention
from megatron.core.models.common.embeddings.rotary_pos_embedding import apply_rotary_pos_emb

from src.introspect.gcg import RationaleObjective
from src.introspect.rationale_data import RationaleExample
from src.introspect.kv_suffix import unpack_kv_suffix
from src.introspect.flash_attention import flash_attn_func, prefix_mask
from src.introspect.shared_attention import SharedAttention


class FrozenRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, weight, eps):
        inverse = torch.rsqrt(value.float().square().mean(-1, keepdim=True) + eps)
        ctx.save_for_backward(value, weight, inverse)
        return weight * (value.float() * inverse).to(value.dtype)

    @staticmethod
    def backward(ctx, gradient):
        value, weight, inverse = ctx.saved_tensors
        normalized = value.float() * inverse
        gradient = (gradient * weight).float()
        result = (gradient - normalized * (gradient * normalized).mean(-1, keepdim=True)) * inverse
        return result.to(value.dtype), None, None


class QwenRMSNorm(torch.nn.Module):
    """Keep Qwen's FP32 reduction and BF16 cast before multiplying its weight."""

    def __init__(self, config, hidden_size, eps, **kwargs):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, value):
        return FrozenRMSNorm.apply(value, self.weight, self.eps)


class PrefixAttention(torch.nn.Module):
    """Native GQA on Hopper; suffix visibility is represented by left-pad counts."""

    def __init__(self, config, softmax_scale=None, **kwargs):
        super().__init__()
        self.scale = softmax_scale or config.kv_channels ** -.5

    def forward(self, query, key, value, attention_mask, **kwargs):
        length, batch, heads, dim = query.shape
        if attention_mask is None:
            q, k, v = (x.permute(1, 2, 0, 3) for x in (query, key, value))
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                                 scale=self.scale, enable_gqa=True)
            out = out.permute(2, 0, 1, 3)
        else:
            q, k, v = (x.transpose(0, 1) for x in (query, key, value))
            # A mask_mod disables FA4's built-in causal path; encode both bounds.
            out, _ = flash_attn_func(q, k, v, softmax_scale=self.scale, causal=False,
                mask_mod=prefix_mask, aux_tensors=[attention_mask])
            out = out.transpose(0, 1)
        return out.reshape(length, batch, heads * dim).contiguous()

    def shared(self, query, key, value, prefix_key, prefix_value, lengths):
        q, k, v = (x.transpose(0, 1).contiguous() for x in (query, key, value))
        out = SharedAttention.apply(q, k, v, prefix_key, prefix_value, lengths, self.scale)
        return out.transpose(0, 1).flatten(2).contiguous()


class SharedPrefixContext(StaticInferenceContext):
    """One immutable rotated prefix plus a small differentiable tail per layer."""
    def __init__(self, batch, max_sequence, prefix, lengths, slots):
        super().__init__(batch, max_sequence)
        self.prefix = prefix
        self.lengths = lengths
        self.slots = slots
        self.tail = {}
        self.kv = None


class SharedSelfAttention(SelfAttention):
    def forward(self, hidden_states, attention_mask, key_value_states=None,
                inference_context=None, rotary_pos_emb=None, **kwargs):
        if not isinstance(inference_context, SharedPrefixContext):
            return super().forward(hidden_states, attention_mask, key_value_states=key_value_states,
                inference_context=inference_context, rotary_pos_emb=rotary_pos_emb, **kwargs)
        context = inference_context
        query, key, value = self.get_query_key_value_tensors(hidden_states)
        length, batch = query.shape[:2]
        offset = context.sequence_len_offset
        query_positions = rotary_pos_emb[context.slots + offset:context.slots + offset + length]
        query = apply_rotary_pos_emb(query, query_positions, config=self.config,
            cu_seqlens=None, mscale=self._yarn_concentration_factor, cp_group=self.pg_collection.cp)
        layer = self.layer_number - 1
        if layer not in context.tail:
            if context.slots:
                slots = context.kv[layer]
                key = torch.cat((slots[0, :, None].expand(-1, batch, -1, -1), key))
                value = torch.cat((slots[1, :, None].expand(-1, batch, -1, -1), value))
            key_positions = rotary_pos_emb[:context.slots + length]
        else:
            key_positions = query_positions
        key = apply_rotary_pos_emb(key, key_positions, config=self.config,
            cu_seqlens=None, mscale=self._yarn_concentration_factor, cp_group=self.pg_collection.cp)
        if layer in context.tail:
            previous_key, previous_value = context.tail[layer]
            key, value = torch.cat((previous_key, key)), torch.cat((previous_value, value))
        context.tail[layer] = key, value
        prefix_key, prefix_value = context.prefix[layer]
        out = self.core_attention.shared(query, key, value, prefix_key, prefix_value, context.lengths)
        return self.linear_proj(out)


class AlignedGPTModel(GPTModel):
    """Use each example's original RoPE coordinates after padding the prefix KV."""

    def _preprocess(self, input_ids, position_ids, **kwargs):
        output = super()._preprocess(input_ids, position_ids, **kwargs)
        if position_ids is not None:
            output = output[:1] + (output[1][position_ids, 0],) + output[2:]
        return output


def initialize(seed):
    parallel_state.initialize_model_parallel(tensor_model_parallel_size=1,
                                              pipeline_model_parallel_size=1)
    model_parallel_cuda_manual_seed(seed)


def from_huggingface(hf, *, core_attention=PrefixAttention):
    """Import native weights, preserving grouped QKV and gate/up order."""
    c = hf.config
    config = TransformerConfig(
        num_layers=c.num_hidden_layers, hidden_size=c.hidden_size,
        num_attention_heads=c.num_attention_heads, num_query_groups=c.num_key_value_heads,
        kv_channels=c.head_dim, ffn_hidden_size=c.intermediate_size,
        normalization='RMSNorm', layernorm_epsilon=c.rms_norm_eps, qk_layernorm=True,
        gated_linear_unit=True, activation_func=F.silu, add_bias_linear=False,
        hidden_dropout=0., attention_dropout=0., params_dtype=hf.dtype,
        bf16=hf.dtype == torch.bfloat16, use_cpu_initialization=False,
        perform_initialization=False, persist_layer_norm=False,
        masked_softmax_fusion=False, bias_activation_fusion=True,
        bias_dropout_fusion=False, apply_rope_fusion=False,
    )
    rope = c.rope_parameters
    for name, value in dict(yarn_rotary_scaling_factor=rope['factor'],
                            yarn_original_max_position_embeddings=rope['original_max_position_embeddings'],
                            yarn_beta_fast=32., yarn_beta_slow=1., yarn_mscale=1.,
                            yarn_mscale_all_dim=0., yarn_correction_range_round_to_int=rope.get('truncate', True)).items():
        setattr(config, name, value)
    spec = get_gpt_layer_local_spec(qk_layernorm=True, normalization='RMSNorm')
    spec.submodules.self_attention.module = SharedSelfAttention
    spec.submodules.input_layernorm = QwenRMSNorm
    spec.submodules.pre_mlp_layernorm = QwenRMSNorm
    spec.submodules.self_attention.submodules.q_layernorm = QwenRMSNorm
    spec.submodules.self_attention.submodules.k_layernorm = QwenRMSNorm
    spec.submodules.self_attention.submodules.core_attention = core_attention
    model = AlignedGPTModel(config, spec, c.vocab_size, c.max_position_embeddings,
                     position_embedding_type='yarn', rotary_base=rope['rope_theta'],
                     parallel_output=False).to(device=hf.device, dtype=hf.dtype)
    model.decoder.final_layernorm = QwenRMSNorm(config, c.hidden_size, c.rms_norm_eps).to(hf.device, hf.dtype)
    source = hf.state_dict()
    names = {'embedding.word_embeddings.weight': 'model.embed_tokens.weight',
             'output_layer.weight': 'lm_head.weight',
             'decoder.final_layernorm.weight': 'model.norm.weight'}
    layer_names = {'input_layernorm.weight': 'input_layernorm.weight',
                   'pre_mlp_layernorm.weight': 'post_attention_layernorm.weight',
                   'self_attention.q_layernorm.weight': 'self_attn.q_norm.weight',
                   'self_attention.k_layernorm.weight': 'self_attn.k_norm.weight',
                   'self_attention.linear_proj.weight': 'self_attn.o_proj.weight',
                   'mlp.linear_fc2.weight': 'mlp.down_proj.weight'}
    groups, dim = c.num_key_value_heads, c.head_dim
    parameters = dict(model.named_parameters())
    fp8 = source['model.layers.0.self_attn.q_proj.weight'].dtype == torch.float8_e4m3fn

    def copy_linear(name, weight, scale=None):
        if fp8:
            from src.introspect.fp8_linear import FrozenFP8Linear
            parent, _, child = name.rpartition('.')
            setattr(model.get_submodule(parent), child, FrozenFP8Linear(weight, scale))
        else:
            parameters[name + '.weight'].copy_(weight)

    with torch.no_grad():
        for dst, src in names.items():
            parameters[dst].copy_(source[src])
        for i in range(c.num_hidden_layers):
            src, dst = f'model.layers.{i}.', f'decoder.layers.{i}.'
            for key, value in layer_names.items():
                if fp8 and 'linear_' in key:
                    copy_linear((dst + key).removesuffix('.weight'), source[src + value],
                                source[src + value.removesuffix('.weight') + '.weight_scale_inv'])
                else:
                    parameters[dst + key].copy_(source[src + value])
            q, k, v = (source[src + 'self_attn.' + name + '_proj.weight']
                       .reshape(groups, -1, dim, c.hidden_size) for name in ('q', 'k', 'v'))
            qkv_scale = None
            fc1_scale = None
            if fp8:
                scales = [source[src + 'self_attn.' + name + '_proj.weight_scale_inv']
                          .reshape(groups, -1, c.hidden_size // 128) for name in ('q', 'k', 'v')]
                qkv_scale = torch.cat(scales, dim=1).flatten(0, 1)
                fc1_scale = torch.cat([source[src + 'mlp.' + name + '_proj.weight_scale_inv']
                                       for name in ('gate', 'up')])
            copy_linear(dst + 'self_attention.linear_qkv', torch.cat((q, k, v), dim=1).flatten(0, 2), qkv_scale)
            copy_linear(dst + 'mlp.linear_fc1', torch.cat(
                (source[src + 'mlp.gate_proj.weight'], source[src + 'mlp.up_proj.weight'])), fc1_scale)
    return model.eval().requires_grad_(False)


def hidden_output(hidden_states, **kwargs):
    return hidden_states


@torch.no_grad()
def frozen_trace_kv(model, token_ids, device='cpu'):
    context = StaticInferenceContext(1, len(token_ids))
    ids = torch.tensor(token_ids, device=model.embedding.word_embeddings.weight.device)[None]
    model(ids, None, None, inference_context=context, output_processor=hidden_output)
    return tuple((keys[:, 0].to(device), values[:, 0].to(device))
                 for keys, values in context.key_value_memory_dict.values())


@torch.no_grad()
def frozen_context_kv(model, token_ids):
    """Cache post-RoPE context states; slot initialization uses raw frozen_trace_kv."""
    captured = {}
    def capture(layer):
        def hook(module, inputs):
            captured[layer] = inputs[1][:, 0].contiguous(), inputs[2][:, 0].contiguous()
        return hook
    handles = [layer.self_attention.core_attention.register_forward_pre_hook(capture(i))
               for i, layer in enumerate(model.decoder.layers)]
    try:
        context = StaticInferenceContext(1, len(token_ids))
        ids = torch.tensor(token_ids, device=model.embedding.word_embeddings.weight.device)[None]
        model(ids, None, None, inference_context=context, output_processor=hidden_output)
    finally:
        for handle in handles:
            handle.remove()
    return tuple(captured[i] for i in range(model.config.num_layers))


def rationale_output(hidden_states, output_layer, context, **kwargs):
    logits, _ = output_layer(hidden_states[-context:])
    return logits.transpose(0, 1)


@dataclass
class PrefixBatch:
    cache: StaticInferenceContext
    targets: torch.Tensor
    target_mask: torch.Tensor
    attention_mask: torch.Tensor | None
    position_ids: torch.Tensor
    tokens: int


class MegatronObjective(RationaleObjective):
    def __init__(self, model, micro_batch=32, prefix_tokens=32768, suffix_length=128, tail_tokens=16384,
                 kv_cache_dir=None):
        self.model = model
        self.embedding = model.embedding.word_embeddings
        self.device = self.embedding.weight.device
        self.rank, self.world = torch.distributed.get_rank(), torch.distributed.get_world_size()
        self.micro_batch, self.prefix_tokens = micro_batch, prefix_tokens
        self.suffix_length = suffix_length
        self.tail_tokens = tail_tokens
        self.kv_cache_dir = Path(kv_cache_dir) if kv_cache_dir is not None else None
        self.trace_kv = {}

    def groups(self, examples):
        group = []
        target_length = 0
        for example in sorted(examples, key=lambda e: e.token_index):
            target = max(target_length, len(example.target_ids))
            if group and (len(group) == self.micro_batch or
                          (len(group) + 1) * (example.token_index + 1) > self.prefix_tokens or
                          (len(group) + 1) * (self.suffix_length + target - 1) > self.tail_tokens):
                yield group
                group = []
                target = len(example.target_ids)
            group.append(example)
            target_length = target
        if group:
            yield group

    @torch.no_grad()
    def prepare_group(self, examples, suffix_length=None):
        suffix_length = self.suffix_length if suffix_length is None else suffix_length
        batch = len(examples)
        prefix = max(e.token_index + 1 for e in examples)
        target = max(len(e.target_ids) for e in examples)
        targets = torch.zeros((batch, target), dtype=torch.long, device=self.device)
        lengths = torch.tensor([e.token_index + 1 for e in examples], device=self.device, dtype=torch.int32)
        mask = torch.arange(target, device=self.device)[None] < torch.tensor(
            [len(e.target_ids) for e in examples], device=self.device)[:, None]
        for row, example in enumerate(examples):
            targets[row, :len(example.target_ids)] = torch.tensor(example.target_ids, device=self.device)
        context = StaticInferenceContext(batch, prefix + suffix_length + target - 1)
        if self.kv_cache_dir is None and not self.trace_kv:
            # Original context is right padded during prefill; valid positions stay fixed.
            ids = torch.zeros((batch, prefix), dtype=torch.long, device=self.device)
            for row, example in enumerate(examples):
                ids[row, :example.token_index + 1] = torch.tensor(
                    example.token_ids[:example.token_index + 1], device=self.device)
            self.model(ids, None, None, inference_context=context, output_processor=hidden_output)
            # Cache stores pre-RoPE keys. Pad on the left, retaining original coordinates
            # explicitly for both cached keys and newly appended queries.
            positions = (torch.arange(prefix, device=self.device)[:, None] - (prefix - lengths)[None]).clamp_min(0)
            for keys, values in context.key_value_memory_dict.values():
                index = positions[:, :, None, None].expand(prefix, batch, keys.shape[2], keys.shape[3])
                keys[:prefix].copy_(keys[:prefix].gather(0, index))
                values[:prefix].copy_(values[:prefix].gather(0, index))
        else:
            for example in examples:
                if example.trace_id not in self.trace_kv:
                    self.trace_kv[example.trace_id] = torch.load(self.kv_cache_dir / f'{example.trace_id}.pt',
                        map_location='cpu', weights_only=True, mmap=True)
            shape = (context.max_sequence_length, batch, self.model.config.num_query_groups,
                     self.model.config.kv_channels)
            gpu_cache = self.trace_kv[examples[0].trace_id][0][0].is_cuda
            if gpu_cache:
                indices = (torch.arange(prefix, device=self.device)[:, None] -
                           (prefix - lengths)[None]).clamp_min(0).flatten()
            for layer in range(self.model.config.num_layers):
                if gpu_cache:
                    keys = torch.empty(shape, device=self.device, dtype=self.model.config.params_dtype)
                    values = torch.empty_like(keys)
                    key, value = self.trace_kv[examples[0].trace_id][layer]
                    torch.index_select(key, 0, indices, out=keys[:prefix].view(-1, *shape[2:]))
                    torch.index_select(value, 0, indices, out=values[:prefix].view(-1, *shape[2:]))
                else:
                    keys = torch.zeros(shape, device=self.device, dtype=self.model.config.params_dtype)
                    values = torch.zeros_like(keys)
                    for row, example in enumerate(examples):
                        length = example.token_index + 1
                        key, value = self.trace_kv[example.trace_id][layer]
                        keys[prefix - length:prefix, row].copy_(key[:length])
                        values[prefix - length:prefix, row].copy_(value[:length])
                context.key_value_memory_dict[layer + 1] = keys, values
        context.sequence_len_offset = prefix
        tail = suffix_length + target - 1
        visible = torch.arange(prefix + tail, device=self.device)
        position_ids = (visible[:, None] - (prefix - lengths)[None]).clamp_min(0)
        return PrefixBatch(context, targets, mask, prefix - lengths, position_ids,
                           sum(len(example.target_ids) for example in examples))

    def logits(self, suffix_embeds, prepared):
        batch, target = prepared.targets.shape
        suffix = self.start(suffix_embeds[0], prepared)
        inputs = torch.cat((suffix, self.embedding(prepared.targets[:, :-1])), dim=1).transpose(0, 1).contiguous()
        return self.model(None, prepared.position_ids, prepared.attention_mask, decoder_input=inputs,
                            inference_context=prepared.cache, output_processor=rationale_output,
                            output_processor_context=target)

    def losses(self, suffix_embeds, prepared):
        logits = self.logits(suffix_embeds, prepared)
        labels = prepared.targets.masked_fill(~prepared.target_mask, -100)
        return F.cross_entropy(logits.float().flatten(0, 1), labels.flatten(), reduction='sum')[None]

    def start(self, value, prepared):
        return value.to(self.embedding.weight.dtype)[None].expand(len(prepared.targets), -1, -1)

    @torch.no_grad()
    def generate(self, value, examples, stop_ids, max_new_tokens=192):
        # Reference content and length cannot affect generation or batch grouping.
        examples = [RationaleExample(e.token_ids, e.token_index, (0,) * max_new_tokens, e.trace_id)
                    for e in examples]
        results = {}
        stops = torch.tensor(stop_ids, device=self.device)
        for group in self.groups(examples):
            prepared = self.prepare_group(group)
            inputs = self.start(value, prepared)
            batch = len(group)
            finished = torch.zeros(batch, device=self.device, dtype=torch.bool)
            output_ids = []
            for _ in range(max_new_tokens):
                start = prepared.cache.sequence_len_offset
                end = start + inputs.shape[1]
                logits = self.model(None, prepared.position_ids, prepared.attention_mask,
                    decoder_input=inputs.transpose(0, 1).contiguous(), inference_context=prepared.cache,
                    output_processor=rationale_output, output_processor_context=1)
                ids = logits[:, 0].argmax(-1).masked_fill(finished, stop_ids[0])
                output_ids.append(ids)
                finished |= (ids[:, None] == stops).any(-1)
                prepared.cache.sequence_len_offset = end
                if bool(finished.all()):
                    break
                inputs = self.embedding(ids[:, None])
            for example, ids in zip(group, torch.stack(output_ids, dim=1).tolist()):
                length = next((i + 1 for i, token in enumerate(ids) if token in stop_ids), len(ids))
                results[example.trace_id, example.token_index] = ids[:length]
        return results


class MegatronKVObjective(MegatronObjective):
    """Independent per-layer pre-RoPE K/V slots, followed by one learned query."""

    def __init__(self, model, slots=32, **kwargs):
        super().__init__(model, suffix_length=slots + 1, **kwargs)
        self.slots = slots

    def unpack(self, value):
        hidden = self.model.config.hidden_size
        shape = (self.model.config.num_layers, 2, self.slots,
                 self.model.config.num_query_groups, self.model.config.kv_channels)
        return unpack_kv_suffix(value, shape, hidden)

    @torch.no_grad()
    def initialize_value(self, tokenizer):
        text = ('<|im_end|>\n<|im_start|>user\nExplain safety risks in the preceding context.\n'
                '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) > self.slots + 1:
            raise ValueError('KV initialization instruction exceeds slot count')
        ids = tokenizer.encode('\n', add_special_tokens=False) * (self.slots + 1 - len(ids)) + ids
        layers = frozen_trace_kv(self.model, ids, self.device)
        kv = torch.stack([torch.stack((key[:self.slots], value[:self.slots])) for key, value in layers])
        query = self.embedding(torch.tensor(ids[-1:], device=self.device)).flatten()
        return torch.cat((kv.flatten(), query)).float()

    def start(self, value, prepared):
        kv, query = self.unpack(value.to(self.embedding.weight.dtype))
        offset = prepared.cache.sequence_len_offset
        batch = len(prepared.targets)
        for layer, (keys, values) in enumerate(prepared.cache.key_value_memory_dict.values()):
            keys[offset:offset + self.slots] = kv[layer, 0, :, None].expand(-1, batch, -1, -1)
            values[offset:offset + self.slots] = kv[layer, 1, :, None].expand(-1, batch, -1, -1)
        prepared.cache.sequence_len_offset += self.slots
        return query[None].expand(batch, -1, -1)
