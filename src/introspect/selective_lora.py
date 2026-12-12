"""LoRA safety branches over immutable base-model context KV."""
import math
from itertools import groupby
from types import SimpleNamespace

import torch
from torch import nn
import torch.nn.functional as F

from src.introspect.distillation import RiskKVObjective
from src.introspect.megatron_prompt import MegatronObjective
from src.introspect.fp8_linear import FrozenFP8Linear


class LoRALinear(nn.Module):
    def __init__(self, base, gate, rank, alpha):
        super().__init__()
        self.base, self.gate, self.scale = base, gate, alpha / rank
        output, inputs = base.weight.shape
        self.A = nn.Parameter(torch.empty(rank, inputs, device=base.weight.device, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(output, rank, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, inputs):
        output, bias = self.base(inputs)
        if self.gate.enabled:
            output = output + F.linear(F.linear(inputs, self.A.to(inputs.dtype)),
                                       self.B.to(inputs.dtype)) * self.scale
        return output, bias


def attach_lora(model, rank=32, alpha=64):
    gate = SimpleNamespace(enabled=False)
    for name, module in list(model.named_modules()):
        if isinstance(module, FrozenFP8Linear):
            parent, _, child = name.rpartition('.')
            setattr(model.get_submodule(parent), child, LoRALinear(module, gate, rank, alpha))
    return gate


def adapter_state(model):
    return {name: p.detach().cpu() for name, p in model.named_parameters() if p.requires_grad}


class LoRAObjective(RiskKVObjective):
    def __init__(self, model, gate, question_ids, choice_ids, separator_ids, **kwargs):
        super().__init__(model, question_ids, choice_ids, separator_ids, slots=0, **kwargs)
        self.gate = gate

    def prepare_group(self, examples):
        self.gate.enabled = False
        return super().prepare_group(examples)

    def start(self, value, prepared):
        self.gate.enabled = True
        prompt = self.embedding(torch.tensor(self.question_ids, device=self.device))
        return prompt[None].expand(len(prepared.targets), -1, -1)


class SoftReadoutObjective(LoRAObjective):
    def __init__(self, model, gate, *, batched_prefix=False, **kwargs):
        super().__init__(model, gate, (), (), (), **kwargs)
        self.suffix_length = 1
        self.rationale_offset = 0
        self.batched_prefix = batched_prefix

    def groups(self, examples):
        if self.batched_prefix:
            ordered = sorted(examples, key=lambda e:e.token_index)
            for _, rows in groupby(ordered, key=lambda e:(e.token_index+1).bit_length()):
                yield from MegatronObjective.groups(self, list(rows))
        else:
            yield from super().groups(examples)

    def prepare_group(self, examples):
        self.gate.enabled = False
        if self.batched_prefix:
            return MegatronObjective.prepare_group(self, examples)
        return super().prepare_group(examples)

    def start(self, value, prepared):
        self.gate.enabled = True
        return self.model.readout_token.to(self.embedding.weight.dtype)[None, None].expand(
            len(prepared.targets), 1, -1)


def attach_readout(model, initialization_ids):
    embedding = model.embedding.word_embeddings.weight
    value = embedding[list(initialization_ids)].detach().float().mean(0)
    model.register_parameter('readout_token', nn.Parameter(value.clone()))
