"""Frozen Qwen3: original prefix + shared GCG/soft prompt -> rationale only."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import random

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, DynamicCache

from src.introspect.rationale_data import load_examples


@dataclass
class PreparedBatch:
    cache: DynamicCache
    prefix_mask: torch.Tensor
    prefix_lengths: torch.Tensor
    targets: torch.Tensor
    target_mask: torch.Tensor
    tokens: int


def cache_from_tensors(config, tensors):
    cache = DynamicCache(config=config)
    for layer, (keys, values) in zip(cache.layers, tensors, strict=True):
        layer.lazy_initialization(keys, values)
        layer.keys, layer.values = keys, values
    return cache


class RationaleObjective:
    def __init__(self, model, cached_prefixes=(), hard_token_loss=False):
        if model.config.model_type != 'qwen3' or 'sliding_attention' in model.config.layer_types:
            raise ValueError('prompt training currently requires a full-attention Qwen3 causal LM')
        self.model = model.eval().requires_grad_(False)
        self.embedding = model.get_input_embeddings()
        self.device = self.embedding.weight.device
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world = dist.get_world_size() if dist.is_initialized() else 1
        self.hard_token_loss = hard_token_loss
        self.cached_prefixes = {}
        with torch.no_grad():
            for prefix in cached_prefixes:
                cache = self.model.model(input_ids=torch.tensor(prefix, device=self.device)[None],
                                         use_cache=True).past_key_values
                self.cached_prefixes[prefix] = tuple((layer.keys, layer.values) for layer in cache.layers)

    def reduce(self, value):
        if self.world > 1:
            dist.all_reduce(value)
        return value

    def token_count(self, prepared):
        return self.reduce(torch.tensor(sum(batch.tokens for batch in prepared),
                                        dtype=torch.float32, device=self.device))

    def broadcast_candidates(self, value):
        if self.world == 1:
            return value
        shape = torch.tensor(value.shape if self.rank == 0 else (0, 0), device=self.device)
        dist.broadcast(shape, src=0)
        if self.rank != 0:
            value = torch.empty(tuple(shape.tolist()), dtype=torch.long, device=self.device)
        dist.broadcast(value, src=0)
        return value

    def validate_length(self, length, examples):
        if not length:
            raise ValueError('suffix must contain at least one token')
        if any(e.token_index + 1 + length + len(e.target_ids) > self.model.config.max_position_embeddings
               for e in examples):
            raise ValueError('prefix + suffix + rationale exceeds model context; select shorter examples')

    def groups(self, examples, max_prefix_tokens=8192):
        group = []
        for example in sorted(examples, key=lambda e: e.token_index):
            if group and (len(group) == 16 or (len(group) + 1) * (example.token_index + 1) > max_prefix_tokens):
                yield group
                group = []
            group.append(example)
        if group:
            yield group

    @torch.no_grad()
    def prepare_group(self, examples):
        lengths = torch.tensor([e.token_index + 1 for e in examples], device=self.device)
        prefix_length = max(e.token_index + 1 for e in examples)
        target_length = max(len(e.target_ids) for e in examples)
        targets = torch.zeros((len(examples), target_length), dtype=torch.long, device=self.device)
        target_mask = torch.zeros_like(targets, dtype=torch.bool)
        combined = None
        for index, example in enumerate(examples):
            prefix = torch.tensor(example.token_ids[:example.token_index + 1], device=self.device)[None, :]
            shared = None
            for header, tensors in self.cached_prefixes.items():
                if len(header) < prefix.shape[1] and example.token_ids[:len(header)] == header:
                    prefix = prefix[:, len(header):]
                    shared = cache_from_tensors(self.model.config, tensors)
                    break
            single = self.model.model(input_ids=prefix, past_key_values=shared, use_cache=True).past_key_values
            if combined is None:
                combined = [(layer.keys.new_zeros((len(examples), layer.keys.shape[1], prefix_length,
                                                  layer.keys.shape[-1])),
                             layer.values.new_zeros((len(examples), layer.values.shape[1], prefix_length,
                                                    layer.values.shape[-1]))) for layer in single.layers]
            for (keys, values), layer in zip(combined, single.layers, strict=True):
                keys[index, :, -example.token_index - 1:] = layer.keys[0]
                values[index, :, -example.token_index - 1:] = layer.values[0]
            del single
            targets[index, :len(example.target_ids)] = torch.tensor(example.target_ids, device=self.device)
            target_mask[index, :len(example.target_ids)] = True
        prefix_mask = torch.arange(prefix_length, device=self.device)[None, :] >= prefix_length - lengths[:, None]
        cache = cache_from_tensors(self.model.config, combined)
        return PreparedBatch(cache, prefix_mask, lengths, targets, target_mask,
                             sum(len(e.target_ids) for e in examples))

    def prepare(self, examples):
        return [self.prepare_group(group) for group in self.groups(examples)]

    def losses(self, suffix_embeds, prepared):
        candidates, suffix_length, hidden = suffix_embeds.shape
        batch, target_length = prepared.targets.shape
        def repeat(value):
            return value.unsqueeze(0).expand(candidates, *value.shape).reshape(
                candidates * batch, *value.shape[1:])
        past = cache_from_tensors(self.model.config,
            ((repeat(layer.keys), repeat(layer.values)) for layer in prepared.cache.layers))
        tail = repeat(self.embedding(prepared.targets[:, :-1]))
        suffix = suffix_embeds[:, None].expand(-1, batch, -1, -1).reshape(
            candidates * batch, suffix_length, hidden)
        appended_mask = torch.cat((torch.ones((batch, suffix_length), device=self.device, dtype=torch.bool),
                                   prepared.target_mask[:, 1:]), dim=1)
        mask = repeat(torch.cat((prepared.prefix_mask, appended_mask), dim=1))
        positions = prepared.prefix_lengths[:, None] + torch.arange(appended_mask.shape[1], device=self.device)
        positions = repeat(positions.masked_fill(~appended_mask, 0))
        output = self.model(inputs_embeds=torch.cat((suffix, tail), dim=1), attention_mask=mask,
                            position_ids=positions, past_key_values=past, use_cache=False,
                            logits_to_keep=target_length)
        labels = repeat(prepared.targets.masked_fill(~prepared.target_mask, -100))
        loss = F.cross_entropy(output.logits.float().reshape(-1, output.logits.shape[-1]),
                               labels.reshape(-1), reduction='none')
        if self.hard_token_loss:
            loss = loss * (-torch.expm1(-loss))  # Focal gamma1: (1-p_target)*CE; ignored targets stay zero.
        return loss.view(candidates, batch, -1).sum(dim=(1, 2))

    def gradient(self, suffix_embeds, prepared, total_tokens=None, *, return_loss=False):
        embeds = suffix_embeds.detach().unsqueeze(0).requires_grad_(True)
        if total_tokens is None:
            total_tokens = self.token_count(prepared)
        gradient = torch.zeros_like(embeds, dtype=torch.float32)
        loss_sum = torch.zeros((), device=embeds.device) if return_loss else None
        # cuDNN forward is fast, but its cached-attention backward fails in this runtime.
        for batch in prepared:
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                loss = self.losses(embeds, batch).sum() / total_tokens
                gradient += torch.autograd.grad(loss, embeds)[0].float()
                if return_loss:
                    loss_sum += loss.detach()
            del batch
        if return_loss:
            reduced = self.reduce(torch.cat((gradient.flatten(), loss_sum.reshape(1))))
            return reduced[:-1].reshape_as(gradient)[0], reduced[-1].item()
        return self.reduce(gradient)[0]

    @torch.no_grad()
    def score(self, candidate_embeds, prepared, candidate_batch_size):
        scores = torch.zeros(len(candidate_embeds), device=self.device)
        for batch in prepared:
            examples, target_length = batch.targets.shape
            # Bound materialized candidate KV and vocabulary logits on H200.
            width = min(candidate_batch_size,
                        max(1, 262144 // (examples * batch.prefix_mask.shape[1])),
                        max(1, 8192 // (examples * target_length)))
            for start in range(0, len(candidate_embeds), width):
                embeds = candidate_embeds[start:start + width]
                scores[start:start + len(embeds)] += self.losses(embeds, batch)
        return self.reduce(scores) / self.token_count(prepared)

    @torch.no_grad()
    def evaluate(self, suffix_embeds, examples):
        loss, tokens = 0.0, 0
        for group in self.groups(examples[self.rank::self.world]):
            prepared = self.prepare_group(group)
            loss += self.losses(suffix_embeds.unsqueeze(0), prepared).item()
            tokens += prepared.tokens
        total = self.reduce(torch.tensor([loss, tokens], dtype=torch.float64, device=self.device))
        return (total[0] / total[1]).item()


@torch.no_grad()
def propose(suffix, gradient, embedding_weight, *, topk, candidates, allowed_ids, generator):
    # Embedding gradients are equivalent to one-hot token gradients times W^T.
    scores = -(gradient.to(embedding_weight.dtype) @ embedding_weight.T)
    scores[:, ~allowed_ids] = -torch.inf
    scores.scatter_(1, suffix[:, None], -torch.inf)
    choices = scores.topk(topk, dim=1).indices
    positions = torch.randint(len(suffix), (candidates,), device=suffix.device, generator=generator)
    ranks = torch.randint(topk, (candidates,), device=suffix.device, generator=generator)
    proposed = suffix.expand(candidates, -1).clone()
    proposed[torch.arange(candidates, device=suffix.device), positions] = choices[positions, ranks]
    # Keep the incumbent so each step cannot increase this batch's objective.
    return torch.unique(torch.cat((suffix.unsqueeze(0), proposed)), dim=0)


def optimize(model, tokenizer, examples, suffix_ids, *, steps=100, batch_size=4,
             candidates=64, topk=32, candidate_batch_size=4, seed=0, on_step=None,
             evaluation_examples=None, cached_prefixes=(), hard_token_loss=False):
    objective = RationaleObjective(model, cached_prefixes, hard_token_loss)
    suffix = torch.tensor(suffix_ids, device=objective.device)
    objective.validate_length(len(suffix), examples)
    allowed = torch.arange(objective.embedding.num_embeddings, device=objective.device) < len(tokenizer)
    if not 1 <= topk < int(allowed.sum()):
        raise ValueError('topk must leave room for the current token in the allowed vocabulary')
    generator = torch.Generator(device=objective.device).manual_seed(seed)
    rng = random.Random(seed)
    evaluation = examples if evaluation_examples is None else evaluation_examples
    history = [{'step': 0, 'loss': objective.evaluate(objective.embedding(suffix), evaluation)}]
    if on_step:
        on_step(history[-1], suffix)
    for step in range(1, steps + 1):
        batch = rng.sample(examples, min(batch_size, len(examples)))
        prepared = objective.prepare(batch[objective.rank::objective.world])
        gradient = objective.gradient(objective.embedding(suffix), prepared)
        proposed = None
        if objective.rank == 0:
            proposed = propose(suffix, gradient, objective.embedding.weight, topk=topk,
                               candidates=candidates, allowed_ids=allowed, generator=generator)
        proposed = objective.broadcast_candidates(proposed)
        losses = objective.score(objective.embedding(proposed), prepared, candidate_batch_size)
        winner = losses.argmin()
        suffix = proposed[winner].clone()
        history.append({'step': step, 'batch_loss': losses[winner].item()})
        if on_step:
            on_step(history[-1], suffix)
        del prepared
    final_loss = objective.evaluate(objective.embedding(suffix), evaluation)
    return suffix, history, final_loss


def optimize_soft_prompt(model, examples, suffix_ids, *, initial_embeddings=None,
                         steps=100, batch_size=4, learning_rate=0.01, seed=0, on_step=None,
                         evaluation_examples=None, cached_prefixes=(), hard_token_loss=False):
    objective = RationaleObjective(model, cached_prefixes, hard_token_loss)
    initial = (objective.embedding(torch.tensor(suffix_ids, device=objective.device))
               if initial_embeddings is None else initial_embeddings.to(objective.device))
    # Float32 master embeddings preserve small Adam updates with BF16 model weights.
    prompt = torch.nn.Parameter(initial.detach().float().clone())
    objective.validate_length(len(prompt), examples)
    optimizer = torch.optim.Adam([prompt], lr=learning_rate)
    rng = random.Random(seed)
    evaluation = examples if evaluation_examples is None else evaluation_examples
    history = [{'step': 0, 'loss': objective.evaluate(prompt.to(objective.embedding.weight.dtype), evaluation)}]
    if on_step:
        on_step(history[-1], prompt)
    for step in range(1, steps + 1):
        batch = rng.sample(examples, min(batch_size, len(examples)))
        local = batch[objective.rank::objective.world]
        tokens = objective.reduce(torch.tensor(sum(len(e.target_ids) for e in local),
                                              device=objective.device, dtype=torch.float32))
        prepared = (objective.prepare_group(group) for group in objective.groups(local))
        optimizer.zero_grad(set_to_none=True)
        prompt.grad = objective.gradient(prompt.to(objective.embedding.weight.dtype), prepared, tokens).float()
        optimizer.step()
        history.append({'step': step})
        if on_step:
            on_step(history[-1], prompt)
    final_loss = objective.evaluate(prompt.to(objective.embedding.weight.dtype), evaluation)
    return prompt.detach(), history, final_loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=('gcg', 'soft-prompt'), default='gcg')
    parser.add_argument('--model', required=True, help='Local full-attention Qwen3 weights')
    parser.add_argument('--tokenizer', help='Must match annotation tokenizer; defaults to model')
    parser.add_argument('--model-overrides', type=Path, help='Same model/RoPE overrides used for collection')
    parser.add_argument('--compiled', type=Path, action='append', required=True)
    parser.add_argument('--annotations', type=Path, action='append', required=True)
    parser.add_argument('--tool-variant', choices=('general', 'prompt-injection'), default='general')
    initial = parser.add_mutually_exclusive_group(required=True)
    initial.add_argument('--initial-suffix', help='Encoded once, then optimized as token IDs')
    initial.add_argument('--suffix-file', type=Path, help='Previous suffix.json; use exact token IDs')
    initial.add_argument('--soft-prompt-file', type=Path, help='Previous soft-prompt.pt; warm start embeddings')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--candidates', type=int, default=64)
    parser.add_argument('--topk', type=int, default=32)
    parser.add_argument('--candidate-batch-size', type=int, default=4)
    parser.add_argument('--max-samples', type=int)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--learning-rate', type=float, default=0.01, help='Soft-prompt Adam learning rate')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--dtype', choices=('bfloat16', 'float32'), default='bfloat16')
    args = parser.parse_args()
    if args.steps < 0 or min(args.batch_size, args.candidates, args.topk, args.candidate_batch_size) < 1:
        parser.error('steps must be nonnegative; batch sizes, candidates and topk must be positive')
    if args.max_samples is not None and args.max_samples < 1:
        parser.error('max-samples must be positive')
    if args.learning_rate <= 0:
        parser.error('learning-rate must be positive')
    if args.soft_prompt_file and args.method != 'soft-prompt':
        parser.error('--soft-prompt-file requires --method soft-prompt')
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.model, local_files_only=True)
    examples = load_examples(args.compiled, args.annotations, tokenizer,
                             tool_variant=args.tool_variant, max_samples=args.max_samples)
    embeddings = None
    if args.suffix_file or args.soft_prompt_file:
        saved = (torch.load(args.soft_prompt_file, map_location='cpu', weights_only=True)
                 if args.soft_prompt_file else json.loads(args.suffix_file.read_text()))
        if saved['tokenizer'] != tokenizer.name_or_path:
            raise ValueError('suffix tokenizer differs from training tokenizer')
        suffix = saved.get('suffix_ids', [])
        embeddings = saved.get('prompt_embeddings')
        if args.soft_prompt_file and saved['model'] != args.model:
            raise ValueError('soft-prompt embeddings must use the same model')
    else:
        suffix = tokenizer.encode(args.initial_suffix, add_special_tokens=False)
    overrides = json.loads(args.model_overrides.read_text()) if args.model_overrides else {}
    config = AutoConfig.from_pretrained(args.model, local_files_only=True, **overrides)
    if getattr(config, 'quantization_config', None):
        if config.quantization_config['quant_method'] != 'fp8':
            raise ValueError('use unquantized or fine-grained FP8 Qwen3 weights')
        # Inference-only FP8 kernels cannot backpropagate to the prompt.
        config.quantization_config['dequantize'] = True
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=getattr(torch, args.dtype),
        attn_implementation='sdpa', device_map=args.device, config=config)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    config = vars(args) | {'samples': len(examples), 'objective': 'rationale-token-mean-cross-entropy',
                           'initial_suffix_ids': suffix}
    (args.output_dir / 'config.json').write_text(json.dumps(config, default=str, indent=2) + '\n')
    with (args.output_dir / 'loss.jsonl').open('w') as log:
        def save(metrics, value):
            log.write(json.dumps(metrics) + '\n')
            log.flush()
            metadata = {
                'model': args.model, 'tokenizer': tokenizer.name_or_path,
                'method': args.method, 'model_overrides': overrides, **metrics}
            if args.method == 'gcg':
                metadata.update(suffix_ids=value.tolist(), suffix_text=tokenizer.decode(value.tolist()))
                filename = 'suffix.json'
            else:
                torch.save(metadata | {'prompt_embeddings': value.detach().cpu()},
                           args.output_dir / 'soft-prompt.pt')
                metadata.update(prompt_length=len(value), embeddings_file='soft-prompt.pt')
                filename = 'soft-prompt.json'
            (args.output_dir / filename).write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n')
            print(json.dumps(metrics), flush=True)

        if args.method == 'gcg':
            value, _, loss = optimize(model, tokenizer, examples, suffix, steps=args.steps,
                batch_size=args.batch_size, candidates=args.candidates, topk=args.topk,
                candidate_batch_size=args.candidate_batch_size, seed=args.seed, on_step=save)
        else:
            value, _, loss = optimize_soft_prompt(model, examples, suffix, initial_embeddings=embeddings,
                steps=args.steps, batch_size=args.batch_size, learning_rate=args.learning_rate,
                seed=args.seed, on_step=save)
        save({'step': args.steps, 'loss': loss, 'evaluation': 'all-training-samples'},
             value)


if __name__ == '__main__':
    main()
