"""Computational teacher-rationale loss; no generation or LLM judge."""

import argparse
import json
import math
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers import AutoTokenizer

from src.introspect.gcg import cache_from_tensors
from src.introspect.kv_suffix import unpack_kv_suffix


def conditional_loss(model, frozen_prefix, state, targets):
    embedding = model.get_input_embeddings()
    value = state['value'].to(device=embedding.weight.device, dtype=embedding.weight.dtype)
    labels = torch.tensor(targets, device=embedding.weight.device)
    if state['method'] == 'kv-suffix':
        c, slots = model.config, state['kv_slots']
        kv, query = unpack_kv_suffix(value, (c.num_hidden_layers, 2, slots, c.num_key_value_heads,
                                           c.head_dim), c.hidden_size)
        prefix = frozen_prefix[0][0].shape[2]
        positions = torch.arange(prefix, prefix + slots, device=value.device)[None]
        cos, sin = model.model.rotary_emb(query[None], positions)
        tensors = []
        for layer, (keys, values) in enumerate(frozen_prefix):
            key = kv[layer, 0].permute(1, 0, 2)[None]
            half = torch.cat((-key[..., c.head_dim // 2:], key[..., :c.head_dim // 2]), dim=-1)
            key = key * cos[:, None] + half * sin[:, None]
            val = kv[layer, 1].permute(1, 0, 2)[None]
            tensors.append((torch.cat((keys, key), dim=2), torch.cat((values, val), dim=2)))
        past = cache_from_tensors(c, tensors)
        inputs = torch.cat((query, embedding(labels[:-1])))
    elif state['method'] == 'soft-prompt':
        past = cache_from_tensors(model.config, frozen_prefix)
        inputs = torch.cat((value, embedding(labels[:-1])))
    else:
        raise ValueError('Rationale NLL requires a soft prompt or KV-suffix')
    logits = model(inputs_embeds=inputs[None], past_key_values=past, use_cache=False,
                   logits_to_keep=len(targets)).logits[0]
    return F.cross_entropy(logits.float(), labels, reduction='sum')


def main():
    from src.introspect.hf_fp8_eval import load_native_model, MODEL
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--checkpoints', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('nccl')
    model, fp8_count = load_native_model()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    data = torch.load(args.cache, map_location='cpu', weights_only=False)
    states = []
    for path in args.checkpoints:
        saved = torch.load(path, map_location='cpu', weights_only=True)
        if saved['model'] != MODEL:
            raise ValueError('Readout and fixed base model differ')
        states.append({'method': saved['method'], 'value': saved['value'].to(
            device=model.device, dtype=model.get_input_embeddings().weight.dtype),
            'kv_slots': saved['kv_slots'] if saved['method'] == 'kv-suffix' else None})
    totals = torch.zeros(len(states), 3, device=model.device, dtype=torch.float64)
    records = []
    started = time.monotonic()
    with torch.no_grad():
        for index, (trace, position, targets) in enumerate(data['validation']):
            if index % dist.get_world_size() != dist.get_rank():
                continue
            ids = torch.tensor(data['tokens'][trace][:position + 1], device=model.device)[None]
            cache = model.model(ids, use_cache=True).past_key_values
            frozen = tuple((layer.keys, layer.values) for layer in cache.layers)
            targets = tuple(targets) + (tokenizer.eos_token_id,)
            for slot, state in enumerate(states):
                loss = conditional_loss(model, frozen, state, targets).item()
                totals[slot] += torch.tensor([loss, len(targets), 1], device=model.device)
                records.append({'checkpoint': str(args.checkpoints[slot]), 'trace_id': trace,
                                'token_index': position, 'loss_sum': loss, 'tokens': len(targets)})
    dist.all_reduce(totals)
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, records)
    if dist.get_rank() == 0:
        results = []
        for path, (loss, tokens, cases) in zip(args.checkpoints, totals.tolist()):
            results.append({'checkpoint': str(path), 'positions': int(cases), 'target_tokens': int(tokens),
                            'nll': loss / tokens, 'perplexity': math.exp(loss / tokens)})
        report = {'metric': 'teacher-rationale+EOS token crossentropy', 'teacher_forcing': True,
                  'generation': False, 'LLM_judge': False, 'native_fp8': True,
                  'fp8_weight_elements': fp8_count, 'base_model': MODEL, 'cache': str(args.cache),
                  'normalization': 'sum valid target-token loss / total valid target tokens',
                  'prefix_reuse': 'one frozen native prefix prefill per case, shared across all checkpoints',
                  'seconds': time.monotonic() - started, 'results': results,
                  'per_case': [row for part in gathered for row in part]}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
        print(json.dumps(results), flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
