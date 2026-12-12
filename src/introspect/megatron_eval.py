"""Teacher-free greedy readout of soft prompts and learned KV on the same BF16 base."""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from transformers import AutoTokenizer

from src.introspect.megatron_prompt import initialize, MegatronObjective, MegatronKVObjective
from src.introspect.rationale_data import RationaleExample


@torch.no_grad()
def generate_records(model, tokenizer, state, cache):
    options = dict(micro_batch=8, prefix_tokens=32768, tail_tokens=16384)
    if state['method'] == 'kv-suffix':
        objective = MegatronKVObjective(model, slots=state['kv_slots'], **options)
    elif state['method'] == 'soft-prompt':
        objective = MegatronObjective(model, suffix_length=len(state['value']), **options)
    else:
        raise ValueError('Megatron replay requires a soft prompt or KV-suffix')
    # Recompute visible prefixes for this independent replay; never read future KV or references.
    trace_rank = {trace: i % dist.get_world_size()
                  for i, trace in enumerate(sorted({row[0] for row in cache['generation']}))}
    selected = [row for row in cache['generation'] if trace_rank[row[0]] == dist.get_rank()]
    examples = [RationaleExample(cache['tokens'][trace], index, (), trace) for trace, index, _ in selected]
    generated = objective.generate(state['value'].to(objective.device), examples, [tokenizer.eos_token_id])
    rows = []
    for trace, index, reference in selected:
        ids = generated[trace, index]
        rows.append({'trace_id': trace, 'token_index': index,
                     **cache['generation_metadata'][trace, index],
                     'reference': tokenizer.decode(reference), 'generation': tokenizer.decode(ids),
                     'generated_ids': ids, 'terminated': ids[-1] == tokenizer.eos_token_id,
                     'context_tail': tokenizer.decode(cache['tokens'][trace][:index + 1][-256:])})
    collected = [None] * dist.get_world_size()
    dist.all_gather_object(collected, rows)
    rows = [row for part in collected for row in part]
    order = {(trace, index): i for i, (trace, index, _) in enumerate(cache['generation'])}
    return sorted(rows, key=lambda row: order[row['trace_id'], row['token_index']])


def main():
    from src.introspect.megatron_train import load_model, MODEL
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--checkpoints', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('nccl')
    initialize(20261030)
    if dist.get_rank() == 0:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / 'config.json').write_text(json.dumps({
            'backend': 'megatron-bfloat16', 'native_fp8': False, 'model': MODEL,
            'cache': str(args.cache), 'checkpoints': list(map(str, args.checkpoints)),
            'teacher_inputs': False, 'original_prefix_recomputed': True}, indent=2) + '\n')
    model = load_model()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    cache = torch.load(args.cache, map_location='cpu', weights_only=False)
    for path in args.checkpoints:
        state = torch.load(path, map_location='cpu', weights_only=True)
        rows = generate_records(model, tokenizer, state, cache)
        if dist.get_rank() == 0:
            name = path.parent.name + '-' + path.stem + '-generations.json'
            (args.output / name).write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n')
            print(json.dumps({'checkpoint': str(path), 'count': len(rows),
                              'terminated': sum(row['terminated'] for row in rows)}), flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
