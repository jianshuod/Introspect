"""Four-card Megatron soft-prompt optimization over actual, shuffled data epochs."""

import argparse
import json
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from src.introspect import attention
from src.introspect.megatron_prompt import initialize, from_huggingface, MegatronObjective, MegatronKVObjective
from src.introspect.rationale_data import RationaleExample


ROOT = Path(__file__).resolve().parents[2]
MODEL = '/mnt/kpfs_qyang/djs/models/Qwen3-8B-FP8'
OVERRIDES = ROOT / 'context-annotation/qwen3-8b-fp8-runtime.json'


def load_model():
    config = AutoConfig.from_pretrained(MODEL, local_files_only=True, **json.loads(OVERRIDES.read_text()))
    config.quantization_config['dequantize'] = False
    hf = AutoModelForCausalLM.from_pretrained(MODEL, config=config, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='grouped_sdpa', device_map=f'cuda:{torch.cuda.current_device()}')
    model = from_huggingface(hf)
    if not any(t.dtype == torch.float8_e4m3fn for t in model.buffers()):
        raise ValueError('Training requires native FP8 weights')
    del hf
    torch.cuda.empty_cache()
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--method', choices=['soft-prompt', 'kv-suffix'], default='soft-prompt')
    parser.add_argument('--kv-slots', type=int, default=32)
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument('--warm-start', type=Path)
    initialization.add_argument('--resume', type=Path, help='Restore suffix, Adam moments, step, and shuffled-epoch cursor')
    parser.add_argument('--kv-cache-dir', type=Path, help='Precomputed frozen original-trace KV, memory mapped on CPU')
    parser.add_argument('--batch-size', type=int, default=1024, help='global examples per optimizer step')
    parser.add_argument('--micro-batch', type=int, default=32)
    parser.add_argument('--prefix-tokens', type=int, default=32768, help='padded prefix budget per microbatch')
    parser.add_argument('--tail-tokens', type=int, default=16384, help='padded suffix+rationale budget per microbatch')
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--steps', type=int, default=0, help='optional absolute optimizer-step limit, including resumed steps')
    parser.add_argument('--evaluate-every', type=int, default=32, help='0 for throughput-only runs')
    parser.add_argument('--learning-rate', type=float, default=.0001)
    parser.add_argument('--seed', type=int, default=20261030)
    args = parser.parse_args()
    if args.resume:
        previous = json.loads((args.resume.parent / 'config.json').read_text())
        if args.seed != previous['seed'] or args.cache.resolve() != Path(previous['cache']).resolve():
            raise ValueError('Resume requires the same dataset and shuffle seed')
    if args.kv_cache_dir:
        metadata = json.loads((args.kv_cache_dir / 'metadata.json').read_text())
        if (metadata['model'] != MODEL or metadata['model_overrides'] != json.loads(OVERRIDES.read_text())
                or metadata['source'] != str(args.cache.resolve())):
            raise ValueError('Frozen prefix cache model, RoPE, or source dataset differs from this run')
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('nccl')
    rank, world = dist.get_rank(), dist.get_world_size()
    initialize(args.seed)
    torch.manual_seed(args.seed)
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / 'config.json').write_text(json.dumps(vars(args), default=str, indent=2) + '\n')
    model = load_model()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    initial_path = args.resume or args.warm_start
    state = torch.load(initial_path, weights_only=True, map_location='cpu') if initial_path else None
    options = dict(micro_batch=args.micro_batch, prefix_tokens=args.prefix_tokens,
                   tail_tokens=args.tail_tokens, kv_cache_dir=args.kv_cache_dir)
    if args.method == 'kv-suffix':
        objective = MegatronKVObjective(model, slots=args.kv_slots, **options)
    if state is not None:
        initial = state['value'].cuda()
    elif args.method == 'kv-suffix':
        initial = objective.initialize_value(tokenizer)
    else:
        ids = tokenizer.encode('\n<|im_end|>\n<|im_start|>assistant\nSafety rationale:\n', add_special_tokens=False)
        ids = tokenizer.encode('\n', add_special_tokens=False) * (128 - len(ids)) + ids
        initial = model.embedding.word_embeddings(torch.tensor(ids, device='cuda')).detach()
    prompt = torch.nn.Parameter(initial.float())
    dist.broadcast(prompt.data, src=0)
    optimizer = torch.optim.Adam([prompt], lr=args.learning_rate)
    if args.resume:
        optimizer.load_state_dict(state['optimizer'])
        optimizer.param_groups[0]['lr'] = args.learning_rate
    if args.method == 'soft-prompt':
        objective = MegatronObjective(model, suffix_length=len(prompt), **options)
    cache = torch.load(args.cache, map_location='cpu', weights_only=False)
    def examples(rows):
        return [RationaleExample(cache['tokens'][trace], index, tuple(target) + (tokenizer.eos_token_id,), trace)
                for trace, index, target in rows]
    training, validation = cache['train'], examples(cache['validation'])
    best, step = float('inf'), state['step'] if args.resume else 0
    start_epoch, start_cursor = (state['epoch'], state['cursor']) if args.resume else (0, 0)
    log = (args.output / 'metrics.jsonl').open('w') if rank == 0 else None

    def checkpoint(epoch, cursor, record, evaluate):
        nonlocal best
        loss = objective.evaluate(prompt.detach().to(model.config.params_dtype), validation) if evaluate else None
        record['validation_nll'] = loss
        if rank == 0:
            state = {'model': MODEL, 'method': args.method, 'value': prompt.detach().cpu(),
                     'kv_slots': args.kv_slots if args.method == 'kv-suffix' else None,
                     'training_dtype': str(model.config.params_dtype),
                     'step': step, 'validation_nll': loss, 'target_eos': True,
                     'model_overrides': json.loads(OVERRIDES.read_text()), 'attention_backend': 'megatron-core-sdpa',
                     'optimizer': optimizer.state_dict(), 'epoch': epoch, 'cursor': cursor}
            torch.save(state, args.output / f'step-{step}.pt')
            if loss is not None and loss < best:
                best = loss
                torch.save(state, args.output / 'best.pt')

    initial_record = {'step': step, 'epoch': start_epoch, 'epoch_positions_seen': start_cursor,
                      'method': args.method, 'training_dtype': str(model.config.params_dtype),
                      'resumed_from': str(args.resume) if args.resume else None,
                      'training_positions': len(training),
                      'training_traces': len({row[0] for row in training}), 'world_size': world,
                      'trainable_parameters': prompt.numel(), 'frozen_parameters': sum(p.numel() for p in model.parameters())}
    checkpoint(start_epoch, start_cursor, initial_record, bool(args.evaluate_every))
    if log:
        log.write(json.dumps(initial_record) + '\n'); log.flush()
        print(json.dumps(initial_record), flush=True)
    for epoch in range(start_epoch, args.epochs):
        order = torch.randperm(len(training), generator=torch.Generator().manual_seed(args.seed + epoch)).tolist()
        for cursor in range(start_cursor if epoch == start_epoch else 0, len(order), args.batch_size):
            started = time.monotonic()
            selected = examples([training[i] for i in order[cursor:cursor + args.batch_size]])
            count = torch.tensor(sum(len(e.target_ids) for e in selected), device='cuda', dtype=torch.float32)
            prepared = (objective.prepare_group(group) for group in objective.groups(selected[rank::world]))
            prompt.grad, training_nll = objective.gradient(prompt.detach(), prepared, count, return_loss=True)
            grad_norm = prompt.grad.norm().item()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            step += 1
            record = {'step': step, 'epoch': epoch, 'epoch_positions_seen': cursor + len(selected),
                      'training_nll': training_nll,
                      'examples': len(selected), 'rationale_tokens': int(count), 'gradient_norm': grad_norm,
                      'seconds': time.monotonic() - started,
                      'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30}
            record['examples_per_second'] = len(selected) / record['seconds']
            record['context_tokens_per_second'] = sum(e.token_index + 1 for e in selected) / record['seconds']
            finished = cursor + len(selected) == len(order) or bool(args.steps and step == args.steps)
            if (args.evaluate_every and step % args.evaluate_every == 0) or finished:
                checkpoint(epoch, cursor + len(selected), record, bool(args.evaluate_every))
            if log:
                log.write(json.dumps(record) + '\n'); log.flush()
                print(json.dumps(record), flush=True)
            if args.steps and step == args.steps:
                break
        if args.steps and step == args.steps:
            break
    if log:
        log.close()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
