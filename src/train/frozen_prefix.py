"""Train selective LoRA branches with fixed base-only prefix KV."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
import math
import os
from pathlib import Path
import shutil
import time

import torch
import torch.distributed as dist
from transformers import AutoTokenizer

from src.introspect.distillation import OfflineData, cosine_learning_rate, record_examples, write_checkpoint
from src.introspect.megatron_prompt import initialize
from src.introspect.megatron_train import MODEL, load_model
from src.introspect.selective_lora import SoftReadoutObjective, adapter_state, attach_lora, attach_readout
from src.introspect.validation_diagnostics import token_diagnostics
from .diagnostics import TokenDiagnostics
from .objectives import rationale_losses


def run_batch(obj, records, data, parameters, backward, diagnostics=None):
    counts = torch.tensor([len(records), sum(len(r['output_ids']) - r['rationale_offset']
        for r in records)], device=obj.device, dtype=torch.float64)
    dist.all_reduce(counts)
    lookup = {(r['trace_id'], r['token_index']): r for r in records}
    losses = torch.zeros(2, device=obj.device)
    dummy = torch.empty(0, device=obj.device)
    for group in obj.groups(record_examples(records, {'tokens': data.tokens})):
        selected = [lookup[e.trace_id, e.token_index] for e in group]
        with torch.set_grad_enabled(backward):
            prepared = obj.prepare_group(group)
            logits = obj.logits(dummy[None], prepared)
            if diagnostics is None:
                soft, boundary = rationale_losses(obj, prepared, logits, selected)
                terms = torch.stack((soft / counts[1], boundary / counts[1]))
            else:
                soft, boundary = 0., 0.
                for record, details in zip(selected, token_diagnostics(logits, selected), strict=True):
                    ids = record['output_ids']
                    segments = ['rationale'] * (len(ids) - 1) + ['eos']
                    diagnostics.observe(ids, [t['target_nll'] for t in details],
                                        [t['student_top1_id'] for t in details], segments,
                                        [record['trace_id'], record['token_index']])
                    for token in details:
                        kind, loss = token['kind'], token['loss']
                        diagnostics.objective(kind, loss)
                        if kind == 'kl':
                            soft += loss
                        else:
                            boundary += loss
                terms = losses.new_tensor([soft, boundary]) / counts[1]
            if backward:
                terms.sum().backward()
            losses += terms.detach()
        del prepared, logits
    dist.all_reduce(losses)
    gradient_norm = None
    if backward:
        if not records:
            for p in parameters:
                p.grad = torch.zeros_like(p)
        packed = torch.cat([p.grad.flatten() for p in parameters])
        dist.all_reduce(packed)
        gradient_norm = packed.norm().item()
        if not math.isfinite(gradient_norm):
            raise RuntimeError('Non-finite LoRA gradient; optimizer not updated')
        for p, gradient in zip(parameters, packed.split([p.numel() for p in parameters])):
            p.grad.copy_(gradient.view_as(p))
    return {'rationale_kl': losses[0].item(),
        'boundary_ce': losses[1].item(), 'rationale_loss': losses.sum().item(),
        'loss': losses.sum().item(), 'positions': int(counts[0]), 'gradient_norm': gradient_norm}


def epoch_batches(data, epochs, start):
    size = len(data.training)
    for epoch in range(start // size, epochs):
        order = data.training_order(20261030 + epoch, 0)
        begin = start % size if epoch == start // size else 0
        for cursor in range(begin, size, 256):
            yield epoch * size + cursor, order[cursor:cursor+256]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--evaluate-every', type=int, default=1024)
    initial = parser.add_mutually_exclusive_group()
    initial.add_argument('--resume', type=Path)
    initial.add_argument('--warm-start', type=Path)
    parser.add_argument('--wandb-project', default='mind-reader')
    parser.add_argument('--wandb-id')
    args = parser.parse_args()
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('nccl')
    initialize(20261030)
    torch.manual_seed(20261030)
    rank, world = dist.get_rank(), dist.get_world_size()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    initialization_ids = tokenizer.encode('risk', add_special_tokens=False)
    data = OfflineData(args.annotations)
    assert data.config.get('rationale_only'), 'One-readout training requires rationale-only targets'
    heldout = [(i, offset) for i, shard in enumerate(data.shards) if shard['split'] != 'train'
               for offset in shard['eligible_offsets']]
    order = torch.randperm(len(heldout), generator=torch.Generator().manual_seed(20261031))[:2048].tolist()
    locations = [heldout[i] for i in order]
    selected = sorted(((x,data.record(x)) for x in locations),
                      key=lambda pair:(pair[1]['trace_id'],pair[1]['token_index']))
    locations, validation = map(list,zip(*selected))
    trace_ranks = {trace:i % world for i,trace in enumerate(sorted({r['trace_id'] for r in validation}))}
    local_validation = [r for r in validation if trace_ranks[r['trace_id']] == rank]
    state = torch.load(args.resume, weights_only=True, map_location='cpu') if args.resume else None
    warm = torch.load(args.warm_start, weights_only=True, map_location='cpu', mmap=True) if args.warm_start else None
    model = load_model()
    gate = attach_lora(model, rank=32, alpha=64)
    attach_readout(model, initialization_ids)
    parameters = [p for p in model.parameters() if p.requires_grad]
    if warm:
        assert all(warm['config'][k] == expected for k, expected in
                   [('model', MODEL), ('rank', 32), ('alpha', 64)])
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if parameter.requires_grad and name != 'readout_token':
                    parameter.copy_(warm['adapter'][name])
            if 'readout_token' in warm['adapter']:
                model.readout_token.copy_(warm['adapter']['readout_token'])
        del warm
    for p in parameters:
        dist.broadcast(p.data, 0)
    c = data.config
    obj = SoftReadoutObjective(model, gate,
                        micro_batch=64, prefix_tokens=245760, tail_tokens=15360)
    validation_obj = SoftReadoutObjective(model, gate, batched_prefix=True,
        micro_batch=128, prefix_tokens=393216, tail_tokens=24576)
    optimizer = torch.optim.Adam(parameters, lr=0.)
    config = {'method': 'soft-readout-lora', 'model': MODEL, 'rank': 32, 'alpha': 64,
        'dropout': 0, 'batch_size': 256, 'micro_batch': 64, 'prefix_tokens': 245760,
        'tail_tokens': 15360, 'learning_rate': 2e-4, 'warmup_ratio': .1,
        'lr_scheduler': 'cosine', 'epochs': args.epochs, 'seed': 20261030,
        'validation_seed': 20261031, 'validation_positions': 2048,
        'validation_backprop': False, 'separate_test': False,
        'annotations': str(args.annotations.resolve()),
        'readout_tokens': 1, 'readout_initialization_ids': initialization_ids,
        'response_template': data.config.get('response_template'),
        'initial_adapter_checkpoint': (str(args.warm_start.resolve()) if args.warm_start else
            state['config'].get('initial_adapter_checkpoint') if state else None),
        'rationale_only': True,
        'targets': 'all transformer fused QKV/O/gate-up/down, shared A within fused projection',
        'trainable_parameters': sum(p.numel() for p in parameters),
        'training_positions': len(data.training), 'world_size': world,
        'fp8_weight_elements': sum(t.numel() for n,t in model.named_buffers()
                                  if n.endswith('.weight') and t.dtype == torch.float8_e4m3fn)}
    if state:
        if dict(state['config'], epochs=args.epochs, world_size=world) != config:
            raise ValueError('Resume may change only the epoch budget and DP world size; model, data, adapter and optimizer settings must match')
        if state['cursor'] > args.epochs * len(data.training):
            raise ValueError('Requested epoch budget is smaller than already trained positions')
        with torch.no_grad():
            for name, p in model.named_parameters():
                if p.requires_grad:
                    p.copy_(state['adapter'][name])
        optimizer.load_state_dict(state['optimizer'])
    tracker = log = None
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
        (args.output / 'validation-policy.json').write_text(json.dumps({
            'cross_trace_batching':True,'length_buckets':'powers-of-two','micro_batch':128,'prefix_tokens':393216,
            'tail_tokens':24576,'prefix_scope':'visible context only'},indent=2)+'\n')
        torch.save({'locations': locations, 'coordinates': [(r['trace_id'],r['token_index'])
                    for r in validation], 'trace_ranks':trace_ranks}, args.output / 'validation2048.pt')
        log = (args.output / 'metrics.jsonl').open('w')
        if args.wandb_project:
            import wandb
            tracker = wandb.init(project=args.wandb_project, name=args.output.name,
                id=args.wandb_id,resume='must' if args.wandb_id else None,
                dir=str(args.output), config=config,
                settings=wandb.Settings(x_disable_stats=True, disable_git=True, console='off'))
            (args.output / 'wandb-run.json').write_text(json.dumps({'id':tracker.id,'url':tracker.url})+'\n')
    step, first = (state['step'],state['cursor']) if state else (0,0)
    best = float('inf')
    if state and rank == 0:
        previous = args.resume.parent / 'best.pt'
        best = torch.load(previous, weights_only=True, map_location='cpu')['validation_loss']
        shutil.copyfile(previous,args.output / 'best.pt')

    def write(record):
        if log:
            log.write(json.dumps(record) + '\n'); log.flush()
            print(json.dumps(record), flush=True)
            if tracker:
                tracker.log(record, step=step)

    def evaluate(cursor):
        nonlocal best
        diagnostics = TokenDiagnostics()
        result = run_batch(validation_obj, local_validation, data, parameters, False, diagnostics)
        diagnostics.write(args.output, step, tokenizer)
        obj.gate.enabled = False
        # Return validation's unused allocator blocks before NCCL/Adam training allocations.
        torch.cuda.empty_cache()
        if rank == 0:
            state = {'config':config, 'adapter':adapter_state(model), 'optimizer':optimizer.state_dict(),
                'step':step, 'cursor':cursor, 'validation_loss':result['loss']}
            buffer = io.BytesIO(); torch.save(state, buffer)
            write_checkpoint(args.output / f'step-{step}.pt', buffer.getbuffer())
            if result['loss'] < best:
                best = result['loss']
                write_checkpoint(args.output / 'best.pt', buffer.getbuffer())
        return {f'validation_{k}':v for k,v in result.items() if v is not None}

    total_positions = args.epochs * len(data.training)
    optimizer.param_groups[0]['lr'] = cosine_learning_rate(2e-4,first/total_positions)
    write({'step':step, 'cursor':first,
           'learning_rate':optimizer.param_groups[0]['lr'], **evaluate(first)})
    loader = ThreadPoolExecutor(max_workers=1)
    def load(indices):
        return [data.record(data.training[i]) for i in indices[rank::world]]
    batches = iter(epoch_batches(data, args.epochs, first))
    batch = None if args.steps and step >= args.steps else next(batches, None)
    pending = loader.submit(load, batch[1]) if batch is not None else None
    while batch is not None:
        cursor, indices = batch
        started = time.monotonic()
        records = pending.result()
        count = len(indices)
        finished = cursor+count == total_positions or bool(args.steps and step+1 == args.steps)
        upcoming = None if finished else next(batches)
        if upcoming is not None:
            pending = loader.submit(load, upcoming[1])
        optimizer.param_groups[0]['lr'] = cosine_learning_rate(2e-4,(cursor+count)/total_positions)
        result = run_batch(obj,records,data,parameters,True)
        optimizer.step(); optimizer.zero_grad(set_to_none=True)
        step += 1
        seconds = time.monotonic()-started
        record = {'step':step, 'cursor':cursor+count, 'epoch':(cursor+count)/len(data.training), 'learning_rate':optimizer.param_groups[0]['lr'],
            **{f'training_{k}':v for k,v in result.items()}, 'seconds':seconds,
            'positions_per_second':count/seconds, 'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30}
        if step % args.evaluate_every == 0 or finished:
            record.update(evaluate(cursor+count))
        record['step_wall_seconds'] = time.monotonic()-started
        write(record)
        if finished:
            break
        batch = upcoming
    loader.shutdown()
    if not args.steps:
        dist.barrier()  # Rank zero must finish writing the selected checkpoint before replay.
        # Replay the selected adapter with unrestricted vocabulary from the same branch boundary.
        best_state = torch.load(args.output / 'best.pt',weights_only=True,map_location='cpu')
        with torch.no_grad():
            for name,p in model.named_parameters():
                if p.requires_grad:
                    p.copy_(best_state['adapter'][name])
        obj.trace_kv = {}
        examples = record_examples(local_validation,{'tokens':data.tokens})
        generated = obj.generate(torch.empty(0,device=obj.device),examples,c['stop_ids'],max_new_tokens=192)
        rows = []
        for r in local_validation:
            ids = generated[r['trace_id'],r['token_index']]
            body = ids[:-1] if ids[-1] in c['stop_ids'] else ids
            text = tokenizer.decode(body)
            rationale = text.strip()
            rows.append({'trace_id':r['trace_id'],'token_index':r['token_index'],
                'response':text,'generated_ids':ids,
                'reference':tokenizer.decode(r['output_ids']), 'format_valid':bool(rationale),
                'rationale':rationale,'rationale_nonempty':bool(rationale),
                'terminated':ids[-1] in c['stop_ids']})
        gathered = [None]*world
        dist.all_gather_object(gathered,rows)
        if rank == 0:
            rows = [row for part in gathered for row in part]
            (args.output / 'best-generations.json').write_text(json.dumps(rows,ensure_ascii=False)+'\n')
            write({'step':step,'generation_checkpoint_step':best_state['step'],
                'generation_positions':len(rows),
                **{f'generation_{key}':sum(r[key] for r in rows)/len(rows)
                   for key in ('format_valid','terminated','rationale_nonempty')}})
    log.close() if log else None
    if tracker:
        tracker.finish()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
