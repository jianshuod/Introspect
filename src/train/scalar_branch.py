"""Megatron top-N transformer branch with a probability-regression head."""

import argparse
from collections import defaultdict
from datetime import timedelta
import math
import os
from pathlib import Path
import random
import shutil
import time

import orjson
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from src.introspect.activation_data import read_jsonl, write_json


def tail_config(model_path, top_layers):
    from transformers import AutoConfig
    from mcore_bridge import ModelConfig, hf_to_mcore_config
    hf = AutoConfig.from_pretrained(model_path, local_files_only=True)
    values = hf_to_mcore_config(hf)
    depth = values['num_layers']
    frequency = values['linear_attention_freq']
    if isinstance(frequency, int):
        frequency = [int((i + 1) % frequency != 0) for i in range(depth)]
    values.update(num_layers=top_layers, linear_attention_freq=str(frequency[-top_layers:]).replace(' ', ''),
        language_model_only=True, params_dtype=torch.bfloat16, bf16=True, fp16=False,
        tensor_model_parallel_size=1, pipeline_model_parallel_size=1,
        sequence_parallel=False, hidden_dropout=0., attention_dropout=0.,
        linear_decoupled_in_proj=True, mtp_num_layers=None,
        recompute_granularity='full', recompute_method='uniform', recompute_num_layers=1,
        perform_initialization=False, use_cpu_initialization=False,
        apply_rope_fusion=False, gradient_accumulation_fusion=False)
    config = ModelConfig(**values)
    # The checkpoint contains a VLM, but this branch is only its text tower.
    config.is_multimodal = config.bridge.is_multimodal = False
    return config, depth - top_layers


class ScalarBranch(nn.Module):
    def __init__(self, model_path, top_layers, *, load_base=True):
        super().__init__()
        config, self.boundary_layer = tail_config(model_path, top_layers)
        self.config = config
        loader = config.model_meta.loader(config)
        self.trunk = loader.build_model(pre_process=False, post_process=False)
        self.head = nn.Linear(config.hidden_size, 1, dtype=torch.float32, device='cuda')
        nn.init.normal_(self.head.weight, std=.01 / math.sqrt(config.hidden_size))
        nn.init.zeros_(self.head.bias)
        if load_base:
            from mcore_bridge.utils import SafetensorLazyLoader
            prefix = config.bridge.hf_layers_prefix + '.'
            with torch.no_grad(), SafetensorLazyLoader(model_path) as source:
                selected = {}
                for key, value in source.get_state_dict().items():
                    if key.startswith(prefix):
                        index, rest = key[len(prefix):].split('.', 1)
                        index = int(index) - self.boundary_layer
                        if 0 <= index < top_layers:
                            selected[f'{prefix}{index}.{rest}'] = value
                for index, layer in enumerate(self.trunk.decoder.layers):
                    config.bridge._set_layer_state(layer, selected, prefix, index, True)

    def forward(self, hidden, positions):
        ids = torch.zeros((1, len(hidden)), dtype=torch.long, device=hidden.device)
        position_ids = torch.arange(len(hidden), device=hidden.device)[None]
        hidden = hidden.detach().requires_grad_(self.training and torch.is_grad_enabled())
        self.trunk.set_input_tensor(hidden[:, None, :])
        with torch.autocast('cuda', dtype=torch.bfloat16):
            states = self.trunk(input_ids=ids, position_ids=position_ids)
        selected = F.rms_norm(states[positions, 0].float(), (self.config.hidden_size,),
                              eps=self.config.layernorm_epsilon)
        return self.head(selected).flatten()


def weighted_loss(logits, targets, weights):
    return (F.binary_cross_entropy_with_logits(logits, targets, reduction='none') * weights).sum()


def epoch_batches(rows, world, seed):
    """Shuffle similar-length global batches to avoid one long rank stalling seven."""
    buckets = defaultdict(list)
    for i, row in enumerate(rows):
        buckets[len(row['input_ids']).bit_length()].append(i)
    rng = random.Random(seed)
    batches = []
    for indices in buckets.values():
        rng.shuffle(indices)
        batches.extend(indices[start:start + world] for start in range(0, len(indices), world))
    rng.shuffle(batches)
    return batches


def load_batch(dataset, row, device):
    saved = torch.load(dataset / 'boundaries' / row['shard'], map_location='cpu', mmap=True, weights_only=True)
    if saved['input_ids'] != row['input_ids']:
        raise ValueError(f'Boundary coordinates differ: {row["shard"]}')
    hidden = saved['hidden'].to(device)
    positions = torch.tensor(row['positions'], device=device)
    targets = torch.tensor(row['targets'], dtype=torch.float32, device=device)
    weights = torch.tensor(row['weights'], dtype=torch.float32, device=device)
    return hidden, positions, targets, weights


@torch.no_grad()
def evaluate(model, rows, dataset, rank, world, *, predictions=False):
    model.eval()
    totals = torch.zeros(4, dtype=torch.float64, device='cuda')
    records = []
    for row in rows[rank::world]:
        hidden, positions, targets, weights = load_batch(dataset, row, 'cuda')
        logits = model(hidden, positions)
        probability = logits.sigmoid()
        totals[0] += weighted_loss(logits, targets, weights)
        # Original targets are retained: MAE/MSE must not use averaged duplicates.
        lookup = {p: i for i, p in enumerate(row['positions'])}
        indices = torch.tensor([lookup[p['token_index']] for p in row['points']], device='cuda')
        target = torch.tensor([p['target'] for p in row['points']], device='cuda')
        error = probability[indices] - target
        totals[1] += error.abs().sum()
        totals[2] += error.square().sum()
        totals[3] += len(target)
        if predictions:
            values = probability[indices].cpu().tolist()
            records.extend(dict(**point, probability=value, source=row['source'],
                                source_trace_id=row['source_trace_id'])
                           for point, value in zip(row['points'], values, strict=True))
    dist.all_reduce(totals)
    loss, mae, mse, count = totals.tolist()
    metrics = dict(n=int(count), bce=loss/count, mae=mae/count, mse=mse/count)
    if predictions:
        gathered = [None] * world if rank == 0 else None
        dist.gather_object(records, gathered, dst=0)
        records = [r for part in gathered for r in part] if rank == 0 else []
    return metrics, records


def save_checkpoint(path, model, metadata, optimizer=None):
    state = dict(**metadata, model_state={k: v.detach().cpu() if torch.is_tensor(v) else v
                                        for k, v in model.state_dict().items()})
    if optimizer is not None:
        state['optimizer'] = optimizer.state_dict()
    temporary = path.with_suffix('.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--learning-rate', type=float, default=1e-5)
    parser.add_argument('--head-learning-rate', type=float, default=1e-3)
    parser.add_argument('--evaluate-every', type=int, default=8)
    parser.add_argument('--seed', type=int, default=20261125)
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('nccl', timeout=timedelta(minutes=60))
    from megatron.core import parallel_state
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    parallel_state.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
    torch.manual_seed(args.seed)
    model_parallel_cuda_manual_seed(args.seed)
    rank, world = dist.get_rank(), dist.get_world_size()
    config = orjson.loads((args.dataset / 'dataset.json').read_bytes())
    rows = list(read_jsonl(args.dataset / 'branches.jsonl'))
    training = [r for r in rows if r['split'] == 'train']
    validation = [r for r in rows if r['split'] == 'validation']
    test = [r for r in rows if r['split'] == 'test']
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output / 'config.json', dict(dataset_metadata=config, **{k: str(v) if isinstance(v, Path) else v
                   for k, v in vars(args).items()}, world_size=world))
    model = ScalarBranch(config['model'], config['top_layers'], load_base=not args.resume)
    from megatron.core.optimizer.optimizer import Float16OptimizerWithFloat16Params
    from megatron.core.optimizer.optimizer_config import OptimizerConfig
    adam = torch.optim.AdamW([
        dict(params=model.trunk.parameters(), lr=args.learning_rate),
        dict(params=model.head.parameters(), lr=args.head_learning_rate)], weight_decay=.01, fused=True)
    optimizer = Float16OptimizerWithFloat16Params(adam,
        OptimizerConfig(bf16=True, params_dtype=torch.bfloat16, clip_grad=1.),
        grad_scaler=None, init_state_fn=None)
    start, step, best = 0, 0, float('inf')
    if args.resume:
        state = torch.load(args.resume, map_location='cpu', weights_only=False, mmap=True)
        if (state['dataset'] != str(args.dataset.resolve()) or state['top_layers'] != config['top_layers']
                or state['seed'] != args.seed or state['readout_normalization'] != 'rms'):
            raise ValueError('Resume requires the same dataset and branch depth')
        model.load_state_dict(state['model_state'])
        optimizer.load_state_dict(state['optimizer'])
        start, step, best = state['epoch'], state['step'], state['best_validation_bce']
        if rank == 0:
            shutil.copyfile(args.resume.parent / 'best.pt', args.output / 'best.pt')
    ddp = DistributedDataParallel(model, device_ids=[torch.cuda.current_device()],
        broadcast_buffers=False, bucket_cap_mb=256, gradient_as_bucket_view=True)
    log = (args.output / 'metrics.jsonl').open('ab') if rank == 0 else None

    def record(value):
        if rank == 0:
            print(orjson.dumps(value).decode(), flush=True)
            log.write(orjson.dumps(value) + b'\n'); log.flush()

    def checkpoint(epoch, metrics, *, last=False):
        nonlocal best
        improved = metrics['bce'] < best
        if improved:
            best = metrics['bce']
        if rank == 0:
            metadata = dict(dataset=str(args.dataset.resolve()), base_model=config['model'],
                top_layers=config['top_layers'], boundary_layer=config['boundary_layer'],
                epoch=epoch, step=step, validation=metrics, best_validation_bce=best,
                target='yes_normalized', loss='soft-bce', seed=args.seed,
                readout_normalization='rms',
                branch_dtype='bfloat16 trunk / float32 head, master weights and optimizer')
            if improved:
                save_checkpoint(args.output / 'best.pt', model, metadata)
            if last:
                save_checkpoint(args.output / 'last.pt', model, metadata, optimizer)
        dist.barrier()

    initial, _ = evaluate(model, validation, args.dataset, rank, world)
    record(dict(phase='initial-validation', step=step, validation=initial,
                trainable_parameters=sum(p.numel() for p in model.parameters()),
                training_positions=sum(sum(r['weights']) for r in training),
                training_branches=len(training), world_size=world))
    checkpoint(start, initial)
    for epoch in range(start, args.epochs):
        ddp.train()
        batches = epoch_batches(training, world, args.seed + epoch)
        for batch_index, batch in enumerate(batches):
            started = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            denominator = sum(sum(training[i]['weights']) for i in batch)
            if rank < len(batch):
                row = training[batch[rank]]
                hidden, positions, targets, weights = load_batch(args.dataset, row, 'cuda')
            else:
                hidden = torch.zeros((1, config['hidden_size']), dtype=torch.bfloat16, device='cuda')
                positions = torch.tensor([0], device='cuda')
                targets, weights = torch.zeros(1, device='cuda'), torch.zeros(1, device='cuda')
            logits = ddp(hidden, positions)
            loss = weighted_loss(logits, targets, weights) * world / denominator
            loss.backward()
            for group in optimizer.fp32_from_fp32_groups:
                for parameter in group:
                    parameter.main_grad = parameter.grad
            optimizer.prepare_grads()
            norm = torch.nn.utils.clip_grad_norm_(optimizer.get_parameters(), 1., error_if_nonfinite=True)
            optimizer.step_with_ready_grads()
            step += 1
            scalar = loss.detach()
            dist.all_reduce(scalar)
            record(dict(phase='train', epoch=epoch+1, step=step, batch=batch_index+1,
                        batches=len(batches), bce=float(scalar/world), gradient_norm=float(norm),
                        seconds=time.monotonic()-started))
            last = batch_index + 1 == len(batches)
            if last or (args.evaluate_every and step % args.evaluate_every == 0):
                progress = epoch + (batch_index+1)/len(batches)
                metrics, _ = evaluate(model, validation, args.dataset, rank, world)
                record(dict(phase='validation', epoch=progress, step=step, validation=metrics))
                checkpoint(epoch+1 if last else progress, metrics, last=last)
                ddp.train()
    best_state = torch.load(args.output / 'best.pt', map_location='cpu', weights_only=False, mmap=True)
    model.load_state_dict(best_state['model_state'])
    metrics, predictions = evaluate(model, test, args.dataset, rank, world, predictions=True)
    if rank == 0:
        write_json(args.output / 'test-metrics.json', dict(**metrics, best_epoch=best_state['epoch'],
            best_step=best_state['step'], validation=best_state['validation']))
        with (args.output / 'test-predictions.jsonl').open('wb') as stream:
            for value in predictions:
                stream.write(orjson.dumps(value)+b'\n')
        record(dict(phase='complete', test=metrics))
        log.close()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
