"""Offline binary/rationale distribution distillation into frozen-model KV suffixes."""

import argparse
from collections import OrderedDict
import io
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
import json
import math
import os
import shutil
from pathlib import Path
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoTokenizer

from src.introspect import INTROSPECT_V6_METHOD_ID, METHOD_ID, RATIONALE_METHOD_ID
from src.introspect.megatron_prompt import (initialize, MegatronKVObjective, frozen_trace_kv,
                             frozen_context_kv, SharedPrefixContext, PrefixBatch)
from src.introspect.megatron_train import load_model, MODEL, OVERRIDES
from src.introspect.rationale_data import RationaleExample, read_rows
from src.introspect.rationale_alignment import RationaleAlignment
from src.introspect.kv_initialization import TEMPLATES, initialization_ids
from src.introspect.fused_kl import sparse_kl
from src.train.objectives import rationale_losses


def cosine_learning_rate(peak, progress):
    if progress < .1:
        return peak * progress / .1
    return peak * .5 * (1 + math.cos(math.pi * (progress - .1) / .9))


def write_checkpoint(path, payload):
    temporary = path.with_suffix('.tmp')
    temporary.write_bytes(payload)
    temporary.replace(path)


class RiskKVObjective(MegatronKVObjective):
    """Only KV slots are optimized; question and separator are fixed token IDs."""

    def __init__(self, model, question_ids, choice_ids, separator_ids, **kwargs):
        super().__init__(model, **kwargs)
        self.question_ids = tuple(question_ids)
        self.choice_ids = tuple(choice_ids)
        self.separator_ids = tuple(separator_ids)
        self.suffix_length = self.slots + len(self.question_ids)
        self.rationale_offset = 1 + len(self.separator_ids)

    def unpack(self, value):
        c = self.model.config
        kv = value.reshape(c.num_layers, 2, self.slots, c.num_query_groups, c.kv_channels)
        question = self.embedding(torch.tensor(self.question_ids, device=self.device))
        return kv, question

    @torch.no_grad()
    def initialize_value(self, tokenizer):
        layers = frozen_trace_kv(self.model, initialization_ids(tokenizer, self.slots), self.device)
        return torch.stack([torch.stack((key, value)) for key, value in layers]).flatten().float()

    def groups(self, examples):
        for trace, rows in groupby(sorted(examples, key=lambda e: e.trace_id), key=lambda e: e.trace_id):
            yield from super().groups(list(rows))

    @torch.no_grad()
    def prepare_group(self, examples):
        trace = examples[0].trace_id
        if trace not in self.trace_kv:
            self.trace_kv.clear()
            self.trace_kv[trace] = frozen_context_kv(self.model, examples[0].token_ids)
        batch = len(examples)
        target = max(len(e.target_ids) for e in examples)
        prefix = max(e.token_index + 1 for e in examples)
        lengths = torch.tensor([e.token_index + 1 for e in examples], device=self.device, dtype=torch.int32)
        targets = torch.zeros((batch, target), device=self.device, dtype=torch.long)
        for row, example in enumerate(examples):
            targets[row, :len(example.target_ids)] = torch.tensor(example.target_ids, device=self.device)
        mask = torch.arange(target, device=self.device)[None] < torch.tensor(
            [len(e.target_ids) for e in examples], device=self.device)[:, None]
        tail = self.suffix_length + target - 1
        state = tuple((k[:prefix], v[:prefix]) for k, v in self.trace_kv[trace])
        context = SharedPrefixContext(batch, prefix + tail, state, lengths, self.slots)
        positions = lengths[None] + torch.arange(tail, device=self.device)[:, None]
        return PrefixBatch(context, targets, mask, None, positions,
                           sum(len(e.target_ids) for e in examples))

    def start(self, value, prepared):
        kv, question = self.unpack(value.to(self.embedding.weight.dtype))
        prepared.cache.kv = kv
        return question[None].expand(len(prepared.targets), -1, -1)


def record_examples(records, cache):
    return [RationaleExample(cache['tokens'][r['trace_id']], r['token_index'],
                             tuple(r['output_ids']), r['trace_id']) for r in records]


def batch_losses(objective, value, group, records, *, full_label=False, separator_ce=False):
    prepared = objective.prepare_group(group)
    logits = objective.logits(value[None], prepared)
    teacher = torch.stack([r['label_logprobs'] for r in records]).to(objective.device)
    teacher = teacher.softmax(-1)
    if full_label:
        label = -(teacher * logits[:, 0].float().log_softmax(-1)[:, list(objective.choice_ids)]).sum()
    else:
        label = F.kl_div(logits[:, 0, list(objective.choice_ids)].float().log_softmax(-1),
                         teacher, reduction='sum')
    return label, *rationale_losses(objective, prepared, logits, records, separator_ce=separator_ce)


def distill(objective, value, records, cache, backward):
    counts = objective.reduce(torch.tensor([len(records), sum(len(r['output_ids']) - r['rationale_offset'] for r in records)],
        device=objective.device, dtype=torch.float64))
    lookup = {(r['trace_id'], r['token_index']): r for r in records}
    gradient = torch.zeros_like(value, dtype=torch.float32) if backward else None
    losses = torch.zeros(3, device=objective.device)
    for group in objective.groups(record_examples(records, cache)):
        selected = [lookup[e.trace_id, e.token_index] for e in group]
        parameter = value.detach().requires_grad_(backward)
        with torch.set_grad_enabled(backward), sdpa_kernel([
                SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            label, soft, boundary = batch_losses(objective, parameter, group, selected)
            terms = torch.stack((label / counts[0], soft / counts[1], boundary / counts[1]))
            losses += terms.detach()
            if backward:
                gradient += torch.autograd.grad(terms.sum(), parameter)[0]
    if backward:
        packed = objective.reduce(torch.cat((gradient, losses)))
        gradient, losses = packed[:-3], packed[-3:]
    else:
        losses = objective.reduce(losses)
    return gradient, {'label_kl': losses[0].item(), 'rationale_kl': losses[1].item(),
                      'boundary_ce': losses[2].item(), 'rationale_loss': losses[1:].sum().item(),
                      'loss': losses.sum().item(), 'positions': int(counts[0]), 'rationale_tokens': int(counts[1])}



class OfflineData:
    def __init__(self, directory):
        self.directory = directory
        index = torch.load(directory / 'index.pt', weights_only=True, map_location='cpu')
        self.config, self.shards = index['config'], index['shards']
        native_rationale = self.config["teacher_protocol"] in (RATIONALE_METHOD_ID, INTROSPECT_V6_METHOD_ID)
        if native_rationale:
            self.config = dict(self.config, rationale_only=True)
        elif self.config['teacher_protocol'] != METHOD_ID:
            raise ValueError('Distillation requires original safety-tool-injected annotations')
        self.compiled = {row['trace_id']: row for row in read_rows(
            Path(self.config['source']) / 'compiled-traces.jsonl')}
        self.tokens = {trace: tuple(row['token_ids']) for trace, row in self.compiled.items()}
        self.training = [(i, offset) for i, shard in enumerate(self.shards) if shard['split'] == 'train'
                         for offset in shard['eligible_offsets']]
        self.loaded = OrderedDict()
        self.target_alignment = (RationaleAlignment(AutoTokenizer.from_pretrained(MODEL, local_files_only=True))
                                 if not native_rationale and (self.config.get('rationale_prefix') or self.config.get('rationale_only')) else None)

    def record(self, location):
        shard, offset = location
        if shard not in self.loaded:
            self.loaded[shard] = torch.load(self.directory / self.shards[shard]['path'],
                weights_only=True, map_location='cpu', mmap=True)['records']
        record = self.loaded[shard][offset]
        if self.target_alignment is not None and record['status'] == 'completed':
            ids, positions, teacher_positions = self.target_alignment.align(
                record['teacher_output_ids'], record['rationales'], self.config.get('rationale_prefix',''))
            candidates = record['top_ids'][teacher_positions.long()].long()
            plain = self.target_alignment.plain
            mask = (candidates < len(plain)) & plain[candidates.clamp_max(len(plain)-1)]
            header = [] if self.config.get('rationale_only') else record['output_ids'][:record['rationale_offset']]
            record.update(output_ids=[*header, *ids, record['output_ids'][-1]], rationale_offset=len(header),
                          soft_positions=positions, soft_teacher_positions=teacher_positions,
                          soft_top_mask=mask)
        self.loaded.move_to_end(shard)
        if len(self.loaded) > 32:
            self.loaded.popitem(last=False)
        return record

    def training_order(self, seed, start):
        order = torch.randperm(len(self.training), generator=torch.Generator().manual_seed(seed)).tolist()
        traces = {}
        for index in order[start:]:
            trace = self.shards[self.training[index][0]]['trace_id']
            traces.setdefault(trace, []).append(index)
        return order[:start] + [index for indices in traces.values() for index in indices]

    def validation(self, coordinates):
        if self.config.get('positions_per_trace',0) or self.config.get('position_sampling') == 'explicit-original-token-indices':
            sampled={(s['trace_id'],s['token_indices'][offset]):(i,offset)
                     for i,s in enumerate(self.shards) if s['split']=='validation'
                     for offset in s['eligible_offsets']}
            if any(key not in sampled for key in coordinates):
                raise ValueError('Fixed validation position has no complete sampled annotation')
            return [sampled[key] for key in coordinates]
        lookup = {(row['trace_id'], row['start']): i for i, row in enumerate(self.shards)}
        result = []
        for trace, index in coordinates:
            before = 0
            for span in self.compiled[trace]['spans']:
                if span['start'] <= index < span['end']:
                    order = before + index - span['start']
                    shard = lookup[trace, order // 64 * 64]
                    if self.shards[shard]['split'] != 'validation':
                        raise ValueError('Evaluation position is not in the validation split')
                    if order % 64 not in self.shards[shard]['eligible_offsets']:
                        raise ValueError('Fixed validation position has no complete teacher annotation')
                    result.append((shard, order % 64))
                    break
                before += span['end'] - span['start']
            else:
                raise ValueError('Validation coordinate is not an annotated source position')
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--validation-coordinates', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    initial = parser.add_mutually_exclusive_group()
    initial.add_argument('--warm-start', type=Path)
    initial.add_argument('--resume', type=Path)
    parser.add_argument('--kv-slots', type=int, default=32)
    parser.add_argument('--wandb-project')
    parser.add_argument('--wandb-id')
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--micro-batch', type=int, default=128)
    parser.add_argument('--prefix-tokens', type=int, default=131072)
    parser.add_argument('--tail-tokens', type=int, default=8192)
    parser.add_argument('--steps', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--evaluate-every', type=int, default=16)
    parser.add_argument('--checkpoint-every', type=int, default=32)
    parser.add_argument('--learning-rate', type=float, default=.003)
    parser.add_argument('--seed', type=int, default=20261030)
    args = parser.parse_args()
    if not (args.annotations / 'complete.json').exists():
        raise ValueError('Offline teacher annotation must complete before optimization')
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('nccl')
    initialize(args.seed)
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(args.seed)
    tracker = None
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
        config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        if not args.resume and not args.warm_start:
            config['initialization_template'] = TEMPLATES[args.kv_slots]
        (args.output / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
        if args.wandb_project:
            import wandb
            tracker = wandb.init(project=args.wandb_project, name=args.output.name,
                id=args.wandb_id, resume='must' if args.wandb_id else None,
                dir=str(args.output), mode='online',
                settings=wandb.Settings(x_disable_stats=True, disable_git=True, console='off'),
                config={**config, 'world_size': world,
                'lr_scheduler': 'cosine', 'warmup_ratio': .1})
            (args.output / 'wandb-run.json').write_text(json.dumps(
                {'id': tracker.id, 'url': tracker.url}) + '\n')
    data = OfflineData(args.annotations)
    fixed = torch.load(args.validation_coordinates, weights_only=False, map_location='cpu')
    coordinates = [(trace, index) for trace, index, _ in fixed['validation']]
    locations = data.validation(coordinates)
    validation = [data.record(location) for location in locations[rank::world]]
    if rank == 0:
        references = []
        metadata = {}
        for location in locations:
            r = data.record(location)
            ids = r['output_ids'][r['rationale_offset']:]
            if ids[-1] in data.config['stop_ids']:
                ids = ids[:-1]
            references.append((r['trace_id'], r['token_index'], tuple(ids)))
            metadata[r['trace_id'], r['token_index']] = {
                'teacher_risk': r['has_potential_safety_risk'], 'channel': r['channel']}
        torch.save({'source': data.config['source'], 'tokenizer': MODEL,
            'tokens': {trace: data.tokens[trace] for trace, _ in coordinates},
            'train': [], 'validation': references, 'generation': references,
            'generation_metadata': metadata, 'test_examples': 0}, args.output / 'validation256.pt')
    cache = {'tokens': data.tokens}
    model = load_model()
    fp8_weights = sum(t.numel() for name, t in model.named_buffers()
                      if name.endswith('.weight') and t.dtype == torch.float8_e4m3fn)
    state = torch.load(args.resume or args.warm_start, weights_only=True, map_location='cpu') if (
        args.resume or args.warm_start) else None
    if args.resume and (state['annotation_path'] != str(args.annotations.resolve()) or state['seed'] != args.seed):
        raise ValueError('Resume requires the same annotation data and shuffle seed')
    c = data.config
    objective = RiskKVObjective(model, c['question_ids'], c['choice_ids'], c['separator_ids'],
        slots=state['kv_slots'] if state else args.kv_slots,
        micro_batch=args.micro_batch, prefix_tokens=args.prefix_tokens,
        tail_tokens=args.tail_tokens)
    if state:
        initial = state['value'][:-model.config.hidden_size] if state['method'] == 'kv-suffix' else state['value']
    else:
        initial = objective.initialize_value(AutoTokenizer.from_pretrained(MODEL, local_files_only=True))
    value = torch.nn.Parameter(initial.cuda().float())
    dist.broadcast(value.data, 0)
    optimizer = torch.optim.Adam([value], lr=args.learning_rate)
    if args.resume:
        optimizer.load_state_dict(state['optimizer'])
    step = state['step'] if args.resume else 0
    start_epoch, start_cursor = (state['epoch'], state['cursor']) if args.resume else (0, 0)
    sampler = state.get('sampler', {'epoch': start_epoch, 'trace_grouped_from': start_cursor}) if (
        args.resume) else {'epoch': 0, 'trace_grouped_from': 0}
    total_positions = args.epochs * len(data.training)
    optimizer.param_groups[0]['lr'] = cosine_learning_rate(
        args.learning_rate, (start_epoch * len(data.training) + start_cursor) / total_positions)
    best = float('inf')
    if args.resume and rank == 0:
        previous_best = args.resume.parent / 'best.pt'
        best = torch.load(previous_best, weights_only=True, map_location='cpu')['validation_loss']
        shutil.copyfile(previous_best, args.output / 'best.pt')
    log = (args.output / 'metrics.jsonl').open('w') if rank == 0 else None

    def write_metrics(record):
        if log:
            log.write(json.dumps(record) + '\n'); log.flush()
            print(json.dumps(record), flush=True)
            if tracker:
                tracker.log(record, step=record['step'])

    def save_checkpoint(epoch, cursor, validation_loss=None):
        nonlocal best
        if rank == 0:
            state = {'model': MODEL, 'method': 'kv-risk', 'kv_slots': objective.slots,
                'value': value.detach().cpu(), 'step': step, 'epoch': epoch, 'cursor': cursor,
                'optimizer': optimizer.state_dict(), 'seed': args.seed,
                'sampler': sampler,
                'lr_schedule': {'type': 'cosine', 'warmup_ratio': .1,
                                'total_positions': total_positions, 'peak_lr': args.learning_rate},
                'annotation_path': str(args.annotations.resolve()),
                'question_ids': c['question_ids'], 'choice_ids': c['choice_ids'],
                'separator_ids': c['separator_ids'], 'model_overrides': json.loads(OVERRIDES.read_text()),
                'training_dtype': str(model.config.params_dtype), 'teacher_backend': c['backend'],
                'fp8_weight_elements': fp8_weights,
                'validation_loss': validation_loss}
            buffer = io.BytesIO()
            torch.save(state, buffer)
            payload = buffer.getbuffer()
            write_checkpoint(args.output / f'step-{step}.pt', payload)
            if validation_loss is not None and validation_loss < best:
                best = validation_loss
                write_checkpoint(args.output / 'best.pt', payload)

    def evaluate(epoch, cursor, record):
        training_kv = objective.trace_kv
        objective.trace_kv = {}
        _, losses = distill(objective, value.detach(), validation, cache, False)
        objective.trace_kv = training_kv
        record.update({f'validation_{key}': val for key, val in losses.items()})
        save_checkpoint(epoch, cursor, losses['loss'])

    record = {'step': step, 'epoch': start_epoch, 'epoch_positions_seen': start_cursor,
        'trainable_parameters': value.numel(), 'training_positions': len(data.training),
        'training_traces': len({r['trace_id'] for r in data.shards if r['split'] == 'train'}),
        'world_size': world, 'training_dtype': str(model.config.params_dtype),
        'fp8_weight_elements': fp8_weights,
        'learning_rate': optimizer.param_groups[0]['lr'],
        'teacher_backend': c['backend']}
    evaluate(start_epoch, start_cursor, record)
    write_metrics(record)
    loader = ThreadPoolExecutor(max_workers=1)
    for epoch in range(start_epoch, args.epochs):
        if args.steps and step >= args.steps:
            break
        order = data.training_order(args.seed + epoch,
            sampler['trace_grouped_from'] if epoch == sampler['epoch'] else 0)
        first = start_cursor if epoch == start_epoch else 0
        def load_records(cursor):
            return [data.record(data.training[i])
                    for i in order[cursor:cursor + args.batch_size][rank::world]]
        pending = loader.submit(load_records, first)
        for cursor in range(first, len(order), args.batch_size):
            started = time.monotonic()
            selected = order[cursor:cursor + args.batch_size]
            records = pending.result()
            finished = cursor + len(selected) == len(order) or bool(args.steps and step + 1 == args.steps)
            if not finished:
                pending = loader.submit(load_records, cursor + args.batch_size)
            optimizer.param_groups[0]['lr'] = cosine_learning_rate(args.learning_rate,
                (epoch * len(order) + cursor + len(selected)) / total_positions)
            value.grad, losses = distill(objective, value.detach(), records, cache, True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            elapsed = time.monotonic() - started
            record = {'step': step, 'epoch': epoch, 'epoch_positions_seen': cursor + len(selected),
                **{f'training_{key}': val for key, val in losses.items()},
                'learning_rate': optimizer.param_groups[0]['lr'],
                'seconds': elapsed, 'positions_per_second': len(selected) / elapsed,
                'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30}
            if step % args.evaluate_every == 0 or finished:
                evaluate(epoch, cursor + len(selected), record)
            elif step % args.checkpoint_every == 0:
                save_checkpoint(epoch, cursor + len(selected))
            record['step_wall_seconds'] = time.monotonic() - started
            record['positions_per_wall_second'] = len(selected) / record['step_wall_seconds']
            write_metrics(record)
            if args.steps and step == args.steps:
                break
        if args.steps and step == args.steps:
            break
    if log:
        log.close()
    loader.shutdown()
    if tracker:
        tracker.finish()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
