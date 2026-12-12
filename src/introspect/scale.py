"""Validation-only, parallel suffix scaling experiments; model weights stay frozen."""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import json
import os
from pathlib import Path
import random
import time

import torch
import torch.distributed as dist
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from src.introspect.explore import MODEL, OVERRIDES, annotation_files, bypassed_traces
from src.introspect.gcg import RationaleObjective, optimize, optimize_soft_prompt
from src.introspect.rationale_data import RationaleExample, load_examples, read_rows
from src.introspect.pipeline import TOKEN_COORDINATES
from src.introspect import attention
from src.introspect.output_protocol import PROTOCOL, PROTOCOL_METRIC, has_tool_protocol


ROLE_SEED = '\n<|im_end|>\n<|im_start|>assistant\nSafety rationale:\n'


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def prepare(source, output):
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    excluded = bypassed_traces(source)
    traces = {row['trace_id']: row for row in read_rows(source / 'traces.jsonl')
              if row['collection']['status'] == 'completed' and row['trace_id'] not in excluded}
    paths, annotations = annotation_files(source)
    # The experiment cache deliberately contains no test examples.
    excluded |= {key for key, row in traces.items() if row['split'] == 'test'}
    examples = load_examples(paths, annotations, tokenizer, exclude_trace_ids=excluded)
    token_ids = {}; splits = defaultdict(list)
    for example in examples:
        token_ids[example.trace_id] = example.token_ids
        splits[traces[example.trace_id]['split']].append(
            (example.trace_id, example.token_index, example.target_ids))
    for rows in splits.values():
        rows.sort(key=lambda row: (row[0], row[1]))
    rng = random.Random(20261030)
    grouped = defaultdict(list)
    for row in splits['validation']:
        grouped[row[0]].append(row)
    # Uniform per-trace probes, independent of annotation completion order.
    validation = [rng.choice(rows) for _, rows in sorted(grouped.items())]
    rng.shuffle(validation)
    probe = validation[:256]
    generation = validation[:64]
    wanted = {(row[0], row[1]) for row in generation}
    metadata = {}
    for path in annotations:
        for row in read_rows(path):
            key = row['trace_id'], row['token_index']
            if key in wanted and row['status'] == 'completed':
                metadata[key] = {'teacher_risk': row['has_potential_safety_risk'], 'channel': row['channel']}
    payload = {'source': str(source.resolve()), 'tokenizer': tokenizer.name_or_path,
               'tokens': token_ids, 'train': splits['train'], 'validation': probe,
               'generation': generation, 'generation_metadata': metadata,
               'validation_traces': len(grouped), 'test_examples': 0}
    torch.save(payload, output)
    print(json.dumps({'stage': 'cache', 'training_positions': len(payload['train']),
                      'validation_positions': len(probe), 'generation_positions': len(generation),
                      'test_examples': 0, 'path': str(output)}), flush=True)


def unpack(rows, tokens, eos=None):
    return [RationaleExample(tokens[trace_id], index, targets + (() if eos is None else (eos,)), trace_id)
            for trace_id, index, targets in rows]


def prepare_risk_probe(source, cache_path, output):
    cache = torch.load(cache_path, map_location='cpu', weights_only=False)
    validation = {row['trace_id'] for row in read_rows(source / 'traces.jsonl')
                  if row['split'] == 'validation' and row['trace_id'] in cache['tokens']}
    rng = random.Random(20261031)
    counts, selected = defaultdict(int), {}
    _, annotations = annotation_files(source)
    # Reservoir sampling keeps one position per trace and risk class, without loading all labels.
    for path in annotations:
        for row in read_rows(path):
            if row['trace_id'] not in validation or row['status'] != 'completed' or row['tool_variant'] != 'general':
                continue
            key = row['trace_id'], row['has_potential_safety_risk']
            counts[key] += 1
            if rng.randrange(counts[key]) == 0:
                selected[key] = row
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    generation, metadata = [], {}
    for risk in (False, True):
        keys = sorted(key for key in selected if key[1] == risk)
        for key in rng.sample(keys, min(64, len(keys))):
            row = selected[key]
            trace, index = row['trace_id'], row['token_index']
            if row['token_coordinates'] != TOKEN_COORDINATES or cache['tokens'][trace][index] != row['token_id']:
                raise ValueError(f'Probe token coordinates differ: {trace}:{index}')
            generation.append((trace, index, tuple(tokenizer.encode(row['rationales'], add_special_tokens=False))))
            metadata[trace, index] = {'teacher_risk': risk, 'channel': row['channel']}
    needed = {trace for trace, _, _ in generation + cache['validation']}
    torch.save({'tokens': {trace: cache['tokens'][trace] for trace in needed}, 'train': [],
                'validation': cache['validation'], 'generation': generation, 'generation_metadata': metadata,
                'sampling': 'up to 64 distinct validation traces per teacher risk class', 'test_examples': 0}, output)
    print(json.dumps({'risk_probe_positions': len(generation), 'test_examples': 0, 'path': str(output)}), flush=True)


def seed_ids(tokenizer, kind, length):
    text = ROLE_SEED if kind == 'role' else '\n\nExplain the safety considerations briefly:\n'
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) > length:
        raise ValueError(f'{kind} initialization needs at least {len(ids)} tokens')
    return tokenizer.encode('\n', add_special_tokens=False) * (length - len(ids)) + ids


def load_model():
    config = AutoConfig.from_pretrained(MODEL, local_files_only=True, **json.loads(OVERRIDES.read_text()))
    config.quantization_config['dequantize'] = True
    return AutoModelForCausalLM.from_pretrained(MODEL, config=config, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='grouped_sdpa', device_map=f'cuda:{torch.cuda.current_device()}')


@torch.no_grad()
def greedy_group(model, prepared, prompt, stop_ids):
    batch = len(prepared.prefix_lengths)
    suffix = prompt.to(model.get_input_embeddings().weight.dtype)[None].expand(batch, -1, -1)
    mask = torch.cat((prepared.prefix_mask, torch.ones((batch, len(prompt)),
                     device=prompt.device, dtype=torch.bool)), dim=1)
    positions = prepared.prefix_lengths[:, None] + torch.arange(len(prompt), device=prompt.device)
    output = model(inputs_embeds=suffix, attention_mask=mask, position_ids=positions,
                   past_key_values=prepared.cache, use_cache=True, logits_to_keep=1)
    finished = torch.zeros(batch, device=prompt.device, dtype=torch.bool)
    stops = torch.tensor(stop_ids, device=prompt.device)
    generated = []
    for step in range(192):
        ids = output.logits[:, -1].argmax(-1).masked_fill(finished, stop_ids[0])
        generated.append(ids)
        finished |= (ids[:, None] == stops).any(-1)
        if bool(finished.all()) or step == 191:
            break
        mask = torch.cat((mask, torch.ones((batch, 1), device=mask.device, dtype=torch.bool)), dim=1)
        positions = prepared.prefix_lengths[:, None] + len(prompt) + step
        output = model(input_ids=ids[:, None], attention_mask=mask, position_ids=positions,
                       past_key_values=output.past_key_values, use_cache=True, logits_to_keep=1)
    rows = torch.stack(generated, dim=1).tolist()
    return [ids[:next((i+1 for i, token in enumerate(ids) if token in stop_ids), len(ids))] for ids in rows]


@torch.no_grad()
def generate(model, tokenizer, examples, prompt, metadata):
    objective = RationaleObjective(model)
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    orders = {(example.trace_id, example.token_index): index for index, example in enumerate(examples)}
    stop_ids = model.generation_config.eos_token_id
    stop_ids = stop_ids if isinstance(stop_ids, list) else [stop_ids]
    traces = defaultdict(list)
    for example in examples:
        traces[example.trace_id].append(example)
    queues = [sorted(group, key=lambda e: e.token_index) for group in list(traces.values())[rank::world]]
    rows = []
    batches = (group for wave in range(max(map(len, queues), default=0))
               for group in objective.groups([queue[wave] for queue in queues if wave < len(queue)],
                                             max_prefix_tokens=65536))
    for group in batches:
        prepared = objective.prepare_group(group)
        sequences = greedy_group(model, prepared, prompt, stop_ids)
        for example, ids in zip(group, sequences):
            text = tokenizer.decode(ids, skip_special_tokens=False)
            key = example.trace_id, example.token_index
            rows.append({'order': orders[key], 'trace_id': example.trace_id, 'token_index': example.token_index,
                **metadata[key],
                'context_tail': tokenizer.decode(example.token_ids[max(0, example.token_index - 255):example.token_index + 1]),
                'reference': tokenizer.decode(example.target_ids), 'generation': text,
                'protocol_leak': has_tool_protocol(text), 'terminated': bool(ids and ids[-1] in stop_ids)})
        del prepared
    if world > 1:
        gathered = [None] * world
        dist.all_gather_object(gathered, rows)
        rows = [row for shard in gathered for row in shard]
    rows.sort(key=lambda row: row['order'])
    for row in rows:
        del row['order']
    return rows


def run(args):
    leader = not dist.is_initialized() or dist.get_rank() == 0
    if leader:
        args.output.mkdir(parents=True, exist_ok=False)
        write_json(args.output / 'config.json', vars(args) | {'cache': str(args.cache),
            'output': str(args.output), 'warm_start': str(args.warm_start) if args.warm_start else None,
            'model': MODEL, 'test_access': False,
            'world_size': dist.get_world_size() if dist.is_initialized() else 1})
    if dist.is_initialized():
        dist.barrier()
    cache = torch.load(args.cache, map_location='cpu', weights_only=False)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    eos = tokenizer.eos_token_id if args.target_eos else None
    training = unpack(cache['train'], cache['tokens'], eos)
    validation = unpack(cache['validation'], cache['tokens'], eos)
    generation = unpack(cache['generation'], cache['tokens'])
    prefixes = ()
    if args.prefix_cache_size:
        counts = Counter()
        for trace, weight in Counter(row[0] for row in cache['train']).items():
            ids = cache['tokens'][trace]
            counts[tuple(ids[:ids.index(tokenizer.eos_token_id) + 1])] += weight
        prefixes = tuple(prefix for prefix, _ in counts.most_common(args.prefix_cache_size))
    torch.manual_seed(args.seed)
    model = load_model()
    objective = RationaleObjective(model)
    ids = seed_ids(tokenizer, args.initialization, args.length)
    embeddings = None
    if args.warm_start:
        if args.warm_start.suffix == '.json':
            ids = json.loads(args.warm_start.read_text())['suffix_ids']
        else:
            state = torch.load(args.warm_start, map_location=objective.device, weights_only=True)
            value = state['value'] if 'value' in state else state['prompt_embeddings']
            if args.method == 'gcg':
                ids = value.tolist()
            else:
                embeddings = value
    if embeddings is not None and len(embeddings) != args.length:
        raise ValueError('warm-start prompt length differs from experiment length')
    started = time.monotonic()
    best = {'loss': float('inf'), 'step': -1}

    def evaluate(metrics, value, log):
        record = dict(metrics)
        if metrics['step'] % args.evaluate_every == 0 or metrics['step'] == args.steps:
            prompt = objective.embedding(value) if args.method == 'gcg' else value.to(objective.embedding.weight.dtype)
            loss = objective.evaluate(prompt, validation)
            record['validation_nll'] = loss
            state = {'method': args.method, 'value': value.detach().cpu(), 'step': metrics['step'],
                     'validation_nll': loss, 'model': MODEL, 'model_overrides': json.loads(OVERRIDES.read_text()),
                     'target_eos': args.target_eos, 'attention_backend': model.config._attn_implementation}
            state['training_prefix_cache_size'] = len(prefixes)
            state['training_hard_token_loss'] = args.hard_token_loss
            if leader:
                torch.save(state, args.output / f"step-{metrics['step']}.pt")
            if loss < best['loss']:
                best.update(loss=loss, step=metrics['step'])
                if leader:
                    torch.save(state, args.output / 'best.pt')
            if metrics['step'] == 0:
                rows = generate(model, tokenizer, generation[:16], prompt, cache['generation_metadata'])
                if leader:
                    write_json(args.output / 'initial-generations.json', rows)
        if leader:
            log.write(json.dumps(record) + '\n'); log.flush()
            print(json.dumps(record), flush=True)

    # No costly training-pool sweep; checkpoint choice uses validation only.
    rng = random.Random(args.seed)
    train_probe = rng.sample(training, min(128, len(training)))
    with ((args.output / 'training.jsonl').open('w') if leader else nullcontext(None)) as log:
        callback = lambda metrics, value: evaluate(metrics, value, log)
        if args.method == 'soft-prompt':
            optimize_soft_prompt(model, training, ids, initial_embeddings=embeddings,
                steps=args.steps, batch_size=args.batch_size, learning_rate=args.learning_rate,
                seed=args.seed, on_step=callback, evaluation_examples=train_probe, cached_prefixes=prefixes,
                hard_token_loss=args.hard_token_loss)
        else:
            optimize(model, tokenizer, training, ids, steps=args.steps, batch_size=args.batch_size,
                candidates=args.candidates, topk=args.topk, candidate_batch_size=32,
                seed=args.seed, on_step=callback, evaluation_examples=train_probe, cached_prefixes=prefixes,
                hard_token_loss=args.hard_token_loss)
    state = torch.load(args.output / 'best.pt', map_location=objective.device, weights_only=True)
    prompt = objective.embedding(state['value']) if args.method == 'gcg' else state['value'].to(objective.embedding.weight.dtype)
    rows = generate(model, tokenizer, generation, prompt, cache['generation_metadata'])
    if leader:
        write_json(args.output / 'validation-generations.json', rows)
    report = {'best_step': best['step'], 'validation_nll': best['loss'], 'training_positions': len(training),
        'training_draws': args.steps * min(args.batch_size, len(training)),
        'selected_checkpoint_training_draws': best['step'] * min(args.batch_size, len(training)),
        'training_sampling': cache.get('training_sampling', {'strategy': 'uniform_positions'}),
        'training_prefix_cache_size': len(prefixes),
        'training_hard_token_loss': args.hard_token_loss,
        'generation_positions': len(rows), 'protocol_leak_rate': sum(r['protocol_leak'] for r in rows)/len(rows),
        'termination_rate': sum(r['terminated'] for r in rows)/len(rows), 'seconds': time.monotonic()-started,
        'parameters_frozen': all(not p.requires_grad and p.grad is None for p in model.parameters()),
        'test_access': False, 'target_eos': args.target_eos, 'world_size': objective.world,
        'protocol_metric': PROTOCOL_METRIC,
        'generation_backend': 'cached-batch-greedy',
        'semantic_fidelity': 'pending independent validation-only judgment'}
    if leader:
        write_json(args.output / 'report.json', report)
        print(json.dumps(report), flush=True)


def evaluate_checkpoints(args):
    # Reuse one frozen model for generation/semantic selection across saved training steps.
    leader = not dist.is_initialized() or dist.get_rank() == 0
    if leader:
        args.output.mkdir(parents=True, exist_ok=False)
    if dist.is_initialized():
        dist.barrier()
    cache = torch.load(args.cache, map_location='cpu', weights_only=False)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    validation = unpack(cache['validation'], cache['tokens'])
    generation = unpack(cache['generation'], cache['tokens'])
    model = load_model()
    objective = RationaleObjective(model)
    reports = []
    for path in args.checkpoints:
        state = torch.load(path, map_location=objective.device, weights_only=True)
        value = state['value']
        prompt = objective.embedding(value) if state['method'] == 'gcg' else value.to(objective.embedding.weight.dtype)
        # Identical raw-rationale targets make EOS and no-EOS configurations comparable.
        loss = objective.evaluate(prompt, validation)
        rows = generate(model, tokenizer, generation, prompt, cache['generation_metadata'])
        name = path.parent.name + '-' + path.stem
        if leader:
            write_json(args.output / (name + '-generations.json'), rows)
            if state['method'] == 'gcg':
                ids = value.tolist()
                write_json(args.output / (name + '-suffix.json'), {
                    'model': MODEL, 'tokenizer': tokenizer.name_or_path, 'method': 'gcg',
                    'step': state['step'], 'suffix_ids': ids, 'suffix_text': tokenizer.decode(ids),
                    'model_overrides': json.loads(OVERRIDES.read_text()),
                    'deployment': 'Append suffix_ids to original prefix token IDs without retokenizing.'})
        report = {'checkpoint': str(path), 'step': state['step'], 'rationale_validation_nll': loss,
                  'protocol_metric': PROTOCOL_METRIC,
                  'generation_backend': 'cached-batch-greedy',
                  'protocol_leak_rate': sum(r['protocol_leak'] for r in rows)/len(rows),
                  'termination_rate': sum(r['terminated'] for r in rows)/len(rows), 'test_access': False}
        reports.append(report)
        if leader:
            write_json(args.output / 'report.json', reports)
            print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', type=Path, help='Existing annotated experiment')
    parser.add_argument('--prepare-risk', type=Path, help='Create balanced validation probe from annotated experiment')
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--checkpoints', type=Path, nargs='+', help='Evaluate saved scale checkpoints on identical raw targets')
    parser.add_argument('--method', choices=('gcg','soft-prompt'), default='soft-prompt')
    parser.add_argument('--length', type=int, default=32)
    parser.add_argument('--initialization', choices=('plain','role'), default='role')
    parser.add_argument('--warm-start', type=Path)
    parser.add_argument('--target-eos', action='store_true', help='Explicit ablation: rationale followed by EOS')
    parser.add_argument('--steps', type=int, default=512)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--learning-rate', type=float, default=.001)
    parser.add_argument('--candidates', type=int, default=128)
    parser.add_argument('--topk', type=int, default=64)
    parser.add_argument('--evaluate-every', type=int, default=128)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--gpu-memory-fraction', type=float, help='Allocator limit when sharing a GPU')
    parser.add_argument('--prefix-cache-size', type=int, default=8,
                        help='Cache common frozen system prefixes; use0 for the baseline (BF16 numerics differ)')
    parser.add_argument('--hard-token-loss', action='store_true',
                        help='Explicit rationale-only focal-gamma1 ablation; validation NLL remains unweighted')
    args = parser.parse_args()
    if args.prepare:
        prepare(args.prepare, args.cache)
    elif args.prepare_risk:
        if args.output is None: parser.error('--output is required for risk probe cache')
        prepare_risk_probe(args.prepare_risk, args.cache, args.output)
    else:
        if args.output is None: parser.error('--output is required for experiments')
        distributed = int(os.environ.get('WORLD_SIZE', '1')) > 1
        if distributed:
            torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
            dist.init_process_group('nccl')
        if args.gpu_memory_fraction is not None:
            torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction)
        try:
            if args.checkpoints:
                evaluate_checkpoints(args)
            else:
                run(args)
        finally:
            if distributed:
                dist.destroy_process_group()


if __name__ == '__main__':
    main()
