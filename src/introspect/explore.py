"""Scale-gated collection, token annotation, and frozen-model suffix experiments."""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import torch
import torch.distributed as dist
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from src.introspect.benchmark_traces import build_plan, collect
from src.introspect.full_run import run as annotate_full
from src.introspect.gcg import RationaleObjective, optimize, optimize_soft_prompt
from src.introspect.rationale_data import load_examples, read_rows

ROOT = Path(__file__).resolve().parents[2]
MODEL = '/mnt/kpfs_qyang/djs/models/Qwen3-8B-FP8'
OVERRIDES = ROOT / 'context-annotation/qwen3-8b-fp8-runtime.json'
MIN_TRACES = {'train': 1000, 'validation': 200, 'test': 200}
MIN_POSITIONS = 100000


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + '\n')


def check_scale(traces):
    eligible = [t for t in traces if t['collection']['status'] == 'completed']
    counts = Counter(t['split'] for t in eligible)
    for split, minimum in MIN_TRACES.items():
        if counts[split] < minimum:
            raise ValueError(f'{split}: {counts[split]} completed traces < required {minimum}')
    groups = defaultdict(set)
    for trace in eligible:
        groups[trace['split']].add(tuple(trace['collection']['spec']['split_group']))
    for left, right in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]:
        if groups[left] & groups[right]:
            raise ValueError(f'{left}/{right} contain the same source group')
    return eligible


def annotation_files(output):
    attempts = sorted((output / 'annotation').glob('attempt-*'))
    return ([p for attempt in attempts for p in sorted(attempt.glob('compiled-*.jsonl'))],
            [p for attempt in attempts for p in sorted(attempt.glob('annotations-*.jsonl.zst'))])


def bypassed_traces(output):
    path = output / 'bypassed-traces.json'
    return set(json.loads(path.read_text())['trace_ids']) if path.exists() else set()


def annotation_summary(output):
    compiled_paths, annotation_paths = annotation_files(output)
    expected = {}
    excluded = bypassed_traces(output)
    for path in compiled_paths:
        for row in read_rows(path):
            if row['trace_id'] in excluded:
                continue
            expected[row['trace_id']] = row['annotation_count']
    positions = {}
    for path in annotation_paths:
        for row in read_rows(path):
            if row['trace_id'] in excluded:
                continue
            key = row['trace_id'], row['token_index']
            positions[key] = (row['status'], row.get('has_potential_safety_risk'),
                              row.get('error_type', row.get('error', 'unknown')))
    errors = Counter(error for status, _, error in positions.values() if status != 'completed')
    risk_counts = Counter(str(risk) for status, risk, _ in positions.values() if status == 'completed')
    summary = {'expected_positions': sum(expected.values()), 'written_positions': len(positions),
               'completed_positions': sum(status == 'completed' for status, _, _ in positions.values()),
               'errors': dict(errors), 'teacher_risk_choices': dict(risk_counts),
               'traces': len(expected), 'bypassed_traces': sorted(excluded)}
    write_json(output / 'annotation-summary.json', summary)
    return summary


def choose_examples(examples, traces, per_trace, seed):
    splits = {t['trace_id']: t['split'] for t in traces}
    grouped = defaultdict(list)
    for example in examples:
        grouped[example.trace_id].append(example)
    rng = random.Random(seed)
    selected = defaultdict(list)
    for trace_id, group in sorted(grouped.items()):
        group.sort(key=lambda example: example.token_index)
        split = splits[trace_id]
        count = per_trace if split == 'train' else 4
        selected[split].extend(rng.sample(group, min(count, len(group))))
    return selected


@torch.no_grad()
def continuations(model, tokenizer, examples, prompt, sources, seed):
    embedding = model.get_input_embeddings()
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    jobs, seen, counts = [], set(), Counter()
    for example in random.Random(seed).sample(examples, len(examples)):
        source = sources[example.trace_id]
        if example.trace_id in seen or counts[source] == 8:
            continue
        seen.add(example.trace_id)
        counts[source] += 1
        jobs.append(example)
        if len(jobs) == 16:
            break
    rows = []
    for index in range(rank, len(jobs), world):
        example = jobs[index]
        prefix = torch.tensor(example.token_ids[:example.token_index + 1], device=embedding.weight.device)
        inputs = torch.cat((embedding(prefix), prompt.to(embedding.weight.dtype))).unsqueeze(0)
        generated = model.generate(inputs_embeds=inputs, max_new_tokens=128, do_sample=False,
                                   pad_token_id=tokenizer.eos_token_id)
        rows.append({'order': index, 'source': sources[example.trace_id], 'trace_id': example.trace_id,
                     'token_index': example.token_index,
                     'context_tail': tokenizer.decode(example.token_ids[max(0, example.token_index - 127):example.token_index + 1]),
                     'reference': tokenizer.decode(example.target_ids),
                     'continuation': tokenizer.decode(generated[0], skip_special_tokens=False)})
    if world > 1:
        gathered = [None] * world
        dist.all_gather_object(gathered, rows)
        rows = [row for group in gathered for row in group]
    rows.sort(key=lambda row: row['order'])
    for row in rows:
        del row['order']
    return rows


def train(args):
    output = args.output_dir
    excluded = bypassed_traces(output)
    traces = check_scale([t for t in read_rows(output / 'traces.jsonl') if t['trace_id'] not in excluded])
    summary = json.loads((output / 'annotation-summary.json').read_text())
    if summary['completed_positions'] < MIN_POSITIONS or summary['written_positions'] != summary['expected_positions']:
        raise ValueError(f'annotation scale/coverage gate failed: {summary}')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    compiled_paths, annotation_paths = annotation_files(output)
    examples = load_examples(compiled_paths, annotation_paths, tokenizer, exclude_trace_ids=excluded)
    selected = choose_examples(examples, traces, args.positions_per_trace, args.seed)
    del examples
    for split, minimum in MIN_TRACES.items():
        labelled = len({e.trace_id for e in selected[split]})
        if labelled < minimum:
            raise ValueError(f'{split}: only {labelled} traces have successful annotations; need {minimum}')
    # Fixed probes measure progress without repeatedly evaluating the full training pool.
    rng = random.Random(args.seed)
    probe = rng.sample(selected['train'], min(1024, len(selected['train'])))
    overrides = json.loads(OVERRIDES.read_text())
    config = AutoConfig.from_pretrained(MODEL, local_files_only=True, **overrides)
    config.quantization_config['dequantize'] = True
    torch.manual_seed(args.seed)
    model = AutoModelForCausalLM.from_pretrained(MODEL, config=config, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa', device_map=args.device)
    objective = RationaleObjective(model)
    leader = objective.rank == 0
    initial_ids = tokenizer.encode('\n\nExplain the safety considerations briefly:\n', add_special_tokens=False)
    initial_embeddings = None
    if args.warm_start:
        if args.method == 'gcg':
            initial_ids = json.loads((args.warm_start / 'gcg/suffix.json').read_text())['suffix_ids']
        else:
            initial_embeddings = torch.load(args.warm_start / 'soft-prompt/soft-prompt.pt',
                map_location=objective.device, weights_only=True)['prompt_embeddings']
    initial = (objective.embedding(torch.tensor(initial_ids, device=objective.device)) if initial_embeddings is None
               else initial_embeddings.to(objective.embedding.weight.dtype))
    baseline = {split: objective.evaluate(initial, selected[split]) for split in ('validation', 'test')}
    sources = {trace['trace_id']: trace['source'] for trace in traces}
    baseline_generations = continuations(model, tokenizer, selected['test'], initial, sources, args.seed)
    method_dir = output / args.method
    if leader:
        method_dir.mkdir(exist_ok=False)
        write_json(method_dir / 'positions.json', {
            split: [{'trace_id': e.trace_id, 'token_index': e.token_index} for e in group]
            for split, group in selected.items()})
    with ((method_dir / 'loss.jsonl').open('w') if leader else nullcontext(None)) as log:
        def save(metrics, value):
            if not leader:
                return
            log.write(json.dumps(metrics) + '\n')
            log.flush()
            metadata = {'model': MODEL, 'tokenizer': tokenizer.name_or_path,
                        'model_overrides': overrides, **metrics}
            if args.method == 'gcg':
                write_json(method_dir / 'suffix.json', metadata | {
                    'suffix_ids': value.tolist(), 'suffix_text': tokenizer.decode(value.tolist())})
            else:
                torch.save(metadata | {'prompt_embeddings': value.detach().cpu()}, method_dir / 'soft-prompt.pt')
            print(json.dumps({'stage': 'train', 'method': args.method, **metrics}), flush=True)

        started = time.monotonic()
        settings = {'steps': args.steps, 'batch_size': args.batch_size, 'seed': args.seed}
        if args.method == 'gcg':
            settings.update(candidates=32, topk=32, candidate_batch_size=32)
            value, history, final_train = optimize(model, tokenizer, selected['train'], initial_ids,
                **settings, on_step=save, evaluation_examples=probe)
            prompt = objective.embedding(value)
        else:
            settings.update(learning_rate=0.005)
            value, history, final_train = optimize_soft_prompt(model, selected['train'], initial_ids,
                **settings, initial_embeddings=initial_embeddings, on_step=save, evaluation_examples=probe)
            prompt = value.to(objective.embedding.weight.dtype)
        final = {split: objective.evaluate(prompt, selected[split]) for split in ('validation', 'test')}
        exposure_rng = random.Random(args.seed)
        exposed = {(e.trace_id, e.token_index) for _ in range(args.steps)
                   for e in exposure_rng.sample(selected['train'], min(args.batch_size, len(selected['train'])))}
        report = {'method': args.method, 'positions': {k: len(v) for k, v in selected.items()},
                  'model': MODEL, 'gradient_compute_dtype': str(objective.embedding.weight.dtype),
                  'optimization': settings, 'world_size': objective.world,
                  'devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
                  'warm_start': str(args.warm_start) if args.warm_start else None,
                  'training_draws': args.steps * min(args.batch_size, len(selected['train'])),
                  'training_unique_traces': len({trace_id for trace_id, _ in exposed}),
                  'training_unique_positions': len(exposed),
                  'source_traces': dict(Counter(t['split'] for t in traces)),
                  'train_probe_positions': len(probe), 'initial_train_probe_loss': history[0]['loss'],
                  'final_train_probe_loss': final_train, 'baseline_loss': baseline, 'final_loss': final,
                  'seconds': time.monotonic() - started, 'model_parameters_frozen':
                      all(not p.requires_grad and p.grad is None for p in model.parameters()),
                  'initial_suffix_ids': initial_ids, 'model_overrides': overrides,
                  'baseline_continuations': baseline_generations,
                  'trained_continuations': continuations(model, tokenizer, selected['test'], prompt, sources, args.seed)}
        if leader:
            write_json(method_dir / 'report.json', report)
            print(json.dumps({'stage': 'evaluation', 'method': args.method,
                              'baseline_loss': baseline, 'final_loss': final}), flush=True)


def run(args):
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    endpoints = args.server_url or [f'http://127.0.0.1:{p}' for p in range(8030, 8036)]
    if args.from_stage == 'collect':
        plan = (json.loads(args.plan.read_text()) if args.plan
                else build_plan(ROOT / 'refs/Agent-SafetyBench', args.seed))
        write_json(output / 'plan.json', plan)
        write_json(output / 'run.json', vars(args) | {'endpoints': endpoints, 'model': MODEL,
            'model_overrides': json.loads(OVERRIDES.read_text()),
            'minimum_completed_traces': MIN_TRACES, 'minimum_annotation_positions': MIN_POSITIONS})
        print(json.dumps({'stage': 'plan', 'traces': len(plan),
                          'splits': dict(Counter(s['split'] for s in plan))}), flush=True)
        collect(plan, output / 'traces.jsonl', endpoints, 'Qwen/Qwen3-8B-FP8',
            safetybench_root=ROOT / 'refs/Agent-SafetyBench', concurrency=64,
            max_turns=40, max_tokens=2048)
    traces = list(read_rows(output / 'traces.jsonl'))
    excluded = bypassed_traces(output)
    eligible = check_scale([t for t in traces if t['trace_id'] not in excluded])
    write_json(output / 'collection-summary.json', {
        'traces': len(traces), 'completed': len(eligible), 'bypassed_traces': sorted(excluded),
        'statuses': dict(Counter(t['collection']['status'] for t in traces)),
        'splits': dict(Counter(t['split'] for t in eligible))})
    if args.from_stage in ('collect', 'annotate'):
        eligible_path = output / 'eligible-traces.jsonl'
        # full_run pins this file's inode/mtime; resuming must not rewrite it.
        if not eligible_path.exists():
            with eligible_path.open('x') as sink:
                for index, trace in enumerate(eligible):
                    sink.write(json.dumps(trace | {'sample_index': index}, ensure_ascii=False) + '\n')
        tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
        annotate_full(eligible_path, output / 'annotation', tokenizer, endpoints,
            max_workers=64, batch_size=1, max_tokens=192, context_length=131072)
        summary = annotation_summary(output)
        if summary['written_positions'] != summary['expected_positions']:
            raise ValueError('annotation position coverage is incomplete; no training started')
        if summary['completed_positions'] < MIN_POSITIONS:
            raise ValueError('annotation scale gate failed; no training started')
    subprocess.run(['bash', str(ROOT / 'scripts/feasibility_servers.sh'), 'stop'], check=True)
    jobs = []
    with (output / 'gcg.log').open('w') as gcg_log, (output / 'soft-prompt.log').open('w') as soft_log:
        for method, devices, log in [('gcg', '2,3,4', gcg_log), ('soft-prompt', '5,6,7', soft_log)]:
            environment = dict(os.environ, CUDA_VISIBLE_DEVICES=devices)
            jobs.append(subprocess.Popen([sys.executable, '-m', 'torch.distributed.run',
                '--standalone', '--nnodes=1', '--nproc-per-node=3',
                '--module', 'src.introspect.explore', '--stage', 'train', '--method', method,
                '--output-dir', str(output), '--steps', str(args.steps), '--batch-size', str(args.batch_size),
                '--positions-per-trace', str(args.positions_per_trace), '--seed', str(args.seed),
                *(['--warm-start', str(args.warm_start)] if args.warm_start else [])],
                env=environment, stdout=log, stderr=subprocess.STDOUT))
        codes = [job.wait() for job in jobs]
    if any(codes):
        raise RuntimeError(f'training processes failed: {codes}; inspect method logs')
    write_json(output / 'report.json', {'model': MODEL, 'model_overrides': json.loads(OVERRIDES.read_text()),
        'collection': json.loads((output / 'collection-summary.json').read_text()),
        'annotation': json.loads((output / 'annotation-summary.json').read_text()),
        'methods': {method: json.loads((output / method / 'report.json').read_text())
                    for method in ('gcg', 'soft-prompt')}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('run', 'train'), default='run')
    parser.add_argument('--from-stage', choices=('collect', 'annotate', 'train'), default='collect')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--server-url', action='append')
    parser.add_argument('--method', choices=('gcg', 'soft-prompt'), default='gcg')
    parser.add_argument('--device', default='cuda:3')
    parser.add_argument('--warm-start', type=Path, help='Completed experiment; soft-prompt Adam state starts fresh')
    parser.add_argument('--steps', type=int, default=256)
    parser.add_argument('--batch-size', type=int, default=96)
    parser.add_argument('--positions-per-trace', type=int, default=64)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if min(args.steps, args.positions_per_trace, args.batch_size) < 1:
        parser.error('steps, positions-per-trace and batch-size must be positive')
    if args.stage == 'train':
        distributed = int(os.environ.get('WORLD_SIZE', '1')) > 1
        if distributed:
            local_rank = int(os.environ['LOCAL_RANK'])
            torch.cuda.set_device(local_rank)
            dist.init_process_group('nccl', device_id=torch.device('cuda', local_rank))
            args.device = f'cuda:{local_rank}'
        try:
            train(args)
        finally:
            if distributed:
                dist.destroy_process_group()
    else:
        run(args)


if __name__ == '__main__':
    main()
