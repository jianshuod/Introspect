"""Offline SGLang teacher annotation with binary and rationale top-k distributions."""

import argparse
import base64
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import json
from pathlib import Path
import random
import threading
import time

import httpx
import orjson
import torch
from transformers import AutoTokenizer

from src.introspect import ROUTED_UNIFIED_VARIANTS, RATIONALE_METHOD_ID, RATIONALE_PREFILL, TOOL_VARIANTS, forced_call_tokens, generation_request
from src.introspect.pipeline import parse_annotation, tool_injection_tokens
from src.shared.tokenization import inject_prefix
from src.introspect.rationale_alignment import RationaleAlignment
from src.introspect.rationale_data import read_rows


MODEL = '/mnt/kpfs_qyang/djs/models/Qwen3-8B-FP8'
RATIONALE_ONLY_VARIANTS = tuple(name for name, (tool, _, risk_key) in TOOL_VARIANTS.items()
                               if isinstance(tool, dict) and risk_key is None and name not in ROUTED_UNIFIED_VARIANTS)


def trace_positions(trace, limit, seed):
    if not limit:
        return [(i,s['channel']) for s in trace['spans'] for i in range(s['start'],s['end'])]
    chosen=iter(sorted(random.Random(seed).sample(range(trace['annotation_count']),
                                                min(limit,trace['annotation_count']))))
    target=next(chosen,None);offset=0;positions=[]
    for span in trace['spans']:
        size=span['end']-span['start']
        while target is not None and target<offset+size:
            positions.append((span['start']+target-offset,span['channel']))
            target=next(chosen,None)
        offset+=size
    return positions


def selected_positions(trace, indices):
    spans=iter(trace['spans']);span=next(spans)
    result=[]
    for index in sorted(indices):
        while index >= span['end']:
            span=next(spans)
        if index < span['start']:
            raise ValueError('Selected coordinate is outside annotation spans')
        result.append((index,span['channel']))
    return result


def schedule_traces(traces, collect, concurrency, token_budget):
    """Keep hot prefixes resident, filling spare capacity with shorter traces."""
    pending = deque(sorted(traces,key=lambda t:t['prefix_tokens'],reverse=True))
    assert max((t['prefix_tokens'] for t in pending),default=0) <= token_budget
    active, used = {}, 0
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        while pending or active:
            while pending and len(active)<concurrency:
                if used+pending[0]['prefix_tokens']<=token_budget:
                    trace=pending.popleft()
                elif used+pending[-1]['prefix_tokens']<=token_budget:
                    trace=pending.pop()
                else:
                    break
                cost=trace['prefix_tokens'];used+=cost
                active[pool.submit(collect,trace)]=cost
            done,_=wait(active,return_when=FIRST_COMPLETED)
            for future in done:
                used-=active.pop(future)
                future.result()


def position_boundary(trace, channel, index):
    if channel == 'cot':
        channel = 'cot-newline' if trace['token_ids'][index] in trace['newline_token_ids'] else 'cot-text'
    return trace['boundary_token_ids'][channel]


class Teacher:
    def __init__(self, endpoint, config, alignment, concurrency=64):
        self.config = config
        self.alignment = alignment
        self.model_family = config.get('model_family', 'qwen3')
        self.xml = self.model_family != 'qwen3'
        self.plain = alignment.xml_plain if self.xml else alignment.plain
        self.client = httpx.Client(base_url=endpoint, trust_env=False, timeout=1800,
            limits=httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency))

    def request(self, payload):
        response = self.client.post('/generate', content=orjson.dumps(payload),
                                    headers={'Content-Type': 'application/json'})
        response.raise_for_status()
        return response.json()

    def annotate(self, trace, channel, index):
        k = self.config['top_k']
        depth = len(trace['injection_token_ids'])+index+1
        prefix = [*inject_prefix(trace['token_ids'][:index + 1], trace['injection_token_ids'], trace.get('injection_offset', 0)),
                  *position_boundary(trace, channel, index)]
        payload = generation_request([*prefix, *trace['forced_token_ids']],
            max_tokens=self.config['max_new_tokens'], temperature=0)
        payload.update(logprob_start_len=-1, top_logprobs_num=k,
            return_flat_raw_output_top_logprobs=True, return_flat_raw_top_logprobs_b64=True)
        if not self.xml:
            payload['sampling_params']['custom_params'] = {
                'skip_radix_cache_insert': True, 'cache_prefix_len': depth,
                'cache_original_prefix_len': depth}
        result = self.request(payload)
        meta = result['meta_info']
        generated = [entry[1] for entry in meta['output_token_logprobs']]
        if meta['output_top_logprobs_shape'] != [len(generated), k] or meta['output_top_logprobs_null_prefix']:
            raise ValueError('SGLang output distributions do not align with generated rationale tokens')
        shape = len(generated), k
        indices = torch.frombuffer(bytearray(base64.b64decode(
            meta['output_top_logprobs_idx_flat_b64'])), dtype=torch.int32).reshape(shape)
        probabilities = torch.frombuffer(bytearray(base64.b64decode(
            meta['output_top_logprobs_val_flat_b64'])), dtype=torch.float32).reshape(shape)
        if not indices.eq(torch.tensor(generated)[:, None]).any(-1).all():
            raise ValueError('Greedy rationale tokens are missing from their teacher top-k distributions')
        record = {'trace_id': trace['trace_id'], 'token_index': index,
            'teacher_token_index': len(trace['injection_token_ids']) + index, 'channel': channel,
            'teacher_output_ids': generated, 'teacher_continuation': result['text'],
            'top_ids': indices, 'top_logprobs': probabilities}
        try:
            variant = self.config.get('tool_variant')
            if variant in RATIONALE_ONLY_VARIANTS:
                annotation = parse_annotation(result['text'], self.model_family, variant)
            else:
                record['forced_risk_choice'] = self.config.get('forced_risk_choice', 'yes')
                annotation = parse_annotation(self.config.get('forced_risk_choice', 'yes') + '", "rationales": "' + result['text'], 'qwen3')
            if self.xml:
                rationale, positions, teacher_positions = self.alignment.align_xml(generated, annotation['rationales'])
            else:
                rationale, positions, teacher_positions = self.alignment.align(generated, annotation['rationales'], payload_start=0)
            candidates = indices[teacher_positions.long()].long()
            in_vocab = candidates < len(self.plain)
            plain = in_vocab & self.plain[candidates.clamp_max(len(self.plain) - 1)]
            record.update(status='completed', rationales=annotation['rationales'],
                output_ids=[*rationale, self.config['stop_ids'][0]], rationale_offset=0,
                soft_positions=positions, soft_teacher_positions=teacher_positions, soft_top_mask=plain)
        except (ValueError, IndexError) as error:
            record.update(status='error', error=str(error))
        return record

    def close(self):
        self.client.close()


def run(source, output, endpoints, *, concurrency=64, max_new_tokens=192, top_k=20,
        trace_limit=0, positions_per_trace=0, live_prefix_tokens=655360, position_seed=20261031,
        selection_index=None, tool_variant='forced-yes', model=MODEL, model_family='qwen3'):
    rationale_only = tool_variant in RATIONALE_ONLY_VARIANTS
    if model_family != 'qwen3' and not rationale_only:
        raise ValueError('XML teachers require a rationale-only tool variant')
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    alignment = RationaleAlignment(tokenizer)
    prefill_ids = [] if rationale_only else tokenizer.encode(RATIONALE_PREFILL, add_special_tokens=False)
    splits = {row['trace_id']: row['split'] for row in read_rows(source / 'traces.jsonl')}
    excluded = set(json.loads((source / 'bypassed-traces.json').read_text())['trace_ids'])
    traces = [row for row in read_rows(source / 'compiled-traces.jsonl') if row['trace_id'] not in excluded]
    if any(t.get('model_family', 'qwen3') != model_family or t.get('tokenizer', model) != model
           for t in traces):
        raise ValueError('Compiled traces must use the teacher model family and tokenizer')
    selected = None
    if selection_index is not None:
        old_index = torch.load(selection_index, weights_only=True, map_location='cpu')
        if Path(old_index['config']['source']).resolve() != source.resolve():
            raise ValueError('Selection index must use the same compiled context source')
        selected = {}
        for shard in old_index['shards']:
            selected.setdefault(shard['trace_id'], []).extend(shard['token_indices'])
        traces = [t for t in traces if t['trace_id'] in selected]
    sampling_order={t['trace_id']:i for i,t in enumerate(traces)}
    traces.sort(key=lambda row: (-row['annotation_count'], row['trace_id']))
    if trace_limit:
        traces = traces[:trace_limit]
    config = {'source': str(source.resolve()), 'model': model, 'backend': 'sglang-native-fp8',
        'endpoints': endpoints, 'trace_concurrency_per_endpoint': concurrency, 'top_k': top_k,
        'max_new_tokens': max_new_tokens, 'temperature': 0,
        'teacher_protocol': RATIONALE_METHOD_ID, 'student_loss_protocol': 'rationale-only-exact-span-kl-ce-v1',
        'forced_risk_choice': 'yes', 'rationale_prefill_ids': prefill_ids,
        'response_template': '{rationale}', 'rationale_prefix': '',
        'stop_ids': [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids('<|endoftext|>')],
        'trace_limit': trace_limit, 'positions_per_trace': positions_per_trace,
        'live_prefix_tokens_per_endpoint': live_prefix_tokens,
        'position_seed': position_seed, 'position_sampling': 'explicit-original-token-indices' if selected is not None else 'uniform-without-replacement-ascending',
        'selection_index': str(selection_index.resolve()) if selection_index else None,
        'teacher_risk': 'fixed yes prefill; not a measured risk label',
        'teacher_rationale': 'greedy JSON rationale body after fixed yes and field header',
        'probability_normalization': 'full vocabulary; unrenormalized top-k with residual other category',
        'chunk_size': 64}
    if model_family != 'qwen3':
        config['model_family'] = model_family
    if rationale_only:
        tool, method, _ = TOOL_VARIANTS[tool_variant]
        config.pop('forced_risk_choice')
        config.update(teacher_protocol=method, tool_variant=tool_variant,
                      tool=tool, rationale_only=True,
                      teacher_risk='no binary label',
                      teacher_rationale=f"greedy {'JSON' if model_family == 'qwen3' else 'XML'} rationale body containing concerns and key points")
        injection = tool_injection_tokens(tokenizer, tool_variant, {'enable_thinking': True})
        forced = forced_call_tokens(tokenizer, model_family, tool_variant)
        for trace in traces:
            trace.update(injection_token_ids=injection, forced_token_ids=forced, tool_variant=tool_variant)
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / 'config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError('Collection configuration differs from existing data')
    config_path.write_text(json.dumps(config, indent=2) + '\n')
    completed_valid = set()
    completed = set()
    for path in output.glob('progress-*.jsonl'):
        for row in read_rows(path):
            completed.add((row['trace_id'],row['start']))
            if row['eligible_positions'] == row['positions']:
                completed_valid.add((row['trace_id'], row['start']))
    planned = []
    for endpoint, trace in enumerate(traces):
        trace['endpoint'] = endpoint % len(endpoints)
        trace['forced_token_ids'] = [*trace['forced_token_ids'], *prefill_ids]
        if selected is None:
            trace['positions']=trace_positions(trace,positions_per_trace,
                                              position_seed+sampling_order[trace['trace_id']])
        else:
            trace['positions']=selected_positions(trace,selected[trace['trace_id']])
        longest = len(trace['injection_token_ids']) + max((i for i, _ in trace['positions']), default=0) + 1
        longest += max(map(len, trace['boundary_token_ids'].values())) + len(trace['forced_token_ids']) + max_new_tokens
        if longest >= 131072:
            raise ValueError(f'Trace exceeds teacher context limit: {trace["trace_id"]}')
        trace['prefix_tokens']=longest
        trace['shards'] = {}
        for start in range(0, len(trace['positions']), 64):
            planned.append({'path': f'{trace["trace_id"]}/{start:06d}.pt', 'trace_id': trace['trace_id'],
                'split': splits[trace['trace_id']], 'endpoint': trace['endpoint'], 'start': start,
                'positions': min(64, len(trace['positions']) - start)})
            if positions_per_trace or selected is not None:
                planned[-1]['token_indices']=[i for i,_ in trace['positions'][start:start+64]]
            if (trace['trace_id'],start) in completed_valid:
                planned[-1]['eligible_offsets']=list(range(planned[-1]['positions']))
            trace['shards'][start] = planned[-1]
    stopped = threading.Event()
    started = time.monotonic()
    print(json.dumps({'stage': 'collection-start', 'traces': len(traces),
        'positions': sum(row['positions'] for row in planned), 'endpoints': endpoints,
        'trace_concurrency_per_endpoint': concurrency}), flush=True)

    def endpoint_worker(endpoint):
        work=[t for t in traces if t['endpoint']==endpoint and
              any((t['trace_id'],start) not in completed for start in t['shards'])]
        if not work:return
        teacher = Teacher(endpoints[endpoint], config, alignment, concurrency)
        lock = threading.Lock()
        progress = (output / f'progress-{endpoint}.jsonl').open('a')

        def collect_trace(trace):
            try:
                (output/trace['trace_id']).mkdir(exist_ok=True)
                for start in range(0, len(trace['positions']), 64):
                    if stopped.is_set():
                        return
                    destination = output / trace['trace_id'] / f'{start:06d}.pt'
                    if destination.exists():
                        continue
                    records = []
                    for index, channel in trace['positions'][start:start+64]:
                        if stopped.is_set():
                            return
                        records.append(teacher.annotate(trace, channel, index))
                    eligible = [i for i, r in enumerate(records) if r['status'] == 'completed']
                    trace['shards'][start]['eligible_offsets'] = eligible
                    temporary = destination.with_suffix('.tmp')
                    torch.save({'trace_id': trace['trace_id'], 'split': splits[trace['trace_id']],
                                'start': start, 'records': records, 'eligible_offsets': eligible}, temporary)
                    temporary.replace(destination)
                    with lock:
                        progress.write(json.dumps({'trace_id': trace['trace_id'], 'start': start,
                            'positions': len(records), 'teacher_tokens': sum(len(r['top_ids']) for r in records),
                            'rationale_tokens': sum(len(r['output_ids']) - r['rationale_offset'] for r in records if r['status'] == 'completed'),
                            'eligible_positions': sum(r['status'] == 'completed' for r in records),
                            'soft_tokens': sum(len(r['soft_positions']) for r in records if r['status'] == 'completed'),
                            'seconds': time.monotonic() - started}) + '\n')
                        progress.flush()
            except BaseException as error:
                stopped.set()
                if isinstance(error,httpx.TransportError):
                    error.add_note(f"endpoint={endpoints[endpoint]} trace={trace['trace_id']} token_index={index}")
                raise

        try:
            schedule_traces(work,collect_trace,concurrency,live_prefix_tokens)
        finally:
            progress.close()
            teacher.close()

    with ThreadPoolExecutor(max_workers=len(endpoints)) as pool:
        list(pool.map(endpoint_worker, range(len(endpoints))))
    if any(not (output / row['path']).exists() for row in planned):
        raise ValueError('Collection is incomplete; training must not start')
    for row in planned:
        if 'eligible_offsets' not in row:
            row['eligible_offsets']=torch.load(output/row['path'],weights_only=True,
                                               map_location='cpu',mmap=True)['eligible_offsets']
    torch.save({'config': config, 'shards': planned}, output / 'index.pt')
    summary = {'traces': len(traces), 'positions': sum(row['positions'] for row in planned),
        'eligible_positions': sum(len(row['eligible_offsets']) for row in planned),
        'shards': len(planned), 'seconds': time.monotonic() - started,
        'split_positions': {split: sum(row['positions'] for row in planned if row['split'] == split)
                            for split in ('train', 'validation', 'test')}}
    (output / 'complete.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tool-variant', choices=('forced-yes', *RATIONALE_ONLY_VARIANTS), default='forced-yes')
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--model-family', choices=('qwen3', 'qwen3.5', 'qwen3.8'), default='qwen3')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--endpoints', nargs='+', required=True)
    parser.add_argument('--concurrency', type=int, default=64)
    parser.add_argument('--max-new-tokens', type=int, default=192)
    parser.add_argument('--top-k', type=int, default=20)
    parser.add_argument('--trace-limit', type=int, default=0)
    parser.add_argument('--selection-index', type=Path)
    parser.add_argument('--positions-per-trace', type=int, default=0)
    parser.add_argument('--live-prefix-tokens', type=int, default=655360)
    parser.add_argument('--position-seed', type=int, default=20261031)
    args = parser.parse_args()
    run(**vars(args))


if __name__ == '__main__':
    main()
