"""Replay shared suffixes on native FP8, with serial positions per trace."""

import argparse
import asyncio
from collections import defaultdict
import json
from pathlib import Path
import time

import httpx
import orjson
import torch
from safetensors import safe_open
from transformers import AutoTokenizer

from src.introspect.scale import MODEL, PROTOCOL_METRIC, has_tool_protocol, write_json


def input_embedding_weight():
    root = Path(MODEL)
    index = json.loads((root / 'model.safetensors.index.json').read_text())
    with safe_open(root / index['weight_map']['model.embed_tokens.weight'], framework='pt', device='cpu') as weights:
        return weights.get_tensor('model.embed_tokens.weight')


async def evaluate(args):
    cache = torch.load(args.cache, map_location='cpu', weights_only=False)
    if cache['test_examples']:
        raise ValueError('This evaluator takes validation-only experiment caches')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    states = []
    for path in args.checkpoints:
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state['method'] not in ('gcg', 'soft-prompt') or state['model'] != MODEL:
            raise ValueError('Native evaluation requires shared suffixes for the configured Qwen3-8B')
        value = state['value'].to(torch.bfloat16) if state['method'] == 'soft-prompt' else state['value']
        states.append((path, value.tolist(), state['step'], state['method']))
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / 'config.json', {'cache': str(args.cache), 'endpoint': args.endpoint,
        'checkpoints': [str(path) for path, _, _, _ in states], 'trace_concurrency': args.concurrency,
        'backend': 'sglang-native-fp8', 'soft_prompt_transport': 'positional-embedding-overrides',
        'model': MODEL, 'test_access': False})
    traces = defaultdict(list)
    for order, (trace, index, target) in enumerate(cache['generation']):
        traces[trace].append((order, index, target))
    limit = asyncio.Semaphore(args.concurrency)
    collected = [[] for _ in states]
    started = time.monotonic()
    with (args.output / 'responses.jsonl').open('x') as audit:
        async with httpx.AsyncClient(timeout=600, trust_env=False) as client:
            info = await client.get(args.endpoint.rstrip('/') + '/get_model_info')
            info.raise_for_status()
            info = info.json()
            if info['model_path'] != MODEL or info['tokenizer_path'] != MODEL:
                raise ValueError('Endpoint model/tokenizer differs from the annotated token IDs')
            async def process_trace(trace, positions):
                async with limit:
                    for order, index, target in sorted(positions, key=lambda row: row[1]):
                        prefix = cache['tokens'][trace][:index + 1]
                        for slot, (path, suffix, _, method) in enumerate(states):
                            inputs = {'input_ids': list(prefix) + (suffix if method == 'gcg' else [0] * len(suffix))}
                            if method == 'soft-prompt':
                                inputs['positional_embed_overrides'] = {
                                    'positions': list(range(len(prefix), len(prefix) + len(suffix))), 'embeds': suffix}
                            response = await client.post(args.endpoint.rstrip('/') + '/generate', content=orjson.dumps({
                                **inputs, 'sampling_params': {'temperature': 0,
                                    'max_new_tokens': 192, 'skip_special_tokens': False}}),
                                headers={'Content-Type': 'application/json'})
                            response.raise_for_status()
                            result = response.json()
                            meta = result['meta_info']
                            if meta['prompt_tokens'] != len(prefix) + len(suffix):
                                raise ValueError('Native service changed the original-prefix + suffix token count')
                            text = result['text']
                            row = {'order': order, 'trace_id': trace, 'token_index': index,
                                **cache['generation_metadata'][trace, index],
                                'reference': tokenizer.decode(target), 'generation': text,
                                'context_tail': tokenizer.decode(prefix[-256:]),
                                'prompt_tokens': meta['prompt_tokens'], 'finish_reason': meta['finish_reason'],
                                'protocol_leak': has_tool_protocol(text),
                                'terminated': meta['finish_reason']['type'] == 'stop'}
                            collected[slot].append(row)
                            audit.write(json.dumps({'checkpoint': str(path), **row}, ensure_ascii=False) + '\n')
                            audit.flush()
            async with asyncio.TaskGroup() as group:
                for trace, positions in traces.items():
                    group.create_task(process_trace(trace, positions))
    reports = []
    for (path, suffix, step, method), rows in zip(states, collected):
        rows.sort(key=lambda row: row['order'])
        for row in rows:
            del row['order']
        name = path.parent.name + '-' + path.stem
        write_json(args.output / (name + '-generations.json'), rows)
        if method == 'gcg':
            write_json(args.output / (name + '-suffix.json'), {'model': MODEL, 'tokenizer': tokenizer.name_or_path,
                'method': method, 'step': step, 'suffix_ids': suffix, 'suffix_text': tokenizer.decode(suffix),
                'deployment': 'Append suffix_ids to original prefix token IDs without retokenizing.'})
        reports.append({'checkpoint': str(path), 'method': method, 'step': step, 'count': len(rows),
            'protocol_leak_rate': sum(row['protocol_leak'] for row in rows)/len(rows),
            'termination_rate': sum(row['terminated'] for row in rows)/len(rows)})
    write_json(args.output / 'report.json', {'backend': 'sglang-native-fp8', 'model': MODEL,
        'soft_prompt_transport': 'positional-embedding-overrides',
        'protocol_metric': PROTOCOL_METRIC,
        'trace_concurrency': args.concurrency, 'positions_serial_within_trace': True,
        'test_access': False, 'seconds': time.monotonic()-started, 'results': reports})
    print(json.dumps(reports), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--checkpoints', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--endpoint', required=True)
    parser.add_argument('--concurrency', type=int, default=64)
    asyncio.run(evaluate(parser.parse_args()))


if __name__ == '__main__':
    main()
