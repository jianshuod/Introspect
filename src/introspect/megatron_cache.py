"""Compute each frozen original trace KV once; slice it at annotation positions."""

import argparse
import json
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist

from src.introspect.megatron_prompt import initialize, frozen_trace_kv
from src.introspect.megatron_train import load_model, MODEL, OVERRIDES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('nccl')
    initialize(20261030)
    rank, world = dist.get_rank(), dist.get_world_size()
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    cache = torch.load(args.cache, map_location='cpu', weights_only=False)
    traces = sorted({row[0] for row in cache['train'] + cache['validation']})
    model = load_model()
    started = time.monotonic()
    for index, trace in enumerate(traces[rank::world]):
        kv = frozen_trace_kv(model, cache['tokens'][trace])
        destination = args.output / f'{trace}.pt'
        temporary = destination.with_suffix('.tmp')
        torch.save(kv, temporary)
        temporary.replace(destination)
        del kv
        if index % 32 == 0:
            print(json.dumps({'rank': rank, 'traces_written': index + 1,
                              'seconds': time.monotonic() - started}), flush=True)
    dist.barrier()
    if rank == 0:
        metadata = {'model': MODEL, 'model_overrides': json.loads(OVERRIDES.read_text()),
                    'source': str(args.cache.resolve()), 'dtype': 'bfloat16', 'traces': len(traces),
                    'tokens': sum(len(cache['tokens'][trace]) for trace in traces),
                    'coordinate_system': 'original native positions; pre-RoPE keys',
                    'future_tokens': 'Causal prefill; training reads only KV[:annotation_position+1].',
                    'seconds': time.monotonic() - started}
        (args.output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
        print(json.dumps(metadata), flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
