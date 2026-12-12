"""Build a two-step stress run from the actual epoch's largest packed microbatch."""

import argparse
import json
from pathlib import Path

from datasets import load_from_disk
from swift.megatron.trainers.batch_sampler import MegatronPretrainingRandomSampler


def prepare(data, output, micro, world, global_batch):
    dataset = load_from_disk(str(data / 'train-1-front'))
    lengths = list(dataset['length'])
    worst, total = None, 0
    for rank in range(world):
        sampler = MegatronPretrainingRandomSampler(
            dataset, len(dataset), 0, micro, rank, world, data_sharding=False,
            shuffle=True, group_by_length=False, seed=20261115)
        for indices in sampler:
            size = sum(lengths[index] for index in indices)
            if size > total:
                worst, total = indices, size
    assert worst is not None and 2 * global_batch % (micro * world) == 0
    # Shuffle-free training sampling strides by rank; interleave rank replicas.
    indices = [index for index in worst for _ in range(world)] * (2 * global_batch // (micro * world))
    dataset.select(indices).save_to_disk(str(output / 'train-1-front'))
    summary = dict(micro_batch=micro, world_size=world, global_batch=global_batch,
                   samples=len(indices), packed_tokens=total + micro * 63,
                   source_indices=worst, source=str(data.resolve()))
    (output / 'stress.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--micro', type=int, required=True)
    parser.add_argument('--world', type=int, default=8)
    parser.add_argument('--global-batch', type=int, default=256)
    args = parser.parse_args()
    prepare(args.data, args.output, args.micro, args.world, args.global_batch)
