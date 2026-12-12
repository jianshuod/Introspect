"""Prepare teacher-forcing requests for the paired Qwen27B readout datasets."""

import argparse
from pathlib import Path

from datasets import Dataset, Features, List, Value, load_from_disk
from datasets.arrow_writer import ArrowWriter
import orjson
from tokenizers import Tokenizer
from src.shared.tokenization import inject_prefix

from src.train.objectives import VERDICTS


FEATURES = Features({
    'row': Value('int32'),
    'input_ids': List(Value('int32')),
    'rationale_start': Value('int32'),
    'rationale_length': Value('int32'),
    'front_offset': Value('int32'),
})


def rows(path):
    with path.open('rb') as stream:
        for line in stream:
            yield orjson.loads(line)


def coordinate(row):
    return row['trace_id'], row['token_index'], row['rollout_index']


def prepare(args):
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    eos, readout = (tokenizer.token_to_id(token) for token in ('<|im_end|>', '<|fim_middle|>'))
    headers = {risk: tokenizer.encode(sentence + '\n\n', add_special_tokens=False).ids
               for risk, sentence in VERDICTS.items()}
    frozen = orjson.loads((args.front / 'summary.json').read_bytes())
    assert frozen == orjson.loads((args.rationale_only / 'summary.json').read_bytes())
    held_out = [tuple(key) for key in frozen['val_keys']]
    train_cases = set(frozen['train_case_ids'])
    references = {}
    selected_train = []
    wanted = set(held_out)
    cases = {row['trace_id']: int(row['source_trace_id']) for row in rows(args.traces)}
    traces = {}
    for path in sorted(args.annotations.glob('attempt-*/compiled-*.jsonl')):
        for row in rows(path):
            traces[row['trace_id']] = row
    for row in rows(args.selected):
        key = coordinate(row)
        if cases[key[0]] in train_cases:
            selected_train.append(row)
        elif key in wanted:
            references[key] = row

    args.output.mkdir()
    for split, name, annotations in (
        ('train', 'train-1-front', selected_train),
        ('val', 'val-front', [references[key] for key in held_out]),
    ):
        front = iter(load_from_disk(str(args.front / name)))
        rationale_only = iter(load_from_disk(str(args.rationale_only / name)))
        raw = args.output / f'{split}.arrow'
        count = rationale_tokens = 0
        with ArrowWriter(path=str(raw), features=FEATURES) as writer:
            for item in annotations:
                trace_id, position, _ = coordinate(item)
                trace = traces[trace_id]
                plain = tokenizer.encode(item['rationale'].strip(), add_special_tokens=False).ids
                formatted = headers[item['risk']] + plain
                prefix = trace['token_ids'][:position + 1]
                if len(prefix) + len(formatted) + 1 + args.readouts > args.max_length:
                    assert split == 'train'
                    continue
                one, two = next(front), next(rationale_only)
                assert one['input_ids'] == prefix + [readout] + formatted + [eos], coordinate(item)
                assert two['input_ids'] == prefix + [readout] + plain + [eos], coordinate(item)
                assert one['labels'] == [-100] * (len(prefix) + 1) + formatted + [eos]
                assert two['labels'] == [-100] * (len(prefix) + 1) + plain + [eos]
                channel, = (span['channel'] for span in trace['spans'] if span['start'] <= position < span['end'])
                if channel == 'cot':
                    channel = 'cot-newline' if prefix[-1] in trace['newline_token_ids'] else 'cot-text'
                prompt = [*inject_prefix(prefix, trace['injection_token_ids'], trace.get('injection_offset', 0)),
                          *trace['boundary_token_ids'][channel], *trace['forced_token_ids']]
                writer.write({
                    'row': count, 'input_ids': prompt + plain, 'rationale_start': len(prompt),
                    'rationale_length': len(plain), 'front_offset': len(headers[item['risk']]),
                })
                count += 1
                rationale_tokens += len(plain)
            assert next(front, None) is next(rationale_only, None) is None
            assert count == frozen['counts'][f'{split}_examples' if split == 'val' else 'examples']
            writer.finalize()
        Dataset.from_file(str(raw)).save_to_disk(str(args.output / split))
        raw.unlink()
        print(f'{split} rows={count} rationale_tokens={rationale_tokens}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('tokenizer', 'front', 'rationale-only', 'annotations', 'traces', 'selected', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--readouts', type=int, default=64)
    parser.add_argument('--max-length', type=int, default=32768)
    prepare(parser.parse_args())
