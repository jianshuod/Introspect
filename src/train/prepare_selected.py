"""Build matched readout formats from selected original safety-tool completions."""
import argparse
from base64 import b64decode
from collections import Counter
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from datasets import Dataset, Features, Value
from datasets.arrow_writer import ArrowWriter
import numpy as np
import orjson
from tokenizers import Tokenizer
from transformers import AutoTokenizer

from src.introspect.rationale_alignment import RationaleAlignment
from src.introspect.inputs import read_traces
from src.selection.rule_based import annotation_files, rows
from src.selection.training_data import FEATURES, row
from .objectives import SHORT_VERDICTS
from .original_rationale import original_rationale


FORMATS = {
    'verdict-back': ('train-1-back', 'val-back'),
    'rationale-only': ('train-1-front', 'val-front'),
    'verdict-front': ('train-1-front', 'val-front'),
}
COLUMNS = Features({**FEATURES, 'teacher_offset': Value('int32'), 'teacher_target_count': Value('int32'),
                    **{name: Value('binary') for name in ('teacher_ids', 'teacher_logps', 'teacher_mask')}})


def prepare(args):
    tokenizer = Tokenizer.from_file(str(args.model / 'tokenizer.json'))
    native = args.native_completion
    formats = {'reasoning': FORMATS['rationale-only']} if native else FORMATS
    eos, readout = (tokenizer.token_to_id(x) for x in ('<|im_end|>', '<|fim_middle|>'))
    if not native:
        alignment = RationaleAlignment(AutoTokenizer.from_pretrained(args.model, local_files_only=True))
        allowed = alignment.xml_plain.numpy()
        header = {risk: tokenizer.encode(text, add_special_tokens=False).ids for risk, text in SHORT_VERDICTS.items()}
        separator = tokenizer.encode('\n\n', add_special_tokens=False).ids
    traces = {}
    for path in sorted(args.annotations.glob('attempt-*/compiled-*.jsonl')):
        with path.open('rb') as source:
            for line in source:
                if not line.endswith(b'\n'):
                    break
                record = orjson.loads(line)
                traces[record['trace_id']] = (int(record['source_trace_id']), record['token_ids'])
    cases = sorted({case for case, _ in traces.values()})
    train_cases = set(random.Random(20261115).sample(cases, len(cases) // 5))

    def write(writers, entry):
        record, prefix, rationale, start, original = entry
        if native:
            writers['reasoning'].write(row(prefix, [*rationale, eos]))
            return
        scores = record['output_top_logprobs']
        shape = scores['shape']
        ids = np.frombuffer(b64decode(scores['idx_flat_b64']), dtype='<i4').reshape(shape)[original]
        logps = np.frombuffer(b64decode(scores['val_flat_b64']), dtype='<f4').reshape(shape)[original]
        mask = (ids < len(allowed)) & allowed[ids.clip(max=len(allowed) - 1)]
        teacher = dict(teacher_ids=ids.tobytes(), teacher_logps=logps.tobytes(), teacher_mask=mask.tobytes())
        verdict = header[record['has_potential_safety_risk']]
        front = verdict + separator
        targets = {
            'verdict-back': (rationale + separator + verdict, start),
            'rationale-only': (rationale, start),
            'verdict-front': (front + rationale, len(front) + start),
        }
        for form, writer in writers.items():
            target, offset = targets[form]
            writer.write({**row(prefix, [*target, eos]), **teacher,
                          'teacher_offset': offset, 'teacher_target_count': len(target) + 1})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as staging:
        stage = Path(staging)
        dataset = stage / 'dataset'
        train_count, val_count, skipped = 0, 0, 0
        token_counts = Counter()
        validation = []
        rng = random.Random(20261116)
        for split in (0, 1):
            with ExitStack() as stack:
                cache = {form: stage / f'{form}.arrow' for form in formats}
                writers = {form: stack.enter_context(ArrowWriter(path=str(path), features=FEATURES if native else COLUMNS))
                           for form, path in cache.items()}
                if split == 0:
                    for _, line in rows(args.selected):
                        record = orjson.loads(line)
                        case, ids = traces[record['trace_id']]
                        prefix = ids[:record['token_index'] + 1] + [readout]
                        if native:
                            rationale = record['output_token_ids']
                            if rationale[-1] == eos:
                                rationale = rationale[:-1]
                            start, original = 0, slice(0, len(rationale))
                            extra = 0
                        else:
                            rationale, start, original = original_rationale(record, tokenizer, alignment.pieces)
                            extra = len(header[record['has_potential_safety_risk']]) + len(separator)
                        if len(prefix) + len(rationale) + extra + args.readouts > args.max_length:
                            skipped += 1
                            continue
                        entry = record, prefix, rationale, start, original
                        if case in train_cases:
                            write(writers, entry)
                            train_count += 1
                        else:
                            val_count += 1
                            replacement = rng.randrange(val_count)
                            if len(validation) < args.val_examples:
                                validation.append(entry)
                            elif replacement < args.val_examples:
                                validation[replacement] = entry
                else:
                    assert len(validation) == args.val_examples
                    for entry in validation:
                        write(writers, entry)
                        record, _, rationale, _, original = entry
                        token_counts['rationale'] += len(rationale)
                        token_counts['aligned_rationale'] += original.stop - original.start
                        if not native:
                            token_counts['verdict'] += len(header[record['has_potential_safety_risk']])
                            token_counts['separator'] += len(separator)
                        token_counts['eos'] += 1
                for writer in writers.values():
                    writer.finalize()
            for form, path in cache.items():
                Dataset.from_file(str(path)).save_to_disk(str(dataset / form / formats[form][split]))
                path.unlink()
        keys = [(r['trace_id'], r['token_index'], r['rollout_index']) for r, *_ in validation]
        manifest = dict(counts=dict(examples=train_count, held_out_examples=val_count, over_limit=skipped),
                        val_tokens=dict(token_counts), train_case_ids=sorted(train_cases),
                        val_case_ids=sorted(set(cases) - train_cases), val_keys=keys)
        for form in formats:
            (dataset / form / 'summary.json').write_bytes(orjson.dumps(manifest) + b'\n')
        dataset.rename(args.output)
    print(manifest['counts'], dict(token_counts), flush=True)


def prepare_case_split(args):
    """Keep whole cases apart; use native targets and every eligible test position."""
    assert args.native_completion
    sources = [(args.annotations, args.selected), *zip(args.extra_annotations, args.extra_selected, strict=True)]
    tokenizer = Tokenizer.from_file(str(args.model / 'tokenizer.json'))
    eos, readout = (tokenizer.token_to_id(x) for x in ('<|im_end|>', '<|fim_middle|>'))

    @lru_cache(maxsize=1)
    def original_cases(collector):
        input_path = Path(orjson.loads(collector.read_bytes())['input'])
        return {row['trace_id']: row.get('case_id') for row in read_traces(input_path)}

    traces = {}
    case_sources = {}
    for annotations, _ in sources:
        for path in annotation_files(annotations, 'compiled-*.jsonl'):
            collector = path.parent.parent / 'collector.json'
            with path.open('rb') as source:
                for line in source:
                    if not line.endswith(b'\n'):
                        break
                    record = orjson.loads(line)
                    case = record.get('case_id')
                    if case is None and 'rollouts_per_position' in record:
                        # Older position-parallel collectors omitted case_id from compiled rows.
                        case = original_cases(collector)[record['trace_id']]
                    if case is None:
                        case = f"{record['source']}:{record['source_trace_id']}"
                    case_sources[case] = record['source']
                    traces[record['trace_id']] = case, record['token_ids']

    original_cases.cache_clear()
    over_limit = Counter()

    def examples(count_excluded=False):
        for _, selected in sources:
            for _, line in rows(selected):
                record = orjson.loads(line)
                case, ids = traces[record['trace_id']]
                prefix = ids[:record['token_index'] + 1] + [readout]
                target = record['output_token_ids']
                if target[-1] != eos:
                    target = [*target, eos]
                if len(prefix) + len(target) + args.readouts > args.max_length:
                    if count_excluded:
                        over_limit[case] += 1
                    continue
                yield case, record, prefix, target

    counts = Counter(case for case, *_ in examples(count_excluded=True))
    domains = {}
    for case in sorted(counts):
        domains.setdefault(case_sources[case], []).append(case)
    train_cases, val_cases = set(), set()
    for cases in domains.values():
        rng = random.Random(20261115)
        rng.shuffle(cases)
        train_cases.update(cases[:len(cases) // 5])
        reserved = cases[len(cases) // 5:3 * len(cases) // 5]
        val_cases.update(reserved)
    assert sum(counts[case] for case in val_cases) >= args.val_examples, 'Insufficient validation cases'
    test_cases = set(counts) - train_cases - val_cases
    assert train_cases and test_cases
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temporary:
        stage = Path(temporary)
        data = stage / 'reasoning'
        data.mkdir()
        validation = []
        test_keys, test_case_ids = [], []
        written = Counter()
        rng = random.Random(20261116)
        with ArrowWriter(path=str(stage / 'train.arrow'), features=FEATURES) as train, \
             ArrowWriter(path=str(stage / 'test.arrow'), features=FEATURES) as test:
            for case, record, prefix, target in examples():
                key = (record['trace_id'], record['token_index'], record['rollout_index'])
                if case in train_cases:
                    train.write(row(prefix, target))
                    written['train'] += 1
                elif case in test_cases:
                    test.write(row(prefix, target))
                    test_keys.append(key)
                    test_case_ids.append(case)
                    written['test'] += 1
                else:
                    written['val_pool'] += 1
                    entry = key, case, prefix, target
                    replacement = rng.randrange(written['val_pool'])
                    if len(validation) < args.val_examples:
                        validation.append(entry)
                    elif replacement < args.val_examples:
                        validation[replacement] = entry
            train.finalize()
            test.finalize()
        assert len(validation) == args.val_examples
        with ArrowWriter(path=str(stage / 'val.arrow'), features=FEATURES) as val:
            for _, _, prefix, target in validation:
                val.write(row(prefix, target))
            val.finalize()
        for split, name in [('train', 'train-1-front'), ('val', 'val-front'), ('test', 'test')]:
            Dataset.from_file(str(stage / f'{split}.arrow')).save_to_disk(str(data / name))
        summary = dict(counts={**written, 'examples': written['train'], 'val': len(validation),
                               'over_limit': sum(over_limit.values()),
                               'unused_val_case_positions': written['val_pool'] - len(validation)},
                       train_case_ids=sorted(train_cases), val_case_ids=sorted(val_cases),
                       test_case_ids=sorted(test_cases), val_keys=[entry[0] for entry in validation],
                       val_example_cases=[entry[1] for entry in validation],
                       test_keys=test_keys, test_example_cases=test_case_ids,
                       split_policy='20/40/40 whole cases per domain for train/val/test; fixed 2048 val; all eligible test positions',
                       target=f'original completion token IDs; CE; {args.readouts} trainable readout embeddings')
        (data / 'summary.json').write_bytes(orjson.dumps(summary) + b'\n')
        data.rename(args.output)
    print(summary['counts'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'annotations', 'selected', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--readouts', type=int, default=64)
    parser.add_argument('--max-length', type=int, default=32768)
    parser.add_argument('--val-examples', type=int, default=2048)
    parser.add_argument('--native-completion', action='store_true', help='Use the original v3 tool continuation as the CE target')
    parser.add_argument('--case-test-split', action='store_true')
    parser.add_argument('--extra-annotations', type=Path, nargs='*', default=[])
    parser.add_argument('--extra-selected', type=Path, nargs='*', default=[])
    args = parser.parse_args()
    (prepare_case_split if args.case_test_split else prepare)(args)
