"""Attach shared teacher distributions to the two matched readout datasets."""
import argparse
from pathlib import Path
import shutil
import sqlite3

from datasets import Value, load_from_disk
import numpy as np
from tokenizers import Tokenizer

from src.train.teacher_scores import plan_identity, score_identity


def materialize(args):
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    added = tokenizer.get_added_tokens_decoder()
    allowed = np.array([i not in added and '<' not in tokenizer.id_to_token(i)
                        for i in range(tokenizer.get_vocab_size())])
    with sqlite3.connect(args.scores.resolve().as_uri() + '?mode=ro', uri=True) as scores:
        saved = score_identity(scores)
        if saved is None or saved[0] != plan_identity(args.plan):
            raise ValueError('Scores lack a matching plan identity. Collect scores for this plan into a new database.')
        for split, name in (('train', 'train-1-front'), ('val', 'val-front')):
            plan = load_from_disk(str(args.plan / split)).select_columns(['rationale_length', 'front_offset'])
            columns = {'teacher_ids': [], 'teacher_logps': [], 'teacher_mask': []}
            rows = scores.execute('SELECT row, ids, logps FROM teacher WHERE split = ? ORDER BY row', (split,))
            for index, (row, ids, logps) in enumerate(rows):
                assert index == row
                assert len(ids) == len(logps) == plan[index]['rationale_length'] * 80
                ids_array = np.frombuffer(ids, dtype='<i4')
                columns['teacher_ids'].append(ids)
                columns['teacher_logps'].append(logps)
                mask = (ids_array < len(allowed)) & allowed[ids_array.clip(max=len(allowed) - 1)]
                columns['teacher_mask'].append(mask.tobytes())
            assert len(columns['teacher_ids']) == len(plan)
            for original, arm in ((args.front, 'verdict-front'), (args.rationale_only, 'rationale-only')):
                destination = args.output / arm
                destination.mkdir(parents=True, exist_ok=True)
                data = load_from_disk(str(original / name))
                assert len(data) == len(plan)
                for key, column in columns.items():
                    data = data.add_column(key, column, feature=Value('binary'))
                offsets = plan['front_offset'] if arm == 'verdict-front' else [0] * len(plan)
                data.add_column('teacher_offset', offsets, feature=Value('int32')).save_to_disk(str(destination / name))
                shutil.copyfile(original / 'summary.json', destination / 'summary.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('tokenizer', 'front', 'rationale-only', 'plan', 'scores', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    materialize(parser.parse_args())
