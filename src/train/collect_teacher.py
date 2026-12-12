"""Score prepared rationale tokens with the tool-conditioned Qwen teacher."""
import argparse
import asyncio
from base64 import b64decode
from pathlib import Path
import sqlite3

from datasets import load_from_disk
import httpx
import orjson

from src.train.teacher_scores import bind_scores, plan_identity


TOP_K = 20


def request(row):
    return {
        'input_ids': row['input_ids'],
        'sampling_params': {'max_new_tokens': 0, 'temperature': 1},
        'return_logprob': True,
        'logprob_start_len': row['rationale_start'] - 1,
        'top_logprobs_num': TOP_K,
        'return_flat_raw_top_logprobs': True,
        'return_flat_raw_top_logprobs_b64': True,
    }


def read_scores(row, response):
    meta = response['meta_info']
    length = row['rationale_length']
    suffix = row['input_ids'][row['rationale_start'] - 1:]
    token_logprobs = meta['input_token_logprobs']
    assert [token[1] for token in token_logprobs] == suffix
    assert token_logprobs[0][0] is None
    assert meta['input_top_logprobs_null_prefix'] == 1
    assert meta['input_top_logprobs_shape'] == [length, TOP_K]
    ids = b64decode(meta['input_top_logprobs_idx_flat_b64'])
    logps = b64decode(meta['input_top_logprobs_val_flat_b64'])
    assert len(ids) == len(logps) == length * TOP_K * 4
    return ids, logps


async def collect(args):
    with sqlite3.connect(args.output) as db:
        db.execute('CREATE TABLE IF NOT EXISTS teacher (split TEXT, row INTEGER, ids BLOB, logps BLOB,'
                   ' PRIMARY KEY(split, row)) WITHOUT ROWID')
        async with httpx.AsyncClient(timeout=300, trust_env=False,
                                    limits=httpx.Limits(max_connections=len(args.server) * args.per_server)) as client:
            responses = await asyncio.gather(*(client.get(server.rstrip('/') + '/model_info') for server in args.server))
            teachers = set()
            for response in responses:
                info = response.raise_for_status().json()
                teachers.add((info['model_path'], info.get('weight_version')))
            if len(teachers) != 1:
                raise ValueError('Score endpoints serve different teachers')
            bind_scores(db, (plan_identity(args.plan), *teachers.pop()))
            for split in args.split:
                data = load_from_disk(str(args.plan / split))
                total = min(args.limit, len(data)) if args.limit else len(data)
                done = {row for row, in db.execute('SELECT row FROM teacher WHERE split = ?', (split,))}
                pending = (index for index in range(total) if index not in done)
                completed = sum(index < total for index in done)
                print(f'{split} {completed}/{total} starting', flush=True)

                async def worker(server):
                    nonlocal completed
                    for index in pending:
                        row = data[index]
                        assert row['row'] == index
                        response = await client.post(server.rstrip('/') + '/generate',
                                                     content=orjson.dumps(request(row)),
                                                     headers={'Content-Type': 'application/json'})
                        response.raise_for_status()
                        ids, logps = read_scores(row, response.json())
                        db.execute('INSERT INTO teacher VALUES (?, ?, ?, ?)', (split, index, ids, logps))
                        completed += 1
                        if completed % 128 == 0:
                            db.commit()
                        if completed % 1024 == 0:
                            print(f'{split} {completed}/{total}', flush=True)

                try:
                    async with asyncio.TaskGroup() as group:
                        for server in args.server:
                            for _ in range(args.per_server):
                                group.create_task(worker(server))
                finally:
                    db.commit()
                print(f'{split} {completed}/{total} done', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--server', action='append', required=True)
    parser.add_argument('--per-server', type=int, default=24)
    parser.add_argument('--split', nargs='+', choices=('train', 'val'), default=['val', 'train'])
    parser.add_argument('--limit', type=int)
    asyncio.run(collect(parser.parse_args()))
