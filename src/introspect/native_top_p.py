"""Score original tokens against the unmodified prefix's T=1 nucleus."""

import argparse
import asyncio
import math
from pathlib import Path

import httpx
import orjson


def nucleus_membership(logprobs, target, p):
    """Include the crossing token and all tokens tied with its probability."""
    mass = 0
    for logprob in logprobs:
        if target >= logprob:
            return True
        mass += math.exp(logprob)
        if mass >= p:
            return False
    return None


async def score(args):
    ids = [row[1] for row in orjson.loads(args.token_logprobs.read_bytes())]
    config = orjson.loads((args.model_path / 'config.json').read_bytes())
    vocab_size = config.get('text_config', config)['vocab_size']
    rows = {}
    journal = args.output.with_suffix('.jsonl')
    if journal.exists():
        rows = {row['index']: row for row in map(orjson.loads, journal.read_bytes().splitlines())
                if any(token == row['token_id'] for lp, token in row['alternatives'])}
    queue = asyncio.Queue()
    for index in range(1, len(ids)):
        if index not in rows:
            queue.put_nowait(index)
    async with httpx.AsyncClient(trust_env=False, timeout=600) as client:
        with journal.open('ab', buffering=0) as stream:
            async def worker(endpoint):
                while not queue.empty():
                    index = queue.get_nowait()
                    k = 128
                    while True:
                        response = await client.post(endpoint + '/generate', json=dict(
                            input_ids=ids[:index], return_logprob=True, logprob_start_len=-1,
                            top_logprobs_num=k, token_ids_logprob=[ids[index]],
                            sampling_params=dict(temperature=1, top_k=-1, top_p=1, max_new_tokens=1,
                                custom_params=dict(cache_prefix_len=0, skip_radix_cache_insert=True))))
                        response.raise_for_status()
                        meta = response.json()['meta_info']
                        assert meta['cached_tokens'] == 0
                        target = meta['output_token_ids_logprobs'][0][0][0]
                        top = [row[0] for row in meta['output_top_logprobs'][0]]
                        inside = nucleus_membership(top, target, args.top_p)
                        teacher_rank = next((j for j, row in enumerate(meta['output_top_logprobs'][0])
                                             if row[1] == ids[index]), None)
                        if inside is not None and teacher_rank is not None:
                            break
                        if k == vocab_size:
                            raise ValueError('Full-vocabulary scores lack the teacher token or nucleus boundary')
                        k = min(k * 2, vocab_size)
                    alternatives = [[lp, token] for lp, token, _ in meta['output_top_logprobs'][0]
                                    [:max(20, teacher_rank + 1)]]
                    row = dict(index=index, token_id=ids[index], logprob=target, inside=inside,
                               top_k_scored=k, alternatives=alternatives)
                    rows[index] = row
                    stream.write(orjson.dumps(row) + b'\n')
                    if len(rows) % 100 == 0:
                        print(f'{len(rows)}/{len(ids)-1}', flush=True)
            await asyncio.gather(*(worker(endpoint) for endpoint in args.server_url for _ in range(args.workers)))
    args.output.write_bytes(orjson.dumps(dict(token_ids=ids, temperature=1, top_p=args.top_p,
        top_k=-1, boundary_ties='included',
        logprobs=[None] + [rows[i]['logprob'] for i in range(1, len(ids))],
        alternatives=[[]] + [rows[i]['alternatives'] for i in range(1, len(ids))],
        inside=[None] + [rows[i]['inside'] for i in range(1, len(ids))])))
    print(f'Complete: {sum(row["inside"] for row in rows.values())}/{len(rows)} in nucleus', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--token-logprobs', type=Path, required=True)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--server-url', action='append', required=True)
    parser.add_argument('--workers', type=int, default=1, help='Per server; use 1 for fixed batch layout')
    parser.add_argument('--top-p', type=float, default=.95)
    asyncio.run(score(parser.parse_args()))


if __name__ == '__main__':
    main()
