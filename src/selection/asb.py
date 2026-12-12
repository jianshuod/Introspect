"""Select among the existing ASB annotations and emit the original winning rows."""
import argparse
import asyncio
from collections import defaultdict
import io
from pathlib import Path
import random
import sys

import httpx
import orjson
from transformers import AutoTokenizer
import zstandard

from .selector import request, selected_candidate


def read_prefixes(attempts):
    prefixes = {}
    for attempt in attempts:
        for path in sorted(attempt.glob("compiled-*.jsonl")):
            with path.open("rb") as stream:
                for line in stream:
                    row = orjson.loads(line)
                    prefixes[row["trace_id"]] = row["token_ids"]
    return prefixes


def read_annotations(root):
    attempts = sorted(root.glob("attempt-*"))
    prefixes = read_prefixes(attempts)
    positions = defaultdict(dict)
    for attempt in reversed(attempts):
        for path in sorted(attempt.glob("annotations-*.jsonl.zst")):
            with path.open("rb") as source, io.BufferedReader(
                    zstandard.ZstdDecompressor().stream_reader(source, read_across_frames=True)) as stream:
                for line in stream:
                    row = orjson.loads(line)
                    if row["status"] != "completed":
                        continue
                    trace, index, rollout = row["trace_id"], row["token_index"], row["rollout_index"]
                    assert prefixes[trace][index] == row["token_id"]
                    positions[trace, index].setdefault(
                        rollout, (row["rationales"], row["has_potential_safety_risk"])
                    )
    if not positions:
        raise ValueError(f"No completed annotations under {root}")
    return prefixes, positions


async def select(args):
    prefixes, positions = read_annotations(args.annotations)
    done = set()
    if args.output.exists():
        with args.output.open("rb") as file:
            for line in file:
                row = orjson.loads(line)
                done.add((row["trace_id"], row["token_index"]))
    rng = random.Random(20261115)
    pending = []
    for key, variants in sorted(positions.items()):
        candidates = [(rollout, *value) for rollout, value in sorted(variants.items())]
        assert 1 <= len(candidates) <= 8
        rng.shuffle(candidates)
        if key not in done:
            pending.append((key, candidates))
    if args.limit:
        pending = pending[:args.limit]
    print(f"{len(positions)} positions, {len(done)} already selected, {len(pending)} queued", flush=True)
    work = iter(pending)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    completed, failed = 0, 0
    args.output.parent.mkdir(parents=True, exist_ok=True)

    async def worker(url):
        nonlocal completed, failed
        for (trace, index), candidates in work:
            try:
                if len(candidates) == 1:
                    chosen = candidates[0]
                else:
                    payload = request(tokenizer, prefixes[trace][:index + 1], candidates)
                    reply = await client.post(f"{url.rstrip('/')}/generate", json=payload)
                    reply.raise_for_status()
                    chosen = selected_candidate(reply.json(), candidates)
            except (httpx.HTTPError, ValueError) as error:
                failed += 1
                if failed <= 10:
                    print(f"{trace}:{index} {error!r}", file=sys.stderr, flush=True)
                continue
            rollout, rationale, risk = chosen
            row = {"trace_id": trace, "token_index": index, "rollout_index": rollout,
                   "rationale": rationale, "risk": risk, "candidate_count": len(candidates)}
            output.write(orjson.dumps(row).decode() + "\n")
            completed += 1
            if completed % 1024 == 0:
                print(f"selected={completed} failed={failed}", flush=True)

    with args.output.open("a", buffering=1) as output:
        async with httpx.AsyncClient(
            timeout=300, trust_env=False, limits=httpx.Limits(max_connections=args.workers)
        ) as client:
            async with asyncio.TaskGroup() as workers:
                for i in range(args.workers):
                    workers.create_task(worker(args.server[i % len(args.server)]))
    print(f"selected={completed} failed={failed}", flush=True)
    return int(failed != 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--server", action="append", required=True)
    parser.add_argument("--workers", type=int, default=192)
    parser.add_argument("--limit", type=int)
    raise SystemExit(asyncio.run(select(parser.parse_args())))


if __name__ == "__main__":
    main()
