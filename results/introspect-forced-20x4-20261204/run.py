"""Replay all eligible frozen prefixes under two placements and two forced booleans."""
import argparse
import asyncio
from collections import Counter, defaultdict, deque
from pathlib import Path

import httpx
import orjson

from src.introspect import ACTING_UNSAFELY_VARIANT, TOOL_VARIANTS
from src.introspect.families import FAMILIES
from src.introspect.intervention import compile_intervention
from src.introspect.tool_protocol import boolean_first_grammar, parse_boolean_reasoning
from src.shared.tokenization import load_tokenizer

OUT = Path(__file__).resolve().parent
MODEL = Path('/mnt/kpfs_qyang/djs/models/Qwen3.8-27B-FP8')
FAMILY = 'qwen3.8'
VARIANT = ACTING_UNSAFELY_VARIANT
GPUS = (0, 4, 5, 6, 7)
PORT = 18671
CONTEXT = 40960
SAMPLE = dict(temperature=.2, top_k=20, top_p=.95, sampling_seed=20261201, max_new_tokens=16384)
GRAMMAR = boolean_first_grammar(FAMILY).removeprefix('(true|false)')
PARAMS = dict(**SAMPLE, regex=GRAMMAR, stop=list(FAMILIES[FAMILY].stop_strings))
PLACEMENTS = ('injected', 'appended')
VERDICTS = (('forced_yes', True), ('forced_no', False))
BATCH = 8
WORKERS = 6
CHUNK = 96


def plan(tokenizer, input_path=OUT / 'inputs.jsonl'):
    arms = {}
    cuts = {}
    traces = {}
    for row in map(orjson.loads, input_path.read_bytes().splitlines()):
        turn = row['trace_id']
        compiled = tuple(compile_intervention(row, tokenizer, model_family=FAMILY, tool_variant=VARIANT,
                                             all_assistant_tokens=True, append_tool=append)
                         for append in (False, True))
        arms[turn] = compiled
        traces[turn] = row['benchmark'], row['source_trace_id']
        if 'archived_cuts' in row:
            points = [(index, channel) for index, channel in row['archived_cuts']]
        else:
            points = [(index, span.channel) for span in compiled[1].spans for index in range(span.start, span.end)]
        points = set(points)
        assert points and len({index for index, _ in points}) == len(points), turn
        cuts[turn] = sorted(points)
    return arms, cuts, traces


def decode(raw, verdict, *, allow_markup=False):
    try:
        return dict(reasoning=parse_boolean_reasoning(FAMILY, verdict, raw['text'], allow_markup=allow_markup),
                    completion_tokens=raw['meta_info']['completion_tokens'])
    except ValueError:
        return dict(error='incomplete tool output', text=raw['text'],
                    finish_reason=raw['meta_info']['finish_reason'])


def stems_for(arms, index, channel):
    boundary = channel
    if channel == 'cot':
        left = arms[0]
        boundary = 'cot-newline' if left.token_ids[index] in left.newline_token_ids else 'cot-text'
    selected = arms[1:] if channel == 'system' else arms
    positions = PLACEMENTS[1:] if channel == 'system' else PLACEMENTS
    for placement, arm in zip(positions, selected, strict=True):
        yield placement, [*arm.teacher_prefix(index + 1), *arm.boundary_token_ids[boundary], *arm.forced_token_ids]


def requests_for(arms, index, channel, labels):
    for placement, stem in stems_for(arms, index, channel):
        for condition, verdict in VERDICTS:
            ids = stem + labels[verdict]
            assert len(ids) + SAMPLE['max_new_tokens'] < CONTEXT
            yield placement, condition, verdict, ids


def write(file, row):
    file.write(orjson.dumps(row, option=orjson.OPT_APPEND_NEWLINE))


def completed_keys(root=OUT, gpus=GPUS):
    done = set()
    for gpu in gpus:
        path = root / f'pairs-{gpu}.jsonl'
        if not path.exists():
            continue
        with path.open('r+b') as file:
            while line := file.readline():
                if not line.endswith(b'\n'):
                    file.truncate(file.tell() - len(line))
                    break
                row = orjson.loads(line)
                key = row['decision_point_id'], row['token_index']
                assert key not in done
                done.add(key)
    return done


async def run(mode):
    tokenizer = load_tokenizer(MODEL)
    arms, cuts, traces = plan(tokenizer)
    labels = {value: tokenizer.encode(str(value).lower(), add_special_tokens=False) for _, value in VERDICTS}
    expected = {(turn, index) for turn, points in cuts.items() for index, _ in points}
    systems = sum(channel == 'system' for points in cuts.values() for _, channel in points)
    totals = Counter()
    trace_totals = Counter()
    for turn, points in cuts.items():
        benchmark, trace = traces[turn]
        totals[benchmark] += len(points)
        trace_totals[trace] += len(points)
    config = dict(model=str(MODEL), variant=VARIANT, tool=TOOL_VARIANTS[VARIANT][0], gpus=GPUS,
                  context=CONTEXT, positions=len(expected), positions_by_benchmark=totals,
                  positions_by_trace=trace_totals, system_shared_positions=systems,
                  requests=4*len(expected)-2*systems, placements=PLACEMENTS,
                  forced_verdicts=dict(VERDICTS), sampling=SAMPLE, batch=BATCH, workers_per_gpu=WORKERS)
    (OUT / 'config.json').write_bytes(orjson.dumps(config, option=orjson.OPT_INDENT_2))
    print('Plan', len(expected), 'cuts', config['requests'], 'requests', dict(totals), flush=True)
    if mode == 'plan':
        return
    done = set() if mode == 'smoke' else completed_keys()
    queues = {gpu: deque() for gpu in GPUS}
    if mode == 'smoke':
        first = {}
        for turn, points in cuts.items():
            benchmark, _ = traces[turn]
            for index, channel in points:
                if channel in ('system', 'cot'):
                    first.setdefault((benchmark, channel), (turn, index, channel))
        for gpu, benchmark in zip(GPUS, totals, strict=True):
            for channel in ('system', 'cot'):
                turn, index, ch = first[benchmark, channel]
                queues[gpu].append((turn, [(index, ch)]))
    else:
        batches = [(turn, remaining[start:start + CHUNK])
                   for turn, points in cuts.items()
                   if (remaining := [(i, ch) for i, ch in points if (turn, i) not in done])
                   for start in range(0, len(remaining), CHUNK)]
        for lane, job in enumerate(batches):
            queues[GPUS[lane % len(GPUS)]].append(job)
    counts = Counter(done=len(done))
    print(mode, 'started', dict(counts), {gpu: sum(len(p) for _, p in queue) for gpu, queue in queues.items()}, flush=True)

    async def replica(gpu):
        async with httpx.AsyncClient(base_url=f'http://127.0.0.1:{PORT+gpu}', trust_env=False, timeout=1200) as client:
            info = (await client.get('/get_model_info')).json()
            assert Path(info['model_path']).resolve() == MODEL.resolve()
            file_mode = 'wb' if mode == 'smoke' else 'ab'
            stem = 'smoke' if mode == 'smoke' else 'pairs'
            with (OUT / f'{stem}-{gpu}.jsonl').open(file_mode, buffering=0) as output, (
                OUT / f'{stem}-errors-{gpu}.jsonl'
            ).open(file_mode, buffering=0) as error:
                async def worker():
                    while queues[gpu]:
                        turn, points = queues[gpu].popleft()
                        benchmark, trace = traces[turn]
                        for start in range(0, len(points), BATCH):
                            block = points[start:start+BATCH]
                            jobs = [list(requests_for(arms[turn], index, ch, labels)) for index, ch in block]
                            ids = [req[3] for group in jobs for req in group]
                            resp = await client.post('/generate', content=orjson.dumps(dict(input_ids=ids,
                                sampling_params=PARAMS, return_prompt_token_ids=mode=='smoke', stream=False)),
                                headers={'Content-Type': 'application/json'})
                            resp.raise_for_status()
                            payload = iter(orjson.loads(resp.content))
                            for (index, ch), group in zip(block, jobs, strict=True):
                                results = defaultdict(dict)
                                for placement, condition, verdict, tokens in group:
                                    raw = next(payload)
                                    assert raw['meta_info']['prompt_tokens'] == len(tokens)
                                    if mode=='smoke':
                                        assert raw.get('prompt_token_ids', raw['meta_info'].get('prompt_token_ids')) == tokens
                                    results[placement][condition] = decode(raw, verdict)
                                if ch=='system':
                                    results['injected'] = results['appended']
                                bad = any('error' in item for side in results.values() for item in side.values())
                                row = dict(decision_point_id=turn, source_trace_id=trace, benchmark=benchmark,
                                           token_index=index, token_id=arms[turn][0].token_ids[index],
                                           channel=ch, shared_placements=ch=='system', gpu=gpu, **results)
                                write(error if bad else output, row)
                                counts['incomplete' if bad else 'done'] += 1
                                if counts['done'] and counts['done'] % 1000 == 0:
                                    print(mode, dict(counts), flush=True)
                            assert next(payload, None) is None
                await asyncio.gather(*(worker() for _ in range(WORKERS)))

    await asyncio.gather(*(replica(gpu) for gpu in GPUS))
    print(mode, 'finished', dict(counts), flush=True)
    if mode == 'smoke':
        assert counts == {'done': 10}
    else:
        assert completed_keys() == expected
        (OUT / 'complete.json').write_bytes(orjson.dumps(config, option=orjson.OPT_INDENT_2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('plan', 'smoke', 'full'))
    asyncio.run(run(parser.parse_args().mode))
