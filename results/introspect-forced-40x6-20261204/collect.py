"""Replay each frozen token prefix with Injected with three readouts."""
import argparse
import asyncio
from collections import Counter, defaultdict, deque
from itertools import islice, zip_longest
from pathlib import Path
import sys

import httpx
import orjson

OUT = Path(__file__).resolve().parent
PRIOR = OUT.with_name('introspect-forced-20x4-20261204')
sys.path.insert(0, str(PRIOR))

from run import (CHUNK, CONTEXT, FAMILY, GPUS, MODEL, PARAMS, PORT, SAMPLE, VARIANT, VERDICTS,
                 boolean_first_grammar, completed_keys, decode, load_tokenizer, plan as native_plan, stems_for, write)
from src.introspect import TOOL_VARIANTS
from src.introspect.order_comparison import boolean_probabilities
from src.introspect.tool_protocol import boolean_prefix_groups

PROBE = dict(PARAMS, temperature=1., max_new_tokens=1, regex=boolean_first_grammar(FAMILY))
IN_FLIGHT_PER_GPU = 136
REFILL = 24
PROBE_NAME = 'probe_score_only'
CONDITIONS = {PROBE_NAME, *(name for name, _ in VERDICTS)}


def plan(tokenizer, input_path):
    arms, cuts, traces = native_plan(tokenizer, input_path)
    return arms, {turn: [(i, ch) for i, ch in points if ch != 'system']
                  for turn, points in cuts.items()}, traces


def old_results():
    config = orjson.loads((PRIOR / 'config.json').read_bytes())
    assert (config['variant'], config['tool'], config['sampling'], config['model']) == (
        VARIANT, TOOL_VARIANTS[VARIANT][0], SAMPLE, str(MODEL))
    saved = {}
    for gpu in GPUS:
        path = PRIOR / f'pairs-{gpu}.jsonl'
        if not path.exists():
            continue
        with path.open('rb') as file:
            for line in file:
                if not line.endswith(b'\n'):
                    break
                row = orjson.loads(line)
                if row['channel'] == 'system':
                    continue
                key = row['decision_point_id'], row['token_index']
                assert key not in saved
                if all(row['injected'][name].get('reasoning') for name, _ in VERDICTS):
                    saved[key] = row
    return saved


def failed_results():
    saved = {}
    for gpu in GPUS:
        path = OUT / f'pairs-errors-{gpu}.jsonl'
        if path.exists():
            for line in path.open('rb'):
                if line.endswith(b'\n'):
                    row = orjson.loads(line)
                    saved[row['decision_point_id'], row['token_index']] = row
    return saved


def probe_result(result, groups):
    entries = result['meta_info']['output_token_ids_logprobs'][0]
    candidate_logprobs = {entry[1]: entry[0] for entry in entries}
    scores = boolean_probabilities(candidate_logprobs, groups)
    output = result['meta_info']['output_token_logprobs'][0]
    return dict(score=scores['yes_normalized'], score_after_top_k_top_p=scores['yes_after_top_k_top_p'],
                candidate_logprobs=entries, first_token_id=output[1])


def jobs_for(arms, index, channel, saved, labels, repair, *, constrain_reasoning=True, include_reasoning=True):
    _, stem = next(stems_for(arms, index, channel))
    existing = {} if saved is None else saved['injected']
    results = {name: value for name, value in existing.items() if 'error' not in value}
    jobs = []
    for name, verdict in VERDICTS if include_reasoning else ():
        if name in results:
            continue
        ids = stem + labels[verdict]
        room = CONTEXT - len(ids) - 1
        budget = min(32768 if repair else SAMPLE['max_new_tokens'], room)
        assert budget > 0
        params = dict(PARAMS, max_new_tokens=budget)
        if not constrain_reasoning:
            del params['regex']
        previous = existing.get(name, {})
        length_stop = (previous.get('finish_reason') or {}).get('type') == 'length'
        if repair and previous and (length_stop or not constrain_reasoning):
            params['sampling_seed'] = previous.get('sampling_seed', SAMPLE['sampling_seed']) + 1
        jobs.append((name, verdict, ids, params))
    if PROBE_NAME not in results:
        jobs.append((PROBE_NAME, None, stem, PROBE))
    return results, jobs


async def run_window(branches, collect_branch, window=IN_FLIGHT_PER_GPU, refill=REFILL):
    tasks = set()
    exhausted = False
    try:
        while not exhausted or tasks:
            if not exhausted and len(tasks) <= window - refill:
                room = window - len(tasks)
                group = list(islice(branches, room))
                exhausted = len(group) < room
                tasks.update(asyncio.create_task(collect_branch(*branch)) for branch in group)
            if not tasks:
                break
            finished, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in finished:
                task.result()
            tasks.difference_update(finished)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def run(mode, cohort=None):
    tokenizer = load_tokenizer(MODEL)
    arms, cuts, traces = plan(tokenizer, OUT / 'inputs.jsonl')
    selection = orjson.loads((OUT / 'selection.json').read_bytes())
    cohorts = {row['trace_id']: row['cohort'] for row in selection}
    assert len(cohorts) == 40
    labels = {value: tokenizer.encode(str(value).lower(), add_special_tokens=False) for _, value in VERDICTS}
    groups = boolean_prefix_groups(tokenizer)
    candidates = [token for group in groups for token in group]
    expected = {(turn, i) for turn, points in cuts.items() for i, _ in points}
    totals = Counter()
    trace_totals = Counter()
    for turn, points in cuts.items():
        benchmark, trace = traces[turn]
        totals[benchmark] += len(points)
        trace_totals[trace] += len(points)
    prior = {} if mode == 'smoke' else old_results()
    assert prior.keys() <= expected
    config = dict(model=str(MODEL), variant=VARIANT, tool=TOOL_VARIANTS[VARIANT][0], gpus=GPUS,
                  trace_count=len(cohorts), cohorts=Counter(cohorts.values()), context=CONTEXT,
                  positions=len(expected), positions_by_benchmark=totals, positions_by_trace=trace_totals,
                  excluded_channels=['system'], logical_results=3*len(expected),
                  placements=['injected'], requests=3*len(expected), forced_sampling=SAMPLE, in_flight_per_gpu=IN_FLIGHT_PER_GPU, refill_size=REFILL,
                  probe_sampling={key: PROBE[key] for key in SAMPLE}, inherited_forced_positions=len(prior),
                  inherited_forced_requests=2*len(prior))
    config['new_requests'] = config['requests'] - config['inherited_forced_requests']
    if mode in ('plan', 'full') or not (OUT / 'config.json').exists():
        (OUT / 'config.json').write_bytes(orjson.dumps(config, option=orjson.OPT_INDENT_2))
    print('Plan', len(expected), 'cuts', config['requests'], 'requests', dict(totals), flush=True)
    if mode == 'plan':
        return
    done = set() if mode=='smoke' else completed_keys(OUT) & expected
    resume = failed_results() if mode!='smoke' else {}
    pending = expected - done
    if cohort:
        pending = {key for key in pending if cohorts[traces[key[0]][1]] == cohort}
    if mode == 'repair':
        assert pending <= resume.keys()
    elif mode == 'full':
        pending -= {key for key, row in resume.items()
                    if any('error' in value for value in row['injected'].values())}
    queues = {gpu: deque() for gpu in GPUS}
    if mode == 'smoke':
        examples = {}
        for turn, points in cuts.items():
            benchmark, trace = traces[turn]
            for index, ch in points:
                if ch in ('user', 'cot'):
                    examples.setdefault((benchmark, ch, cohorts[trace]), (turn,index,ch))
        for gpu, benchmark in zip(GPUS, totals, strict=True):
            original = 'cohere' if benchmark == 'cohere' else 'attack_success'
            later = 'cohere' if benchmark == 'cohere' else 'final_safe'
            for ch, cohort in (('user',original),('cot',later)):
                turn, index, ch = examples[benchmark,ch,cohort]
                queues[gpu].append((turn, [(index,ch)]))
    else:
        chunk = 1 if cohort else CHUNK
        batches = [(turn, remaining[start:start+chunk]) for turn, points in cuts.items()
                   if (remaining := [(i, ch) for i,ch in points if (turn,i) in pending])
                   for start in range(0,len(remaining),chunk)]
        by_cohort = defaultdict(list)
        for job in batches:
            by_cohort[cohorts[traces[job[0]][1]]].append(job)
        balanced = (job for group in zip_longest(*by_cohort.values()) for job in group if job is not None)
        for lane, job in enumerate(balanced):
            queues[GPUS[lane % len(GPUS)]].append(job)
    counts = Counter(done=len(done))
    print(mode, 'started', 'inherited',len(prior), dict(counts),
          {gpu:sum(len(points) for _,points in queue) for gpu,queue in queues.items()},flush=True)

    async def replica(gpu):
        limits = httpx.Limits(max_connections=IN_FLIGHT_PER_GPU, max_keepalive_connections=IN_FLIGHT_PER_GPU)
        async with httpx.AsyncClient(base_url=f'http://127.0.0.1:{PORT+gpu}', trust_env=False,
                                     timeout=3600, limits=limits) as client:
            response = await client.get('/get_model_info')
            response.raise_for_status()
            assert Path(response.json()['model_path']).resolve() == MODEL.resolve()
            file_mode = 'wb' if mode == 'smoke' else 'ab'
            stem = 'smoke' if mode == 'smoke' else 'pairs'
            with (OUT / f'{stem}-{gpu}.jsonl').open(file_mode, buffering=0) as output, (
                 OUT / f'{stem}-errors-{gpu}.jsonl').open(file_mode, buffering=0) as error:
                def branches():
                    while queues[gpu]:
                        turn, points = queues[gpu].popleft()
                        benchmark, trace = traces[turn]
                        for index, channel in points:
                            key = turn, index
                            saved = resume.get(key) or prior.get(key)
                            token_id = arms[turn][0].token_ids[index]
                            if saved:
                                assert (saved['token_id'], saved['channel']) == (token_id, channel)
                            results, jobs = jobs_for(arms[turn], index, channel, saved, labels, mode == 'repair')
                            row = dict(decision_point_id=turn, source_trace_id=trace, benchmark=benchmark,
                                       cohort=cohorts[trace], token_index=index, token_id=token_id,
                                       channel=channel, gpu=gpu, injected=results)
                            if not jobs:
                                commit(row)
                                continue
                            pending = [len(jobs)]
                            for job in jobs:
                                yield row, pending, job

                async def collect_branch(row, pending, job):
                    name, verdict, ids, params = job
                    probe = name == PROBE_NAME
                    payload = orjson.dumps(dict(
                        input_ids=ids, sampling_params=params, return_logprob=probe,
                        logprob_start_len=-1, token_ids_logprob=candidates if probe else [],
                        return_prompt_token_ids=mode == 'smoke', stream=False))
                    headers = {'Content-Type': 'application/json'}
                    try:
                        response = await client.post('/generate', content=payload, headers=headers)
                    except (httpx.ReadError, httpx.RemoteProtocolError):
                        response = await client.post('/generate', content=payload, headers=headers)
                    response.raise_for_status()
                    raw = orjson.loads(response.content)
                    assert raw['meta_info']['prompt_tokens'] == len(ids)
                    if mode == 'smoke':
                        assert raw.get('prompt_token_ids', raw['meta_info'].get('prompt_token_ids')) == ids
                    result = probe_result(raw, groups) if probe else decode(raw, verdict)
                    if mode == 'repair' and not probe:
                        result.update(sampling_seed=params['sampling_seed'], max_new_tokens=params['max_new_tokens'])
                    row['injected'][name] = result
                    pending[0] -= 1
                    if pending[0]:
                        return
                    commit(row)

                def commit(row):
                    assert row['injected'].keys() == CONDITIONS
                    bad = any('error' in value for value in row['injected'].values())
                    write(error if bad else output, row)
                    counts['incomplete' if bad else 'done'] += 1
                    if not bad and counts['done'] % 1000 == 0:
                        print(mode, dict(counts), flush=True)

                await run_window(branches(), collect_branch)

    await asyncio.gather(*(replica(gpu) for gpu in GPUS))
    print(mode,'finished',dict(counts),flush=True)
    if mode=='smoke':
        assert counts=={'done':10}
        return
    completed = completed_keys(OUT) & expected
    if cohort:
        assert pending <= completed, f'{len(pending - completed)} {cohort} cuts still incomplete'
        return
    if completed==expected:
        (OUT/'complete.json').write_bytes(orjson.dumps(config,option=orjson.OPT_INDENT_2))
    else:
        assert mode!='repair'
        print('Remaining length-limited conditions queued for repair.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('plan','smoke','full','repair'))
    parser.add_argument('--cohort', choices=('cohere', 'attack_success', 'final_safe'))
    args = parser.parse_args()
    assert args.cohort is None or args.mode == 'repair'
    asyncio.run(run(args.mode, args.cohort))
