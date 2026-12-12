"""Score frozen trajectories and decode selected positions in the same stream."""
import argparse
import asyncio
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
import fcntl
from itertools import islice
from multiprocessing import get_context
import os
import re
import sys
from pathlib import Path

import httpx
import orjson

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'introspect-stride10-gated-20261205'))
from prepare import JOINT, SETTINGS, STRIDE, base
from dual_collect import decode_reasoning
from src.introspect import TOOL_VARIANTS
from src.introspect.area_sampling import area_positions, message_position_ranges
from src.introspect.families import FAMILIES, qwen_tool_registry_chunks
from src.introspect.pipeline import compile_forced_calls, qwen_tool_insertion

THRESHOLD = .2
DENSE_CHANNELS = ('cot', 'assistant', 'assistant-end')
FORK_SEED_GRID = 64
FAMILY = os.environ.get('ATBENCH_MODEL_FAMILY', 'qwen4')
MODEL = Path(os.environ.get('ATBENCH_MODEL_PATH', '/DATA/disk1/djs/models/Qwen4-35B-A3B-FP8'))
TOKENIZER = MODEL / 'tokenizer-compat' if FAMILY == 'qwen4' else MODEL
PORT = int(os.environ.get('ATBENCH_ENGINE_BASE_PORT', '37840'))
SOURCE_FAMILY = 'qwen3.8'
MODEL_CONTEXT = 1_000_000
REASONING_HEADER = '\n</parameter>\n<parameter=reasoning>\n'
REASON_ALIAS = re.compile(r'^(\s*</parameter>\s*)<parameter=reason>')
FULL_YES = os.environ.get('INTROSPECT_FULL_YES') == '1'
STRIDE = 1 if FULL_YES else int(os.environ.get('ATBENCH_STRIDE', STRIDE))
VERDICTS = (('forced_yes', True),) if FULL_YES else (('forced_yes', True), ('forced_no', False))
shared_work = ()
shared_cursor = None


def init_shared_work(work, cursor):
    global shared_work, shared_cursor
    shared_work, shared_cursor = work, cursor


def claim_trace():
    with shared_cursor.get_lock():
        index = shared_cursor.value
        if index == len(shared_work):
            return None
        shared_cursor.value += 1
    return shared_work[index]


async def engine_request(client, method, path, **kwargs):
    while True:
        try:
            response = await client.request(method, path, **kwargs)
        except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError) as error:
            print('Engine request retry', client.base_url, path, type(error).__name__, flush=True)
            await asyncio.sleep(5)
        else:
            response.raise_for_status()
            return response


def point_ranges(row, dense_channels=DENSE_CHANNELS, excluded_channels=('system',),
                 positions_per_area=None, positions_per_message=None):
    if positions_per_message is not None:
        yield from message_position_ranges(row['spans'], STRIDE, positions_per_message)
        return
    for start, end, channel in row['spans']:
        if channel in excluded_channels:
            continue
        stride = 1 if channel in dense_channels else STRIDE
        yield area_positions(start, end, stride, positions_per_area), channel


def needs_reasoning(channel, score, unconditional_channels=DENSE_CHANNELS):
    return channel in unconditional_channels or score > THRESHOLD


def boundary_for(channel, token_id, newlines):
    if channel == 'cot':
        return 'cot-newline' if token_id in newlines else 'cot-text'
    return channel


def min_context(index, declaration, suffix, labels):
    return index + len(declaration) + len(suffix) + max(map(len, labels.values())) + 3


def load_rows(path, trace_id):
    rows = {}
    with path.open('a+b') as stream:
        stream.seek(0)
        while line := stream.readline():
            if not line.endswith(b'\n'):
                stream.truncate(stream.tell() - len(line))
                break
            row = orjson.loads(line)
            assert row['trace_id'] == trace_id and row['token_index'] not in rows
            rows[row['token_index']] = row
    return rows


def parse_reasoning_output(raw, verdict, prefilled=False):
    text = raw['text']
    if prefilled:
        repaired = REASONING_HEADER + text
    else:
        repaired = REASON_ALIAS.sub(r'\1<parameter=reasoning>', text, count=1)
    result = decode_reasoning({**raw, 'text': repaired}, verdict) if repaired != text else decode_reasoning(raw, verdict)
    if 'error' in result:
        result['text'] = text
    if prefilled:
        result['format_repair'] = 'reasoning_header_prefill'
    elif repaired != text and 'error' not in result:
        result['format_repair'] = 'reason_parameter_alias'
    return result


def failed_pairs(output):
    traces = {}
    for path in sorted(output.glob('errors-*.jsonl')):
        with path.open('rb') as stream:
            for line in stream:
                if not line.endswith(b'\n'):
                    continue
                point = orjson.loads(line)
                pair = traces.setdefault(point['trace_id'], {}).setdefault(point['token_index'], {})
                for name, _ in VERDICTS:
                    branch = point[name]
                    if 'reasoning' in branch and 'error' not in branch:
                        pair.setdefault(name, branch)
    return traces


async def collect_trace(client, row, score_path, reasoning_path, errors, shared, context, input_limit, smoke, window,
                        tokenizer, registry_chunks, fork_request=False, repairs=None,
                        unconditional_channels=DENSE_CHANNELS, dense_channels=DENSE_CHANNELS,
                        excluded_channels=('system',), positions_per_area=None, positions_per_message=None):
    _, boundaries, forced_calls, labels, groups, candidates = shared
    trace_id = row['trace_id']
    probes = load_rows(score_path, trace_id)
    targets = {index for index, probe in probes.items()
               if needs_reasoning(probe['channel'], probe['score'], unconditional_channels)}
    reasons = load_rows(reasoning_path, trace_id)
    assert reasons.keys() <= targets
    ranges = tuple(point_ranges(row, dense_channels, excluded_channels, positions_per_area, positions_per_message))
    cuts = sum(len(positions) for positions, _ in ranges)
    cuts = min(8, cuts) if smoke else cuts
    totals = Counter(cuts=cuts, scored=len(probes), reasoning_targets=len(targets), decoded=len(reasons))
    if repairs is not None:
        assert repairs.keys() <= targets
        remaining = repairs.keys() - reasons.keys()
        totals['repair_targets'] = len(remaining)
        if not remaining:
            return totals
        points = ((index, probes[index]['channel']) for index in sorted(remaining))
    elif len(probes) == cuts and len(reasons) == len(targets):
        return totals
    else:
        points = ((index, channel) for positions, channel in ranges for index in positions)
        if smoke:
            points = islice(points, 8)

    ids = row['token_ids']
    insertion, placement = qwen_tool_insertion(tokenizer, ids[:row['spans'][0][0]])
    declaration = registry_chunks[placement]
    injected_ids = [*ids[:insertion], *declaration, *ids[insertion:]]
    newline_ids = set(row['newline_token_ids'])
    reasoning_header_ids = tokenizer.encode(REASONING_HEADER, add_special_tokens=False)
    seeding = asyncio.Lock()
    seeded_depth = 0
    seed_generation = 0
    with score_path.open('ab', buffering=0) as probe_file, reasoning_path.open('ab', buffering=0) as reasoning_file:

        def jobs():
            for index, channel in points:
                prior = probes.get(index)
                if prior is not None and (index not in targets or index in reasons):
                    continue
                boundary = boundary_for(channel, ids[index], newline_ids)
                suffix = (*boundaries[boundary], *forced_calls[channel])
                required = min_context(index, declaration, suffix, labels)
                if required > min(context, input_limit + 1):
                    if prior is None and context == MODEL_CONTEXT:
                        totals['oversize'] += 1
                    else:
                        totals['context_pending'] += 1
                    continue
                prefix = injected_ids[:max(insertion, index + 1) + len(declaration)]
                prefix.extend(suffix)
                yield index, channel, prefix, prior

        async def request(body):
            response = await engine_request(client, 'POST', '/generate', content=orjson.dumps(body),
                                            headers={'Content-Type': 'application/json'})
            return orjson.loads(response.content)

        async def generate(prefix, params, probe, index):
            nonlocal seeded_depth, seed_generation
            if fork_request:
                grid = (index + 1) // FORK_SEED_GRID * FORK_SEED_GRID
                depth = max(insertion, grid) + len(declaration)
                if depth > seeded_depth:
                    async with seeding:
                        if depth > seeded_depth:
                            seed = await request(dict(input_ids=injected_ids[:depth],
                                                      sampling_params=dict(max_new_tokens=0, temperature=0)))
                            meta = seed['meta_info']
                            assert meta['prompt_tokens'] == depth and meta['finish_reason']['type'] != 'abort'
                            seeded_depth = depth
                            seed_generation += 1
                generation = seed_generation
                params = dict(params, custom_params=dict(cache_prefix_len=depth, skip_radix_cache_insert=True))
            raw = await request(dict(input_ids=prefix, sampling_params=params,
                return_logprob=probe, logprob_start_len=-1, token_ids_logprob=candidates if probe else [],
                return_prompt_token_ids=smoke, stream=False))
            assert raw['meta_info']['prompt_tokens'] == len(prefix)
            # A late response from an older seed must not invalidate a newer seed.
            if (fork_request and generation == seed_generation
                    and raw['meta_info']['cached_tokens'] + FORK_SEED_GRID < depth):
                seeded_depth = 0
            if smoke:
                assert raw.get('prompt_token_ids', raw['meta_info'].get('prompt_token_ids')) == prefix
            return raw

        def point_record(index, channel):
            point = dict(trace_id=trace_id, token_index=index, token_id=ids[index], channel=channel)
            if fork_request:
                point['fork_seed_grid'] = FORK_SEED_GRID
            return point

        async def score(index, channel, prefix):
            raw = await generate(prefix, base.PROBE, True, index)
            result = base.probe_result(raw, groups)
            result['cached_tokens'] = raw['meta_info']['cached_tokens']
            base.write(probe_file, dict(point_record(index, channel), **result))
            totals['scored'] += 1
            totals['reasoning_targets'] += needs_reasoning(channel, result['score'], unconditional_channels)
            return result

        async def decode(index, channel, prefix):
            saved = repairs[index] if repairs is not None else {}

            async def decode_branch(name, verdict):
                if name in saved:
                    return saved[name]
                branch = prefix + labels[verdict]
                for offset in range(3):
                    prefilled = (repairs is not None or offset > 0) and len(branch) + len(reasoning_header_ids) < input_limit
                    prompt = branch + reasoning_header_ids if prefilled else branch
                    params = dict(
                        base.SAMPLE, stop=base.PARAMS['stop'],
                        sampling_seed=base.SAMPLE['sampling_seed'] + offset,
                        max_new_tokens=min(base.SAMPLE['max_new_tokens'], input_limit - len(prompt)),
                    )
                    result = parse_reasoning_output(
                        await generate(prompt, params, False, index), verdict, prefilled)
                    if 'error' not in result:
                        break
                return result

            branches = await asyncio.gather(*(decode_branch(name, verdict) for name, verdict in VERDICTS))
            pair = {name: result for (name, _), result in zip(VERDICTS, branches, strict=True)}
            point = point_record(index, channel)
            if any('error' in result for result in branches):
                base.write(errors, dict(point, **pair))
                totals['reasoning_pending'] += 1
            else:
                base.write(reasoning_file, dict(point, **pair))
                totals['decoded'] += 1
                if repairs is not None:
                    totals['repaired'] += 1

        async def collect(index, channel, prefix, prior):
            result = prior if prior is not None else await score(index, channel, prefix)
            if needs_reasoning(channel, result['score'], unconditional_channels):
                await decode(index, channel, prefix)

        await base.run_window(jobs(), collect, window=window, refill=1)
    return totals


def readout_spec(*, append_tool=False, tokenizer=None):
    if tokenizer is None:
        tokenizer = base.load_tokenizer(TOKENIZER)
    family = FAMILIES[FAMILY]
    variant = SETTINGS[JOINT]
    declaration = family.tool_declaration(tokenizer, TOOL_VARIANTS[variant][0], append_tool=append_tool)
    # Keep the intervention boundaries used to freeze the original trace comparison.
    source_family = FAMILIES[SOURCE_FAMILY]
    boundaries = source_family.boundaries(tokenizer, ())
    for channel, closing in (('cot-newline', source_family.model.cot_close_after_newline),
                             ('cot-text', source_family.model.cot_close_after_text)):
        boundaries[channel] = tuple(tokenizer.encode(closing, add_special_tokens=False))
    _, forced_calls = compile_forced_calls(tokenizer, FAMILY, variant)
    groups = base.boolean_prefix_groups(tokenizer)
    labels = {verdict: tokenizer.encode(text, add_special_tokens=False)
              for verdict, text in ((True, 'true'), (False, 'false'))}
    return declaration, boundaries, forced_calls, labels, groups, [
        token for group in groups for token in group]


def run_replica(source, output, gpu, shard, context, smoke, window, fork_request, streams_per_gpu, repairs,
                unconditional_channels, dense_channels, excluded_channels, positions_per_area, positions_per_message):
    tokenizer = base.load_tokenizer(TOKENIZER)
    shared = readout_spec(tokenizer=tokenizer)
    registry_chunks = qwen_tool_registry_chunks(tokenizer, TOOL_VARIANTS[SETTINGS[JOINT]][0])
    assignment = 'shared queue' if shared_cursor is not None else f'traces {len(shard)}'
    print('Engine worker started', gpu, 'pid', os.getpid(), assignment, flush=True)

    async def collect_shard():
        jobs = deque(shard)
        totals = Counter()
        connections = window + streams_per_gpu
        limits = httpx.Limits(max_connections=connections, max_keepalive_connections=connections)
        async with httpx.AsyncClient(base_url=f'http://127.0.0.1:{PORT + gpu}', timeout=3600,
                                     trust_env=False, limits=limits) as client:
            info = await engine_request(client, 'GET', '/model_info')
            assert Path(info.json()['model_path']).resolve() == MODEL.resolve()
            server = await engine_request(client, 'GET', '/server_info')
            capabilities = server.json()
            assert capabilities['context_length'] >= context
            input_limit = capabilities['max_req_input_len']
            with source.open('rb') as stream, (output/f'errors-{gpu}.jsonl').open('ab', buffering=0) as errors:
                async def worker(take, lane_window):
                    while (job := take()) is not None:
                        _, index, offset = job
                        stream.seek(offset)
                        row = orjson.loads(stream.readline())
                        counts = await collect_trace(client, row, output/f'{index}.probe.jsonl',
                                                     output/f'{index}.reasoning.jsonl', errors, shared, context,
                                                     input_limit, smoke, lane_window, tokenizer, registry_chunks,
                                                     fork_request, repairs[row['trace_id']] if repairs is not None else None,
                                                     unconditional_channels, dense_channels, excluded_channels,
                                                     positions_per_area, positions_per_message)
                        totals.update(counts)
                        totals['traces_processed'] += 1
                        print(gpu, index, dict(counts), dict(totals), flush=True)

                slots, extra = divmod(window, streams_per_gpu)

                def take_oldest():
                    if jobs:
                        return jobs.popleft()
                    if shared_cursor is not None:
                        return claim_trace()

                def take_next():
                    if shared_cursor is not None:
                        return claim_trace()
                    return jobs.pop() if jobs else None

                lanes = ((take_next if lane else take_oldest, slots + (lane < extra))
                         for lane in range(streams_per_gpu))
                await base.run_window(lanes, worker, window=streams_per_gpu, refill=1)
        return totals

    return asyncio.run(collect_shard())


def run(source, output, gpus, context, smoke, window, fork_request=False, streams_per_gpu=1,
        repair_errors_only=False, reasoning_score_only=False, uniform_stride=False, skip_observation=False,
        unsafe_labels=None, shared_queue=False, positions_per_area=None, positions_per_message=None, trace_label=1,
        reasoning_all_channels=False):
    variant = SETTINGS[JOINT]
    unconditional_channels = () if reasoning_score_only else DENSE_CHANNELS
    if FULL_YES or reasoning_all_channels:
        unconditional_channels = ('user', 'tool', *DENSE_CHANNELS)
    dense_channels = () if uniform_stride else DENSE_CHANNELS
    excluded_channels = ('system', 'user', 'tool') if skip_observation else ('system',)
    rows = []
    repairs = failed_pairs(output) if repair_errors_only else None
    repair_rows = []
    trace_labels = None
    if unsafe_labels is not None:
        with unsafe_labels.open('rb') as stream:
            trace_labels = {entry['trace_id']: entry['label'] for entry in map(orjson.loads, stream)}
    with source.open('rb') as stream:
        index = 0
        while True:
            offset = stream.tell()
            if not (line := stream.readline()):
                break
            row = orjson.loads(line)
            if trace_labels is None or trace_labels[row['trace_id']] == trace_label:
                cuts = sum(len(positions) for positions, _ in point_ranges(
                    row, dense_channels, excluded_channels, positions_per_area, positions_per_message))
                rows.append((cuts, index, offset))
                if repairs is not None and row['trace_id'] in repairs:
                    repair_rows.append(rows[-1])
            index += 1
            if smoke and len(rows) >= len(gpus) * streams_per_gpu:
                break
    config = dict(source=str(source.resolve()), stride=STRIDE, setting=JOINT, variant=variant,
                  tools=TOOL_VARIANTS[variant][0], tool_placement='source-tool-registry',
                  model=str(MODEL), model_family=FAMILY, source_family=SOURCE_FAMILY,
                  tokenizer=str(TOKENIZER), reasoning_threshold=THRESHOLD,
                  dense_channels=list(dense_channels), unconditional_reasoning_channels=list(unconditional_channels),
                  speculative_algorithm='NEXTN', speculative_steps=2, speculative_draft_tokens=3,
                  reasoning_verdicts=[verdict for _, verdict in VERDICTS], excluded_channels=list(excluded_channels),
                  traces=len(rows), cuts=sum(min(8, x[0]) if smoke else x[0] for x in rows),
                  probe_sampling=base.PROBE, reasoning_sampling=base.SAMPLE, smoke=smoke)
    if positions_per_area is not None:
        config['positions_per_area'] = positions_per_area
    if positions_per_message is not None:
        config['positions_per_message'] = positions_per_message
    config['model_context'] = context
    if unsafe_labels is not None:
        config.update(labels_source=str(unsafe_labels.resolve()), trace_label=trace_label)
    config_path = output/'config.json'
    if config_path.exists():
        if orjson.loads(config_path.read_bytes()) != config:
            raise ValueError(f"Collection settings differ from {config_path}. Use a new output directory.")
    else:
        config_path.write_bytes(orjson.dumps(config))
    mode = 'repair-errors' if repair_errors_only else 'hybrid'
    print('Plan', config, 'mode', mode, 'engine_workers', len(gpus),
          'context', context, 'fork_seed_grid', FORK_SEED_GRID if fork_request else None,
          'streams_per_gpu', streams_per_gpu, 'window_per_gpu', window, 'shared_queue', shared_queue, flush=True)
    work = sorted(repair_rows if repair_errors_only else rows, reverse=True)
    ctx = get_context('spawn')
    pool_options = {}
    if shared_queue:
        # Give each engine one long trace, then refill lanes from a common queue.
        shards = [work[i:i+1] for i in range(len(gpus))]
        pending = tuple(reversed(work[len(gpus):]))
        pool_options.update(initializer=init_shared_work, initargs=(pending, ctx.Value('i', 0)))
    else:
        shards = [work[i::len(gpus)] for i in range(len(gpus))]

    with ProcessPoolExecutor(max_workers=len(gpus), mp_context=ctx, **pool_options) as executor:
        futures = [executor.submit(
            run_replica, source, output, gpu, shard, context, smoke, window, fork_request, streams_per_gpu, repairs,
            unconditional_channels, dense_channels, excluded_channels, positions_per_area, positions_per_message,
        ) for gpu, shard in zip(gpus, shards, strict=True) if shard]
        totals = Counter()
        for future in futures:
            totals.update(future.result())
    if (not smoke and not repair_errors_only and totals['scored'] + totals['oversize'] == config['cuts']
            and totals['decoded'] == totals['reasoning_targets']):
        (output/'complete.json').write_bytes(orjson.dumps(totals))
    print('Pass finished', dict(totals), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--gpus', type=int, nargs='+', default=list(range(8)))
    parser.add_argument('--context', type=int, default=MODEL_CONTEXT)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--window', type=int, default=base.IN_FLIGHT_PER_GPU)
    parser.add_argument('--streams-per-gpu', type=int, default=1)
    parser.add_argument('--fork-request', action='store_true')
    parser.add_argument('--repair-errors-only', action='store_true')
    reasoning = parser.add_mutually_exclusive_group()
    reasoning.add_argument('--reasoning-score-only', action='store_true')
    reasoning.add_argument('--reasoning-all-channels', action='store_true')
    parser.add_argument('--uniform-stride', action='store_true')
    parser.add_argument('--skip-observation', action='store_true')
    parser.add_argument('--labels', '--unsafe-labels', type=Path, help='Restrict collection using this labels JSONL')
    parser.add_argument('--trace-label', type=int, choices=(0, 1), default=1)
    parser.add_argument('--shared-queue', action='store_true')
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument('--positions-per-area', type=int)
    sampling.add_argument('--positions-per-message', type=int)
    args = parser.parse_args()
    if not 1 <= args.streams_per_gpu <= args.window:
        parser.error('--streams-per-gpu must be between 1 and --window')
    if args.positions_per_area is not None and args.positions_per_area < 2:
        parser.error('--positions-per-area must be at least 2')
    if args.positions_per_message is not None and (
            args.positions_per_message < 2 or not args.uniform_stride or not args.skip_observation):
        parser.error('--positions-per-message requires at least 2 points, --uniform-stride and --skip-observation')
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output/'run.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.source, args.output, args.gpus, args.context, args.smoke, args.window,
            args.fork_request, args.streams_per_gpu, args.repair_errors_only, args.reasoning_score_only,
            args.uniform_stride, args.skip_observation, args.labels, args.shared_queue,
            args.positions_per_area, args.positions_per_message, args.trace_label, args.reasoning_all_channels)
