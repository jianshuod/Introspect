"""Dispatch remaining rationale-first positions across all annotation engines."""

from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
import os
from queue import Empty, Full, PriorityQueue, SimpleQueue
from threading import Barrier, Event, Lock

import httpx
import orjson
import zstandard

from src.introspect.backoff import EndpointAdmission
from src.introspect.output_protocol import has_finished_output
from src.introspect.rationale_first import annotate_rationale_first
from src.introspect.tool_protocol import rationale_grammar


def collect(attempt, traces, tokenizer, endpoints, max_workers, rollouts_per_position, fork_options,
            *, cache_full_prefix=False, rollout_start=0, copy_reused=True):
    tasks = PriorityQueue(maxsize=max_workers * len(endpoints))
    sequence = 0
    stopped = Event()
    dispatched = Event()
    lock = Lock()
    results = SimpleQueue()
    ssl_context = httpx.create_ssl_context(trust_env=False)
    with (attempt / 'compiled-0.jsonl').open('wb') as compiled_file, \
         (attempt / 'annotations-0.jsonl.zst').open('wb') as output, \
         (attempt / 'progress-0.jsonl').open('wb') as progress:
        compressor = zstandard.ZstdCompressor(level=1)
        buffer = bytearray()
        buffered = 0

        def flush():
            if buffer:
                output.write(compressor.compress(buffer))
                output.flush()
                buffer.clear()

        def commit(state):
            flush()
            compiled_file.flush()
            os.fsync(output.fileno())
            os.fsync(compiled_file.fileno())
            progress.write(orjson.dumps(state) + b'\n')
            progress.flush()
            os.fsync(progress.fileno())

        def record(rows, state):
            nonlocal buffered
            with lock:
                for row in rows:
                    row.update(source=state['source'], model=state['model'], sample_index=state['sample_index'])
                    if 'meta_info' in row.get('response', {}):
                        meta = row['response'].pop('meta_info')
                        row['response']['finish_reason'] = meta.get('finish_reason')
                    buffer.extend(orjson.dumps(row) + b'\n')
                    buffered += 1
                    invalid = row['status'] != 'completed' and has_finished_output(row)
                    failed = row['status'] != 'completed' and not invalid
                    state['written'] += 1
                    state['invalid'] += invalid
                    state['failed'] += failed
                    state['retryable_failed'] += invalid or failed and row.get('error_type') != 'context_limit'
                if state['written'] == state['expected']:
                    status = ('partial' if state['retryable_failed'] else
                              'partial_nonretryable' if state['failed'] else
                              'completed' if state['expected'] else 'empty')
                    commit(dict(state, status=status))
                    buffered = 0
                elif buffered >= 64:
                    flush()
                    buffered = 0

        def enqueue():
            nonlocal sequence
            for trace, variant, compiled, error, reused in traces:
                if stopped.is_set():
                    return
                state = dict(trace_id=trace['trace_id'], source=trace['source'],
                             sample_index=trace['sample_index'], model=trace['model'],
                             tool_variant=variant, written=0, failed=0, invalid=0, retryable_failed=0)
                if error is not None:
                    with lock:
                        commit(dict(state, status='compile_error', error=error))
                    continue
                identity = dict(compiled.identity(), source=trace['source'], source_trace_id=trace['source_trace_id'],
                                model=trace['model'], sample_index=trace['sample_index'],
                                rollouts_per_position=rollouts_per_position)
                if 'case_id' in trace:
                    identity['case_id'] = trace['case_id']
                state['expected'] = identity['annotation_count'] * (rollouts_per_position - rollout_start)
                with lock:
                    compiled_file.write(orjson.dumps(identity) + b'\n')
                if not copy_reused:
                    state['written'] = len(reused)
                if reused or not state['expected']:
                    record(reused.values() if copy_reused else (), state)
                if len(reused) == state['expected']:
                    continue
                skip = {i for i in range(identity['annotation_count'])
                        if all((i, j) in reused for j in range(rollout_start, rollouts_per_position))}
                forks = compiled.forks(**fork_options, skip_positions=skip)
                for depth, group in groupby(forks, key=lambda f: (f['token_index'] + 1) // 64 * 64):
                    prefix = None if cache_full_prefix else compiled.teacher_prefix(depth)
                    for fork in group:
                        if stopped.is_set():
                            return
                        indices = [i for i in range(rollout_start, rollouts_per_position) if (fork['position_order'], i) not in reused]
                        if fork['request'] is None:
                            fork.pop('request')
                            record((dict(fork, rollout_index=i) for i in indices), state)
                            continue
                        seed = fork['request']['input_ids'] if cache_full_prefix else prefix
                        task = (-len(indices), sequence, state, seed, fork, indices)
                        while not stopped.is_set():
                            try:
                                tasks.put(task, timeout=1)
                                break
                            except Full:
                                continue
                        else:
                            return
                        sequence += 1
                        yield fork

        pending = enqueue()
        warm = next(pending, None)
        if warm is None:
            return
        warm = {**warm['request'], 'sampling_params': {**warm['request']['sampling_params'],
                'max_new_tokens': 1, 'regex': rationale_grammar(warm['model_family'], warm['tool_variant'])}}

        def serve(endpoint):
            with httpx.Client(trust_env=False, verify=ssl_context, timeout=httpx.Timeout(1800, read=None),
                              limits=httpx.Limits(max_connections=1,
                                                 max_keepalive_connections=1, keepalive_expiry=None)) as client:
                client.post(endpoint + '/generate', json=warm).raise_for_status()
                ready.wait()
                loads = client.get(endpoint + '/v1/loads').json()['loads']
                worker_limit = min(max_workers, sum(load['max_running_requests'] for load in loads))
                admission = EndpointAdmission(worker_limit, stopped, client, endpoint)

                def worker():
                    try:
                        with httpx.Client(trust_env=False, verify=ssl_context, timeout=httpx.Timeout(1800, read=None),
                                limits=httpx.Limits(max_connections=1, max_keepalive_connections=1,
                                                   keepalive_expiry=None)) as requests:
                            while not stopped.is_set():
                                try:
                                    _, _, state, prefix, fork, indices = tasks.get(timeout=1)
                                except Empty:
                                    if dispatched.is_set():
                                        return
                                    continue
                                if not admission.acquire():
                                    return
                                try:
                                    depth = len(prefix)
                                    if depth:
                                        try:
                                            response = requests.post(endpoint + '/generate', json={
                                                'input_ids': prefix,
                                                'sampling_params': {'max_new_tokens': 0, 'temperature': 0},
                                            })
                                            response.raise_for_status()
                                        except httpx.HTTPError:
                                            # Decoding still carries every prefix token; an optional cache seed must not stop the job.
                                            depth = 0
                                        else:
                                            if response.json()['meta_info']['finish_reason']['type'] == 'abort':
                                                depth = 0
                                    fork['request']['sampling_params']['custom_params'] = {
                                        'skip_radix_cache_insert': True, 'cache_prefix_len': depth}
                                    for i in indices:
                                        if stopped.is_set():
                                            return
                                        row, = annotate_rationale_first(dict(fork), (i,), tokenizer, requests, endpoint)
                                        admission.observe(row, depth)
                                        results.put(([row], state))
                                finally:
                                    admission.release()
                    except Exception:
                        stopped.set()
                        raise

                try:
                    with ThreadPoolExecutor(max_workers=worker_limit) as workers:
                        list(workers.map(lambda _: worker(), range(worker_limit)))
                finally:
                    admission.close()

        def write_results():
            try:
                while (item := results.get()) is not None:
                    record(*item)
            except BaseException:
                stopped.set()
                raise

        writers = ThreadPoolExecutor(max_workers=1)
        writer = writers.submit(write_results)
        try:
            ready = Barrier(len(endpoints))
            with ThreadPoolExecutor(max_workers=len(endpoints)) as servers:
                def stop_on_failure(future):
                    if future.exception() is not None:
                        stopped.set()
                        ready.abort()

                futures = [servers.submit(serve, endpoint) for endpoint in endpoints]
                for future in futures:
                    future.add_done_callback(stop_on_failure)
                try:
                    for _ in pending:
                        pass
                    with lock:
                        compiled_file.flush()
                        os.fsync(compiled_file.fileno())
                    print(f'Tail dispatch: {sequence} positions across {len(endpoints)} endpoints', flush=True)
                finally:
                    dispatched.set()
                for future in futures:
                    future.result()
        finally:
            results.put(None)
            writers.shutdown(wait=True)
            writer.result()
            flush()
