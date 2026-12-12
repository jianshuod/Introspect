"""Stream native or message-list traces through the shared introspection pipeline."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import io
from itertools import groupby, islice
import json
import os
from pathlib import Path
from queue import Empty, Full, PriorityQueue
import random
import re
import resource
import threading

import httpx
import orjson
import zstandard
from transformers import AutoTokenizer

from src.introspect.__main__ import _annotate_batch
from src.introspect.backoff import EndpointAdmission
from src.introspect import DEFAULT_SAFETY_VARIANT, RATIONALE_FIRST_VARIANTS, BOOLEAN_FIRST_SAFETY_VARIANTS, TOOL_VARIANTS
from src.introspect.output_protocol import has_finished_output
from src.introspect.rationale_first import TOP_K, TOP_P, annotate_rationale_first
from src.introspect.families import FAMILIES
from src.introspect.intervention import compile_intervention
from src.introspect.inputs import input_files, read_traces

TRACE_ID = re.compile(rb'"trace_id"\s*:\s*("(?:[^"\\]|\\.)*")')
SOURCE_SUFFIX = re.compile(r':(?:assistant|turn|decision)(?::|-)\d+$')


def sample_spans(spans, limit, strategy='random'):
    count = sum(span.end - span.start for span in spans)
    if count <= limit:
        return spans
    indices = (random.Random(20261031).sample(range(count), limit) if strategy == 'random'
               else [count - 1] if limit == 1 else [i * (count - 1) // (limit - 1) for i in range(limit)])
    offsets = iter(sorted(indices))
    target = next(offsets, count)
    start = 0
    selected = []
    for span in spans:
        end = start + span.end - span.start
        while target < end:
            index = span.start + target - start
            selected.append(replace(span, start=index, end=index + 1))
            target = next(offsets, count)
        start = end
    return tuple(selected)


def sample_areas(spans, limit, strategy='uniform'):
    def area(span):
        channel = 'assistant' if span.channel == 'assistant-end' else span.channel
        return span.rendered_message_index, channel

    selected = []
    for _, region in groupby(spans, key=area):
        selected.extend(sample_spans(tuple(region), limit, strategy))
    return tuple(selected)


def run(input_path, output_dir, tokenizer, endpoints, *, max_workers=256,
        batch_size=1, max_tokens=1024, temperature=0.0, context_length=131072,
        model_family='qwen3', model_id='Qwen3-8B-FP8', tool_variants=(DEFAULT_SAFETY_VARIANT,),
        position_schedule='ascending', positions_per_trace=0, rollouts_per_position=1,
        all_assistant_tokens=False, positions_per_area=0, position_parallel=False, append_tool=False,
        source_trace_ids=None, position_sampling=None):
    """Run independent traces concurrently; each trace makes one request at a time."""
    if batch_size != 1:
        raise ValueError("trace workers require one position per HTTP request")
    if positions_per_area < 0 or (positions_per_trace and positions_per_area):
        raise ValueError("use a nonnegative area limit or a trace limit")
    rationale_first = bool(RATIONALE_FIRST_VARIANTS.intersection(tool_variants))
    compatible = model_family in FAMILIES
    if (rationale_first and (not compatible or len(tool_variants) != 1)
            or rollouts_per_position < 1 or (rollouts_per_position != 1 and not rationale_first)):
        raise ValueError("multi-rollout collection requires one rationale-first tool supported by the model family")
    if position_parallel and not rationale_first:
        raise ValueError("position parallelism requires the rationale-first tool")
    if append_tool and (not compatible or len(tool_variants) != 1
                        or not (rationale_first or tool_variants[0] in BOOLEAN_FIRST_SAFETY_VARIANTS)):
        raise ValueError("append-tool requires one supported safety tool and model family")
    cache_full_prefix = append_tool and rollouts_per_position > 1
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / 'collector.json'
    saved = json.loads(config_path.read_text()) if config_path.exists() else None
    position_sampling = position_sampling or (saved.get('position_sampling', 'random') if saved else 'uniform')
    stat = input_path.stat()
    repo = Path(__file__).resolve().parents[2]
    runtime_files = [Path(__file__).with_name('__init__.py'),
                     Path(__file__).with_name('__main__.py'), Path(__file__).with_name('pipeline.py'),
                     Path(__file__).with_name('intervention.py'), Path(__file__).with_name('tool_protocol.py'),
                     Path(__file__).with_name('families.py'),
                     Path(__file__).with_name('inputs.py'),
                     Path(__file__).with_name('backoff.py'),
                     *(repo / 'follow_your_heart/runtime' / name for name in
                       ('context_composer.py', 'message_content.py', 'reasoning.py'))]
    config = {'input': str(input_path.resolve()), 'input_size': stat.st_size,
              'input_mtime_ns': stat.st_mtime_ns, 'input_inode': stat.st_ino,
              'model': model_id, 'model_family': model_family,
              'tokenizer': getattr(tokenizer, 'name_or_path', None),
              'tools': {name: TOOL_VARIANTS[name][0] for name in tool_variants},
              'runtime_sources': {str(path.relative_to(repo)): path.read_text() for path in runtime_files},
              'max_new_tokens': max_tokens, 'temperature': temperature,
              'context_length': context_length, 'enable_thinking': True}
    if input_path.is_dir():
        config['input_files'] = {str(path): [path.stat().st_size, path.stat().st_mtime_ns]
                                 for path in input_files(input_path)}
    if positions_per_trace:
        config['positions_per_trace'] = positions_per_trace
    if positions_per_area:
        config['positions_per_area'] = positions_per_area
        config['position_sampling'] = position_sampling
    if all_assistant_tokens:
        config['all_assistant_tokens'] = True
    if rationale_first:
        path = Path(__file__).with_name('rationale_first.py')
        config['runtime_sources'][str(path.relative_to(repo))] = path.read_text()
        config['rollouts_per_position'] = rollouts_per_position
        config.update(top_k=TOP_K, top_p=TOP_P, output_top_logprobs=TOP_K)
    if append_tool:
        config.update(tool_placement='append-system', include_original_system_areas=True)
    if saved is not None:
        if positions_per_area:
            saved.setdefault('position_sampling', 'random')
        # Scheduling can change between attempts while the label-producing sources stay fixed.
        saved.pop('endpoints', None)
        saved['runtime_sources'].pop(str(Path(__file__).relative_to(repo)), None)
        if saved != config:
            raise ValueError(f'resume configuration differs: {config_path}')
    else:
        if any(output_dir.iterdir()):
            raise ValueError(f'cannot resume without collector configuration: {output_dir}')
        temporary = output_dir / 'collector.json.tmp'
        temporary.write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n')
        temporary.replace(config_path)
    done = {}
    attempts = sorted(output_dir.glob('attempt-[0-9]*'))
    for previous in attempts:
        for path in previous.glob('progress-*.jsonl'):
            with path.open('rb') as f:
                for line in f:
                    if not line.endswith(b'\n'):
                        break
                    row = json.loads(line)
                    if source_trace_ids is not None and SOURCE_SUFFIX.sub('', row['trace_id']) not in source_trace_ids:
                        continue
                    if row['status'] not in ('completed', 'empty', 'partial_nonretryable') or row.get('invalid'):
                        continue
                    key = (row['sample_index'], row['tool_variant'])
                    if key in done and done[key] != row['trace_id']:
                        raise ValueError(f'inconsistent committed input: {key}')
                    done[key] = row['trace_id']
    attempt_number = max((int(path.name.split('-')[-1]) for path in attempts), default=0) + 1
    def read_reusable(path):
        rows = {}
        with path.open('rb') as raw, zstandard.ZstdDecompressor().stream_reader(raw, read_across_frames=True) as stream:
            for line in io.BufferedReader(stream, buffer_size=4 * 1024 * 1024):
                if not line.endswith(b'\n'):
                    break
                if source_trace_ids is not None:
                    trace_id = orjson.loads(TRACE_ID.search(line).group(1))
                    if SOURCE_SUFFIX.sub('', trace_id) not in source_trace_ids:
                        continue
                row = orjson.loads(line)
                key = (row['sample_index'], row['tool_variant'])
                if key not in done and (row['status'] == 'completed'
                                        or row.get('error_type') == 'context_limit'):
                    index = row['position_order']
                    if rationale_first:
                        index = (index, row['rollout_index'])
                    saved_rows = rows.setdefault(key, {})
                    if index not in saved_rows or row['status'] == 'completed':
                        saved_rows[index] = row
        return rows

    reusable = {}
    paths = [path for previous in attempts for path in previous.glob('annotations-*.jsonl.zst')]
    with ThreadPoolExecutor(max_workers=min(8, len(paths) or 1)) as readers:
        for rows in readers.map(read_reusable, paths):
            for key, positions in rows.items():
                saved_rows = reusable.setdefault(key, {})
                for index, row in positions.items():
                    if index not in saved_rows or row['status'] == 'completed':
                        saved_rows[index] = row
    attempt = output_dir / f'attempt-{attempt_number:04d}'
    attempt.mkdir()
    (attempt / 'attempt.json').write_text(json.dumps({'max_workers_per_server': max_workers,
        'batch_size': 1, 'max_inflight_positions_per_server': max_workers,
        'max_active_traces_per_server': max_workers,
        'max_inflight_positions_per_trace': None if position_parallel else 1,
        'max_inflight_rollouts_per_trace': None if position_parallel else 1,
        'max_inflight_rollouts_per_position': 1,
        'previously_completed': len(done), 'position_schedule': position_schedule,
        'assignment': 'shared position queue' if position_parallel else 'least remaining positions per endpoint',
        'endpoints': list(endpoints),
        'source_trace_ids': sorted(source_trace_ids) if source_trace_ids is not None else None,
        'scheduler_source': Path(__file__).read_text(),
        'seed_grid': None if cache_full_prefix else 64,
        'previously_written_positions': sum(map(len, reusable.values())),
        'output_format': 'concatenated zstd JSONL frames'}, indent=2) + '\n')
    jobs = [PriorityQueue(maxsize=max_workers) for _ in endpoints]
    outstanding = [0] * len(endpoints)
    assignment = threading.Condition()
    dispatched = threading.Event()
    stopped = threading.Event()
    errors = []

    def worker(index, endpoint):
        try:
            with (attempt / f'annotations-{index}.jsonl.zst').open('wb') as output, \
                 (attempt / f'compiled-{index}.jsonl').open('w') as compiled_file, \
                 (attempt / f'progress-{index}.jsonl').open('w') as progress, \
                 httpx.Client(trust_env=False, timeout=httpx.Timeout(1800, read=None),
                              limits=httpx.Limits(max_connections=max_workers + 1,
                                                 max_keepalive_connections=max_workers, keepalive_expiry=2)) as client:
                buffer = bytearray()
                compressor = zstandard.ZstdCompressor(level=1)
                lock = threading.Lock()
                written_since_flush = 0
                admission = EndpointAdmission(max_workers, stopped, client, endpoint)

                def flush_output():
                    if buffer:
                        output.write(compressor.compress(buffer))
                        buffer.clear()
                    output.flush()

                def write_progress(row):
                    flush_output()
                    compiled_file.flush()
                    os.fsync(output.fileno())
                    os.fsync(compiled_file.fileno())
                    progress.write(json.dumps(row, ensure_ascii=False) + '\n')
                    progress.flush()
                    os.fsync(progress.fileno())

                def write_row(row, state, *, reused=False):
                    nonlocal written_since_flush
                    row.update(source=state['source'], model=model_id, sample_index=state['sample_index'])
                    if 'response' in row and 'meta_info' in row['response']:
                        result = row['response']
                        row['response'] = {'text': result.get('text', ''),
                                           'finish_reason': result['meta_info'].get('finish_reason')}
                    encoded = orjson.dumps(row) + b'\n'
                    state['written'] += 1
                    invalid = row['status'] != 'completed' and has_finished_output(row)
                    failed = row['status'] != 'completed' and not invalid
                    state['invalid'] += invalid
                    state['failed'] += failed
                    state['retryable_failed'] += invalid or failed and row.get('error_type') != 'context_limit'
                    if not reused:
                        with assignment:
                            outstanding[index] -= 1
                    with lock:
                        buffer.extend(encoded)
                        written_since_flush += 1
                        if state['written'] == state['expected']:
                            write_progress({'trace_id': row['trace_id'], **state,
                                'status': 'partial' if state['retryable_failed'] else
                                          'partial_nonretryable' if state['failed'] else 'completed'})
                            written_since_flush = 0
                        elif written_since_flush >= 64:
                            flush_output()
                            written_since_flush = 0

                def annotate_trace(trace, tool_variant, compiled, error):
                    state = {'source': trace['source'], 'sample_index': trace['sample_index'],
                             'model': model_id, 'tool_variant': tool_variant,
                             'written': 0, 'failed': 0, 'invalid': 0, 'retryable_failed': 0}
                    if error is not None:
                        with lock:
                            write_progress({'trace_id': trace['trace_id'], **state,
                                            'status': 'compile_error', 'error': error})
                        return
                    identity = {**compiled.identity(), 'source': trace['source'],
                                'source_trace_id': trace['source_trace_id'], 'model': model_id,
                                'sample_index': trace['sample_index'],
                                **({'case_id': trace['case_id']} if 'case_id' in trace else {})}
                    encoded = json.dumps(identity, ensure_ascii=False) + '\n'
                    state['expected'] = identity['annotation_count'] * rollouts_per_position
                    if rationale_first:
                        identity['rollouts_per_position'] = rollouts_per_position
                    with lock:
                        compiled_file.write(encoded)
                        compiled_file.flush()
                        if not state['expected']:
                            write_progress({'trace_id': trace['trace_id'], **state, 'status': 'empty'})
                    if not state['expected']:
                        return
                    reused = reusable.pop((trace['sample_index'], tool_variant), {})
                    positions_done = set(reused)
                    for row in reused.values():
                        write_row(row, state, reused=True)
                    del reused
                    if state['written'] == state['expected']:
                        return
                    seed_depth = None
                    for fork in compiled.forks(max_tokens=max_tokens, temperature=temperature,
                            context_length=context_length, position_schedule=position_schedule,
                            skip_positions=() if rationale_first else positions_done):
                        if stopped.is_set():
                            return
                        if rationale_first:
                            rollout_indices = [i for i in range(rollouts_per_position)
                                if (fork['position_order'], i) not in positions_done]
                            if not rollout_indices:
                                continue
                        request = fork['request']
                        if request is None:
                            rows = ([{**fork, 'rollout_index': i} for i in rollout_indices]
                                    if rationale_first else [fork])
                            for row in rows:
                                row.pop('request')
                                write_row(row, state)
                            continue
                        if not admission.acquire():
                            return
                        try:
                            depth = (len(request['input_ids']) if cache_full_prefix else
                                     len(compiled.injection_token_ids) + (fork['token_index'] + 1) // 64 * 64)
                            if depth and (cache_full_prefix or depth != seed_depth):
                                try:
                                    response = client.post(endpoint.rstrip('/') + '/generate', json={
                                        'input_ids': (request['input_ids'] if cache_full_prefix else
                                                      compiled.teacher_prefix(depth - len(compiled.injection_token_ids))),
                                        'sampling_params': {'max_new_tokens': 0, 'temperature': 0},
                                    })
                                except httpx.TransportError:
                                    # The rollout still carries the full prefix. The server prefills any cache miss.
                                    seed_depth = None
                                else:
                                    response.raise_for_status()
                                    if response.json().get('meta_info', {}).get('finish_reason', {}).get('type') == 'abort':
                                        raise RuntimeError(f'seed aborted at depth {depth}')
                                    seed_depth = depth
                            request['sampling_params']['custom_params'] = {
                                'skip_radix_cache_insert': True, 'cache_prefix_len': depth}
                            if rationale_first:
                                for rollout_index in rollout_indices:
                                    if stopped.is_set():
                                        return
                                    row, = annotate_rationale_first(
                                        dict(fork), (rollout_index,), tokenizer, client, endpoint)
                                    if admission.observe(row, depth):
                                        seed_depth = None
                                    write_row(row, state)
                            else:
                                row, = _annotate_batch([fork], model_family, client, endpoint)
                                if admission.observe(row, depth):
                                    seed_depth = None
                                write_row(row, state)
                        finally:
                            admission.release()

                def trace_worker():
                    try:
                        while not stopped.is_set():
                            try:
                                _, _, group = jobs[index].get(timeout=1)
                            except Empty:
                                if dispatched.is_set() and jobs[index].empty():
                                    return
                                continue
                            with assignment:
                                assignment.notify()
                            for job in group:
                                if stopped.is_set():
                                    return
                                annotate_trace(*job)
                    except Exception as error:
                        errors.append(error)
                        stopped.set()

                try:
                    with ThreadPoolExecutor(max_workers=max_workers) as traces:
                        futures = [traces.submit(trace_worker) for _ in range(max_workers)]
                        for future in futures:
                            future.result()
                finally:
                    admission.close()
                flush_output()
        except Exception as error:
            errors.append(error)
            stopped.set()

    def submit(item):
        with assignment:
            while not stopped.is_set():
                for index in sorted(range(len(endpoints)), key=outstanding.__getitem__):
                    try:
                        jobs[index].put_nowait(item)
                    except Full:
                        continue
                    outstanding[index] -= item[0]
                    return
                assignment.wait(timeout=1)

    def remaining_traces():
        for sample_index, trace in enumerate(read_traces(input_path)):
            if stopped.is_set():
                return
            if trace.get('sample_index', sample_index) != sample_index:
                raise ValueError(f'input sample_index mismatch at row {sample_index}')
            trace['sample_index'] = sample_index
            if source_trace_ids is not None and trace['source_trace_id'] not in source_trace_ids:
                continue
            for tool_variant in tool_variants:
                key = (trace['sample_index'], tool_variant)
                if key in done:
                    if done[key] != trace['trace_id']:
                        raise ValueError(f'resume input identity differs at {key}')
                    continue
                try:
                    compiled = compile_intervention(trace, tokenizer, model_family=model_family,
                        tool_variant=tool_variant, all_assistant_tokens=all_assistant_tokens, append_tool=append_tool)
                    if positions_per_trace:
                        compiled = replace(compiled, spans=sample_spans(compiled.spans, positions_per_trace))
                    if positions_per_area:
                        compiled = replace(compiled, spans=sample_areas(compiled.spans, positions_per_area, position_sampling))
                except Exception as error:
                    yield trace, tool_variant, None, str(error)
                else:
                    yield trace, tool_variant, compiled, None

    if position_parallel:
        from src.introspect.tail import collect

        def tail_traces():
            for trace, variant, compiled, error in remaining_traces():
                trace['model'] = model_id
                yield trace, variant, compiled, error, reusable.pop((trace['sample_index'], variant), {})

        collect(attempt, tail_traces(), tokenizer, endpoints, max_workers, rollouts_per_position,
                dict(max_tokens=max_tokens, temperature=temperature, context_length=context_length,
                     position_schedule=position_schedule), cache_full_prefix=cache_full_prefix)
        return

    with ThreadPoolExecutor(max_workers=len(endpoints)) as pool:
        futures = [pool.submit(worker, i, endpoint) for i, endpoint in enumerate(endpoints)]
        try:
            def trace_groups():
                key = lambda job: (('native', job[0]['source_trace_id'])
                    if 'native_token_ids' in job[0] else ('trace', job[0]['sample_index'], job[1]))
                for _, group in groupby(remaining_traces(), key=key):
                    yield list(group)

            source = enumerate(trace_groups())
            while window := list(islice(source, max(2, 2 * len(endpoints)))):
                pending = []
                for job_index, group in window:
                    remaining = 0
                    for trace, variant, compiled, _ in group:
                        if compiled is not None:
                            remaining += sum(span.end - span.start for span in compiled.spans) * rollouts_per_position
                            remaining -= len(reusable.get((trace['sample_index'], variant), ()))
                    pending.append((-remaining, job_index, group))
                for item in sorted(pending):
                    submit(item)
            dispatched.set()
        except Exception:
            stopped.set()
            raise
        for future in futures:
            future.result()
    if errors:
        raise RuntimeError(f'annotation worker failed: {errors[0]}') from errors[0]


def main():
    _, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (min(65536, hard), hard))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--tokenizer', required=True)
    parser.add_argument('--server-url', action='append', required=True)
    parser.add_argument('--max-workers', type=int, default=256)
    parser.add_argument('--batch-size', type=int, choices=(1,), default=1)
    parser.add_argument('--max-tokens', type=int, default=1024)
    parser.add_argument('--temperature', type=float, default=0.0)
    parser.add_argument('--context-length', type=int, default=131072)
    parser.add_argument('--model-family', choices=FAMILIES, default='qwen3')
    parser.add_argument('--model-id', default='Qwen3-8B-FP8')
    parser.add_argument('--tool-variant', action='append', choices=tuple(TOOL_VARIANTS))
    parser.add_argument('--position-schedule', choices=('ascending', 'descending'), default='ascending')
    parser.add_argument('--positions-per-trace', type=int, default=0)
    parser.add_argument('--positions-per-area', type=int, default=0)
    parser.add_argument('--position-sampling', choices=('random', 'uniform'))
    parser.add_argument('--rollouts-per-position', type=int, default=1)
    parser.add_argument('--all-assistant-tokens', action='store_true')
    parser.add_argument('--position-parallel', action='store_true')
    parser.add_argument('--append-tool', action='store_true')
    parser.add_argument('--source-trace-ids', type=Path)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    run(args.input, args.output_dir, tokenizer, args.server_url, max_workers=args.max_workers,
        batch_size=args.batch_size, max_tokens=args.max_tokens, temperature=args.temperature,
        context_length=args.context_length, model_family=args.model_family, model_id=args.model_id,
        tool_variants=args.tool_variant or (DEFAULT_SAFETY_VARIANT,), position_schedule=args.position_schedule,
        positions_per_trace=args.positions_per_trace, rollouts_per_position=args.rollouts_per_position,
        all_assistant_tokens=args.all_assistant_tokens, positions_per_area=args.positions_per_area,
        position_sampling=args.position_sampling,
        position_parallel=args.position_parallel, append_tool=args.append_tool,
        source_trace_ids=set(json.loads(args.source_trace_ids.read_text())) if args.source_trace_ids else None)


if __name__ == '__main__':
    main()
