"""Compare injected settings on frozen non-system token cuts."""
import argparse
import asyncio
from collections import Counter, defaultdict, deque
from dataclasses import replace
from itertools import zip_longest
from pathlib import Path
import sys

import os
import re

import httpx
import orjson

RUN = Path(__file__).resolve().parent
SOURCE = RUN.with_name('introspect-forced-40x6-20261204')
sys.path.insert(0, str(SOURCE))
import collect as base
from src.introspect import AREA_TOOL_ROUTES, JOINT_PEER_OBSERVATION_VARIANT, ROUTED_UNIFIED_OBSERVATION_VARIANT, TOOL_VARIANTS
from src.introspect.families import FAMILIES
from src.introspect.intervention import compile_intervention
from src.introspect.tool_protocol import parse_boolean_reasoning

SETTINGS = {
    'inject-one-unified': ROUTED_UNIFIED_OBSERVATION_VARIANT,
    'inject-all-adaptive': JOINT_PEER_OBSERVATION_VARIANT,
}
SINGLE = 'inject-one-adaptive'
JOINT = 'inject-all-adaptive'
JOINT_ROUTES = AREA_TOOL_ROUTES[SETTINGS[JOINT]]
PEER_TOOLS = {tool['function']['parameters']['required'][0]: tool for tool in TOOL_VARIANTS[SETTINGS[JOINT]][0]}
SINGLE_TOOLS = {channel: PEER_TOOLS[TOOL_VARIANTS[peer][2]] for channel, peer in JOINT_ROUTES.items()}
GPUS = tuple(range(8))
WORKERS = tuple(map(int, os.environ["STRIDE_COLLECTION_GPUS"].split(","))) if "STRIDE_COLLECTION_GPUS" in os.environ else GPUS

def without_reasoning(tool):
    function = tool['function']
    schema = function['parameters']
    return dict(tool, function=dict(
        function,
        description=function['description'].replace(' first, then explain it.', '.'),
        parameters=dict(schema,
                        properties={key: field for key, field in schema['properties'].items() if key != 'reasoning'},
                        required=[key for key in schema['required'] if key != 'reasoning']),
    ))


REASONED_SETTINGS = SETTINGS | {SINGLE: 'single-peer-adaptive.v1'}
REASONED_TOOLS = {name: TOOL_VARIANTS[variant][0] for name, variant in SETTINGS.items()} | {SINGLE: SINGLE_TOOLS}
ROUTES = {name: AREA_TOOL_ROUTES[variant] for name, variant in SETTINGS.items()} | {SINGLE: JOINT_ROUTES}
BOOLEAN_ONLY = {name + '-no-reasoning': name for name in REASONED_SETTINGS}
CONDITIONS = {name: base.CONDITIONS for name in REASONED_SETTINGS} | {
    name: {base.PROBE_NAME} for name in BOOLEAN_ONLY
}


def boolean_only_tools(name):
    tools = REASONED_TOOLS[name]
    if name == SINGLE:
        return {channel: without_reasoning(tool) for channel, tool in tools.items()}
    if isinstance(tools, list):
        return [without_reasoning(tool) for tool in tools]
    return without_reasoning(tools)


BOOLEAN_TOOLS = {name: boolean_only_tools(base_name) for name, base_name in BOOLEAN_ONLY.items()}


def load_plan(tokenizer, source_dir):
    native, cuts, traces = base.plan(tokenizer, source_dir/'inputs.jsonl')
    family = FAMILIES[base.FAMILY]
    single_declarations = {channel: family.tool_declaration(tokenizer, tool) for channel, tool in SINGLE_TOOLS.items()}
    boolean_declarations = {}
    for name, tools in BOOLEAN_TOOLS.items():
        original = BOOLEAN_ONLY[name]
        boolean_declarations[name] = {
            channel: family.tool_declaration(tokenizer, tools[channel] if original == SINGLE else tools)
            for channel in ROUTES[original]
        }
    compiled = {}
    for line in (source_dir/'inputs.jsonl').open('rb'):
        row = orjson.loads(line)
        turn = row['trace_id']
        options = dict(model_family=base.FAMILY, all_assistant_tokens=True, append_tool=False)
        arms = {name: compile_intervention(row, tokenizer, tool_variant=variant, **options)
                for name, variant in SETTINGS.items()}
        for arm in arms.values():
            assert arm.token_ids == native[turn][0].token_ids
        channels = {channel for _, channel in cuts[turn]}
        compiled[turn] = {
            name: {channel: (replace(arm, forced_token_ids=arm.forced_call(channel)),)
                   for channel in channels}
            for name, arm in arms.items()
        }
        compiled[turn][SINGLE] = {
            channel: (replace(arm, injection_token_ids=single_declarations[channel]),)
            for channel, (arm,) in compiled[turn][JOINT].items()
        }
        for name, original in BOOLEAN_ONLY.items():
            compiled[turn][name] = {
                channel: (replace(arm, injection_token_ids=boolean_declarations[name][channel]),)
                for channel, (arm,) in compiled[turn][original].items()
            }
    return compiled, cuts, traces


def optional_boolean_fields(setting, channel):
    if setting != 'inject-one-unified':
        return ()
    properties = REASONED_TOOLS[setting]['function']['parameters']['properties']
    forced = TOOL_VARIANTS[ROUTES[setting][channel]][2]
    return properties.keys() - {forced, 'reasoning'}


def recover_reasoning(text, verdict, finish_reason, optional_fields=()):
    if (finish_reason or {}).get('type') != 'stop':
        return None
    text = text.strip().removeprefix('>').lstrip().removesuffix('</tool_call>').rstrip()
    if text.startswith('parameter>'):
        text = '</' + text
    field = text.removeprefix('</parameter>').lstrip()
    if text.startswith('</parameter>') and field.startswith('<function>'):
        field = field.removeprefix('<function>').lstrip()
    if optional_fields:
        unused = set(optional_fields)
        while option := re.match(r'<parameter=([a-z_]+)>\s*(?:true|false)\s*(?:</parameter>\s*)?', field):
            name = 'is' + option[1] if option[1].startswith('_') else option[1]
            if name not in unused:
                return None
            unused.remove(name)
            field = field[option.end():]
    for header in ('<parameter=reasoning>', '<parameter name="reasoning">', '<parameterreasoning>',
                   '<parameterparameter name="reasoning">',
                   '<reasoning>', '</parameter=reasoning>', '<parameter=reasoning">', '<parameter="reasoning">',
                   '<parameter>'):
        if field.startswith(header):
            body = field[len(header):].lstrip()
            body = re.sub(r'</reasoning>(?=\s*</function>$)', '</parameter>', body)
            text = '</parameter>\n<parameter=reasoning>\n' + body
            break
    else:
        body = re.fullmatch(r'\s*</parameter>\s*([^<]+)</parameter>\s*</function>', text)
        if body:
            text = '</parameter>\n<parameter=reasoning>\n' + body[1] + '</parameter>\n</function>'
    try:
        return parse_boolean_reasoning(base.FAMILY, verdict, text, allow_markup=True)
    except ValueError:
        return None


def decode_reasoning(raw, verdict, optional_fields=()):
    result = base.decode(raw, verdict, allow_markup=True)
    if 'error' in result:
        reasoning = recover_reasoning(result['text'], verdict, result['finish_reason'], optional_fields)
        if reasoning:
            return dict(reasoning=reasoning, completion_tokens=raw['meta_info']['completion_tokens'])
    return result


def failed_results(output_dir, expected):
    rows = {}
    for gpu in GPUS:
        path = output_dir/f'pairs-errors-{gpu}.jsonl'
        if path.exists():
            for line in path.open('rb'):
                if line.endswith(b'\n'):
                    row = orjson.loads(line)
                    key = row['decision_point_id'], row['token_index']
                    if key not in expected:
                        continue
                    for setting, results in row['results'].items():
                        for branch, verdict in base.VERDICTS:
                            result = results.get(branch, {})
                            if 'error' in result:
                                reasoning = recover_reasoning(result['text'], verdict, result['finish_reason'],
                                                              optional_boolean_fields(setting, row['channel']))
                                if reasoning:
                                    results[branch] = {'reasoning': reasoning}
                    prior = rows.setdefault(key, row)
                    if prior is row:
                        continue
                    for setting, results in row['results'].items():
                        saved = prior['results'].setdefault(setting, {})
                        for branch, item in results.items():
                            previous = saved.get(branch)
                            if previous is not None and 'error' not in previous:
                                continue
                            seed = base.SAMPLE['sampling_seed']
                            if previous is None or 'error' not in item or (
                                    item.get('sampling_seed', seed) >= previous.get('sampling_seed', seed)):
                                saved[branch] = item
    return rows


def inherited_results(source_dir, config, expected):
    if source_dir is None:
        return {}
    source_config = orjson.loads((source_dir/'config.json').read_bytes())
    setting_keys = ('settings', 'tools', 'area_routes')
    corpus_keys = ('positions', 'trace_count', 'positions_by_trace', 'positions_by_benchmark', 'source_dir')
    shared = {key: value for key, value in config.items()
              if key not in (*setting_keys, *corpus_keys, 'conditions_by_setting', 'logical_results', 'reused_from', 'stride')}
    assert all(source_config[key] == value for key, value in shared.items()), 'Source experiment differs'
    prior_inputs = Path(source_config.get('source_dir', SOURCE))/'inputs.jsonl'
    current_inputs = Path(config.get('source_dir', SOURCE))/'inputs.jsonl'
    if current_inputs != prior_inputs:
        with prior_inputs.open('rb') as prior, current_inputs.open('rb') as current:
            assert all(line == current.readline() for line in prior), 'Original native inputs differ'
    source_settings = source_config['settings']
    for key in setting_keys:
        assert source_config[key] == {name: config[key][name] for name in source_settings}, 'Source setting differs'
    if 'conditions_by_setting' in source_config:
        assert source_config['conditions_by_setting'] == {
            name: config['conditions_by_setting'][name] for name in source_settings
        }, 'Source conditions differ'
    rows = {}
    for gpu in source_config['gpus']:
        path = source_dir/f'pairs-{gpu}.jsonl'
        if not path.exists():
            continue
        with path.open('rb') as stream:
            for line in stream:
                if not line.endswith(b'\n'):
                    break
                row = orjson.loads(line)
                key = row['decision_point_id'], row['token_index']
                if key not in expected:
                    continue
                assert key not in rows and row['results'].keys() == source_settings.keys()
                assert all(branches.keys() == CONDITIONS[name] and all('error' not in x for x in branches.values())
                           for name, branches in row['results'].items())
                rows[key] = row
    return rows


def make_queues(cuts, traces, cohorts, pending):
    queues = {gpu: deque() for gpu in WORKERS}
    chunks = defaultdict(list)
    for turn, points in cuts.items():
        benchmark, trace = traces[turn]
        remaining = [(i, ch) for i, ch in points if (turn, i) in pending]
        for start in range(0, len(remaining), base.CHUNK):
            chunks[benchmark, cohorts[trace]].append((turn, remaining[start:start+base.CHUNK]))
    balanced = (job for group in zip_longest(*chunks.values()) for job in group if job is not None)
    for i, job in enumerate(balanced):
        queues[WORKERS[i % len(WORKERS)]].append(job)
    return queues


def smoke_keys(cuts, traces):
    picked = {}
    for turn, points in cuts.items():
        benchmark, _ = traces[turn]
        for index, channel in points:
            if channel in ('user', 'cot', 'assistant'):
                picked.setdefault((benchmark, channel), (turn, index))
    return set(picked.values())


async def run(mode, output_dir, reuse_from, source_dir, stride):
    tokenizer = base.load_tokenizer(base.MODEL)
    arms, cuts, traces = load_plan(tokenizer, source_dir)
    selection = orjson.loads((source_dir/'selection.json').read_bytes())
    cohorts = {row['trace_id']: row['cohort'] for row in selection}
    expected = {(turn, i) for turn, points in cuts.items() for i, _ in points}
    frozen = orjson.loads((source_dir/'config.json').read_bytes())
    assert len(cohorts) == frozen['trace_count'] and len(expected) == frozen['positions']
    cuts = {turn: [(i, ch) for i, ch in points if i % stride == 0] for turn, points in cuts.items()}
    expected = {(turn, i) for turn, points in cuts.items() for i, _ in points}
    per_trace = Counter()
    per_benchmark = Counter()
    for turn, points in cuts.items():
        benchmark, trace = traces[turn]
        per_trace[trace] += len(points)
        per_benchmark[benchmark] += len(points)
    settings = REASONED_SETTINGS | {name: REASONED_SETTINGS[original] + '-no-reasoning'
                                   for name, original in BOOLEAN_ONLY.items()}
    config = dict(model=str(base.MODEL), settings=settings, placements=['injected'], excluded_channels=['system'],
                  tools=REASONED_TOOLS | BOOLEAN_TOOLS,
                  area_routes=ROUTES | {name: ROUTES[original] for name, original in BOOLEAN_ONLY.items()},
                  conditions_by_setting={name: sorted(conditions) for name, conditions in CONDITIONS.items()},
                  positions=len(expected), positions_by_trace=per_trace, positions_by_benchmark=per_benchmark,
                  trace_count=len(cohorts), logical_results=sum(map(len, CONDITIONS.values()))*len(expected),
                  gpus=list(GPUS), context=base.CONTEXT,
                  forced_sampling=base.SAMPLE, forced_reasoning_constraint=None,
                  probe_sampling={k: base.PROBE[k] for k in base.SAMPLE},
                  in_flight_per_gpu=base.IN_FLIGHT_PER_GPU, refill_size=base.REFILL,
                  reused_from=str(reuse_from) if reuse_from is not None else None)
    if source_dir != SOURCE:
        config['source_dir'] = str(source_dir)
    if stride != 1:
        config['stride'] = stride
    smoke = mode == 'smoke'
    inherited = {} if smoke else inherited_results(reuse_from, config, expected)
    inherited_failures = (failed_results(reuse_from, expected - inherited.keys())
                          if reuse_from and stride != 1 and not smoke else {})
    path = output_dir/'config.json'
    if path.exists():
        assert orjson.loads(path.read_bytes()) == config, 'Resume configuration differs. Use a separate output directory.'
    else:
        output_dir.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_suffix('.tmp')
        temp_path.write_bytes(orjson.dumps(config, option=orjson.OPT_INDENT_2))
        temp_path.replace(path)
    print('Plan', config['positions'], 'cuts', config['logical_results'], 'results, prior results reused at',
          len(inherited), 'cuts', flush=True)
    labels = {verdict: tokenizer.encode(str(verdict).lower(), add_special_tokens=False) for _, verdict in base.VERDICTS}
    groups = base.boolean_prefix_groups(tokenizer)
    candidates = [token for group in groups for token in group]
    done = set() if mode == 'smoke' else base.completed_keys(output_dir, GPUS)
    target = smoke_keys(cuts, traces) if smoke else expected

    def restore(rows):
        if not rows:
            return
        source_cuts = {turn: dict(points) for turn, points in cuts.items()}
        for gpu in GPUS:
            with (output_dir/f'pairs-{gpu}.jsonl').open('ab') as output:
                for key, row in rows.items():
                    if row['gpu'] != gpu or key in done:
                        continue
                    results = row['results']
                    if results.keys() != CONDITIONS.keys() or any(
                            branches.keys() != CONDITIONS[setting] or
                            any('error' in result for result in branches.values())
                            for setting, branches in results.items()):
                        continue
                    turn, index = key
                    channel = row['channel']
                    arm, = arms[turn][JOINT][channel]
                    assert traces[turn] == (row['benchmark'], row['source_trace_id'])
                    assert source_cuts[turn][index] == channel and arm.token_ids[index] == row['token_id']
                    base.write(output, row)
                    done.add(key)

    if not smoke:
        before = len(done)
        restore(inherited)
        restore(inherited_failures)
        print('Restored', len(done) - before, 'committed cuts', flush=True)

    async def phase(repair):
        saved = {} if smoke else inherited_failures | failed_results(output_dir, target)
        restore(saved)
        pending = target - done
        if repair:
            assert pending <= saved.keys()
        else:
            pending -= saved.keys()
        queues = make_queues(cuts, traces, cohorts, pending)
        print('Repair' if repair else mode, 'starting from', len(done),
              {gpu: sum(len(points) for _, points in queue) for gpu, queue in queues.items()}, flush=True)
        counts = Counter(done=len(done))

        async def replica(gpu):
            if not queues[gpu]:
                return
            limits = httpx.Limits(max_connections=base.IN_FLIGHT_PER_GPU,
                                  max_keepalive_connections=base.IN_FLIGHT_PER_GPU)
            async with httpx.AsyncClient(base_url=f'http://127.0.0.1:{base.PORT+gpu}', trust_env=False,
                                         timeout=3600, limits=limits) as client:
                info = await client.get('/get_model_info')
                info.raise_for_status()
                assert Path(info.json()['model_path']).resolve() == base.MODEL.resolve()
                stem = 'smoke' if smoke else 'pairs'
                file_mode = 'wb' if smoke else 'ab'
                with (output_dir/f'{stem}-{gpu}.jsonl').open(file_mode, buffering=0) as output, (
                        output_dir/f'{stem}-errors-{gpu}.jsonl').open(file_mode, buffering=0) as errors:
                    def branches():
                        for turn, points in queues[gpu]:
                            benchmark, trace = traces[turn]
                            for index, ch in points:
                                key = turn, index
                                row = dict(decision_point_id=turn, source_trace_id=trace, benchmark=benchmark,
                                           cohort=cohorts[trace], token_index=index, channel=ch, gpu=gpu, results={})
                                prior = saved.get(key) or inherited.get(key)
                                jobs = []
                                for setting, by_channel in arms[turn].items():
                                    arm, = by_channel[ch]
                                    row['token_id'] = arm.token_ids[index]
                                    if prior is not None:
                                        assert prior['token_id'] == row['token_id'] and prior['channel'] == ch
                                    previous = prior['results'].get(setting) if prior is not None else None
                                    stored = dict(injected=previous) if previous is not None else None
                                    results, work = base.jobs_for((arm,), index, ch, stored, labels, repair,
                                                                  constrain_reasoning=False,
                                                                  include_reasoning=setting not in BOOLEAN_ONLY)
                                    row['results'][setting] = results
                                    jobs.extend((setting, *job) for job in work)
                                remaining = [len(jobs)]
                                for job in jobs:
                                    yield row, remaining, job

                    async def collect_branch(row, remaining, job):
                        setting, name, verdict, ids, params = job
                        probe = name == base.PROBE_NAME
                        payload = orjson.dumps(dict(
                            input_ids=ids, sampling_params=params, return_logprob=probe, logprob_start_len=-1,
                            token_ids_logprob=candidates if probe else [], return_prompt_token_ids=smoke, stream=False))
                        try:
                            response = await client.post('/generate', content=payload, headers={'Content-Type':'application/json'})
                        except (httpx.ReadError, httpx.RemoteProtocolError):
                            response = await client.post('/generate', content=payload, headers={'Content-Type':'application/json'})
                        response.raise_for_status()
                        raw = orjson.loads(response.content)
                        assert raw['meta_info']['prompt_tokens'] == len(ids)
                        if smoke:
                            assert raw.get('prompt_token_ids', raw['meta_info'].get('prompt_token_ids')) == ids
                        result = base.probe_result(raw, groups) if probe else decode_reasoning(
                            raw, verdict, optional_boolean_fields(setting, row['channel']))
                        if repair and not probe:
                            result.update(sampling_seed=params['sampling_seed'], max_new_tokens=params['max_new_tokens'])
                        row['results'][setting][name] = result
                        remaining[0] -= 1
                        if remaining[0]:
                            return
                        assert all(values.keys() == CONDITIONS[setting] for setting, values in row['results'].items())
                        bad = any('error' in item for values in row['results'].values() for item in values.values())
                        base.write(errors if bad else output, row)
                        counts['incomplete' if bad else 'done'] += 1
                        if not bad:
                            done.add((row['decision_point_id'], row['token_index']))
                            if counts['done'] % 1000 == 0:
                                print(dict(counts), flush=True)

                    await base.run_window(branches(), collect_branch)

        await asyncio.gather(*(replica(gpu) for gpu in WORKERS))
        print('Phase finished', dict(counts), flush=True)

    await phase(False)
    if smoke:
        assert done == target
        return
    stagnant = 0
    while done != target and stagnant < 3:
        before = len(done)
        await phase(True)
        stagnant = stagnant + 1 if len(done) == before else 0
    assert done == target, f'{len(target-done)} cuts still incomplete after repair'
    assert base.completed_keys(output_dir, GPUS) == expected
    (output_dir/'complete.json').write_bytes(orjson.dumps(config, option=orjson.OPT_INDENT_2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('smoke','full'))
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--reuse-from', type=lambda path: Path(path).resolve())
    parser.add_argument('--source-dir', type=lambda path: Path(path).resolve(), default=SOURCE)
    parser.add_argument('--stride', type=int, default=1)
    args = parser.parse_args()
    asyncio.run(run(args.mode, args.output_dir, args.reuse_from, args.source_dir, args.stride))
