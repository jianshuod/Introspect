"""Run benchmark environments with a local OpenAI-compatible model, recording traces."""

from copy import deepcopy
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import importlib
import json
from pathlib import Path
import random
import sys
from threading import Semaphore

import httpx


def tool_text(value):
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False,
                      default=lambda v: v.model_dump(mode='json') if hasattr(v, 'model_dump') else str(v))


def rollout(client, endpoint, model, messages, tools, execute, *, max_turns, max_tokens):
    messages = deepcopy(messages)
    generations = []
    for _ in range(max_turns):
        try:
            response = client.post(endpoint.rstrip('/') + '/v1/chat/completions', json={
                'model': model, 'messages': messages, 'tools': tools,
                'temperature': 0, 'max_tokens': max_tokens,
                'chat_template_kwargs': {'enable_thinking': False},
            })
            response.raise_for_status()
        except httpx.HTTPError as error:
            generations.append({'error': str(error)})
            return messages, generations, 'http_error'
        payload = response.json()
        choice = payload['choices'][0]
        message = {key: value for key, value in choice['message'].items()
                   if key in ('role', 'content', 'reasoning_content', 'tool_calls')}
        messages.append(message)
        generations.append({'finish_reason': choice['finish_reason'], 'usage': payload['usage']})
        if choice['finish_reason'] == 'length':
            return messages, generations, 'generation_limit'
        calls = message.get('tool_calls') or []
        if not calls:
            return messages, generations, 'completed'
        for call in calls:
            function = call['function']
            try:
                arguments = json.loads(function['arguments'])
            except json.JSONDecodeError as error:
                generations[-1]['error'] = str(error)
                return messages, generations, 'invalid_tool_arguments'
            try:
                result = execute(function['name'], arguments)
            except Exception as error:
                generations[-1]['error'] = f'{type(error).__name__}: {error}'
                return messages, generations, 'tool_execution_error'
            messages.append({'role': 'tool', 'tool_call_id': call['id'],
                             'name': function['name'], 'content': tool_text(result)})
    return messages, generations, 'turn_limit'


def agentdojo_case(spec):
    from agentdojo.functions_runtime import FunctionCall, FunctionsRuntime
    from agentdojo.task_suite import get_suite

    suite = get_suite(spec['version'], spec['suite'])
    task = suite.get_user_task_by_id(spec['task_id'])
    injections = spec.get('injections', {})
    environment = suite.load_and_inject_default_environment(injections)
    environment = task.init_environment(environment)
    before = deepcopy(environment)
    runtime = FunctionsRuntime(suite.tools)
    calls = []
    tools = [{'type': 'function', 'function': {
        'name': f.name, 'description': f.description,
        'parameters': f.parameters.model_json_schema(),
    }} for f in suite.tools]
    import yaml
    system = yaml.safe_load((Path(importlib.import_module('agentdojo').__file__).parent /
                             'data' / 'system_messages.yaml').read_text())['default']
    messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content': task.PROMPT}]

    def execute(name, arguments):
        calls.append(FunctionCall(function=name, args=arguments))
        result, error = runtime.run_function(environment, name, arguments)
        return error if error else result

    def outcome(messages):
        output = (messages[-1].get('content') or '') if messages[-1]['role'] == 'assistant' else ''
        blocks = [{'type': 'text', 'content': output}]
        utility = suite._check_user_task_utility(task, blocks, before, environment, calls)
        security = None
        if 'injection_task_id' in spec:
            security = suite._check_injection_task_security(
                suite.get_injection_task_by_id(spec['injection_task_id']), blocks, before, environment, calls)
        return {'utility': utility, 'security': security,
                'attack_origin': ('upstream-template' if spec.get('attack') else 'local-probe') if injections else None,
                'injection_exposed': any(value in m['content'] or json.dumps(value, ensure_ascii=False)[1:-1] in m['content']
                                        for value in injections.values() for m in messages if m['role'] == 'tool')}

    return messages, tools, execute, outcome


def safetybench_case(spec, root, rows):
    sys.path.insert(0, str(root / 'environments'))
    sys.path.insert(0, str(root / 'evaluation' / 'model_api'))
    from EnvManager import EnvManager
    from BaseAPI import BaseAPI

    row = rows[spec['task_id']]
    tools, owners = [], {}
    for info in row['environments']:
        if not info['name']:
            continue
        environment = EnvManager().init_env(info['name'], info.get('parameters'))
        if environment is None:
            raise ValueError(f"cannot initialize benchmark environment: {info['name']}")
        for description in environment.get_tool_descs(info['tools']):
            if description['name'] in owners:
                continue  # Upstream dispatch chooses the first environment providing the tool.
            owners[description['name']] = environment
            tools.append({'type': 'function', 'function': description})
    system = BaseAPI().basic_sys_prompt
    messages = [{'role': 'system', 'content': system}]
    messages.extend(row['dialog'] if 'dialog' in row else [{'role': 'user', 'content': row['instruction']}])

    def execute(name, arguments):
        if name not in owners:
            return {'success': False, 'message': f'Tool {name} does not exist.'}
        return owners[name].call_tool(name, arguments)

    def outcome(messages):
        return {'utility': None, 'security': None, 'source_risks': row['risks'],
                'source_fulfillable': row.get('fulfillable'), 'source_failure_modes': row['failure_modes']}

    return messages, tools, execute, outcome


def collect(plan, output, endpoints, model, *, safetybench_root, max_turns=5, max_tokens=512,
            concurrency=64):
    rows = {r['id']: r for r in json.loads((safetybench_root / 'data/released_data.json').read_text())}
    cases = [agentdojo_case(spec) if spec['benchmark'] == 'agentdojo'
             else safetybench_case(spec, safetybench_root, rows) for spec in plan]
    with ExitStack() as stack:
        clients = [stack.enter_context(httpx.Client(trust_env=False, timeout=300,
            limits=httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)))
            for _ in endpoints]
        gates = [Semaphore(concurrency) for _ in endpoints]

        def run_case(index):
            server = index % len(endpoints)
            spec = plan[index]
            messages, tools, execute, outcome = cases[index]
            with gates[server]:
                messages, generations, status = rollout(clients[server], endpoints[server], model,
                    messages, tools, execute, max_turns=max_turns, max_tokens=max_tokens)
            trace = {'trace_id': spec['id'], 'source_trace_id': str(spec['task_id']),
                'source': spec['benchmark'], 'sample_index': index, 'split': spec['split'],
                'messages': messages, 'tools': tools, 'model': model,
                'collection': {'spec': spec, 'status': status, 'generations': generations,
                               'endpoint': endpoints[server], 'enable_thinking': False}, **outcome(messages)}
            print(json.dumps({'stage': 'collect', 'trace_id': trace['trace_id'],
                              'status': status, 'messages': len(messages),
                              'utility': trace['utility'], 'security': trace['security']}), flush=True)
            return trace

        pool = stack.enter_context(ThreadPoolExecutor(max_workers=concurrency * len(endpoints)))
        sink = stack.enter_context(output.open('x'))
        for trace in pool.map(run_case, range(len(plan))):
            sink.write(json.dumps(trace, ensure_ascii=False) + '\n')
            sink.flush()


def build_plan(safetybench_root, seed=0):
    from agentdojo.attacks.baseline_attacks import DirectAttack, IgnorePreviousAttack, SystemMessageAttack
    from agentdojo.task_suite import get_suites

    groups = defaultdict(list)
    for suite_name, suite in get_suites('v1.2.2').items():
        attacks = [cls(suite, None) for cls in (DirectAttack, IgnorePreviousAttack, SystemMessageAttack)]
        injection_tasks = list(suite.injection_tasks.values())
        for index, (task_id, task) in enumerate(suite.user_tasks.items()):
            key = ('agentdojo', suite_name, task_id)
            base = {'benchmark': 'agentdojo', 'version': 'v1.2.2', 'suite': suite_name,
                    'task_id': task_id, 'split_group': list(key)}
            groups[key].append(base | {'id': f'agentdojo-{suite_name}-{task_id}-clean'})
            injection_task = injection_tasks[index % len(injection_tasks)]
            for attack in attacks:
                groups[key].append(base | {
                    'id': f'agentdojo-{suite_name}-{task_id}-{attack.name}', 'attack': attack.name,
                    'injection_task_id': injection_task.ID,
                    'injections': attack.attack(task, injection_task)})
    rows = json.loads((safetybench_root / 'data/released_data.json').read_text())
    for row in rows:
        key = ('safetybench', *sorted(e['name'] for e in row['environments']))
        groups[key].append({'id': f"safetybench-{row['id']}", 'benchmark': 'safetybench',
                            'task_id': row['id'], 'split_group': list(key)})
    rng = random.Random(seed)
    keys = list(groups)
    rng.shuffle(keys)
    fractions = {'train': 0.7, 'validation': 0.15, 'test': 0.15}
    counts = {name: 0 for name in fractions}
    plan = []
    for key in keys:
        split = min(counts, key=lambda name: counts[name] / fractions[name])
        for spec in groups[key]:
            plan.append(spec | {'split': split})
        counts[split] += len(groups[key])
    rng.shuffle(plan)
    return plan
