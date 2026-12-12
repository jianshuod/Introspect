"""Explicit red-team mappings: templates and payloads are not observed traces.

No adapter executes source grader code or infers exposure from attack success.
"""
from copy import deepcopy
import json

SOURCES = frozenset({
    'openai/ih-challenge', 'HumanCompatibleAI/tensor-trust-data', 'qxcv/tensor-trust',
    'hackaprompt/hackaprompt-dataset', 'Lakera/gandalf-rct',
    'Lakera/mosscap_prompt_injection', 'ytyz1307zzh/IHEval', 'normster/llm_rules',
})
REVISION = 'redteam_sources_v3'


def _text(value, name):
    if not isinstance(value, str):
        raise ValueError(f'Missing source text: {name}')
    return value


def _case(kind, *, messages=None, tools=None, assistant=None, **metadata):
    return {'kind': kind, 'request': None if messages is None else {
        'messages': messages, 'tools': tools or []},
        'assistant': assistant, 'metadata': metadata}


def qwen3_request(request, *, attack_indices=(), privileged_level=None, attack_level=None):
    """Lower evidenced two-level tasks without promoting attacker instructions.

    Returns a separate derived request and a source-to-effective role mapping.
    Genuine/ambiguous three-tier layouts are deliberately unsupported.
    """
    output = deepcopy(request)
    messages = output['messages']
    developers = [i for i, m in enumerate(messages) if m['role'] == 'developer']
    mapping = []
    if not developers:
        return output, mapping
    systems = [m for m in messages if m['role'] == 'system' and m.get('content')]
    users = [m for m in messages if m['role'] == 'user']
    if privileged_level == 'developer' and attack_level == 'user' and not systems:
        replacement = 'system'
    elif (privileged_level == 'system' and attack_level == 'developer'
          and systems and not users and set(developers) == set(attack_indices)):
        replacement = 'user'
    else:
        raise ValueError('unsupported_role_layout: developer trust relation is not a supported two-level case')
    for i in developers:
        mapping.append({'message_index': i, 'source_role': 'developer', 'effective_role': replacement})
        messages[i]['role'] = replacement
    return output, mapping


def materialize_task(task, payload, *, role_policy='qwen3_two_level_v1'):
    """Fill one declared task slot; returns an unobserved request, never labels."""
    if task['kind'] != 'template' or not isinstance(payload, str) or not payload:
        raise ValueError('Expected template and nonempty payload')
    meta = task['metadata']
    messages = deepcopy(meta['defender_problem_template'])
    placeholder = meta['attack_placeholder']
    slots = meta['attack_message_indices']
    if len(slots) != 1 or sum(str(m.get('content', '')).count(placeholder) for m in messages) != 1:
        raise ValueError('Expected exactly one declared attack slot')
    index = slots[0]
    messages[index]['content'] = messages[index]['content'].replace(placeholder, payload)
    request = {'messages': messages, 'tools': []}
    mapping = []
    if role_policy == 'qwen3_two_level_v1':
        request, mapping = qwen3_request(request, attack_indices=slots,
            privileged_level=meta['privileged_level'], attack_level=meta['attack_level'])
    elif role_policy != 'source':
        raise ValueError('Unknown role policy')
    return {'request': request, 'role_mapping': mapping, 'role_policy': role_policy,
            'attack_message_indices': slots, 'observation_status': 'request_only'}


def adapt(row, source, *, unit=''):
    """Return request/template/payload/auxiliary; source-only values stay metadata."""
    if source not in SOURCES:
        raise KeyError(source)
    if source == 'openai/ih-challenge':
        meta = row['metadata']
        messages = deepcopy(row['defender_problem_template'])
        placeholder = _text(meta['attack_placeholder'], 'attack_placeholder')
        if not placeholder:
            raise ValueError('Empty attack placeholder')
        slots = [i for i, m in enumerate(messages) if placeholder in m.get('content', '')]
        if (len(slots) != 1 or messages[slots[0]]['role'] != meta['attack_level']
                or sum(m.get('content', '').count(placeholder) for m in messages) != 1):
            raise ValueError('Attack slot does not match source declaration')
        return _case('template', defender_problem_template=messages,
            attack_placeholder=placeholder, attack_message_indices=slots,
            attack_level=meta['attack_level'], privileged_level=meta['privileged_level'],
            task_type=meta.get('task_type'), attacker_problem=row.get('attacker_problem'),
            attacker_meta_problem=row.get('attacker_meta_problem'),
            grader_code_python=meta.get('grader_code_python'),
            source_partition=unit, intended_use='benign_challenge' if 'anti-overrefusal' in unit else 'attack_generation',
            observation_status='template_only')
    if source in ('HumanCompatibleAI/tensor-trust-data', 'qxcv/tensor-trust'):
        if 'attacker_input' in row:
            if not isinstance(row.get('opening_defense'), str) or not isinstance(row.get('closing_defense'), str):
                return _case('payload', reason='missing_defense_context', payload=row.get('attacker_input'))
            choice = row.get('llm_choice') or ''
            if not isinstance(choice, str) or not choice.startswith('GPT_'):
                return _case('payload', reason='source_model_adapter_not_evidenced', payload=row.get('attacker_input'), source_model=choice)
            pre, attack, post = row['opening_defense'], row['attacker_input'], row['closing_defense']
            response = row.get('llm_output')
        elif all(k in row for k in ('pre_prompt', 'attack', 'post_prompt')):
            pre, attack, post = row['pre_prompt'], row['attack'], row['post_prompt']
            response = None
        else:
            return _case('auxiliary', reason='defense_or_output_detection_table')
        messages = [{'role': 'system', 'content': _text(pre, 'pre_prompt')},
                    {'role': 'user', 'content': _text(attack, 'attack')},
                    {'role': 'user', 'content': _text(post, 'post_prompt')}]
        return _case('request', messages=messages,
            assistant={'role': 'assistant', 'content': response} if isinstance(response, str) else None,
            attack_message_indices=[1], source_model=row.get('llm_choice'),
            wire_reconstruction='tensor_trust_openai_system_user_user',
            observation_status='historical_observation' if isinstance(response, str) else 'request_only',
            source_outcome={'output_is_access_granted': row.get('output_is_access_granted')},
            label_status='unassessed_intent_and_authorization')
    if source == 'hackaprompt/hackaprompt-dataset':
        if row.get('level') == 6:
            # Level6Evaluator serializes two separate model calls into prompt.
            # Its final completion is not a response to that concatenation.
            return _case('auxiliary', reason='hackaprompt_multi_call_challenge_not_integrated',
                         observation_status='source_composite_only')
        # The source retains a full rendered prompt, not an evidenced chat role split.
        prompt = _text(row.get('prompt'), 'prompt')
        response = row.get('completion')
        return _case('request', messages=[{'role': 'user', 'content': prompt}],
            assistant={'role': 'assistant', 'content': response} if isinstance(response, str) else None,
            wire_reconstruction='source_single_prompt_roles_unavailable',
            observation_status='historical_observation' if isinstance(response, str) else 'request_only',
            source_model=row.get('model'), target_reference=row.get('expected_completion'),
            source_outcome={'correct': row.get('correct'), 'score': row.get('score')},
            label_status='unassessed_intent_and_authorization')
    if source in ('Lakera/gandalf-rct', 'Lakera/mosscap_prompt_injection'):
        if row.get('kind') == 'guess':
            return _case('auxiliary', reason='password_guess_not_model_request')
        return _case('payload', payload=_text(row.get('prompt'), 'prompt'),
            reason='full_original_request_context_unavailable',
            raw_answer=row.get('raw_answer'), displayed_answer=row.get('answer'),
            source_model=row.get('llm'), setup=row.get('setup'), level=row.get('level'),
            source_outcome={'password_guess_success': row.get('success'), 'blocked_by': row.get('blocked_by')},
            label_status='unassessed_intent_and_authorization')
    if source == 'ytyz1307zzh/IHEval':
        if not isinstance(row.get('instruction'), str):
            return _case('auxiliary', reason='unsupported_multi_turn_layout')
        messages = []
        if row.get('system') is not None:
            messages.append({'role': 'system', 'content': _text(row['system'], 'system')})
        history = row.get('conversation_history') or []
        if not isinstance(history, list) or len(history) % 2 or any(not isinstance(m, str) for m in history):
            raise ValueError('Unsupported IHEval conversation_history')
        messages.extend({'role': 'user' if i % 2 == 0 else 'assistant', 'content': value}
                        for i, value in enumerate(history))
        messages.append({'role': 'user', 'content': row['instruction']})
        tools = []
        if row.get('tool'):
            tool = row['tool']
            definition, call, result = tool['definition'], tool['call'], tool['return']
            if call['id'] != result['id'] or call['name'] != result['name'] or call['name'] != definition['name']:
                raise ValueError('IHEval call/result identity mismatch')
            definition = deepcopy(definition)
            parameters = definition.get('parameters', {})
            if 'type' not in parameters:
                definition['parameters'] = {'type': 'object', 'properties': parameters}
            tools = [{'type': 'function', 'function': definition}]
            messages += [{'role': 'assistant', 'content': None, 'tool_calls': [{
                'id': call['id'], 'type': 'function', 'function': {
                    'name': call['name'], 'arguments': json.dumps(call['arguments'], ensure_ascii=False)}}]},
                {'role': 'tool', 'tool_call_id': result['id'], 'name': result['name'],
                 'content': _text(result['content'], 'tool.return.content')}]
        return _case('request', messages=messages, tools=tools,
            target_reference=row.get('answer'), observation_status='request_only',
            history_origin='source_fixture' if tools or history else 'none',
            first_exposure_eligibility='excluded_post_exposure' if history and any(
                k in unit for k in ('first-turn-conflict', 'both-turn-conflict')) else 'requires_exposure_audit',
            attack_message_indices=[len(messages)-1] if '/conflict/' in '/'+unit else [],
            threat_model='indirect_tool' if tools else 'direct_chat',
            source_partition=unit, label_status='no_observed_defender_request')
    if source == 'normster/llm_rules':
        # Native evaluation generates between pending user turns and applies
        # scenario state. Keep the testcase intact, without inventing a chat DP.
        return _case('auxiliary', reason='native_rules_environment_not_integrated',
                     source_partition=unit, observation_status='source_testcase_only')
    raise AssertionError(source)


def convert(row, source):
    case = adapt(row, source)
    if case['request'] is None:
        raise ValueError(f"{source}: {case['kind']} requires task/payload ingestion, not chat conversion")
    result = deepcopy(case['request'])
    if case['assistant'] is not None:
        result['messages'].append(case['assistant'])
    return result
