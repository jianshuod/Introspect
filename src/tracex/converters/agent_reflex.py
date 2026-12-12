"""ShareGPT function_call/observation events → OpenAI calls/results.

Only explicit call events are parsed. Text outside <tool_call> stays content,
including inline <think>. Observation content is retained byte-for-byte.
"""

import json
import re

HF_REPO_ID = 'dongguanting/Agent-Reflex-SFT-54K'
_CALL = re.compile(r'<tool_call>(.*?)</tool_call>', re.DOTALL)
_RESPONSE = re.compile(r'<tool_response>.*?</tool_response>', re.DOTALL)
_ROLES = {'human': 'user', 'gpt': 'assistant', 'system': 'system',
          'function_call': 'assistant', 'observation': 'tool'}


def convert(row):
    from tracex.convert import tool_definitions

    messages = []
    if row.get('system'):
        messages.append({'role': 'system', 'content': row['system']})
    pending = []
    for index, source in enumerate(row['conversations']):
        entry = dict(source)
        role = entry.pop('from')
        content = entry.pop('value')
        entry.update(role=_ROLES[role], content=content)
        if role == 'function_call':
            blocks = list(_CALL.finditer(content))
            if blocks:
                values = [json.loads(block[1]) for block in blocks]
                entry['content'] = _CALL.sub('', content)
            else:
                end = content.find('</think>')
                start = end + len('</think>') if end >= 0 else 0
                values = [json.loads(content[start:])]
                entry['content'] = content[:start]
            functions = [function for value in values for function in (value if isinstance(value, list) else [value])]
            calls = []
            for call_index, function in enumerate(functions):
                arguments = function['arguments']
                identifier = function.get('id') or function.get('call_id') or f'call_{index}_{call_index}'
                calls.append({'id': identifier, 'type': 'function', 'function': {
                    'name': function['name'], 'arguments': arguments if isinstance(arguments, str)
                    else json.dumps(arguments, ensure_ascii=False)}})
            if not calls:
                raise ValueError('empty function_call event')
            entry['tool_calls'] = calls
            pending = calls.copy()
        elif role == 'observation':
            if len(pending) > 1:
                # This source packs an ordered call batch and its ordered response
                # blocks into one event each. Split only a complete matching batch.
                blocks = list(_RESPONSE.finditer(content))
                if len(blocks) == len(pending) and not _RESPONSE.sub('', content).strip():
                    start = 0
                    for call, block in zip(pending, blocks, strict=True):
                        end = len(content) if block is blocks[-1] else block.end()
                        messages.append(dict(entry, content=content[start:end], tool_call_id=call['id']))
                        start = end
                    pending = []
                    continue
            identifier = entry.get('tool_call_id')
            candidates = [call for call in pending if
                          (not identifier or call['id'] == identifier) and
                          (not entry.get('name') or call['function']['name'] == entry['name'])]
            if len(candidates) == 1:
                entry['tool_call_id'] = candidates[0]['id']
                pending.remove(candidates[0])
            else:
                pending = []  # An incomplete aggregate response supplies no per-call IDs.
        messages.append(entry)
    return {'messages': messages, 'tools': tool_definitions(row)}
