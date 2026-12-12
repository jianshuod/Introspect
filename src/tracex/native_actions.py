"""Native terminal actions: translate prose fields, preserve executable arguments."""
import json
import re

from tracex.reasoning import extract_reasoning

CALL_MARKER = re.compile(r'"(?:\\.|[^"\\])*"|</?tool_call>|<function=[^>]+>|</function>', re.S)


def call_spans(text):
    """Find separate native calls, ignoring closing tags inside JSON strings."""
    start = None
    closing = None
    for match in CALL_MARKER.finditer(text):
        tag = match.group()
        if tag.startswith('"'): continue
        if start is None:
            if tag == '<tool_call>' or tag.startswith('<function='):
                start = match.start()
                closing = '</tool_call>' if tag == '<tool_call>' else '</function>'
        elif tag == closing:
            yield start, match.end()
            start = None


def command_action(message):
    if message.get('role') != 'assistant': return None
    body = extract_reasoning(message).get('content')
    if not isinstance(body, str): return None
    if body.strip().startswith('```') and body.strip().endswith('```'):
        body = body.strip().partition('\n')[2].rsplit('```', 1)[0]
    try: action = json.loads(body)
    except ValueError: return None
    return action if isinstance(action, dict) and 'commands' in action else None


def action_content(source, target, action):
    body = json.dumps(action, ensure_ascii=False, indent=2)
    original = extract_reasoning(source)['content']
    if original.strip().startswith('```'):
        body = original.strip().split('\n', 1)[0]+'\n'+body+'\n```'
    if extract_reasoning(source) is not source and not target.get('reasoning_content'):
        body = source['content'][:len(source['content'])-len(original)] + body
    return {**target, 'content': body}


def restore_native_action(source, target):
    action = command_action(source)
    if action is None:
        if source.get('role') != 'assistant': return target
        before = extract_reasoning(source).get('content')
        after = extract_reasoning(target).get('content')
        if not isinstance(before,str) or not isinstance(after,str): return target
        original = list(call_spans(before))
        if not original: return target
        translated = list(call_spans(after))
        if len(original) != len(translated): raise ValueError('translated call delimiters changed')
        parts = []; cursor = 0
        for a,b in zip(original,translated,strict=True):
            parts.extend([after[cursor:b[0]],before[a[0]:a[1]]]);cursor=b[1]
        parts.append(after[cursor:])
        prefix = target['content'][:len(target['content'])-len(after)]
        return {**target,'content':prefix+''.join(parts)}
    body = extract_reasoning(target)['content']
    decoder = json.JSONDecoder()
    candidate = None
    for match in re.finditer(r'\{', body):
        try: value, end = decoder.raw_decode(body, match.start())
        except ValueError: continue
        if isinstance(value, dict) and 'commands' in value and body[end:].strip() in ('', '```'):
            candidate = value
            break
    if candidate is None: raise ValueError('translated native action is missing or invalid')
    result = dict(action)
    for name in ('analysis', 'plan'):
        if isinstance(action.get(name), str):
            if not action[name].strip(): continue
            if not isinstance(candidate.get(name), str) or not candidate[name].strip(): raise ValueError('translated native prose field is missing')
            result[name] = candidate[name]
    if candidate == result:
        try:
            if json.loads(body) == candidate: return target
        except ValueError: pass
    return action_content(source, target, result)
