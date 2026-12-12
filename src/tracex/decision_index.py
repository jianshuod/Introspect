"""Compact DP storage; consumers receive the ordinary complete OpenAI request."""
from threading import local
import json

_cache = local()

def trace_at(path, offset, continuation_path, continuation_offset):
    key = (path, offset, continuation_path, continuation_offset)
    if getattr(_cache, 'key', None) == key:
        return _cache.value
    with open(path, 'rb') as stream:
        stream.seek(offset)
        row = json.loads(stream.readline())
    request = row.get('replay_request') or row.get('request_payload') or row
    messages = list(request['messages'])
    if row.get('assistant_message'):
        messages.append(row['assistant_message'])
    if continuation_offset is not None:
        with open(continuation_path, 'rb') as stream:
            stream.seek(continuation_offset)
            messages.extend(json.loads(stream.readline())['continuation_messages'])
    _cache.key, _cache.value = key, (row, messages)
    return _cache.value


def resolve_decision(row, source=None):
    from .references import ReferenceReader, is_reference
    if is_reference(row):
        with ReferenceReader(source) as reader:
            return reader.expand(row)
    ref = row.get('decision_ref')
    if ref is None:
        return row
    source, messages = trace_at(ref['path'], ref['offset'], ref.get('continuation_path'), ref.get('continuation_offset'))
    assert source['decision_point_id'] == ref['source_decision_point_id']
    index = ref.get('prefix_end', row['assistant_message_index'])
    request = source.get('replay_request') or source.get('request_payload') or source
    source_metadata = source.get('metadata') or {}
    if isinstance(source_metadata, str):
        source_metadata = json.loads(source_metadata)
    result = {**source, **row, 'replay_request': {**request, 'messages': messages[:index]},
              'metadata': {**source_metadata, **row.get('metadata', {})}}
    if 'prefix_end' not in ref:
        result['metadata']['decision_policy'] = 'all_complete_rounds_v1'
    result.pop('decision_ref')
    result.pop('request_payload', None)
    result.pop('assistant_message', None)
    if 'prefix_end' in ref and not ref.get('native_request', False):
        from .convert import convert
        result['replay_request'] = convert(result)
    if row.get('patches'):
        from .patches import apply_patches
        result['replay_request']['messages'] = apply_patches(result['replay_request']['messages'], row['patches'])
        result['assistant_message_index'] = len(result['replay_request']['messages'])
        for field in ('patches', 'prompt_token_ids', 'response_token_ids', 'assistant_response_payload', 'response_payload', 'risk_faced', 'risk_visible', 'injection_behavior', 'behavior_assessment', 'security', 'utility'):
            result.pop(field, None)
        for field in ('token_capture', 'behavior_assessment', 'risk_faced', 'risk_visible', 'injection_behavior', 'security', 'utility'):
            result['metadata'].pop(field, None)
    elif index < len(messages):
        result['assistant_message'] = messages[index]
    return result
