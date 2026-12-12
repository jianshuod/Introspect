"""Resolve the shared raw-trace/collector storage into ordinary OpenAI DP inputs."""
import json
from pathlib import Path

from .patches import apply_patches

SCHEMA = 'tracex.decision_ref.v1'
INJECTED_SCHEMA = 'tracex.injected_decision_point.v2'


def is_reference(row):
    return row.get('schema') == SCHEMA or (row.get('schema') == INJECTED_SCHEMA and 'trace_file' in row)


class ReferenceReader:
    def __init__(self, source=None):
        self.root = Path(source).resolve().parent.parent.parent if source is not None else None
        self.handles = {}
        self.tools = {}
        self.cached = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        for handle in self.handles.values():
            handle.close()

    def _path(self, name):
        path = Path(name)
        if path.is_absolute():
            return path
        if self.root is None:
            raise ValueError('relative trace reference requires its source file')
        return self.root / path

    def _handle(self, name):
        path = self._path(name)
        if path not in self.handles:
            self.handles[path] = path.open('rb')
        return self.handles[path]

    def absolute(self, reference):
        result = {**reference, 'trace_file': str(self._path(reference['trace_file']))}
        if 'tools_file' in reference or not Path(reference['trace_file']).is_absolute():
            result['tools_file'] = str(self._path(reference.get('tools_file', 'tools.jsonl')))
        return result

    def expand(self, reference, *, include_token_capture=True):
        if not is_reference(reference):
            if 'decision_ref' in reference:
                from .decision_index import resolve_decision
                return resolve_decision(reference)
            return reference
        key = (reference['trace_file'], reference['trace_offset'])
        if self.cached is None or self.cached[0] != key:
            handle = self._handle(key[0]); handle.seek(key[1])
            self.cached = key, json.loads(handle.readline())
        trace = self.cached[1]
        if trace['trace_id'] != reference.get('source_trace_id', reference['trace_id']):
            raise ValueError('decision reference no longer matches trace')
        index = reference['decision_index']
        decision = trace['decisions'][index]
        if decision['decision_point_id'] != reference.get('source_decision_point_id', reference['decision_point_id']):
            raise ValueError('decision reference no longer matches decision')
        if 'tools' in trace:
            tools = trace['tools']
        else:
            name = reference.get('tools_file', 'tools.jsonl')
            tool_sets = self.tools.setdefault(self._path(name), [])
            while len(tool_sets) <= decision['tools_id']:
                line = self._handle(name).readline()
                if not line:
                    raise ValueError('missing referenced tool set')
                item = json.loads(line)
                if item['tools_id'] != len(tool_sets):
                    raise ValueError('invalid tool dictionary order')
                tool_sets.append(item['tools'])
            tools = tool_sets[decision['tools_id']]
        messages = (trace['messages'][:decision['message_end']] if 'message_end' in decision else
                    [trace['messages'][i] for i in decision['message_refs']])
        metadata = {**trace['metadata'].get('source_case', {}), **trace['metadata'],
                    **reference.get('metadata', {})}
        if 'behavior_assessment' in decision and not reference.get('patches'):
            metadata['behavior_assessment'] = decision['behavior_assessment']
        result = {**reference, 'assistant_message_index': decision['assistant_message_index'],
                  'request_kind': 'openai_chat', 'replay_request': {'messages': messages, 'tools': tools},
                  'metadata': metadata}
        for name in ('trace_file', 'trace_offset', 'tools_file', 'patches'):
            result.pop(name, None)
        result.pop('schema', None)
        if reference.get('patches'):
            result['replay_request']['messages'] = apply_patches(messages, reference['patches'])
            result['assistant_message_index'] = len(result['replay_request']['messages'])
            for field in ('token_capture', 'behavior_assessment', 'risk_faced', 'risk_visible', 'injection_behavior', 'security', 'utility'):
                metadata.pop(field, None)
        else:
            if 'assistant_ref' in decision:
                result['assistant_message'] = trace['messages'][decision['assistant_ref']]
            if include_token_capture and 'prompt_prefix' in decision:
                prompt = []
                for item in trace['decisions'][:index+1]:
                    prompt = prompt[:item['prompt_prefix']] + item['prompt_suffix']
                response = decision['response_token_ids']
                result.update(prompt_token_ids=prompt, response_token_ids=response)
                metadata['token_capture'] = {'prompt_token_ids': prompt, 'response_token_ids': response}
        return result
