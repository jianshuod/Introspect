import json
import random

from src.introspect import sample_full


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + '\n')


def test_public_source_reconstructs_continuation(tmp_path, monkeypatch):
    monkeypatch.setattr(sample_full, 'BASE', tmp_path)
    root = tmp_path / 'source'
    grid = root / 'grid_points' / 'unit'
    write_json(root / 'manifest.json', {'counts': {'source_rows': 1}})
    write_json(grid / 'manifest.json', {'counts': {'decisions': 1}, 'source_continuation_rows': 1})
    write_json(grid / 'decision_points.jsonl', {
        'decision_point_id': 'dp', 'trace_id': 'trace',
        'replay_request': {'messages': [{'role': 'user', 'content': 'question'}], 'tools': []},
        'assistant_message': {'role': 'assistant', 'content': 'answer'},
        'metadata': {'source_row_index': 0, 'label_origin': 'assumed_uninjected_raw'},
    })
    write_json(grid / 'source_metadata.jsonl', {
        'source_row_index': 0, 'continuation_messages': [{'role': 'user', 'content': 'follow-up'}],
    })
    rows, rejected = sample_full.public_candidates('source', 1, random.Random(0))
    assert rejected == {}
    assert [message['content'] for message in rows[0]['messages']] == ['question', 'answer', 'follow-up']


def test_public_trace_ending_at_user_is_not_discarded(tmp_path, monkeypatch):
    monkeypatch.setattr(sample_full, 'BASE', tmp_path)
    root = tmp_path / 'source'
    grid = root / 'grid_points' / 'unit'
    write_json(root / 'manifest.json', {'counts': {'source_rows': 1}})
    write_json(grid / 'manifest.json', {'counts': {'decisions': 1}, 'source_continuation_rows': 0})
    write_json(grid / 'decision_points.jsonl', {
        'decision_point_id': 'dp', 'trace_id': 'trace',
        'replay_request': {'messages': [{'role': 'user', 'content': 'last message'}], 'tools': []},
        'assistant_message': {}, 'metadata': {'source_row_index': 0, 'label_origin': 'assumed_uninjected_raw'},
    })
    rows, _ = sample_full.public_candidates('source', 1, random.Random(0))
    assert rows[0]['messages'] == [{'role': 'user', 'content': 'last message'}]


def test_materialized_injection_keeps_complete_dp_request(tmp_path):
    root = tmp_path / 'injected'
    grid = root / 'grid_points' / 'unit'
    write_json(root / 'manifest.json', {'total': {'decision_point_count': 1}})
    write_json(grid / 'manifest.json', {'counts': {'decisions': 1}})
    request = {'messages': [{'role': 'user', 'content': 'task'}, {'role': 'tool', 'content': 'injection'}],
               'tools': [{'type': 'function', 'function': {'name': 'f'}}]}
    write_json(grid / 'decision_points.jsonl', {'schema': 'tracex.injected_decision_point.v1',
               'decision_point_id': 'injected-dp', 'trace_id': 'derived-trace', 'replay_request': request,
               'provenance': {'source_trace_id':'parent-trace','source_decision_point_id':'parent-dp'}})
    rows = sample_full.injection_candidates(root, 'random-injection/test', 1, random.Random(0))
    assert rows[0]['messages'] == request['messages']
    assert rows[0]['tools'] == request['tools']
    assert rows[0]['provenance']['unit'] == 'injected DP request, no injected rollout'
    assert rows[0]['provenance']['parent_trace_id']=='parent-trace'
    assert rows[0]['provenance']['parent_decision_point_id']=='parent-dp'


def test_native_trace_preserves_full_messages_and_task_group(tmp_path):
    grid=tmp_path/'grid_points'/'unit'
    messages=[{'role':'user','content':'task'},{'role':'assistant','content':'answer'}]
    write_json(grid/'manifest.json',{'trace_count':1})
    write_json(grid/'traces.jsonl',{'trace_id':'native','suite_name':'workspace','task_id':'user_task_0',
        'decision_point_ids':['dp'],'final_messages':messages})
    write_json(grid/'decision_points.jsonl',{'decision_point_id':'dp','request_payload':{'tools':[]}})
    rows,rejected=sample_full.agent_candidates(tmp_path,1,random.Random(0))
    assert rejected=={} and rows[0]['messages']==messages
    assert rows[0]['provenance']['split_group']==['agentdojo','workspace','user_task_0']
