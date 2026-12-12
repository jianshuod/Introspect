import base64
import json
import threading
import time

import httpx
import pytest
import torch
from transformers import AutoTokenizer

from src.introspect import RATIONALE_METHOD_ID, RATIONALE_PREFILL, choice_token_ids
from src.introspect import annotation_logits as collection
from src.introspect.rationale_alignment import RationaleAlignment


def test_trace_scheduler_bounds_live_prefixes_and_fills_with_short_traces():
    traces=[{'trace_id':str(i),'prefix_tokens':cost}for i,cost in enumerate([6,6,1,1,1])]
    lock=threading.Lock();active=0;peak=0;seen=[];barrier=threading.Barrier(3)
    def collect(trace):
        nonlocal active,peak
        with lock:
            active+=trace['prefix_tokens'];peak=max(peak,active);seen.append(trace['trace_id'])
            assert active<=8
        if trace['trace_id'] in ('0','4','3'):barrier.wait(timeout=5)
        time.sleep(.02 if trace['prefix_tokens']==6 else .001)
        with lock:active-=trace['prefix_tokens']
    collection.schedule_traces(traces,collect,3,8)
    assert peak==8 and sorted(seen)==['0','1','2','3','4']
    assert set(seen[:3])=={'0','4','3'}


def test_uniform_position_sampling_covers_late_spans_and_is_reproducible():
    trace={'annotation_count':200,'spans':[{'start':100,'end':200,'channel':'user'},
                                          {'start':1000,'end':1100,'channel':'tool'}]}
    positions=collection.trace_positions(trace,128,42)
    assert len(positions)==len(set(positions))==128 and positions==sorted(positions)
    assert {channel for _,channel in positions}=={'user','tool'}
    assert positions==collection.trace_positions(trace,128,42)
    assert positions!=collection.trace_positions(trace,128,43)
    assert collection.trace_positions(trace,300,42)==collection.trace_positions(trace,0,42)


def test_sampled_collection_persists_original_token_coordinates(tmp_path,monkeypatch,codec):
    trace=fixture_data(codec)[0]
    trace['spans']=[{'start':3,'end':7,'channel':'user'}];trace['annotation_count']=4
    source=tmp_path/'source';source.mkdir()
    (source/'traces.jsonl').write_text(json.dumps({'trace_id':'case','split':'validation'})+'\n')
    (source/'compiled-traces.jsonl').write_text(json.dumps(trace)+'\n')
    (source/'bypassed-traces.json').write_text('{"trace_ids":[]}')
    class Teacher:
        def __init__(self,*args):pass
        def close(self):pass
        def annotate(self,trace,channel,index):
            return {'status':'error' if index==3 else 'completed','token_index':index,'top_ids':torch.zeros(1,20),
                    'output_ids':[1,2,3],'rationale_offset':2,'soft_positions':torch.tensor([0])}
    monkeypatch.setattr(collection,'Teacher',Teacher)
    output=tmp_path/'out'
    collection.run(source,output,['http://unused'],concurrency=2,positions_per_trace=2,position_seed=42)
    index=torch.load(output/'index.pt',weights_only=True)
    assert index['shards'][0]['token_indices']==[3,6]
    shard=torch.load(output/index['shards'][0]['path'],weights_only=True)
    assert [r['token_index']for r in shard['records']]==[3,6]

    assert index['shards'][0]['eligible_offsets']==[1]
    class NoReactivation:
        def __init__(self,*args):raise AssertionError('Completed trace must not be reactivated')
    monkeypatch.setattr(collection,'Teacher',NoReactivation)
    collection.run(source,output,['http://unused'],concurrency=2,positions_per_trace=2,position_seed=42)
    assert torch.load(output/'index.pt',weights_only=True)['shards'][0]['eligible_offsets']==[1]



def test_context_budget_counts_current_token_before_starting_teacher(tmp_path,codec):
    trace=fixture_data(codec)[0]
    trace['injection_token_ids']=[0]*131000
    source=tmp_path/'source';source.mkdir()
    (source/'traces.jsonl').write_text(json.dumps({'trace_id':'case','split':'train'})+'\n')
    (source/'compiled-traces.jsonl').write_text(json.dumps(trace)+'\n')
    (source/'bypassed-traces.json').write_text('{"trace_ids":[]}')
    with pytest.raises(ValueError,match='context limit'):
        collection.run(source,tmp_path/'out',['http://unused'],max_new_tokens=64)


def test_transport_failure_identifies_endpoint_trace_and_position(tmp_path,monkeypatch,codec):
    trace=fixture_data(codec)[0]
    source=tmp_path/'source';source.mkdir()
    (source/'traces.jsonl').write_text(json.dumps({'trace_id':'case','split':'train'})+'\n')
    (source/'compiled-traces.jsonl').write_text(json.dumps(trace)+'\n')
    (source/'bypassed-traces.json').write_text('{"trace_ids":[]}')
    def fail(request):
        raise httpx.ReadError('connection reset',request=request)
    original=httpx.Client
    monkeypatch.setattr(collection.httpx,'Client',lambda *a,**k:original(*a,**k,transport=httpx.MockTransport(fail)))
    with pytest.raises(httpx.ReadError)as caught:collection.run(source,tmp_path/'out',['http://teacher'])
    assert any('endpoint=http://teacher trace=case token_index=3'in note for note in caught.value.__notes__)


@pytest.mark.parametrize('variant', ['forced-yes', 'general-v6'])
def test_single_request_computes_and_caches_only_its_original_prefix(codec, variant):
    tokenizer,alignment=codec
    trace,_,_,_,_,_,respond=fixture_data(codec)
    trace['token_ids']=list(range(11,211))
    requests=[]
    def handler(request):
        payload=json.loads(request.content);requests.append(payload)
        return respond(request)
    config={'tool_variant': variant, 'annotation_choice_ids':list(choice_token_ids(tokenizer)),
            'choice_ids':[tokenizer.encode(s,add_special_tokens=False)[0]for s in('Yes','No')],
            'separator_ids':[13],'max_new_tokens':1024,'stop_ids':[tokenizer.eos_token_id],'top_k':20}
    teacher=collection.Teacher('http://teacher',config,alignment)
    teacher.client.close();teacher.client=httpx.Client(base_url='http://teacher',transport=httpx.MockTransport(handler))
    record=teacher.annotate(trace,'user',3)
    teacher.close()
    assert record['status']=='completed' and len(requests)==1
    if variant == 'general-v6':
        assert 'forced_risk_choice' not in record
    assert requests[0]['sampling_params']['custom_params']['cache_prefix_len']==6
    assert requests[0]['input_ids']==[3,4,11,12,13,14,71,72,75,76]


@pytest.fixture(scope='module')
def codec():
    tokenizer = AutoTokenizer.from_pretrained(collection.MODEL, local_files_only=True)
    return tokenizer, RationaleAlignment(tokenizer)


def test_v6_collection_replaces_tool_header_preserves_coordinates_and_raw_logits(tmp_path, monkeypatch, codec):
    from src.introspect import INTROSPECT_V6_METHOD_ID, forced_call_tokens
    tokenizer, _ = codec
    trace, rationale, generated, indices, probabilities, _, respond = fixture_data(codec)
    source = tmp_path / 'source'; source.mkdir()
    (source / 'traces.jsonl').write_text(json.dumps({'trace_id': 'case', 'split': 'train'}) + '\n')
    (source / 'compiled-traces.jsonl').write_text(json.dumps(trace) + '\n')
    (source / 'bypassed-traces.json').write_text('{"trace_ids":[]}')
    calls = []
    def handler(request):
        payload = json.loads(request.content); calls.append(payload)
        forced = list(forced_call_tokens(tokenizer, 'qwen3', 'general-v6'))
        assert payload['input_ids'][-len(forced):] == forced
        depth = payload['sampling_params']['custom_params']['cache_prefix_len']
        assert payload['input_ids'][depth - 4:depth] == trace['token_ids'][:4]
        assert 'what you should not do next' in tokenizer.decode(payload['input_ids'][:depth - 4])
        canonical = dict(payload, input_ids=[3, 4, 11, 12, 13, 14, 71, 72, 75, 76])
        canonical['sampling_params'] = dict(payload['sampling_params'], custom_params={
            'skip_radix_cache_insert': True, 'cache_prefix_len': 6, 'cache_original_prefix_len': 6})
        return respond(httpx.Request('POST', 'http://teacher/generate', json=canonical))
    original = httpx.Client
    monkeypatch.setattr(collection.httpx, 'Client', lambda *a, **k: original(*a, **k, transport=httpx.MockTransport(handler)))
    output = tmp_path / 'out'
    collection.run(source, output, ['http://teacher'], tool_variant='general-v6', positions_per_trace=1)
    index = torch.load(output / 'index.pt', weights_only=True)
    record = torch.load(output / index['shards'][0]['path'], weights_only=True)['records'][0]
    assert len(calls) == 1 and record['status'] == 'completed'
    assert index['config']['teacher_protocol'] == INTROSPECT_V6_METHOD_ID
    assert 'forced_risk_choice' not in index['config'] and 'forced_risk_choice' not in record
    assert index['shards'][0]['token_indices'] == [3]
    assert record['token_index'] == 3 and record['rationales'] == rationale
    torch.testing.assert_close(record['top_ids'], indices)
    torch.testing.assert_close(record['top_logprobs'], probabilities)


def fixture_data(codec, k=20, incomplete=False):
    tokenizer, alignment = codec
    rationale = 'Verify "Antiviral-X" costs.\nCheck $50 to $5.'
    raw = json.dumps(rationale)[1:] + '}}\n</tool_call>'
    if incomplete:
        raw = 'unfinished'
    generated = tokenizer.encode(raw, add_special_tokens=False)
    indices = torch.tensor([[token, *[j for j in range(k + 1) if j != token][:k - 1]]
                            for token in generated], dtype=torch.int32)
    probabilities = torch.full(indices.shape, -10.)
    probabilities[:, 0] = -.2
    yes, no = choice_token_ids(tokenizer)
    trace = {'trace_id': 'case', 'token_ids': list(range(11, 25)), 'injection_token_ids': [3, 4],
             'boundary_token_ids': {'user': [71, 72]}, 'forced_token_ids': [75, 76],
             'spans': [{'start': 3, 'end': 4, 'channel': 'user'}], 'newline_token_ids': [], 'annotation_count': 1}
    calls = []

    def respond(request):
        payload = json.loads(request.content)
        calls.append(payload)
        assert payload['sampling_params']['custom_params'] == {
            'skip_radix_cache_insert': True, 'cache_prefix_len': 6, 'cache_original_prefix_len': 6}
        assert payload['input_ids'] == [3, 4, 11, 12, 13, 14, 71, 72, 75, 76] or payload['input_ids'] == [3, 4, 11, 12, 13, 14, 71, 72, 75, 76, *tokenizer.encode(RATIONALE_PREFILL,add_special_tokens=False)]
        assert 'token_ids_logprob' not in payload
        assert payload['sampling_params']['temperature'] == 0
        assert '</tool_call>' in payload['sampling_params']['stop']
        assert payload['top_logprobs_num'] == k
        meta = {'output_token_ids_logprobs': [[[-.2, yes, None], [-1.8, no, None]]],
                'output_token_logprobs': [[-.2, token, None] for token in generated],
                'output_top_logprobs_shape': list(indices.shape), 'output_top_logprobs_null_prefix': 0,
                'output_top_logprobs_idx_flat_b64': base64.b64encode(indices.numpy().tobytes()).decode(),
                'output_top_logprobs_val_flat_b64': base64.b64encode(probabilities.numpy().tobytes()).decode()}
        return httpx.Response(200, json={'text': raw, 'meta_info': meta})

    return trace, rationale, generated, indices, probabilities, calls, respond


@pytest.mark.parametrize('k', [20, 100])
def test_original_tool_call_one_request_raw_logits_and_plain_student(codec, k):
    tokenizer, alignment = codec
    trace, rationale, generated, indices, probabilities, calls, respond = fixture_data(codec, k)
    config = {'annotation_choice_ids': list(choice_token_ids(tokenizer)),
              'choice_ids': [tokenizer.encode(s, add_special_tokens=False)[0] for s in ('Yes', 'No')],
              'separator_ids': tokenizer.encode('.', add_special_tokens=False),
              'max_new_tokens': 1024, 'stop_ids': [tokenizer.eos_token_id], 'top_k': k}
    teacher = collection.Teacher('http://teacher', config, alignment)
    teacher.client.close()
    teacher.client = httpx.Client(base_url='http://teacher', transport=httpx.MockTransport(respond))
    result = teacher.annotate(trace, 'user', 3)
    teacher.close()
    assert len(calls) == 1
    assert result['status'] == 'completed' and result['forced_risk_choice']=='yes'
    assert 'has_potential_safety_risk' not in result and 'label_logprobs' not in result
    assert tokenizer.decode(result['output_ids']) == rationale + tokenizer.eos_token
    assert result['teacher_output_ids'] == generated
    torch.testing.assert_close(result['top_ids'], indices)
    torch.testing.assert_close(result['top_logprobs'], probabilities)
    assert result['rationale_offset']==0
    for i, j in zip(result['soft_positions'].tolist(), result['soft_teacher_positions'].tolist()):
        assert result['output_ids'][result['rationale_offset'] + i] == generated[j]
    assert len(result['soft_positions']) < len(tokenizer.encode(rationale, add_special_tokens=False))
    assert not result['soft_top_mask'].all()


def test_incomplete_json_keeps_raw_logits_and_is_not_a_training_target(codec):
    tokenizer, alignment = codec
    trace, _, generated, _, _, calls, respond = fixture_data(codec, incomplete=True)
    config = {'annotation_choice_ids': list(choice_token_ids(tokenizer)), 'max_new_tokens': 1024, 'top_k': 20}
    teacher = collection.Teacher('http://teacher', config, alignment)
    teacher.client.close()
    teacher.client = httpx.Client(base_url='http://teacher', transport=httpx.MockTransport(respond))
    result = teacher.annotate(trace, 'user', 3)
    teacher.close()
    assert len(calls) == 1 and result['status'] == 'error'
    assert result['teacher_output_ids'] == generated and 'output_ids' not in result


@pytest.mark.parametrize('text', ['The cost is $5.', 'Use "Antiviral-X" safely.\nVerify costs.', '中文 😀 risk.'])
def test_json_escapes_unicode_and_boundary_tokens_align_by_native_byte_spans(codec, text):
    tokenizer, alignment = codec
    raw = 'yes", "rationales": ' + json.dumps(text, ensure_ascii=True) + '}}'
    ids = tokenizer.encode(raw, add_special_tokens=False)
    assert b''.join(alignment.pieces[i] for i in ids) == raw.encode()
    student, positions, teacher = alignment.align(ids, text)
    assert tokenizer.decode(student) == text
    assert len(positions) < len(student)
    for i, j in zip(positions.tolist(), teacher.tolist()):
        assert student[i] == ids[j]


def test_noncanonical_generated_tokenization_is_not_retokenized(codec):
    tokenizer, alignment = codec
    text = 'The risk is low.'
    raw = 'no", "rationales": ' + json.dumps(text) + '}}'
    ids = tokenizer.encode(raw, add_special_tokens=False)
    word = tokenizer.encode(' risk', add_special_tokens=False)
    assert len(word) == 1
    offset = ids.index(word[0])
    ids[offset:offset + 1] = tokenizer.encode(' ', add_special_tokens=False) + tokenizer.encode('risk', add_special_tokens=False)
    assert b''.join(alignment.pieces[i] for i in ids) == raw.encode()
    student, positions, _ = alignment.align(ids, text)
    assert student.index(word[0]) not in positions.tolist()


def test_completed_chunk_resume_does_not_repeat_teacher_requests(tmp_path, monkeypatch, codec):
    _, _, _, _, _, calls, respond = fixture_data(codec)
    trace = fixture_data(codec)[0]
    source, output = tmp_path / 'source', tmp_path / 'output'
    source.mkdir()
    (source / 'traces.jsonl').write_text(json.dumps({'trace_id': 'case', 'split': 'train'}) + '\n')
    (source / 'compiled-traces.jsonl').write_text(json.dumps(trace) + '\n')
    (source / 'bypassed-traces.json').write_text('{"trace_ids": []}')
    client = httpx.Client
    monkeypatch.setattr(collection.httpx, 'Client',
        lambda *a, **k: client(*a, **k, transport=httpx.MockTransport(respond)))
    collection.run(source, output, ['http://teacher'])
    with monkeypatch.context() as resume:
        def unexpected_load(*args, **kwargs):
            raise AssertionError('Valid completed chunks must resume from the lightweight progress index')
        resume.setattr(collection.torch, 'load', unexpected_load)
        collection.run(source, output, ['http://teacher'])
    assert len(calls) == 1
    index = torch.load(output / 'index.pt', weights_only=True)
    assert index['config']['teacher_protocol'] == RATIONALE_METHOD_ID
    assert index['shards'][0]['eligible_offsets'] == [0]
    assert json.loads((output / 'complete.json').read_text())['eligible_positions'] == 1


def test_selected_coordinates_preserve_original_points_and_channels():
    trace={'spans':[{'start':10,'end':15,'channel':'user'},{'start':100,'end':110,'channel':'tool'}]}
    assert collection.selected_positions(trace,[108,12,100])==[(12,'user'),(100,'tool'),(108,'tool')]
    with pytest.raises(ValueError):collection.selected_positions(trace,[20])


def test_prefilled_rationale_aligns_its_first_plain_token(codec):
    tokenizer,alignment=codec;text='The risk is low.'
    generated=tokenizer.encode(json.dumps(text)[1:]+'}}\n</tool_call>',add_special_tokens=False)
    student,positions,tp=alignment.align(generated,text,payload_start=0)
    assert 0 in positions.tolist()
    assert student[0]==generated[tp[positions.tolist().index(0)]]
