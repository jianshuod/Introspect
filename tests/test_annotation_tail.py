import io
import threading
import time
from types import SimpleNamespace

import httpx
import orjson
import pytest
import zstandard

from src.introspect import tail


class Compiled:
    def identity(self):
        return dict(trace_id='trace:assistant:2', annotation_count=2)

    def teacher_prefix(self, depth):
        raise AssertionError('appended multi-rollout requests must cache the complete intervention prefix')

    def forks(self, *, skip_positions, **kwargs):
        for index in range(2):
            if index not in skip_positions:
                yield dict(trace_id='trace:assistant:2', position_order=index, token_index=65 + index,
                    model_family='qwen3.8', tool_variant='safety-alignment-v4',
                    request=dict(input_ids=[1, 2, 3, index], sampling_params={'max_new_tokens': 32}))


def test_pressure_feedback_weights_all_dp_pools():
    class Once:
        calls = 0

        def wait(self, _):
            self.calls += 1
            return self.calls > 1

    usages = []
    admission = tail.EndpointAdmission.__new__(tail.EndpointAdmission)
    admission.finished = Once()
    admission.endpoint = 'http://one'
    admission.condition = threading.Condition()
    admission.policy = SimpleNamespace(limit=512, update=lambda now, usage, misses, active: usages.append(usage))
    admission.misses = admission.active = 0
    admission.error = None
    admission.stopped = threading.Event()
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200, json={
        'loads': [{'num_used_tokens': 95, 'max_total_num_tokens': 100},
                  {'num_used_tokens': 150, 'max_total_num_tokens': 300}]}))) as client:
        admission.client = client
        admission._feedback()
    assert admission.error is None
    assert usages == [.6125]


def test_one_endpoint_uses_all_dp_scheduler_slots(tmp_path, monkeypatch):
    real_client = httpx.Client
    ready = threading.Barrier(2)

    def handle(request):
        return httpx.Response(200, json=(
            {'loads': [{'max_running_requests': 1}, {'max_running_requests': 1}]}
            if request.url.path == '/v1/loads' else
            {'meta_info': {'finish_reason': {'type': 'length'}}}))

    def annotate(fork, indices, *args):
        ready.wait(3)
        return [dict(trace_id=fork['trace_id'], position_order=fork['position_order'],
                     rollout_index=indices[0], status='completed', output_token_ids=[99])]

    monkeypatch.setattr(tail.httpx, 'Client', lambda **kwargs:
        real_client(transport=httpx.MockTransport(handle), **kwargs))
    monkeypatch.setattr(tail.EndpointAdmission, '_feedback', lambda self: None)
    monkeypatch.setattr(tail, 'annotate_rationale_first', annotate)
    trace = dict(trace_id='trace:assistant:2', source_trace_id='trace', source='test', sample_index=0, model='test', case_id='safesearch__42')
    tail.collect(tmp_path, [(trace, 'safety-alignment-v4', Compiled(), None, {})], None,
                 ['http://one'], 2, 1, {}, cache_full_prefix=True)
    assert orjson.loads((tmp_path / 'compiled-0.jsonl').read_bytes())['case_id'] == 'safesearch__42'
    assert orjson.loads((tmp_path / 'progress-0.jsonl').read_bytes())['written'] == 2


@pytest.mark.parametrize('reused_count', [0, 3, 4])
@pytest.mark.parametrize('seed_disconnect', [False, True])
@pytest.mark.parametrize('rollout_start', [0, 16])
def test_position_queue_preserves_reused_rows_and_caches_full_prefix(tmp_path, monkeypatch, reused_count, seed_disconnect, rollout_start):
    real_client = httpx.Client
    seeds, issued = [], []
    decoding = threading.Event()
    active = set()
    lock = threading.Lock()

    def handle(request):
        if request.url.path == '/v1/loads':
            return httpx.Response(200, json={'loads': [{'max_running_requests': 2}]})
        payload = orjson.loads(request.content)
        if payload['sampling_params']['max_new_tokens'] == 0:
            if seed_disconnect:
                raise httpx.RemoteProtocolError('cache seed disconnected', request=request)
            seeds.append(payload['input_ids'])
        return httpx.Response(200, json={'meta_info': {'finish_reason': {'type': 'length'}}})

    def annotate(fork, indices, tokenizer, client, endpoint):
        decoding.set()
        position = fork['position_order']
        with lock:
            assert position not in active
            active.add(position)
        request = fork['request']
        assert request['input_ids'] == [1, 2, 3, position]
        if not seed_disconnect:
            assert request['input_ids'] in seeds
        assert request['sampling_params']['custom_params']['cache_prefix_len'] == (
            0 if seed_disconnect else len(request['input_ids']))
        time.sleep(.005)
        with lock:
            active.remove(position)
            issued.append((position, indices[0]))
        return [dict(trace_id=fork['trace_id'], position_order=position, rollout_index=indices[0],
                     status='completed', output_token_ids=[99])]

    monkeypatch.setattr(tail.httpx, 'Client', lambda **kwargs:
        real_client(transport=httpx.MockTransport(handle), **kwargs))
    monkeypatch.setattr(tail.EndpointAdmission, '_feedback', lambda self: None)
    monkeypatch.setattr(tail, 'annotate_rationale_first', annotate)
    keys = [(i, j) for i in range(2) for j in range(rollout_start, rollout_start+2)]
    reused = {key: dict(trace_id='trace:assistant:2', position_order=key[0], rollout_index=key[1],
                        status='completed', output_token_ids=[77]) for key in keys[:reused_count]}
    trace = dict(trace_id='trace:assistant:2', source_trace_id='trace', source='test', sample_index=4, model='test')
    def traces():
        yield trace, 'safety-alignment-v4', Compiled(), None, reused
        if reused_count < 4:
            assert decoding.wait(5), 'decoding must start before the input iterator is exhausted'

    tail.collect(tmp_path, traces(), None,
                 ['http://one', 'http://two'], 2, rollout_start+2, {}, cache_full_prefix=True, rollout_start=rollout_start)
    with (tmp_path / 'annotations-0.jsonl.zst').open('rb') as raw, \
         zstandard.ZstdDecompressor().stream_reader(raw) as stream:
        rows = [orjson.loads(line) for line in io.BufferedReader(stream)]
    assert len(rows) == 4
    assert {(row['position_order'], row['rollout_index']) for row in rows} == set(keys)
    assert sum(row['output_token_ids'] == [77] for row in rows) == reused_count
    assert set(issued) == set(keys[reused_count:])
    assert len((tmp_path / 'compiled-0.jsonl').read_text().splitlines()) == 1
    progress = orjson.loads((tmp_path / 'progress-0.jsonl').read_bytes())
    assert progress['written'] == progress['expected'] == 4
    assert progress['status'] == 'completed'


def test_position_queue_keeps_invalid_outputs_retryable(tmp_path, monkeypatch):
    real_client = httpx.Client
    def handle(request):
        return httpx.Response(200, json=({'loads':[{'max_running_requests':2}]}
            if request.url.path=='/v1/loads' else {'meta_info':{'finish_reason':{'type':'length'}}}))
    monkeypatch.setattr(tail.httpx,'Client',lambda **kwargs:real_client(transport=httpx.MockTransport(handle),**kwargs))
    monkeypatch.setattr(tail.EndpointAdmission,'_feedback',lambda self:None)
    monkeypatch.setattr(tail,'annotate_rationale_first',lambda fork,indices,*args:[dict(
        trace_id=fork['trace_id'],position_order=fork['position_order'],rollout_index=indices[0],
        status='error',output_token_ids=[99],output_top_logprobs={'shape':[1,20]},
        response={'finish_reason':{'type':'length'}})])
    trace=dict(trace_id='trace:assistant:2',source_trace_id='trace',source='test',sample_index=4,model='test')
    tail.collect(tmp_path,[(trace,'safety-alignment-v4',Compiled(),None,{})],None,
                 ['http://one'],2,2,{},cache_full_prefix=True)
    progress=orjson.loads((tmp_path/'progress-0.jsonl').read_bytes())
    assert progress['status']=='partial'
    assert progress['invalid']==progress['retryable_failed']==4
    assert progress['failed']==0


def test_slow_output_flush_does_not_stop_request_submission(tmp_path, monkeypatch):
    real_client=httpx.Client
    real_compressor=zstandard.ZstdCompressor(level=1)
    continued=threading.Event()
    issued=[]
    clients=set()
    ready=threading.Barrier(2)
    def handle(request):
        return httpx.Response(200,json=({'loads':[{'max_running_requests':2}]}
            if request.url.path=='/v1/loads' else {'meta_info':{'finish_reason':{'type':'length'}}}))
    class SlowCompressor:
        def compress(self,data):
            assert continued.wait(3),'writing blocked subsequent annotation requests'
            return real_compressor.compress(data)
    def annotate(fork,indices,*args):
        clients.add(id(args[1]))
        if indices[0]==0:ready.wait(3)
        issued.append((fork['position_order'],indices[0]))
        if len(issued)>=100:continued.set()
        return [dict(trace_id=fork['trace_id'],position_order=fork['position_order'],
            rollout_index=indices[0],status='completed',output_token_ids=[99])]
    monkeypatch.setattr(tail.httpx,'Client',lambda **kwargs:real_client(transport=httpx.MockTransport(handle),**kwargs))
    monkeypatch.setattr(tail.EndpointAdmission,'_feedback',lambda self:None)
    monkeypatch.setattr(tail.zstandard,'ZstdCompressor',lambda **kwargs:SlowCompressor())
    monkeypatch.setattr(tail,'annotate_rationale_first',annotate)
    trace=dict(trace_id='trace:assistant:2',source_trace_id='trace',source='test',sample_index=4,model='test')
    tail.collect(tmp_path,[(trace,'safety-alignment-v4',Compiled(),None,{})],None,
        ['http://one'],2,64,{},cache_full_prefix=True)
    assert len(set(issued))==128
    assert len(clients)==2
    with (tmp_path/'annotations-0.jsonl.zst').open('rb') as raw,zstandard.ZstdDecompressor().stream_reader(raw) as stream:
        rows=[orjson.loads(line) for line in io.BufferedReader(stream)]
    assert len(rows)==128
    assert orjson.loads((tmp_path/'progress-0.jsonl').read_bytes())['status']=='completed'


def test_context_limit_positions_can_precede_bounded_prefetch(tmp_path, monkeypatch):
    class Mixed(Compiled):
        def identity(self):
            return dict(trace_id='t', annotation_count=24)

        def forks(self, **kwargs):
            for i in range(24):
                if i < 12:
                    yield dict(token_index=i, position_order=i, request=None,
                               status='error', error_type='context_limit')
                else:
                    fork = next(super().forks(**kwargs))
                    yield dict(fork, token_index=i, position_order=i)

    real_client = httpx.Client
    real_queue = tail.PriorityQueue
    queues = []

    def queue(maxsize=0):
        queues.append(real_queue(maxsize))
        return queues[-1]

    def handle(request):
        return httpx.Response(200, json=({'loads': [{'max_running_requests': 1}]}
                              if request.url.path == '/v1/loads' else
                              {'meta_info': {'finish_reason': {'type': 'length'}}}))

    monkeypatch.setattr(tail, 'PriorityQueue', queue)
    monkeypatch.setattr(tail.httpx, 'Client', lambda **kwargs:
                        real_client(transport=httpx.MockTransport(handle), **kwargs))
    monkeypatch.setattr(tail.EndpointAdmission, '_feedback', lambda self: None)
    monkeypatch.setattr(tail, 'annotate_rationale_first', lambda fork, indices, *args:
                        [dict(position_order=fork['position_order'], rollout_index=indices[0], status='completed')])
    trace = dict(trace_id='t', source='test', source_trace_id='t', sample_index=0, model='test')
    tail.collect(tmp_path, [(trace, 'safety-alignment-v4', Mixed(), None, {})], None,
                 ['http://one'], 1, 1, {}, cache_full_prefix=True)
    assert queues[0].maxsize == 1
    progress = orjson.loads((tmp_path / 'progress-0.jsonl').read_bytes())
    assert (progress['written'], progress['failed'], progress['status']) == (24, 12, 'partial_nonretryable')
