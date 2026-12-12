from collections import Counter
import json

import torch

from src.introspect.merge_annotations import split_group, validation_groups


def test_merge_preserves_shard_coordinates_and_produces_collection_metadata(tmp_path):
    from src.introspect.merge_annotations import merge
    source = tmp_path / 'source'; source.mkdir()
    annotations = tmp_path / 'annotations'; annotations.mkdir()
    trace = {'trace_id': 'trace', 'source': 'public', 'source_trace_id': '1',
             'split_group': ['public', 'tasks', '1']}
    compiled = {'trace_id': 'trace', 'token_ids': [1, 2, 3, 4, 5],
                'spans': [{'start': 2, 'end': 5, 'channel': 'user'}]}
    (source / 'traces.jsonl').write_text(json.dumps(trace) + '\n')
    (source / 'compiled-traces.jsonl').write_text(json.dumps(compiled) + '\n')
    torch.save({'records': [1, 2, 3]}, annotations / 'part.pt')
    config = dict(model='test', teacher_protocol='test', top_k=20, choice_ids=[1, 2],
                  separator_ids=[3], stop_ids=[4], student_loss_protocol='test',
                  probability_normalization='full', source=str(source))
    shard = dict(trace_id='trace', path='part.pt', start=0, positions=3, eligible_offsets=[0, 2])
    torch.save({'config': config, 'shards': [shard]}, annotations / 'index.pt')
    output = tmp_path / 'merged'
    merge([annotations], output)
    result = torch.load(output / 'index.pt', weights_only=True)
    assert json.loads((output / 'bypassed-traces.json').read_text()) == {'trace_ids': []}
    assert json.loads((output / 'compiled-traces.jsonl').read_text()) == compiled
    assert json.loads((output / 'traces.jsonl').read_text())['trace_id'] == 'trace'
    assert result['shards'][0]['token_indices'] == [2, 3, 4]
    assert result['shards'][0]['eligible_offsets'] == [0, 2]
    assert result['shards'][0]['path'] == str(annotations / 'part.pt')
    assert not (output / 'part.pt').exists()


def test_source_parent_groups_join_old_and_new_tasks():
    old={'source':'agentdojo','collection':{'spec':{'split_group':['agentdojo','travel','user_task_16']}}}
    new={'source':'agentdojo-collected/model','split_group':['agentdojo','travel','user_task_16']}
    assert split_group(old)==split_group(new)
    safety={'source':'safetybench','source_trace_id':'1904','collection':{'spec':{'split_group':['safetybench','']}}}
    assert split_group(safety)==('safetybench','1904')


def test_split_has_every_source_without_parent_overlap():
    groups=Counter({(source,family,str(i)):10 for source,family in [('agentdojo','travel'),('public','tools')]
                    for i in range(100)})
    selected=validation_groups(groups,42)
    assert selected==validation_groups(groups,42)
    assert len(selected)==20
    assert {g[:2]for g in selected}=={('agentdojo','travel'),('public','tools')}
    assert not selected.intersection(set(groups)-selected)


def test_epoch_batches_cover_three_epochs_and_resume_at_boundary():
    from src.introspect.lora_distillation import epoch_batches
    class Data:
        training=list(range(515))
        def training_order(self,seed,start):
            return torch.randperm(515,generator=torch.Generator().manual_seed(seed)).tolist()
    data=Data();batches=list(epoch_batches(data,3,0))
    assert [cursor for cursor,_ in batches]==[0,256,512,515,771,1027,1030,1286,1542]
    for epoch in range(3):
        assert sorted(i for _,indices in batches[epoch*3:epoch*3+3]for i in indices)==list(range(515))
    assert batches[:3]!=batches[3:6]
    assert list(epoch_batches(data,3,515))==batches[3:]
    assert list(epoch_batches(data,3,771))==batches[4:]
    assert list(epoch_batches(data,3,1545))==[]


def test_shard_cache_is_bounded_and_keeps_recent_shard(tmp_path):
    from collections import OrderedDict
    from src.introspect.distillation import OfflineData
    data=OfflineData.__new__(OfflineData);data.directory=tmp_path
    data.shards=[{'path':f'{i}.pt'}for i in range(34)];data.loaded=OrderedDict();data.target_alignment=None
    for i in range(34):torch.save({'records':[{'index':i}]},tmp_path/f'{i}.pt')
    for i in range(32):assert data.record((i,0))=={'index':i}
    data.record((0,0));data.record((32,0));data.record((33,0))
    assert len(data.loaded)==32 and 0 in data.loaded and 1 not in data.loaded and 2 not in data.loaded
