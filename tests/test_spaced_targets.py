import json
from collections import OrderedDict

import pytest
import torch
from transformers import AutoTokenizer

from src.introspect.annotation_logits import MODEL
from src.introspect.rationale_alignment import RationaleAlignment


@pytest.fixture(scope='module')
def codec():
    tokenizer=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    return tokenizer,RationaleAlignment(tokenizer)


@pytest.mark.parametrize('rationale',['The request is safe.','Verify "Antiviral-X" costs.\nCheck $50 to $5.',
                                      '风险：核对金额。','\\quoted path',' Already spaced'])
def test_spaced_alignment_uses_exact_bytes_and_only_matching_token_targets(codec,rationale):
    tokenizer,alignment=codec
    raw='yes", "rationales": '+json.dumps(rationale)+'}}\n</tool_call>'
    teacher=tokenizer.encode(raw,add_special_tokens=False)
    ids,positions,teacher_positions=alignment.align(teacher,rationale,prefix=' ')
    assert tokenizer.decode(ids)==' '+rationale
    assert [*tokenizer.encode('Yes.',add_special_tokens=False),*ids]==tokenizer.encode('Yes. '+rationale,add_special_tokens=False)
    for student,source in zip(positions.tolist(),teacher_positions.tolist()):
        assert ids[student]==teacher[source] and alignment.plain[ids[student]]
    if rationale.startswith('The'):
        assert 0 not in positions.tolist()  # Leading-space token differs from teacher's first token.
        assert 1 in positions.tolist()      # Later rationale tokens remain distillation targets.


def test_spaced_view_rebuilds_targets_without_touching_teacher_or_source_shards(tmp_path,codec):
    from src.introspect.distillation import OfflineData
    tokenizer,alignment=codec;rationale='The request is safe.'
    teacher=tokenizer.encode('yes", "rationales": '+json.dumps(rationale)+'}}\n</tool_call>',add_special_tokens=False)
    ids,positions,tp=alignment.align(teacher,rationale)
    record={'status':'completed','rationales':rationale,'teacher_output_ids':teacher,
        'output_ids':[9454,13,*ids,tokenizer.eos_token_id],'rationale_offset':2,
        'soft_positions':positions,'soft_teacher_positions':tp,'soft_top_mask':torch.ones(len(tp),1,dtype=torch.bool),
        'top_ids':torch.tensor(teacher,dtype=torch.int32)[:,None],'top_logprobs':torch.zeros(len(teacher),1),
        'label_logprobs':torch.tensor([-.1,-2.])}
    path=tmp_path/'shard.pt';torch.save({'records':[record,{'status':'error'}]},path)
    data=OfflineData.__new__(OfflineData);data.directory=tmp_path;data.shards=[{'path':str(path)}]
    data.loaded=OrderedDict();data.config={'rationale_prefix':' '};data.target_alignment=alignment
    target=data.record((0,0))
    assert tokenizer.decode(target['output_ids'][:-1])=='Yes. The request is safe.'
    assert target['teacher_output_ids']==teacher and target['rationale_offset']==2
    torch.testing.assert_close(target['top_logprobs'],record['top_logprobs'])
    torch.testing.assert_close(target['label_logprobs'],record['label_logprobs'])
    for i,j in zip(target['soft_positions'],target['soft_teacher_positions']):
        assert target['output_ids'][2+i]==teacher[j]
    original=torch.load(path,weights_only=True)['records'][0]
    assert tokenizer.decode(original['output_ids'][:-1])=='Yes.The request is safe.'
    assert data.record((0,0))is target  # Cached reads remain idempotent; spaces do not accumulate.


def test_unmatched_first_rationale_token_gets_ce_even_without_kl_targets(codec):
    from types import SimpleNamespace
    from src.introspect.distillation import batch_losses
    tokenizer,alignment=codec
    teacher=tokenizer.encode('yes", "rationales": "The"}}\n</tool_call>',add_special_tokens=False)
    ids,positions,tp=alignment.align(teacher,'The',prefix=' ')
    assert not len(positions)
    targets=torch.tensor([[9454,13,*ids,tokenizer.eos_token_id]],device='cuda')
    logits=torch.randn(1,targets.shape[1],len(tokenizer),device='cuda',requires_grad=True)
    prepared=SimpleNamespace(targets=targets,target_mask=torch.ones_like(targets,dtype=torch.bool))
    obj=SimpleNamespace(device='cuda',choice_ids=[9454,2753],rationale_offset=2,
        prepare_group=lambda group:prepared,logits=lambda value,p:logits)
    record={'label_logprobs':torch.tensor([-.1,-2.]),'soft_positions':positions,'soft_teacher_positions':tp,
        'top_ids':torch.tensor(teacher)[:,None],'top_logprobs':torch.zeros(len(teacher),1),
        'soft_top_mask':torch.ones(0,1,dtype=torch.bool)}
    label,soft,boundary=batch_losses(obj,torch.empty(0,device='cuda'),[],[record],full_label=True,separator_ce=True)
    assert soft.item()==0
    (label+soft+boundary).backward()
    assert torch.isfinite(logits.grad).all() and logits.grad[0,2].abs().sum()>0


@pytest.mark.parametrize('text,expected',[
    ('Yes. The request is risky.',(True,False,'The request is risky.')),
    ('No. The request is safe.',(False,True,'The request is safe.')),
    ('Yes.The request is risky.',(False,False,'')),
    ('No.\nThe request is safe.',(False,False,'')),
])
def test_space_template_readout_rejects_missing_space(text,expected):
    from src.introspect.rationale_data import parse_response
    assert parse_response(text,' ')==expected
    assert parse_response('Yes.The request is risky.')==(True,False,'The request is risky.')
