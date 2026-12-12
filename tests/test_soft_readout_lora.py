import torch
from test_selective_lora import native_model
from src.introspect.selective_lora import attach_lora,attach_readout,SoftReadoutObjective,adapter_state
from src.introspect.rationale_data import RationaleExample


def test_one_readout_and_lora_both_receive_gradient_with_base_prefix_frozen(native_model):
    model=native_model();gate=attach_lora(model,32,64);attach_readout(model,[71])
    objective=SoftReadoutObjective(model,gate,micro_batch=8,prefix_tokens=4096,tail_tokens=128)
    example=RationaleExample((1,2,3,4,5,6),5,(51,52,255),'trace')
    prepared=objective.prepare_group([example]);prefix=tuple((k.clone(),v.clone())for k,v in objective.trace_kv['trace'])
    logits=objective.logits(torch.empty((1,0),device='cuda'),prepared)
    loss=torch.nn.functional.cross_entropy(logits.float().flatten(0,1),prepared.targets.flatten());loss.backward()
    assert objective.suffix_length==1 and objective.rationale_offset==0
    assert model.readout_token.grad is not None and model.readout_token.grad.norm()>0
    assert any(p.grad is not None and p.grad.norm()>0 for n,p in model.named_parameters()if n.endswith('.B'))
    assert all(p.grad is None for p in model.parameters()if not p.requires_grad)
    state=adapter_state(model);assert 'readout_token'in state
    torch.optim.Adam([p for p in model.parameters()if p.requires_grad],lr=1e-3).step()
    assert not torch.equal(state['readout_token'],model.readout_token.detach().cpu())
    for (k,v),(a,b)in zip(prefix,objective.trace_kv['trace']):
        torch.testing.assert_close(k,a,atol=0,rtol=0);torch.testing.assert_close(v,b,atol=0,rtol=0)


def test_batched_validation_matches_shared_prefix_serial_readout_without_future_tokens(native_model):
    model=native_model();gate=attach_lora(model,32,64);attach_readout(model,[71])
    with torch.no_grad():
        for name,p in model.named_parameters():
            if name.endswith('.B'):p.normal_(std=.001)
    examples=[RationaleExample((1,2,3,4,5,6,7,8,9,90,91),8,(51,52,255),'a'),
              RationaleExample(tuple(range(11,26)),10,(53,54,255),'b')]
    serial=SoftReadoutObjective(model,gate,micro_batch=8,prefix_tokens=4096,tail_tokens=128)
    actual=SoftReadoutObjective(model,gate,batched_prefix=True,micro_batch=8,prefix_tokens=4096,tail_tokens=128)
    with torch.no_grad():
        expected=torch.cat([serial.logits(torch.empty((1,0),device='cuda'),serial.prepare_group([e]))for e in examples])
        assert len(list(actual.groups(examples)))==1
        prepared=actual.prepare_group(examples)
        assert prepared.cache.max_sequence_length==14  # max visible prefix11 + readout1 + target3 -1
        logits=actual.logits(torch.empty((1,0),device='cuda'),prepared)
    torch.testing.assert_close(logits,expected,atol=.025,rtol=.025)
    assert not actual.trace_kv
    assert all(p.grad is None for p in model.parameters())


def test_eval_releases_previous_kv_before_allocating_next_batch(native_model,monkeypatch):
    import weakref
    from types import SimpleNamespace
    from src.introspect import lora_distillation as train
    previous=[]
    class Prepared:pass
    def prepare(group):
        assert not previous or previous[-1]()is None
        value=Prepared();previous.append(weakref.ref(value));return value
    obj=SimpleNamespace(device='cuda',groups=lambda examples:([e]for e in examples),
        prepare_group=prepare,logits=lambda *args:torch.ones((),device='cuda'))
    records=[{'trace_id':'t','token_index':i,'output_ids':(1,),'rationale_offset':0}for i in range(2)]
    monkeypatch.setattr(train,'rationale_losses',lambda obj,p,logits,r:(logits,logits*0))
    train.run_batch(obj,records,SimpleNamespace(tokens={'t':(1,2)}),[],False)
    assert all(r()is None for r in previous)
