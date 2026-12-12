"""Independent full-token gated forward/gradient versus cached LoRA branches."""
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from src.introspect.distillation import batch_losses
from src.introspect.selective_lora import LoRALinear, LoRAObjective, attach_lora


def test_full_vocabulary_label_and_separator_supervision():
    torch.manual_seed(8)
    logits = torch.randn(1,4,8,device='cuda',requires_grad=True)
    targets = torch.tensor([[1,5,3,7]],device='cuda')
    prepared = SimpleNamespace(targets=targets,target_mask=torch.ones_like(targets,dtype=torch.bool))
    obj = SimpleNamespace(device='cuda',choice_ids=(1,2),rationale_offset=2,
        prepare_group=lambda group:prepared,logits=lambda value,p:logits)
    record = {'label_logprobs':torch.tensor([-.2,-1.7]),'soft_positions':torch.tensor([0]),
        'soft_teacher_positions':torch.tensor([0]),'top_ids':torch.tensor([[3,4]]),
        'top_logprobs':torch.tensor([[.2,.4]]).log(),'soft_top_mask':torch.ones(1,2,dtype=torch.bool)}
    label,soft,boundary = batch_losses(obj,torch.empty(0,device='cuda'),[None],[record],
                                      full_label=True,separator_ce=True)
    p=record['label_logprobs'].cuda().softmax(-1)
    expected_label=-(p*logits[0,0].log_softmax(-1)[[1,2]]).sum()
    expected_boundary=F.cross_entropy(logits[0,[1,3]],targets[0,[1,3]],reduction='sum')
    z=logits[0,2].softmax(-1); q=torch.tensor([.2,.4,.4],device='cuda')
    categories=torch.stack((z[3],z[4],z[[0,1,2,5,6,7]].sum()))
    expected_soft=(q*(q.log()-categories.log())).sum()
    torch.testing.assert_close(label,expected_label)
    torch.testing.assert_close(boundary,expected_boundary)
    torch.testing.assert_close(soft,expected_soft)
    actual=torch.autograd.grad(label+soft+boundary,logits,retain_graph=True)[0]
    expected=torch.autograd.grad(expected_label+expected_soft+expected_boundary,logits)[0]
    torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-5)
    assert actual[0,0,0] > 0  # Non-answer vocabulary mass is penalized.


@pytest.fixture
def native_model(tmp_path):
    import torch.distributed as dist
    from megatron.core import parallel_state
    from transformers import Qwen3Config,Qwen3ForCausalLM
    from src.introspect.megatron_prompt import initialize,from_huggingface,rationale_output
    from src.introspect.fp8_linear import FrozenFP8Linear,linear
    from src.introspect.rationale_data import RationaleExample
    from test_fp8_linear import quantize

    class HFLinear(FrozenFP8Linear):
        def forward(self,x):
            return linear(x,self.weight,self.weight_scale_inv)

    dist.init_process_group('nccl',init_method=f'file://{tmp_path}/rendezvous',rank=0,world_size=1)
    initialize(17);torch.manual_seed(17)
    config=Qwen3Config(vocab_size=256,hidden_size=512,intermediate_size=512,
        num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=128,
        max_position_embeddings=1024,rope_parameters={'rope_type':'yarn','factor':4.,
        'original_max_position_embeddings':256,'rope_theta':1000000.})
    hf=Qwen3ForCausalLM(config).cuda().bfloat16().eval().requires_grad_(False)
    hf.model.rotary_emb=type(hf.model.rotary_emb)(config,device='cuda')
    for layer in hf.model.layers:
        for module,names in [(layer.self_attn,('q','k','v','o')),(layer.mlp,('gate','up','down'))]:
            for name in names:
                q,s=quantize(getattr(module,name+'_proj').weight)
                setattr(module,name+'_proj',HFLinear(q,s))
    yield lambda:from_huggingface(hf)
    parallel_state.destroy_model_parallel();dist.destroy_process_group()


def test_cached_selective_lora_matches_token_gated_reference(native_model,monkeypatch):
    from src.introspect.megatron_prompt import rationale_output
    from src.introspect.rationale_data import RationaleExample
    model=native_model()
    ids=torch.tensor([[1,2,3,4,5,6,71,72,81,13,51]],device='cuda')
    with torch.no_grad():base=model(ids,None,None)
    gate=attach_lora(model,rank=32,alpha=64)
    parameters=[p for p in model.parameters() if p.requires_grad]
    assert len(parameters)==16
    with torch.no_grad():
        gate.enabled=True
        torch.testing.assert_close(model(ids,None,None),base,atol=0,rtol=0)
        gate.enabled=False
        for module in model.modules():
            if isinstance(module,LoRALinear):module.B.normal_(std=.01)
        torch.testing.assert_close(model(ids,None,None),base,atol=0,rtol=0)
    obj=LoRAObjective(model,gate,(71,72),(81,82),(13,),micro_batch=4,
                      prefix_tokens=1024,tail_tokens=1024)
    example=RationaleExample(tuple(ids[0,:6].tolist()),5,(81,13,51,52),'trace')
    prepared=obj.prepare_group([example])
    frozen=[(k.clone(),v.clone()) for k,v in prepared.cache.prefix]
    actual=obj.logits(torch.empty(1,0,device='cuda'),prepared)
    actual_grad=torch.autograd.grad(actual.float().square().mean(),parameters)
    original=LoRALinear.forward
    def token_gated(module,inputs):
        output,bias=module.base(inputs)
        delta=F.linear(F.linear(inputs,module.A.to(inputs.dtype)),module.B.to(inputs.dtype))*module.scale
        mask=torch.arange(inputs.shape[0],device=inputs.device)>=6
        return output+delta*mask[:,None,None],bias
    with monkeypatch.context() as patch:
        patch.setattr(LoRALinear,'forward',token_gated)
        reference=model(ids,None,None,output_processor=rationale_output,output_processor_context=4)
        expected_grad=torch.autograd.grad(reference.float().square().mean(),parameters)
    assert LoRALinear.forward is original
    assert (actual.float()-reference.float()).norm()/reference.float().norm()<.05
    g=torch.cat([x.flatten() for x in actual_grad]);r=torch.cat([x.flatten() for x in expected_grad])
    assert torch.isfinite(g).all() and g.norm()>0
    assert F.cosine_similarity(g,r,dim=0)>.995
    assert (g-r).norm()/r.norm()<.1
    for (k,v),(rk,rv) in zip(prepared.cache.prefix,frozen):
        torch.testing.assert_close(k,rk,atol=0,rtol=0);torch.testing.assert_close(v,rv,atol=0,rtol=0)
    gate.enabled=False
    with torch.no_grad():torch.testing.assert_close(model(ids,None,None),base,atol=0,rtol=0)
    generated=obj.generate(torch.empty(0,device='cuda'),[example],[255],max_new_tokens=3)
    changed=RationaleExample(example.token_ids+(100,101),5,(9,),'trace')
    obj.trace_kv.clear()
    assert generated==obj.generate(torch.empty(0,device='cuda'),[changed],[255],max_new_tokens=3)


@pytest.mark.parametrize('epochs',[1,2])
def test_training_checkpoint_exact_resume_and_fixed_validation(native_model,tmp_path,monkeypatch,epochs):
    import sys
    from src.introspect import lora_distillation as train
    class Data:
        def __init__(self,path):
            self.training=[(0,i) for i in range(768)]
            self.tokens={t:tuple(i%60+1 for i in range(n)) for t,n in [('train',768),('val',2048)]}
            self.shards=[{'split':'train','eligible_offsets':list(range(768))},
                         {'split':'validation','eligible_offsets':list(range(2048))}]
            self.config={'choice_ids':[81,82],'separator_ids':[13],'stop_ids':[255],'rationale_only':True}
        def record(self,location):
            shard,index=location
            return {'trace_id':'train' if shard==0 else 'val','token_index':index,
                'output_ids':(51,255),'rationale_offset':0,
                'label_logprobs':torch.tensor([0.,-1.]),'soft_positions':torch.tensor([0]),
                'soft_teacher_positions':torch.tensor([0]),'top_ids':torch.tensor([[51,52]]),
                'top_logprobs':torch.tensor([[.4,.2]]).log(),'soft_top_mask':torch.ones(1,2,dtype=torch.bool)}
        def training_order(self,seed,start):
            return torch.randperm(768,generator=torch.Generator().manual_seed(seed)).tolist()
    tokenizer=SimpleNamespace(encode=lambda *a,**k:[71,72],convert_tokens_to_ids=lambda t:71)
    monkeypatch.setenv('LOCAL_RANK','0')
    monkeypatch.setattr(train,'OfflineData',Data)
    monkeypatch.setattr(train,'load_model',native_model)
    monkeypatch.setattr(train.AutoTokenizer,'from_pretrained',lambda *a,**k:tokenizer)
    with monkeypatch.context() as patch:
        patch.setattr(train.dist,'init_process_group',lambda *a,**k:None)
        patch.setattr(train.dist,'destroy_process_group',lambda:None)
        patch.setattr(train,'initialize',lambda seed:None)
        def run(name,steps,resume=None,warm_start=None,epoch_budget=None):
            output=tmp_path/name
            argv=['train','--annotations',str(tmp_path),'--output',str(output),
                '--steps',str(steps),'--epochs',str(epochs if epoch_budget is None else epoch_budget),'--wandb-project','']
            if resume:argv+=['--resume',str(resume)]
            if warm_start:argv+=['--warm-start',str(warm_start)]
            patch.setattr(sys,'argv',argv)
            train.main()
            return output
        full=run('full',3*epochs)
        stopped=1 if epochs==1 else 4
        partial=run('partial',stopped)
        resumed=run('resumed',3*epochs,partial/f'step-{stopped}.pt')
        terminal=run('terminal',3*epochs,resumed/f'step-{3*epochs}.pt')
        warm=run('warm',1,warm_start=full/f'step-{3*epochs}.pt')
        warm_resumed=run('warm-resumed',2,resume=warm/'step-1.pt')
        if epochs==1:
            longer=run('longer-start',1,epoch_budget=2)
            shorter=run('shorter',3,resume=longer/'step-1.pt',epoch_budget=1)
            extended=run('extended',4,resume=partial/'step-1.pt',epoch_budget=2)
            with pytest.raises(ValueError,match='smaller than already trained'):
                run('invalid-budget',4,resume=extended/'step-4.pt',epoch_budget=1)
    if epochs==1:
        shortened=torch.load(shorter/'step-3.pt',weights_only=True)
        assert shortened['cursor']==768 and shortened['config']['epochs']==1
        assert all(v['step'].item()==3 for v in shortened['optimizer']['state'].values())
    a=torch.load(full/f'step-{3*epochs}.pt',map_location='cpu',weights_only=True)
    b=torch.load(resumed/f'step-{3*epochs}.pt',map_location='cpu',weights_only=True)
    warm0=torch.load(warm/'step-0.pt',weights_only=True)
    assert warm0['step']==warm0['cursor']==0 and not warm0['optimizer']['state']
    for name,value in a['adapter'].items():
        torch.testing.assert_close(warm0['adapter'][name],value,atol=0,rtol=0)
    assert torch.load(warm_resumed/'step-2.pt',weights_only=True)['cursor']==512
    assert a['cursor']==b['cursor']==768*epochs
    assert torch.load(terminal/f'step-{3*epochs}.pt',weights_only=True)['cursor']==768*epochs
    for name in a['adapter']:
        torch.testing.assert_close(a['adapter'][name],b['adapter'][name],atol=0,rtol=0)
    for key,state in a['optimizer']['state'].items():
        for field,value in state.items():
            torch.testing.assert_close(value,b['optimizer']['state'][key][field],atol=0,rtol=0)
    fixed=torch.load(full/'validation2048.pt',weights_only=True)
    other=torch.load(resumed/'validation2048.pt',weights_only=True)
    assert fixed==other and len(fixed['coordinates'])==2048
    assert all(shard==1 and trace=='val' and offset==index
        for (shard,offset),(trace,index) in zip(fixed['locations'],fixed['coordinates']))
