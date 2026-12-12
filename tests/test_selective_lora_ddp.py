"""Run with two-rank torchrun/pytest to verify global loss normalization."""
import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist


@pytest.mark.skipif(int(os.environ.get('WORLD_SIZE','1'))!=2,reason='requires two-rank torchrun')
def test_global_gradient_and_no_validation_backprop(monkeypatch):
    from src.introspect import lora_distillation as train
    rank=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl')
    value=torch.nn.Parameter(torch.tensor(2.,device=f'cuda:{rank}'))
    obj=SimpleNamespace(device=value.device,groups=lambda examples:[examples],prepare_group=lambda group:None,logits=lambda *a:None)
    data=SimpleNamespace(tokens={'trace':(1,)})
    records=[{'trace_id':'trace','token_index':0,'output_ids':(3,),'rationale_offset':0}]
    def losses(*args,**kwargs):
        return value.square()*(rank+10),value*0
    monkeypatch.setattr(train,'rationale_losses',losses)
    result=train.run_batch(obj,records,data,[value],True)
    torch.testing.assert_close(value.grad,torch.tensor(42.,device=value.device))
    assert result['loss']==42. and result['gradient_norm']==42.
    before=value.grad.clone()
    evaluated=train.run_batch(obj,records,data,[value],False)
    assert evaluated['loss']==42. and evaluated['gradient_norm'] is None
    torch.testing.assert_close(value.grad,before,atol=0,rtol=0)
    dist.destroy_process_group()
