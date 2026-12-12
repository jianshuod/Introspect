import os
from types import SimpleNamespace
import pytest
import torch
import torch.distributed as dist


@pytest.fixture(scope='module')
def six_rank_group():
    dist.init_process_group('gloo')
    yield dist.get_rank(),dist.get_world_size()
    dist.destroy_process_group()


@pytest.mark.skipif(int(os.environ.get('WORLD_SIZE','1'))!=6,reason='six CPU ranks')
@pytest.mark.parametrize('positions',[256,1])
def test_six_rank_global_batch_normalizes_loss_and_gradient(monkeypatch,positions,six_rank_group):
    from src.introspect import lora_distillation as train
    rank,world=six_rank_group
    n=len(range(rank,positions,world));value=torch.nn.Parameter(torch.tensor(2.))
    records=[{'trace_id':'t','token_index':i,'output_ids':(1,),'rationale_offset':0}for i in range(n)]
    obj=SimpleNamespace(device='cpu',groups=lambda examples:[examples] if examples else [],prepare_group=lambda group:None,logits=lambda *a:None)
    data=SimpleNamespace(tokens={'t':tuple(range(n))})
    monkeypatch.setattr(train,'rationale_losses',lambda obj,p,z,r:(value.square()*(rank+10)*len(r),value*0))
    result=train.run_batch(obj,records,data,[value],True)
    expected=4*sum(len(range(r,positions,world))*(r+10)for r in range(world))/positions
    assert result['positions']==positions
    torch.testing.assert_close(value.grad,torch.tensor(expected))
    assert result['loss']==pytest.approx(expected)
    before=value.grad.clone();train.run_batch(obj,records,data,[value],False)
    torch.testing.assert_close(value.grad,before)
