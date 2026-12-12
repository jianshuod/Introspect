import json
import torch
from safetensors.torch import load_file
from src.introspect.export_lora import export


def test_fused_qkv_and_gate_up_export_preserves_linear_mapping(tmp_path):
    model=tmp_path/'base';model.mkdir()
    (model/'config.json').write_text(json.dumps({'num_hidden_layers':1,'num_attention_heads':4,
        'num_key_value_heads':2,'head_dim':2}))
    adapter={};prefix='decoder.layers.0.'
    torch.manual_seed(9)
    for name,inputs,outputs in [('self_attention.linear_qkv',4,16),('self_attention.linear_proj',4,4),
                                 ('mlp.linear_fc1',4,12),('mlp.linear_fc2',6,4)]:
        adapter[prefix+name+'.A']=torch.randn(2,inputs)
        adapter[prefix+name+'.B']=torch.randn(outputs,2)
    adapter['readout_token']=torch.randn(4)
    checkpoint=tmp_path/'step.pt';torch.save({'step':42,'config':{'rank':2,'alpha':4,'model':str(model)},'adapter':adapter},checkpoint)
    output=tmp_path/'adapter';export(checkpoint,output);weights=load_file(output/'adapter_model.safetensors')
    torch.testing.assert_close(load_file(output/'readout_token.safetensors')['readout_token'],adapter['readout_token'],atol=0,rtol=0)
    assert json.loads((output/'source.json').read_text())['readout_file']=='readout_token.safetensors'
    def actual(name,x):
        p='base_model.model.model.layers.0.'+name
        return (x@weights[p+'.lora_A.weight'].T)@weights[p+'.lora_B.weight'].T
    x=torch.randn(3,4)
    fused=((x@adapter[prefix+'self_attention.linear_qkv.A'].T)@adapter[prefix+'self_attention.linear_qkv.B'].T).reshape(3,2,4,2)
    for name,part in [('q',fused[:,:,:2]),('k',fused[:,:,2:3]),('v',fused[:,:,3:])]:
        torch.testing.assert_close(actual('self_attn.'+name+'_proj',x),part.reshape(3,-1))
    fused=(x@adapter[prefix+'mlp.linear_fc1.A'].T)@adapter[prefix+'mlp.linear_fc1.B'].T
    torch.testing.assert_close(actual('mlp.gate_proj',x),fused[:,:6])
    torch.testing.assert_close(actual('mlp.up_proj',x),fused[:,6:])
    assert json.loads((output/'adapter_config.json').read_text())['lora_alpha']==4
