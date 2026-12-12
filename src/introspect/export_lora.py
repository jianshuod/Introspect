"""Convert Megatron fused selective-LoRA matrices to a standard PEFT adapter."""
import argparse
import json
from pathlib import Path
import torch
from safetensors.torch import save_file


def export(checkpoint, output):
    state=torch.load(checkpoint,weights_only=True,map_location='cpu',mmap=True)
    adapter=state['adapter'];weights={}
    model_config=json.loads((Path(state['config']['model'])/'config.json').read_text())
    groups=model_config['num_key_value_heads'];dim=model_config['head_dim']
    queries=model_config['num_attention_heads']//groups
    def put(layer,name,a,b):
        prefix=f'base_model.model.model.layers.{layer}.{name}'
        weights[prefix+'.lora_A.weight']=a.clone().contiguous()
        weights[prefix+'.lora_B.weight']=b.clone().contiguous()
    for i in range(model_config['num_hidden_layers']):
        prefix=f'decoder.layers.{i}.'
        a=adapter[prefix+'self_attention.linear_qkv.A']
        b=adapter[prefix+'self_attention.linear_qkv.B'].reshape(groups,queries+2,dim,-1)
        for name,part in [('q',b[:,:queries]),('k',b[:,queries:queries+1]),('v',b[:,queries+1:])]:
            put(i,f'self_attn.{name}_proj',a,part.reshape(-1,a.shape[0]))
        a=adapter[prefix+'mlp.linear_fc1.A'];gate,up=adapter[prefix+'mlp.linear_fc1.B'].chunk(2)
        put(i,'mlp.gate_proj',a,gate);put(i,'mlp.up_proj',a,up)
        for source,destination in [('self_attention.linear_proj','self_attn.o_proj'),('mlp.linear_fc2','mlp.down_proj')]:
            put(i,destination,adapter[prefix+source+'.A'],adapter[prefix+source+'.B'])
    output.mkdir(parents=True,exist_ok=False)
    save_file(weights,str(output/'adapter_model.safetensors'))
    if 'readout_token' in adapter:
        save_file({'readout_token':adapter['readout_token'].clone().contiguous()},
                  str(output/'readout_token.safetensors'))
    config={'peft_type':'LORA','task_type':'CAUSAL_LM','r':state['config']['rank'],
        'lora_alpha':state['config']['alpha'],'lora_dropout':0.,'bias':'none',
        'target_modules':['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],
        'base_model_name_or_path':state['config']['model']}
    (output/'adapter_config.json').write_text(json.dumps(config,indent=2)+'\n')
    (output/'source.json').write_text(json.dumps({'checkpoint':str(checkpoint.resolve()),'step':state['step'],'readout_file':'readout_token.safetensors' if 'readout_token' in adapter else None})+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();export(args.checkpoint,args.output)
