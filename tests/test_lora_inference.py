def test_inference_test_groups_exclude_training_and_model_selection():
    from src.introspect.lora_inference import test_locations
    groups={'train':('task','a'),'val':('task','b'),'sibling':('task','b'),'train_sibling':('task','a'),'unseen':('task','c')}
    shards=[{'trace_id':t,'split':'train'if t=='train'else'validation','eligible_offsets':[0,1]}for t in groups]
    selected,pool=test_locations(shards,groups,[('val',123)],2,42)
    assert pool==2 and set(selected)=={(4,0),(4,1)}
    assert selected==test_locations(shards,groups,[('val',123)],2,42)[0]
