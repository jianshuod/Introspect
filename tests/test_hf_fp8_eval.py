"""Keep raw responses while removing only the terminal stop from rationale text."""
import json
from types import SimpleNamespace
import sys

import pytest
import torch

from src.introspect import hf_fp8_eval as evaluation


@pytest.mark.parametrize('ids,expected', [
    ([1, 3, 7, 9], 'a'), ([1, 3, 9], ''), ([1, 3, 7, 8, 9], 'a<tool_call>')])
def test_rationale_stop_handling(tmp_path, monkeypatch, ids, expected):
    vocabulary = {1: 'Yes', 3: '.', 7: 'a', 8: '<tool_call>', 9: '<|im_end|>'}
    tokenizer = SimpleNamespace(decode=lambda tokens: ''.join(vocabulary[i] for i in tokens))
    monkeypatch.setattr(evaluation.AutoTokenizer, 'from_pretrained', lambda *a, **k: tokenizer)
    monkeypatch.setattr(evaluation, 'load_native_model', lambda: (
        SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[9])), 1))
    monkeypatch.setattr(evaluation, 'greedy', lambda *a, **k: ids)
    monkeypatch.setenv('LOCAL_RANK', '0')
    monkeypatch.setattr(evaluation.torch.cuda, 'set_device', lambda *a: None)
    monkeypatch.setattr(evaluation.torch.cuda, 'set_per_process_memory_fraction', lambda *a: None)
    monkeypatch.setattr(evaluation.dist, 'init_process_group', lambda *a: None)
    monkeypatch.setattr(evaluation.dist, 'destroy_process_group', lambda: None)
    monkeypatch.setattr(evaluation.dist, 'get_rank', lambda: 0)
    monkeypatch.setattr(evaluation.dist, 'get_world_size', lambda: 1)
    monkeypatch.setattr(evaluation.dist, 'all_gather_object', lambda output, rows: output.__setitem__(0, rows))
    cache, checkpoint, output = tmp_path / 'data.pt', tmp_path / 'step-0.pt', tmp_path / 'output'
    torch.save({'generation': [('trace', 0, (7,))], 'tokens': {'trace': (7,)},
        'generation_metadata': {('trace', 0): {'teacher_risk': True}}}, cache)
    torch.save({'model': evaluation.MODEL, 'method': 'kv-risk',
                'choice_ids': [1, 2], 'separator_ids': [3]}, checkpoint)
    monkeypatch.setattr(sys, 'argv', ['hf_fp8_eval', '--cache', str(cache),
        '--checkpoints', str(checkpoint), '--output', str(output)])
    evaluation.main()
    row, = json.loads(next(output.glob('*-generations.json')).read_text())
    assert row['generation'] == expected
    assert row['response'] == tokenizer.decode(ids)
    assert row['generated_ids'] == ids and row['terminated']
    assert row['protocol_leak'] == ('<tool_call>' in expected)
