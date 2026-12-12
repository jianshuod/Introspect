"""Checkpoint publication and stopping semantics with a CPU toy objective."""
import io
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def test_interrupted_checkpoint_write_preserves_published_checkpoint(tmp_path, monkeypatch):
    from src.introspect.distillation import write_checkpoint
    path = tmp_path / 'best.pt'
    old = io.BytesIO(); torch.save({'step': 1}, old)
    new = io.BytesIO(); torch.save({'step': 2}, new)
    write_checkpoint(path, old.getbuffer())
    original = Path.write_bytes

    def interrupted(destination, payload):
        original(destination, payload[:16])
        raise OSError('interrupted write')

    with monkeypatch.context() as patch:
        patch.setattr(Path, 'write_bytes', interrupted)
        with pytest.raises(OSError, match='interrupted'):
            write_checkpoint(path, new.getbuffer())
    assert torch.load(path, weights_only=True)['step'] == 1
    write_checkpoint(path, new.getbuffer())
    assert torch.load(path, weights_only=True)['step'] == 2
    assert not path.with_suffix('.tmp').exists()


@pytest.mark.parametrize('saved_step,limit', [(1, 1), (2, 1)])
def test_resume_at_or_above_step_limit_does_not_update(tmp_path, monkeypatch, saved_step, limit):
    from src.introspect import lora_distillation as train

    class Data:
        training = list(range(768))
        shards = [{'split': 'validation', 'eligible_offsets': list(range(2048))}]
        tokens = {'trace': (1,) * 2048}
        config = {'rationale_only': True, 'stop_ids': [1]}

        def __init__(self, path): pass
        def training_order(self, seed, start): return list(range(768))
        def record(self, location):
            index = location[1] if isinstance(location, tuple) else location
            return {'trace_id': 'trace', 'token_index': index, 'output_ids': (1,), 'rationale_offset': 0}

    def model():
        value = torch.nn.Module()
        value.register_parameter('readout_token', torch.nn.Parameter(torch.tensor(1.)))
        return value

    class Objective:
        device = 'cpu'
        def __init__(self, model, gate, **kwargs): self.model, self.gate = model, gate
        def groups(self, examples): return [examples]
        def prepare_group(self, examples): return examples
        def logits(self, *args): return self.model.readout_token

    monkeypatch.setenv('LOCAL_RANK', '0')
    monkeypatch.setattr(train.torch.cuda, 'set_device', lambda rank: None)
    for name in ('init_process_group', 'destroy_process_group', 'broadcast', 'all_reduce'):
        monkeypatch.setattr(train.dist, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(train.dist, 'get_rank', lambda: 0)
    monkeypatch.setattr(train.dist, 'get_world_size', lambda: 1)
    monkeypatch.setattr(train.dist, 'gather_object', lambda value, output, **_: output.__setitem__(0, value))
    monkeypatch.setattr(train.torch.cuda, 'max_memory_allocated', lambda: 0)
    monkeypatch.setattr(train, 'initialize', lambda seed: None)
    monkeypatch.setattr(train, 'OfflineData', Data)
    monkeypatch.setattr(train, 'load_model', model)
    monkeypatch.setattr(train, 'attach_lora', lambda *a, **k: SimpleNamespace(enabled=False))
    monkeypatch.setattr(train, 'attach_readout', lambda *a: None)
    monkeypatch.setattr(train, 'SoftReadoutObjective', Objective)
    monkeypatch.setattr(train.AutoTokenizer, 'from_pretrained', lambda *a, **k:
                        SimpleNamespace(encode=lambda *a, **k: [1], decode=lambda *a, **k: 'eos'))
    monkeypatch.setattr(train, 'rationale_losses', lambda obj, prepared, logits, records:
                        (logits.square() * len(records), logits * 0))
    monkeypatch.setattr(train, 'token_diagnostics', lambda logits, records: [
        [dict(kind='eos_ce', loss=.7, target_nll=.7, token_id=1, student_top1_id=0)] for _ in records])

    def run(name, steps, checkpoint=None):
        output = tmp_path / name
        args = ['train', '--annotations', str(tmp_path), '--output', str(output),
                '--steps', str(steps), '--wandb-project', '']
        if checkpoint: args += ['--resume', str(checkpoint)]
        monkeypatch.setattr(sys, 'argv', args)
        train.main()
        return output / f'step-{saved_step}.pt'

    checkpoint = run('initial', saved_step)
    resumed = run('resumed', limit, checkpoint)
    a = torch.load(checkpoint, map_location='cpu', weights_only=True)
    b = torch.load(resumed, map_location='cpu', weights_only=True)
    assert a['step'] == b['step'] == saved_step
    assert a['cursor'] == b['cursor'] == saved_step * 256
    torch.testing.assert_close(a['adapter']['readout_token'], b['adapter']['readout_token'], atol=0, rtol=0)
    assert a['optimizer']['param_groups'] == b['optimizer']['param_groups']
    for key, state in a['optimizer']['state'].items():
        for field, value in state.items():
            torch.testing.assert_close(value, b['optimizer']['state'][key][field], atol=0, rtol=0)
