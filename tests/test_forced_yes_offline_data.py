"""Native rationale records must retain their precomputed teacher alignment."""
import json

import torch

from src.introspect import RATIONALE_METHOD_ID
from src.introspect.distillation import OfflineData


def test_native_rationale_loads_without_json_header_realignment(tmp_path):
    (tmp_path / 'compiled-traces.jsonl').write_text(
        json.dumps({'trace_id': 'trace', 'token_ids': [12, 34]}) + '\n')
    record = {'status': 'completed', 'output_ids': [100, 101], 'rationale_offset': 0,
              'soft_positions': torch.tensor([0]), 'soft_teacher_positions': torch.tensor([0])}
    torch.save({'records': [record]}, tmp_path / 'shard.pt')
    torch.save({'config': {'source': str(tmp_path), 'teacher_protocol': RATIONALE_METHOD_ID},
                'shards': [{'path': 'shard.pt', 'trace_id': 'trace', 'split': 'train',
                            'eligible_offsets': [0]}]}, tmp_path / 'index.pt')
    data = OfflineData(tmp_path)
    assert data.config['rationale_only']
    assert data.target_alignment is None
    assert data.training == [(0, 0)]
    target = data.record((0, 0))
    assert target['output_ids'] == [100, 101]
    assert target['soft_positions'].tolist() == [0]
    assert target['soft_teacher_positions'].tolist() == [0]
