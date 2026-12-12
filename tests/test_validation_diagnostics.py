from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from src.introspect.distillation import rationale_losses
from src.introspect.validation_diagnostics import token_diagnostics


@pytest.mark.skipif(not torch.cuda.is_available(), reason='fused KL CUDA reference')
def test_token_attribution_matches_actual_objective_with_padding_and_other_mass():
    torch.manual_seed(7)
    logits = torch.randn(2, 4, 8, device='cuda')
    records = []
    for output_ids, positions in [([1, 2, 7], [0, 1]), ([3, 4, 5, 7], [1, 2])]:
        records.append({'output_ids': output_ids, 'rationale_offset': 0,
            'soft_positions': torch.tensor(positions), 'soft_teacher_positions': torch.tensor([0, 1]),
            'top_ids': torch.tensor([[1, 2, 3], [4, 5, 6]]),
            'top_logprobs': torch.tensor([[.2, .3, .1], [.1, .4, .2]]).log(),
            'soft_top_mask': torch.tensor([[True, True, False], [False, True, True]])})
    prepared = SimpleNamespace(targets=torch.tensor([[1, 2, 7, 0], [3, 4, 5, 7]], device='cuda'),
        target_mask=torch.tensor([[True, True, True, False], [True, True, True, True]], device='cuda'))
    soft, ce = rationale_losses(SimpleNamespace(rationale_offset=0, device='cuda'), prepared, logits, records)
    details = token_diagnostics(logits, records)
    tokens = [token for row in details for token in row]
    assert len(tokens) == 7
    assert sum(t['kind'] == 'eos_ce' for t in tokens) == 2
    assert sum(t['kind'] == 'unaligned_ce' for t in tokens) == 1
    assert sum(t['loss'] for t in tokens if t['kind'] == 'kl') == pytest.approx(soft.item(), abs=1e-6)
    assert sum(t['loss'] for t in tokens if t['kind'] != 'kl') == pytest.approx(ce.item(), abs=1e-6)
    for row_index, (row, record) in enumerate(zip(details, records)):
        for token in row:
            position = token['position']
            expected = F.cross_entropy(logits[row_index, position][None],
                                       torch.tensor([token['token_id']], device='cuda'))
            assert token['target_nll'] == pytest.approx(expected.item(), abs=1e-6)
    assert details[0][0]['teacher_other_probability'] == pytest.approx(.5)
    assert details[0][-1]['teacher_target_probability'] is None
