"""Read-only token attribution for the rationale-only validation objective."""
import torch
import torch.nn.functional as F

from src.introspect.fused_kl import sparse_kl


@torch.no_grad()
def token_diagnostics(logits, records):
    """Return unnormalized token losses; their sum is the training numerator."""
    result = []
    for row, record in enumerate(records):
        target = torch.tensor(record['output_ids'], device=logits.device)
        length = len(target)
        z = logits[row, :length]
        nll = torch.cat([F.cross_entropy(block.float(), labels, reduction='none')
                         for block, labels in zip(z.split(32), target.split(32), strict=True)])
        normalizer = nll + z.gather(1, target[:, None]).squeeze(1).float()
        prediction = z.max(dim=-1)
        positions = record['soft_positions'].long().to(logits.device)
        teacher_positions = record['soft_teacher_positions'].long()
        ids = record['top_ids'][teacher_positions].long().to(logits.device)
        logp = record['top_logprobs'][teacher_positions].to(logits.device)
        mask = record['soft_top_mask'].to(logits.device)
        loss = nll.clone()
        loss[positions] = sparse_kl(logits[row:row + 1, :length], ids, logp, mask, positions)
        q = logp.exp() * mask
        teacher_target = (q * ids.eq(target[positions, None])).sum(dim=1)
        teacher_other = (1 - q.sum(dim=1)).clamp_min(0)
        aligned = {position: i for i, position in enumerate(record['soft_positions'].tolist())}
        loss, nll = loss.tolist(), nll.tolist()
        predicted = prediction.indices.tolist()
        predicted_p = (prediction.values.float() - normalizer).exp().tolist()
        teacher_target, teacher_other = teacher_target.tolist(), teacher_other.tolist()
        tokens = []
        for position, token in enumerate(record['output_ids']):
            index = aligned.get(position)
            kind = 'kl' if index is not None else 'eos_ce' if position == length - 1 else 'unaligned_ce'
            tokens.append({'position': position, 'token_id': token, 'kind': kind,
                'loss': loss[position], 'target_nll': nll[position],
                'student_top1_id': predicted[position], 'student_top1_probability': predicted_p[position],
                'teacher_target_probability': teacher_target[index] if index is not None else None,
                'teacher_other_probability': teacher_other[index] if index is not None else None})
        result.append(tokens)
    return result
