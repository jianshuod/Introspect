"""Packed top-20 + other KL for rationale with hard CE on the remaining labels."""
import torch

from src.introspect.fused_kl import sparse_kl


def metadata(rows):
    soft, hard = [], []
    start = 0
    for row in rows:
        offset = row.pop('teacher_offset')
        length = len(row['teacher_mask']) // 20
        total = row.pop('teacher_target_count', offset + length + 1)
        boundary = start + offset + length
        soft.extend(range(start + offset, boundary))
        hard.extend(range(start, start + offset))
        hard.extend(range(boundary, start + total))
        start += total

    def column(name, dtype):
        data = bytearray().join(row.pop(name) for row in rows)
        if not data:
            return torch.empty((0, 20), dtype=dtype)
        return torch.frombuffer(data, dtype=dtype).view(-1, 20)

    return (torch.tensor(soft, dtype=torch.long), torch.tensor(hard, dtype=torch.long), column('teacher_ids', torch.int32),
            column('teacher_logps', torch.float32), column('teacher_mask', torch.bool))


def output_losses(labels, logits, teacher):
    soft, hard, ids, logps, mask = teacher
    # KL against a point mass is CE. One kernel gives both terms a single dense
    # gradient for the LM head, even when most targets use teacher distributions.
    width = ids.shape[1]
    hard_ids = labels[0].index_select(0, hard).to(ids.dtype)[:, None].expand(-1, width)
    hard_mask = torch.arange(width, device=mask.device)[None, :] == 0
    rows = torch.cat((soft, hard))
    losses = sparse_kl(logits, torch.cat((ids, hard_ids)),
                       torch.cat((logps, logps.new_zeros(hard_ids.shape))),
                       torch.cat((mask, hard_mask.expand_as(hard_ids))), rows)
    return losses.new_empty(labels.shape).index_copy_(1, rows, losses.unsqueeze(0))
