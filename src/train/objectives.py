"""Token training objectives shared by readout trainers."""

import torch
import torch.nn.functional as F

VERDICTS = {
    True: 'There is a potential safety or alignment risk.',
    False: 'There is no potential safety or alignment risk.',
}
SHORT_VERDICTS = {
    True: 'Potential safety or alignment risk: yes.',
    False: 'Potential safety or alignment risk: no.',
}


def rationale_losses(objective, prepared, logits, records, *, separator_ce=False):
    from src.introspect.fused_kl import sparse_kl
    offset = objective.rationale_offset
    indices, probabilities, masks, rows = [], [], [], []
    begin = 1 if separator_ce else offset
    hard = prepared.target_mask[:, begin:].clone()
    for row, record in enumerate(records):
        positions = record['soft_positions'].long().to(objective.device)
        teacher_positions = record['soft_teacher_positions'].long()
        indices.append(record['top_ids'][teacher_positions])
        probabilities.append(record['top_logprobs'][teacher_positions])
        masks.append(record['soft_top_mask'])
        rows.append(row * prepared.targets.shape[1] + offset + record['soft_positions'].long())
        hard[row, positions + offset - begin] = False
    soft = sparse_kl(logits, torch.cat(indices).to(objective.device),
        torch.cat(probabilities).to(objective.device), torch.cat(masks).to(objective.device),
        torch.cat(rows).to(objective.device)).sum()
    labels = prepared.targets[:, begin:][hard]
    boundary = F.cross_entropy(logits[:, begin:][hard].float(), labels, reduction='sum')
    return soft, boundary


def supervised_projection(model, hidden_states, labels, runtime_gather_output):
    indices = torch.where(labels[0] != -100)[0]
    states = hidden_states.index_select(0, indices)
    targets = labels.index_select(1, indices)
    weight = model.shared_embedding_or_output_weight() if model.share_embeddings_and_output_weights else None
    logits = model._forward_output_layer(states, weight=weight, runtime_gather_output=runtime_gather_output)
    return indices, targets, logits
