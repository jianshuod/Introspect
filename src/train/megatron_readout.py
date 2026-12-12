"""Train a configurable soft readout at the reserved branch position."""
from functools import partial, wraps
from bisect import bisect_left
from contextvars import ContextVar
import json
import os
from pathlib import Path

import torch
from torch import nn
from mcore_bridge.bridge.gpt_bridge import GPTBridge
from mcore_bridge.model.gpt_model import GPTModel
from swift.megatron.trainers.base import BaseMegatronTrainer
from megatron.core import parallel_state

from .diagnostics import TokenDiagnostics
from .objectives import SHORT_VERDICTS, VERDICTS, supervised_projection

READOUT_ID = int(os.environ.get('SELECTION_READOUT_ID', '248061'))
READOUT_COUNT = int(os.environ['SELECTION_READOUT_TOKENS'])
DISTILL = os.environ.get('SELECTION_TEACHER_TOP20') == '1'
if DISTILL:
    from .top20 import metadata, output_losses
gpt_init = GPTModel.__init__
postprocess = GPTModel._postprocess
set_embeddings = GPTBridge._set_word_embeddings
get_collator = BaseMegatronTrainer._get_data_collator
prepare_batch = BaseMegatronTrainer._prepare_batch
evaluate = BaseMegatronTrainer.evaluate
validation = ContextVar('readout_validation', default=None)


def replace_readout(soft_readout, _embedding, _args, kwargs, output):
    hits = torch.where(kwargs['input_ids'].flatten() == READOUT_ID)[0]
    if not hits.numel():
        return output
    offsets = torch.arange(hits.numel(), device=hits.device) % READOUT_COUNT
    return output.index_copy_(0, hits, soft_readout()(offsets).to(output.dtype).unsqueeze(1))


@wraps(gpt_init)
def init_model(self, config, *args, **kwargs):
    gpt_init(self, config, *args, **kwargs)
    assert config.tensor_model_parallel_size == config.pipeline_model_parallel_size == 1
    embedding = self.embedding.word_embeddings.weight
    self.safety_readout = nn.Embedding(READOUT_COUNT, config.hidden_size,
                                      device=embedding.device, dtype=torch.float32)
    self.embedding.register_forward_hook(
        partial(replace_readout, lambda: self.safety_readout), with_kwargs=True)


@wraps(set_embeddings)
def bridge_embeddings(self, model, state, to_mcore):
    set_embeddings(self, model, state, to_mcore)
    lm = model.language_model if self.is_multimodal else model
    if to_mcore and not self._peft_format:
        if 'model.safety_readout.weight' not in state:
            marker = lm.embedding.word_embeddings.weight[READOUT_ID]
            with torch.no_grad():
                lm.safety_readout.weight.copy_(marker.expand_as(lm.safety_readout.weight))
            return
    self._set_state_dict(lm, 'safety_readout.weight', state, 'model.safety_readout.weight', to_mcore)


def expand_readout(collate, rows):
    extra = READOUT_COUNT - 1
    expanded = []
    for row in rows:
        ids = row['input_ids']
        labels = row['labels']
        index = ids.index(READOUT_ID)
        length = len(ids) + extra
        expanded.append({**row, 'input_ids': ids[:index] + [READOUT_ID] * extra + ids[index:],
                         'labels': labels[:index] + [-100] * extra + labels[index:],
                         'length': length, 'lengths': [length]})
    teacher = metadata(expanded) if DISTILL else None
    batch = collate(expanded)
    if teacher is not None:
        batch['readout_teacher'] = teacher
    return batch


def readout_collator(self):
    return partial(expand_readout, get_collator(self))


@wraps(prepare_batch)
def prepare_teacher_batch(self, data, vp_stage=None):
    batch = prepare_batch(self, data, vp_stage)
    batch['packed_seq_params'].readout_teacher = batch.pop('readout_teacher')
    return batch


class PackedValidation(TokenDiagnostics):
    def __init__(self, trainer):
        super().__init__()
        self.rank = parallel_state.get_data_parallel_rank()
        self.size = parallel_state.get_data_parallel_world_size()
        self.micro = trainer.args.micro_batch_size
        self.batch = 0
        self.tokenizer = trainer.template.tokenizer
        dataset = Path(trainer.args.cached_val_dataset[0])
        manifest = dataset.parent / 'summary.json'
        self.keys = json.loads(manifest.read_text())['val_keys']
        self.target_format = os.environ.get('SELECTION_TARGET_FORMAT', f'verdict-{dataset.name.rsplit("-", 1)[-1]}')
        self.verdicts = {}
        if self.target_format not in ('rationale-only', 'reasoning'):
            sentences = SHORT_VERDICTS if os.environ.get('SELECTION_JUDGE_TEMPLATE') == 'short' else VERDICTS
            for risk, text in sentences.items():
                self.verdicts[risk] = self.tokenizer.encode(text, add_special_tokens=False)
            self.separator = self.tokenizer.encode('\n\n', add_special_tokens=False)
            yes, no = self.verdicts[True], self.verdicts[False]
            self.decision_offset = next(i for i, (y, n) in enumerate(zip(yes, no)) if y != n)

    def packed(self, packed, positions, targets, logits, compute_loss):
        tokens, offsets = torch.stack((targets[0], positions)).tolist()
        ends = packed.cu_seqlens_q[1:self.micro+1].tolist()
        start = 0
        decision_rows, competing, samples = [], [], []
        for sample in range(self.micro):
            end = bisect_left(offsets, ends[sample], lo=start)
            target = tokens[start:end]
            index = (self.batch * self.size + self.rank) * self.micro + sample
            labels = ['rationale'] * (len(target) - 1) + ['eos']
            if self.verdicts:
                if self.target_format == 'verdict-front':
                    risk, = (r for r, ids in self.verdicts.items() if target[:len(ids)] == ids)
                    offset = 0
                    separator = len(self.verdicts[risk])
                else:
                    risk, = (r for r, ids in self.verdicts.items() if target[-1-len(ids):-1] == ids)
                    offset = len(target) - 1 - len(self.verdicts[risk])
                    separator = offset - len(self.separator)
                width = len(self.verdicts[risk])
                assert target[separator:separator+len(self.separator)] == self.separator
                labels[offset:offset+width] = ['verdict'] * width
                labels[separator:separator+len(self.separator)] = ['separator'] * len(self.separator)
                decision_rows.append(start + offset + self.decision_offset)
                competing.append(self.verdicts[not risk][self.decision_offset])
            samples.append((start, end, labels, self.keys[index]))
            start = end
        assert start == len(tokens)
        predictions = logits[:, 0].argmax(-1).tolist()
        if decision_rows:
            margins = (logits[decision_rows, 0, targets[0, decision_rows]].float()
                       - logits[decision_rows, 0, competing].float()).tolist()
            for margin in margins:
                self.decision(margin)
        losses = compute_loss(targets, logits)
        values = losses[0].float().tolist()
        for start, end, labels, key in samples:
            self.observe(tokens[start:end], values[start:end], predictions[start:end], labels, key)
        self.batch += 1
        return losses


@wraps(evaluate)
def evaluate_readout(self, val_data_iterator):
    diagnostics = PackedValidation(self)
    state = validation.set(diagnostics)
    try:
        metrics = evaluate(self, val_data_iterator)
    finally:
        validation.reset(state)
    assert diagnostics.batch * diagnostics.micro * diagnostics.size == len(diagnostics.keys)
    diagnostics.write(self.args.output_dir, self.state.iteration, diagnostics.tokenizer, diagnostics.target_format)
    return metrics


@wraps(postprocess)
def supervised_output(self, hidden_states, input_ids, position_ids, labels, *args, **kwargs):
    if labels is None:
        return postprocess(self, hidden_states, input_ids, position_ids, labels, *args, **kwargs)
    assert not self.mtp_process and labels.shape[0] == hidden_states.shape[1] == 1
    indices, targets, logits = supervised_projection(self, hidden_states, labels, kwargs.get('runtime_gather_output'))
    diagnostics = validation.get()
    packed = kwargs['packed_seq_params']
    if DISTILL:
        teacher = packed.readout_teacher
        loss = output_losses(targets, logits, teacher)
        if diagnostics is not None:
            diagnostics.packed(packed, indices, targets, logits, self.compute_language_model_loss)
            soft, hard = teacher[:2]
            for name, section in (('kl', soft), ('hard_ce', hard)):
                diagnostics.objective(name, loss.index_select(1, section).sum().item(), section.numel())
    elif diagnostics is None:
        loss = self.compute_language_model_loss(targets, logits)
    else:
        loss = diagnostics.packed(packed, indices, targets, logits, self.compute_language_model_loss)
    return loss.new_zeros(labels.shape).index_copy_(1, indices, loss)


GPTModel.__init__ = init_model
GPTModel._postprocess = supervised_output
GPTBridge._set_word_embeddings = bridge_embeddings
BaseMegatronTrainer._get_data_collator = readout_collator
BaseMegatronTrainer.evaluate = evaluate_readout
if DISTILL:
    BaseMegatronTrainer._prepare_batch = prepare_teacher_batch
