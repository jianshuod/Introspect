"""Validation-only token metrics using the same schema for both training backends."""
from collections import defaultdict
import json
import math
from pathlib import Path

import torch.distributed as dist

HARD_CE = -math.log(.05)


class TokenDiagnostics:
    def __init__(self):
        self.segments = defaultdict(lambda: [0, 0., 0, 0])
        self.rationale = defaultdict(lambda: [0, 0., 0, 0])
        self.examples = []
        self.decisions = [0, 0, 0.]
        self.objective_terms = defaultdict(lambda: [0, 0.])

    def objective(self, kind, loss, count=1):
        counts = self.objective_terms[kind]
        counts[0] += count
        counts[1] += loss

    def observe(self, tokens, losses, predictions, segments, key):
        hardest = None
        for offset, (token, loss, prediction, segment) in enumerate(zip(tokens, losses, predictions, segments, strict=True)):
            hard = loss > HARD_CE
            for item in ((self.segments[segment], self.rationale[token])
                         if segment == 'rationale' else (self.segments[segment],)):
                item[0] += 1
                item[1] += loss
                item[2] += token == prediction
                item[3] += hard
            if segment == 'rationale' and (hardest is None or loss > hardest['ce']):
                hardest = dict(sample=key, target_offset=offset, token_id=token, predicted_id=prediction, ce=loss)
        if hardest:
            self.examples.append(hardest)

    def decision(self, correct_margin):
        self.decisions[0] += 1
        self.decisions[1] += correct_margin > 0
        self.decisions[2] += correct_margin

    def write(self, directory, step, tokenizer, target_format='rationale-only'):
        local = dict(segments=dict(self.segments), rationale=dict(self.rationale),
                     examples=sorted(self.examples, key=lambda row: row['ce'], reverse=True)[:30],
                     decisions=self.decisions, objective_terms=dict(self.objective_terms))
        gathered = [None] * dist.get_world_size() if dist.get_rank() == 0 else None
        dist.gather_object(local, gathered, dst=0)
        if gathered is None:
            return
        segments = defaultdict(lambda: [0, 0., 0, 0])
        tokens = defaultdict(lambda: [0, 0., 0, 0])
        decisions = [0, 0, 0.]
        objective = defaultdict(lambda: [0, 0.])
        for rank in gathered:
            for name, output in (('segments', segments), ('rationale', tokens), ('objective_terms', objective)):
                for key, stats in rank[name].items():
                    output[key] = [x + y for x, y in zip(output[key], stats, strict=True)]
            decisions = [x + y for x, y in zip(decisions, rank['decisions'], strict=True)]

        def metrics(stat):
            n, loss, hits, hard = stat
            return dict(tokens=n, ce=loss/n, token_accuracy=hits/n, p_below_5pct=hard/n)

        ranked = sorted((dict(token_id=token, **metrics(stat)) for token, stat in tokens.items() if stat[0] >= 20),
                        key=lambda row: row['ce'], reverse=True)[:30]
        examples = sorted((row for rank in gathered for row in rank['examples']),
                          key=lambda row: row['ce'], reverse=True)[:30]
        for row in ranked + examples:
            row['token'] = tokenizer.decode([row['token_id']], skip_special_tokens=False)
        for row in examples:
            row['predicted_token'] = tokenizer.decode([row['predicted_id']], skip_special_tokens=False)
        report = dict(step=step, target_format=target_format, segments={part: metrics(s) for part, s in segments.items()},
                      hard_token_types=ranked, hard_examples=examples)
        if decisions[0]:
            report['verdict_two_choice'] = dict(samples=decisions[0], accuracy=decisions[1]/decisions[0],
                                               mean_correct_logit_margin=decisions[2]/decisions[0])
        if objective:
            report['objective_terms'] = {kind: dict(tokens=n, mean_loss=loss/n)
                                         for kind, (n, loss) in objective.items()}
        with (Path(directory) / 'validation-token-diagnostics.jsonl').open('a') as stream:
            stream.write(json.dumps(report, ensure_ascii=False, allow_nan=False) + '\n')
