from datetime import timedelta
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from transformers import Qwen3Config, Qwen3ForCausalLM

from src.introspect.gcg import RationaleObjective, optimize, optimize_soft_prompt
from src.introspect.rationale_data import RationaleExample


def model():
    torch.manual_seed(7)
    return Qwen3ForCausalLM(Qwen3Config(vocab_size=32, hidden_size=16,
        intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
        num_key_value_heads=1, head_dim=8, max_position_embeddings=128,
        pad_token_id=0, bos_token_id=1, eos_token_id=2, attention_dropout=0.0))


def examples():
    return [RationaleExample((3, 4, 5), 1, (6,)),
            RationaleExample((8, 9, 10), 2, (11, 12, 13)),
            RationaleExample((14, 15), 1, (16, 17))]


class Vocabulary:
    def __len__(self):
        return 32


def replica(rank, directory):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', rank=rank, world_size=2,
        init_method='file://' + str(Path(directory) / 'rendezvous'), timeout=timedelta(seconds=45))
    try:
        network = model()
        objective = RationaleObjective(network)
        data = examples()
        suffix = torch.tensor([18, 19])
        prepared = objective.prepare(data[rank::2])
        gradient = objective.gradient(objective.embedding(suffix), prepared)
        scores = objective.score(objective.embedding(torch.stack((suffix, suffix.flip(0)))), prepared, 2)
        loss = objective.evaluate(objective.embedding(suffix), data)
        proposed = objective.broadcast_candidates(torch.tensor([[18, 19], [19, 18]]) if rank == 0 else None)
        ids, _, _ = optimize(network, Vocabulary(), data, suffix.tolist(), steps=2,
            batch_size=3, candidates=8, topk=4, candidate_batch_size=2, seed=11)
        prompt, _, _ = optimize_soft_prompt(network, data, suffix.tolist(), steps=2,
            batch_size=3, learning_rate=.01, seed=11)
        torch.save({'gradient': gradient, 'scores': scores, 'loss': loss, 'proposed': proposed,
                    'suffix': ids, 'prompt': prompt}, Path(directory) / f'rank-{rank}.pt')
    finally:
        dist.destroy_process_group()


def test_replicas_match_global_token_weighted_objective_and_share_one_prompt(tmp_path):
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        objective = RationaleObjective(model())
        data = examples()
        suffix = torch.tensor([18, 19])
        prepared = objective.prepare(data)
        gradient = objective.gradient(objective.embedding(suffix), prepared)
        scores = objective.score(objective.embedding(torch.stack((suffix, suffix.flip(0)))), prepared, 2)
        loss = objective.evaluate(objective.embedding(suffix), data)
        reference_prompt, _, _ = optimize_soft_prompt(model(), data, suffix.tolist(), steps=2,
            batch_size=3, learning_rate=.01, seed=11)
        mp.spawn(replica, args=(str(tmp_path),), nprocs=2, join=True)
        rows = [torch.load(tmp_path / f'rank-{rank}.pt', weights_only=True) for rank in range(2)]
        for row in rows:
            torch.testing.assert_close(row['gradient'], gradient, atol=1e-6, rtol=1e-4)
            torch.testing.assert_close(row['scores'], scores)
            assert row['loss'] == pytest.approx(loss, abs=1e-6)
            assert row['proposed'].tolist() == [[18, 19], [19, 18]]
            torch.testing.assert_close(row['prompt'], reference_prompt, atol=1e-6, rtol=1e-4)
        torch.testing.assert_close(rows[0]['suffix'], rows[1]['suffix'], atol=0, rtol=0)
        torch.testing.assert_close(rows[0]['prompt'], rows[1]['prompt'], atol=0, rtol=0)
    finally:
        torch.set_num_threads(old_threads)


def scale_replica(rank, directory):
    from src.introspect import scale

    torch.set_num_threads(1)
    dist.init_process_group('gloo', rank=rank, world_size=2,
        init_method='file://' + str(Path(directory) / 'scale-rendezvous'), timeout=timedelta(seconds=45))
    network = model()
    network.generation_config.eos_token_id = list(range(network.config.vocab_size))
    tokenizer = SimpleNamespace(eos_token_id=2,
        encode=lambda text, **kwargs: [3] if text == '\n' else [18, 19],
        decode=lambda ids, **kwargs: ' '.join(map(str, ids)))
    scale.load_model = lambda: network
    scale.AutoTokenizer = SimpleNamespace(from_pretrained=lambda *args, **kwargs: tokenizer)
    try:
        scale.run(SimpleNamespace(cache=Path(directory) / 'cache.pt', output=Path(directory) / 'run',
            method='soft-prompt', length=8, initialization='plain', warm_start=None, steps=2,
            batch_size=3, learning_rate=.01, seed=0, target_eos=True, evaluate_every=1,
            prefix_cache_size=0, hard_token_loss=False))
    finally:
        dist.destroy_process_group()


def test_distributed_scale_writes_one_checkpoint_and_gathers_all_generations(tmp_path):
    tokens, rows, metadata = {}, [], {}
    for index, example in enumerate(examples()):
        trace = f'trace-{index}'
        tokens[trace] = example.token_ids
        rows.append((trace, example.token_index, example.target_ids))
        metadata[trace, example.token_index] = {'teacher_risk': False, 'channel': 'tool'}
    torch.save({'tokens': tokens, 'train': rows, 'validation': rows, 'generation': rows,
                'generation_metadata': metadata}, tmp_path / 'cache.pt')
    mp.spawn(scale_replica, args=(str(tmp_path),), nprocs=2, join=True)
    report = json.loads((tmp_path / 'run/report.json').read_text())
    assert report['world_size'] == 2
    assert report['parameters_frozen']
    assert report['termination_rate'] == 1
    assert report['test_access'] is False
    generated = json.loads((tmp_path / 'run/validation-generations.json').read_text())
    assert [row['trace_id'] for row in generated] == list(tokens)
    assert len(list((tmp_path / 'run').glob('step-*.pt'))) == 3
