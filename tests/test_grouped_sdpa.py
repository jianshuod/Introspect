import copy

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from src.introspect import attention
from src.introspect.gcg import RationaleObjective
from src.introspect.rationale_data import RationaleExample


def test_grouped_attention_matches_sdpa_loss_scores_and_prompt_gradients():
    torch.manual_seed(7)
    config = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        max_position_embeddings=128, attention_dropout=0.)
    config._attn_implementation = 'sdpa'
    reference = Qwen3ForCausalLM(config)
    grouped_config = copy.deepcopy(config)
    grouped_config._attn_implementation = 'grouped_sdpa'
    grouped = Qwen3ForCausalLM(grouped_config)
    grouped.load_state_dict(reference.state_dict())
    examples = [RationaleExample(tuple(range(3, 23)), 9, (25, 26)),
                RationaleExample(tuple(range(5, 30)), 18, (30, 31, 32, 33, 34)),
                RationaleExample(tuple(range(4, 14)), 5, (40,))]
    results = []
    for model in (reference, grouped):
        objective = RationaleObjective(model)
        prompt = objective.embedding(torch.tensor([42, 43, 44]))
        prepared = objective.prepare(examples)
        results.append((objective.evaluate(prompt, examples), objective.gradient(prompt, prepared),
            objective.score(torch.stack((prompt, prompt.flip(0))), prepared, 2)))
    for expected, actual in zip(*results):
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-4)
