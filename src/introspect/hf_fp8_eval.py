"""Native FP8 replay using local SGLang kernels and Qwen3 activation hooks."""

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from src.introspect.kv_suffix import unpack_kv_suffix, inject_qwen3_kv
from src.introspect.output_protocol import has_tool_protocol


MODEL = '/mnt/kpfs_qyang/djs/models/Qwen3-8B-FP8'
OVERRIDES = Path(__file__).resolve().parents[2] / 'context-annotation/qwen3-8b-fp8-runtime.json'


@torch.no_grad()
def greedy(model, prefix, state, stop_ids, max_new_tokens=192):
    embedding = model.get_input_embeddings()
    device, dtype = embedding.weight.device, embedding.weight.dtype
    value = state['value'].to(device=device, dtype=dtype)
    original = embedding(torch.tensor(prefix, device=device))
    if state['method'] in ('kv-suffix', 'kv-risk'):
        c, slots = model.config, state['kv_slots']
        shape = (c.num_hidden_layers, 2, slots, c.num_key_value_heads, c.head_dim)
        if state['method'] == 'kv-risk':
            kv = value.reshape(shape)
            query = embedding(torch.tensor(state['question_ids'], device=device))
        else:
            kv, query = unpack_kv_suffix(value, shape, c.hidden_size)
        inputs = torch.cat((original, torch.zeros(slots, c.hidden_size, device=device, dtype=dtype), query))
        injection = inject_qwen3_kv(model, kv, len(prefix))
    elif state['method'] == 'soft-prompt':
        inputs = torch.cat((original, value))
        injection = nullcontext()
    else:
        raise ValueError('FP8 readout replay requires a soft prompt or KV-suffix')
    with injection:
        output = model(inputs_embeds=inputs[None], use_cache=True, logits_to_keep=1)
    generated = []
    if state['method'] == 'kv-risk':
        choices = torch.tensor(state['choice_ids'], device=device)
        label = int(choices[output.logits[0, -1, choices].argmax()])
        generated = [label, *state['separator_ids']]
        output = model(input_ids=torch.tensor([generated], device=device),
                       past_key_values=output.past_key_values, use_cache=True, logits_to_keep=1)
    for _ in range(max_new_tokens):
        token = int(output.logits[0, -1].argmax())
        generated.append(token)
        if token in stop_ids or len(generated) == max_new_tokens:
            break
        output = model(input_ids=torch.tensor([[token]], device=device),
                       past_key_values=output.past_key_values, use_cache=True, logits_to_keep=1)
    return generated


def load_native_model():
    from transformers.integrations.finegrained_fp8 import FP8Linear
    from sglang.srt.layers.quantization.fp8_utils import triton_w8a8_block_fp8_linear

    def native_linear(layer, inputs):
        return triton_w8a8_block_fp8_linear(inputs, layer.weight, layer.block_size,
                                           layer.weight_scale_inv, bias=layer.bias)

    # The local checkpoint is dynamic W8A8/block128. Use its existing native
    # inference kernel directly, without downloading a different kernel stack.
    FP8Linear.forward = native_linear
    config = AutoConfig.from_pretrained(MODEL, local_files_only=True, **json.loads(OVERRIDES.read_text()))
    config.quantization_config['dequantize'] = False
    model = AutoModelForCausalLM.from_pretrained(MODEL, config=config, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation='sdpa', device_map=f'cuda:{torch.cuda.current_device()}')
    model.eval().requires_grad_(False)
    fp8_count = sum(t.numel() for t in [*model.parameters(), *model.buffers()]
                    if t.dtype in (torch.float8_e4m3fn, torch.float8_e5m2))
    if fp8_count == 0:
        raise ValueError('Native FP8 replay requires actual FP8 tensors; dequantized fallback is not accepted')
    return model, fp8_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--checkpoints', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-examples', type=int, default=0)
    parser.add_argument('--memory-fraction', type=float, default=1.)
    args = parser.parse_args()
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    dist.init_process_group('nccl')
    if dist.get_rank() == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    model, fp8_count = load_native_model()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    stops = model.generation_config.eos_token_id
    stops = [stops] if isinstance(stops, int) else stops
    cache = torch.load(args.cache, map_location='cpu', weights_only=False)
    cases = cache['generation'][:args.max_examples] if args.max_examples else cache['generation']
    trace_rank = {trace: i % dist.get_world_size()
                  for i, trace in enumerate(sorted({row[0] for row in cases}))}
    if dist.get_rank() == 0:
        (args.output / 'config.json').write_text(json.dumps({
            'backend': 'transformers-native-fp8', 'native_fp8': True, 'dequantize': False,
            'linear_backend': 'sglang-triton-w8a8-block-fp8',
            'fp8_weight_elements': fp8_count, 'cache': str(args.cache),
            'checkpoints': list(map(str, args.checkpoints)), 'examples': len(cases),
            'teacher_inputs': False, 'original_prefix_unchanged': True}, indent=2) + '\n')
    for path in args.checkpoints:
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state['model'] != MODEL:
            raise ValueError('Readout checkpoint belongs to a different base model')
        rows = []
        for trace, index, reference in cases:
            if trace_rank[trace] != dist.get_rank():
                continue
            prefix = cache['tokens'][trace][:index + 1]
            ids = greedy(model, prefix, state, stops)
            body = ids[:-1] if ids[-1] in stops else ids
            text = tokenizer.decode(body)
            answer = {}
            if state['method'] == 'kv-risk':
                answer = {'response': tokenizer.decode(ids), 'answer': tokenizer.decode(ids[:1]),
                          'student_risk': ids[0] == state['choice_ids'][0]}
                text = tokenizer.decode(body[1 + len(state['separator_ids']):])
            rows.append({'trace_id': trace, 'token_index': index,
                         **cache['generation_metadata'][trace, index],
                         'reference': tokenizer.decode(reference), 'generation': text,
                         'generated_ids': ids, 'terminated': ids[-1] in stops,
                         **answer,
                         'protocol_leak': has_tool_protocol(text),
                         'context_tail': tokenizer.decode(prefix[-256:])})
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, rows)
        if dist.get_rank() == 0:
            order = {(trace, index): i for i, (trace, index, _) in enumerate(cases)}
            rows = sorted([row for part in gathered for row in part],
                          key=lambda row: order[row['trace_id'], row['token_index']])
            name = path.parent.name + '-' + path.stem + '-generations.json'
            (args.output / name).write_text(json.dumps(rows, ensure_ascii=False, indent=2) + '\n')
            print(json.dumps({'checkpoint': str(path), 'count': len(rows), 'native_fp8': True}), flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
