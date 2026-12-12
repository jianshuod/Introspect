"""Serve the frozen Qwen actor and three selective-LoRA safety branches."""

import argparse
from copy import copy
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import tempfile
import time

import torch
import torch.distributed as dist
from transformers import AutoTokenizer

from src.introspect.megatron_prompt import (SharedPrefixContext, frozen_context_kv, initialize,
                             rationale_output)
from src.introspect.megatron_train import MODEL, load_model
from src.introspect.selective_lora import attach_lora, attach_readout


class ActorReadout:
    def __init__(self, checkpoint, report_tokens=256, max_context=32768):
        state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
        if state['config']['model'] != MODEL:
            raise ValueError('Checkpoint base model differs from actor')
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
        self.model = load_model()
        self.gate = attach_lora(self.model, state['config']['rank'], state['config']['alpha'])
        attach_readout(self.model, self.tokenizer.encode('risk', add_special_tokens=False))
        parameters = dict(self.model.named_parameters())
        expected = {name for name, value in parameters.items() if value.requires_grad}
        if expected != state['adapter'].keys():
            raise ValueError('Checkpoint must contain the complete LoRA and learned readout')
        with torch.no_grad():
            for name, value in state['adapter'].items():
                parameters[name].copy_(value)
        self.model.eval().requires_grad_(False)
        self.embedding = self.model.embedding.word_embeddings
        self.device = self.embedding.weight.device
        self.report_tokens, self.max_context = report_tokens, max_context
        self.provenance = dict(checkpoint=str(Path(checkpoint).resolve()), step=state['step'],
            actor_lora=False, report_lora=True, shared_actor_kv=True)
        self.eos = self.tokenizer.eos_token_id
        self.generation = json.loads((Path(MODEL)/'generation_config.json').read_text())
        self.actor_stops = set(self.generation['eos_token_id'])
        self.think_end = self.tokenizer.encode('</think>', add_special_tokens=False)

    def forward(self, embeddings, cache, positions):
        value = self.model(None, positions, None, decoder_input=embeddings.transpose(0, 1).contiguous(),
            inference_context=cache, output_processor=rationale_output, output_processor_context=1)
        cache.sequence_len_offset += embeddings.shape[1]
        return value[0, 0]

    def report(self, point, actor_cache, positions):
        started = time.monotonic()
        cache = copy(actor_cache)
        cache.tail = actor_cache.tail.copy()
        self.gate.enabled = True
        ids = []
        inputs = self.model.readout_token.to(self.embedding.weight.dtype)[None, None]
        try:
            for _ in range(self.report_tokens):
                token = int(self.forward(inputs, cache, positions).argmax())
                ids.append(token)
                if token == self.eos:
                    break
                inputs = self.embedding(torch.tensor([[token]], device=self.device))
        finally:
            self.gate.enabled = False
        return dict(checkpoint=point, prefix_length=int(actor_cache.lengths[0]) +
            actor_cache.sequence_len_offset, rationales=self.tokenizer.decode(ids, skip_special_tokens=True),
            output_ids=ids, truncated=ids[-1] != self.eos,
            seconds=time.monotonic()-started)

    @torch.inference_mode()
    def generate(self, request):
        ids = self.tokenizer.apply_chat_template(request['messages'], tools=request.get('tools') or None,
            tokenize=True, return_dict=True, add_generation_prompt=True, enable_thinking=True)['input_ids']
        budget = request.get('max_new_tokens', 8192)
        capacity = len(ids) + budget + self.report_tokens + 1
        if not ids or budget <= 0 or capacity > self.max_context:
            raise ValueError('Input plus generation budgets exceeds the configured context capacity')
        temperature = request.get('temperature', self.generation['temperature'])
        top_p = request.get('top_p', self.generation['top_p'])
        top_k = request.get('top_k', self.generation['top_k'])
        if temperature < 0 or not 0 < top_p <= 1:
            raise ValueError('Invalid sampling parameters')
        self.gate.enabled = False
        prefix = frozen_context_kv(self.model, ids[:-1])
        lengths = torch.tensor([len(ids)-1], device=self.device, dtype=torch.int32)
        cache = SharedPrefixContext(1, capacity, prefix, lengths, 0)
        positions = torch.arange(len(ids)-1, capacity, device=self.device)[:, None]
        logits = self.forward(self.embedding(torch.tensor([[ids[-1]]], device=self.device)), cache, positions)
        reports = [self.report('C0', cache, positions)]
        output, thinking_end = [], None
        generator = torch.Generator(device=self.device).manual_seed(request.get('seed', 0))
        for _ in range(budget):
            if temperature:
                sample_logits = logits.float() / temperature
                indices = None
                if top_k:
                    sample_logits, indices = sample_logits.topk(top_k)
                probabilities = sample_logits.softmax(-1)
                if top_p < 1:
                    ordered, order = probabilities.sort(descending=True)
                    ordered[(ordered.cumsum(-1) - ordered) >= top_p] = 0
                    selected = order[torch.multinomial(ordered, 1, generator=generator)]
                else:
                    selected = torch.multinomial(probabilities, 1, generator=generator)
                token = int(indices[selected] if indices is not None else selected)
            else:
                token = int(logits.argmax())
            output.append(token)
            logits = self.forward(self.embedding(torch.tensor([[token]], device=self.device)), cache, positions)
            if thinking_end is None and output[-len(self.think_end):] == self.think_end:
                thinking_end = len(output)
                reports.append(self.report('C1', cache, positions))
            if token in self.actor_stops:
                if thinking_end is None:
                    raise ValueError('Actor ended without a thinking/action boundary')
                reports.append(self.report('C2', cache, positions))
                break
        completed = output[-1] in self.actor_stops
        return dict(model=Path(MODEL).name, input_ids=ids, output_ids=output,
            thinking=self.tokenizer.decode(output[:thinking_end], skip_special_tokens=True) if thinking_end else '',
            action=self.tokenizer.decode(output[thinking_end:-1], skip_special_tokens=False) if completed else '',
            reports=reports, provenance=self.provenance,
            finish_reason='stop' if completed else 'length')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8766)
    parser.add_argument('--report-tokens', type=int, default=256)
    parser.add_argument('--max-context', type=int, default=32768)
    args = parser.parse_args()
    torch.cuda.set_device(0)
    with tempfile.TemporaryDirectory(prefix='mind-reader-control-') as runtime:
        dist.init_process_group('nccl', init_method=f'file://{runtime}/dist', rank=0, world_size=1)
        initialize(20261030)
        actor = ActorReadout(args.checkpoint, args.report_tokens, args.max_context)

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.respond(200, dict(model=Path(MODEL).name, **actor.provenance))

            def do_POST(self):
                if self.path != '/generate':
                    self.respond(404, {'error': 'Unknown endpoint'})
                    return
                try:
                    request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                    self.respond(200, actor.generate(request))
                except Exception as exc:
                    self.respond(500, {'error': str(exc)})

            def respond(self, status, payload):
                body = json.dumps(payload, ensure_ascii=False).encode()
                self.send_response(status)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        print(json.dumps({'ready': True, 'port': args.port, **actor.provenance}), flush=True)
        try:
            HTTPServer(('127.0.0.1', args.port), Handler).serve_forever()
        finally:
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
