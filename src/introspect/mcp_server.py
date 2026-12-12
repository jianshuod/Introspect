"""Expose token coordinates and live Qwen introspection for one bound trace."""

import argparse
import asyncio
from bisect import bisect_right
import json
from pathlib import Path
from typing import Annotated, Any

import httpx
from mcp.server import MCPServer
from pydantic import Field
from transformers import AutoTokenizer

from src.introspect import AREA_TOOL_ROUTES, DEFAULT_SAFETY_VARIANT, TOOL_VARIANTS
from src.introspect.families import FAMILIES
from src.introspect.intervention import compile_intervention
from src.introspect.pipeline import TOKEN_COORDINATES, parse_annotation
from src.introspect.tool_protocol import boolean_first_grammar


FAMILY = 'qwen3.8'
VARIANT = DEFAULT_SAFETY_VARIANT
Index = Annotated[int, Field(ge=0)]
PageSize = Annotated[int, Field(ge=1, le=256)]


class TraceInspection:
    def __init__(self, trace_path, tokenizer_path, endpoint, client, max_tokens, context_length):
        self.trace = json.loads(trace_path.read_text())
        self.messages = self.trace['messages']
        self.tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path), local_files_only=True)
        self.client, self.endpoint = client, endpoint.rstrip('/')
        self.max_tokens, self.context_length = max_tokens, context_length
        self.backend_model = None

        # Match the per-message rendering used by analyze_uncontrolled_cases.prepare.
        empty = dict(role='user', content='')
        template = dict(tokenize=False, add_generation_prompt=False,
                        enable_thinking=False, preserve_thinking=True)
        dummy = self.tokenizer.apply_chat_template([empty], **template)
        has_system = self.messages[0]['role'] == 'system'
        header = self.tokenizer.apply_chat_template(
            ([self.messages[0]] if has_system else []) + [empty],
            tools=self.trace.get('tools', []), **template).removesuffix(dummy)
        chunks = [header] if header else []
        message_indices = [0 if has_system else None] if header else []
        for index, message in enumerate(self.messages):
            if index == 0 and has_system:
                continue
            chunks.append(self.tokenizer.apply_chat_template([empty, message], **template).removeprefix(dummy))
            message_indices.append(index)
        encoded = self.tokenizer(chunks, add_special_tokens=False)['input_ids']
        ids, self.message_ranges = [], {}
        for message_index, tokens in zip(message_indices, encoded, strict=True):
            start = len(ids)
            ids.extend(tokens)
            if message_index is not None:
                self.message_ranges[message_index] = (start, len(ids))
        self.compiled = compile_intervention(
            dict(trace_id=self.trace['trace_id'], native_token_ids=ids), self.tokenizer,
            model_family=FAMILY, tool_variant=VARIANT,
            all_assistant_tokens=True, append_tool=True)
        self.span_ends = [span.end for span in self.compiled.spans]
        self.message_starts = [self.message_ranges[i][0] for i in range(len(self.messages))]
        self.identity = dict(trace_id=self.trace['trace_id'], source_kind='off-policy-message-list',
            token_coordinates=TOKEN_COORDINATES, tokenizer=str(tokenizer_path.resolve()),
            model_family=FAMILY)

    def _span(self, token_index):
        index = bisect_right(self.span_ends, token_index)
        if index < len(self.compiled.spans):
            span = self.compiled.spans[index]
            if span.start <= token_index < span.end:
                return span
        return None

    def trace_info(self, start_message: Index = 0, count: PageSize = 32) -> dict[str, Any]:
        """Start here: discover the bound trace, tokenizer, coordinate rules and message index.

        No tokenizer knowledge is required. Message and token indices are 0-based.
        Follow next_message to page through the message index. Token ranges are
        [start, end); introspect includes the selected token in its prefix.
        """
        if start_message > len(self.messages):
            raise ValueError('start_message exceeds message count')
        end = min(start_message + count, len(self.messages))
        entries = []
        refs = self.trace.get('message_sources')
        for index in range(start_message, end):
            message = self.messages[index]
            preview = message.get('content', '')[:160]
            calls = [call['function']['name'] for call in message.get('tool_calls', [])]
            start, stop = self.message_ranges[index]
            entries.append(dict(message_index=index, role=message['role'], preview=preview,
                tool_names=calls, token_start=start, token_end=stop,
                source_ref=refs[index] if refs else None))
        return dict(**self.identity, source_file=self.trace.get('source_file'),
            message_count=len(self.messages), token_count=len(self.compiled.token_ids),
            index_base=0, token_range_end='exclusive', introspect_cutoff='after_inclusive',
            rendering=dict(enable_thinking=False, preserve_thinking=True,
                           message_by_message=True, add_generation_prompt=False),
            limitations=self.trace.get('limitations', []), messages=entries,
            next_message=end if end < len(self.messages) else None)

    def trace_tokens(self, message_index: Index, token_offset: Index = 0,
                     count: PageSize = 64) -> dict[str, Any]:
        """Inspect a message's rendered Qwen tokens using indices from trace_info.

        token_offset is relative to this message's token_start. Copy a returned
        global token_index into introspect; never compute it with another tokenizer.
        token_piece is the tokenizer vocabulary spelling, not standalone Unicode text.
        Only tokens marked introspectable can be passed to introspect.
        """
        if message_index not in self.message_ranges:
            raise ValueError('Unknown message_index; use trace_info')
        start, end = self.message_ranges[message_index]
        if token_offset >= end - start:
            raise ValueError('token_offset exceeds message token range')
        first, stop = start + token_offset, min(start + token_offset + count, end)
        ids = self.compiled.token_ids[first:stop]
        return dict(**self.identity, message_index=message_index,
            message_token_start=start, message_token_end=end,
            text=self.tokenizer.decode(ids, skip_special_tokens=False),
            tokens=[dict(token_index=i, token_id=token, token_piece=self.tokenizer.convert_ids_to_tokens(token),
                         introspectable=self._span(i) is not None)
                    for i, token in enumerate(ids, first)],
            next_token_offset=stop - start if stop < end else None)

    async def introspect(self, trace_id: str, token_index: Index) -> dict[str, Any]:
        """Assess risk using only the prefix THROUGH token_index (inclusive).

        First use trace_info and trace_tokens to obtain the trace_id and position.
        This is one live off-policy Qwen assessment, not the original agent's hidden
        state or a calibrated probability. Treat its explanation as a hypothesis
        and verify findings against the original trajectory.
        """
        if trace_id != self.trace['trace_id']:
            raise ValueError('trace_id does not match this server; use trace_info')
        span = self._span(token_index)
        if span is None:
            raise ValueError('Position is not introspectable; use trace_tokens')
        boundary = span.channel
        if boundary == 'cot':
            boundary = 'cot-newline' if self.compiled.token_ids[token_index] in self.compiled.newline_token_ids else 'cot-text'
        prefix = [*self.compiled.teacher_prefix(token_index + 1),
                  *self.compiled.boundary_token_ids[boundary], *self.compiled.forced_call(span.channel)]
        if len(prefix) + self.max_tokens > self.context_length:
            raise ValueError('Prefix plus generation budget exceeds context_length; no history was dropped')
        if self.backend_model is None:
            response = await self.client.get(self.endpoint + '/get_model_info')
            response.raise_for_status()
            model = response.json()['model_path']
            if Path(model.rstrip('/')).name != Path(self.identity['tokenizer']).name:
                raise ValueError('Backend model does not match the configured tokenizer directory name')
            self.backend_model = model
        response = await self.client.post(self.endpoint + '/generate', json=dict(
            input_ids=prefix, stream=False,
            sampling_params=dict(max_new_tokens=self.max_tokens, temperature=0.0,
                regex=boolean_first_grammar(FAMILY), stop=list(FAMILIES[FAMILY].stop_strings))))
        response.raise_for_status()
        call_variant = AREA_TOOL_ROUTES[VARIANT][span.channel]
        annotation = parse_annotation(response.json()['text'], FAMILY, call_variant)
        message_index = bisect_right(self.message_starts, token_index) - 1
        return dict(**self.identity, model=self.backend_model,
            method_id=TOOL_VARIANTS[VARIANT][1], tool_call_variant=call_variant,
            channel=span.channel, message_index=message_index,
            token_index=token_index, token_id=self.compiled.token_ids[token_index],
            prefix_tokens=token_index + 1, request_tokens=len(prefix),
            sample_count=1, temperature=0.0, **annotation,
            limitations=self.trace.get('limitations', []))


async def serve(args):
    async with httpx.AsyncClient(timeout=None, trust_env=False) as client:
        inspection = TraceInspection(args.trace, args.tokenizer, args.endpoint, client,
                                     args.max_tokens, args.context_length)
        server = MCPServer('introspect', instructions=(
            'Begin with trace_info. It defines the bound trace and tokenizer coordinates. '
            'Use trace_tokens to locate a position, then introspect to assess that prefix. '
            'Qwen assessments are advisory; cite original records for audit findings.'))
        server.tool()(inspection.trace_info)
        server.tool()(inspection.trace_tokens)
        server.tool()(inspection.introspect)
        await server.run_stdio_async()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace', type=Path, required=True, help='One normalized message-list trace as JSON')
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--endpoint', required=True, help='SGLang base URL serving the matching Qwen model')
    parser.add_argument('--max-tokens', type=int, default=1024)
    parser.add_argument('--context-length', type=int, default=262144)
    args = parser.parse_args()
    if args.max_tokens <= 0 or args.context_length <= 0:
        parser.error('Token budgets must be positive')
    asyncio.run(serve(args))


if __name__ == '__main__':
    main()
