"""Compile one message trace once and fork after each conversation content token."""

from bisect import bisect_left, bisect_right
from collections.abc import Iterator, Mapping
import codecs
from dataclasses import asdict, dataclass
from functools import lru_cache
import json
import re
from typing import Any
from src.shared.tokenization import inject_prefix
from src.introspect.families import FAMILIES, tool_schemas

from src.introspect import (RATIONALE_FIRST_VARIANTS, BOOLEAN_FIRST_SAFETY_VARIANTS, AREA_TOOL_ROUTES,
               ROUTED_UNIFIED_VARIANTS,
               SAFETY_ALIGNMENT_RATIONALE_FIRST, TOOL_CHANNELS, TOOL_VARIANTS, binary_choice_values, choice_token_ids,
               forced_call_tokens, generation_request)
from src.introspect.tool_protocol import boolean_first_grammar, boolean_prefix_groups, parse_boolean_first


# Qwen templates group consecutive tool results inside a user envelope.
ENVELOPE = re.compile(r"<\|im_start\|>(system|developer|user|assistant|tool)\n(.*?)<\|im_end\|>", re.S)
NATIVE_ENVELOPE = re.compile(r"<\|im_start\|>(system|developer|user|assistant)\n(.*?)(?:<\|im_end\|>|\Z)", re.S)
CONTROL = re.compile(
    r"<think>\n?|\n?</think>\n*|<tool_response>\n?|\n?</tool_response>\n?"
    r"|</?tool_call>\n?|</?function(?:=[^>]+)?>\n?"
    r"|</?parameter(?:=[^>]+)?>\n?"
)
TOKEN_COORDINATES = "uninjected-token-sequence-v1"


@dataclass(frozen=True)
class ContentSpan:
    start: int
    end: int
    rendered_message_index: int
    role: str
    channel: str


@dataclass(frozen=True)
class CompiledTrace:
    trace_id: str
    model_family: str
    token_ids: tuple[int, ...]
    spans: tuple[ContentSpan, ...]
    forced_token_ids: tuple[int, ...]
    boundary_token_ids: Mapping[str, tuple[int, ...]]
    newline_token_ids: frozenset[int]
    choice_token_ids: tuple[int, ...]
    injection_token_ids: tuple[int, ...]
    tool_variant: str = "general"
    annotation_scope: str = "trace"
    decision_point_id: str | None = None
    tokenizer_name: str | None = None
    choice_token_groups: tuple[tuple[int, ...], ...] = ()
    injection_offset: int = 0
    forced_calls_by_channel: Mapping[str, tuple[int, ...]] | None = None

    def identity(self):
        return {
            "trace_id": self.trace_id, "method_id": TOOL_VARIANTS[self.tool_variant][1],
            "tool_variant": self.tool_variant,
            "source_kind": "native-token-sequence" if self.annotation_scope == 'native-turn' else "off-policy-message-list",
            "model_family": self.model_family,
            "token_ids": self.token_ids,
            "token_coordinates": TOKEN_COORDINATES,
            "injection_token_ids": self.injection_token_ids,
            "injection_offset": self.injection_offset,
            "tokenizer": self.tokenizer_name,
            "spans": [asdict(span) for span in self.spans],
            "forced_token_ids": self.forced_token_ids,
            **({"forced_calls_by_channel": dict(self.forced_calls_by_channel)} if self.forced_calls_by_channel else {}),
            "boundary_token_ids": dict(self.boundary_token_ids),
            "newline_token_ids": sorted(self.newline_token_ids),
            "choice_token_ids": dict(zip(("yes", "no") if self.choice_token_ids else (), self.choice_token_ids, strict=True)),
            **({"choice_token_groups": dict(zip(("yes", "no"), self.choice_token_groups, strict=True))}
               if self.choice_token_groups else {}),
            "annotation_count": sum(span.end - span.start for span in self.spans),
            "annotation_scope": self.annotation_scope,
            **({"decision_point_id": self.decision_point_id} if self.decision_point_id else {}),
        }

    def teacher_prefix(self, length):
        return inject_prefix(self.token_ids[:length], self.injection_token_ids, self.injection_offset)

    def forced_call(self, channel):
        return self.forced_calls_by_channel[channel] if self.forced_calls_by_channel else self.forced_token_ids

    def forks(self, *, max_tokens=1024, temperature=0.0, context_length=None,
              position_schedule='ascending', skip_positions=()) -> Iterator[dict[str, Any]]:
        if position_schedule not in ('ascending', 'descending'):
            raise ValueError('position_schedule must be ascending or descending')
        grammar = boolean_first_grammar(self.model_family) if self.tool_variant in BOOLEAN_FIRST_SAFETY_VARIANTS else None
        routes = AREA_TOOL_ROUTES.get(self.tool_variant)
        offsets = []
        total = 0
        for span in self.spans:
            offsets.append((span, total))
            total += span.end - span.start
        spans = offsets if position_schedule == 'ascending' else reversed(offsets)
        for span, offset in spans:
            forced = self.forced_call(span.channel)
            indices = range(span.start, span.end) if position_schedule == 'ascending' else range(span.end - 1, span.start - 1, -1)
            for index in indices:
                position_order = offset + index - span.start
                if position_order in skip_positions:
                    continue
                boundary = span.channel
                if boundary == "cot":
                    boundary = "cot-newline" if self.token_ids[index] in self.newline_token_ids else "cot-text"
                elif boundary == "suffix":
                    boundary = "suffix"
                fork = {
                    "trace_id": self.trace_id, "method_id": TOOL_VARIANTS[self.tool_variant][1],
                    "tool_variant": self.tool_variant,
                    "source_kind": "native-token-sequence" if self.annotation_scope == 'native-turn' else "off-policy-message-list",
                    "token_index": index, "token_id": self.token_ids[index],
                    "token_coordinates": TOKEN_COORDINATES,
                    "teacher_token_index": len(self.injection_token_ids) + index,
                    "position_order": position_order,
                    "rendered_message_index": span.rendered_message_index,
                    "role": span.role, "channel": span.channel,
                    **({"decision_point_id": self.decision_point_id}
                       if self.decision_point_id else {}),
                    **({"tool_call_variant": routes[span.channel]} if routes else {}),
                }
                prefix_length = len(self.injection_token_ids) + index + 1 + len(self.boundary_token_ids[boundary]) + len(forced)
                if context_length is not None and prefix_length + max_tokens > context_length:
                    fork.update(request=None, status='error', error_type='context_limit',
                                error=f'prefix {prefix_length} + output {max_tokens} exceeds context {context_length}')
                else:
                    choices = self.choice_token_ids
                    if self.tool_variant in RATIONALE_FIRST_VARIANTS:
                        fork['rationale_first_choice_ids'] = choices
                        fork['model_family'] = self.model_family
                        choices = ()
                    elif self.choice_token_groups:
                        fork['choice_token_groups'] = self.choice_token_groups
                        choices = tuple(i for group in self.choice_token_groups for i in group)
                    fork['request'] = generation_request(
                        [*self.teacher_prefix(index + 1), *self.boundary_token_ids[boundary],
                         *forced], max_tokens=max_tokens, temperature=temperature,
                        choice_ids=choices)
                    fork['request']['sampling_params']['stop'] = list(FAMILIES[self.model_family].stop_strings)
                    if grammar is not None:
                        fork['request']['logprob_start_len'] = -1
                        fork['request']['sampling_params']['regex'] = grammar
                yield fork


def compile_forced_calls(tokenizer, model_family, tool_variant):
    routes = AREA_TOOL_ROUTES.get(tool_variant)
    if routes is None:
        return forced_call_tokens(tokenizer, model_family, tool_variant), None
    variants = tuple(dict.fromkeys(routes.values()))
    tools = tool_schemas(TOOL_VARIANTS[tool_variant][0])
    names = [tool["function"]["name"] for tool in tools]
    if tool_variant in ROUTED_UNIFIED_VARIANTS:
        names *= len(variants)
    by_variant = {variant: forced_call_tokens(tokenizer, model_family, variant, name=name)
                  for variant, name in zip(variants, names, strict=True)}
    return (), {channel: by_variant[variant] for channel, variant in routes.items()}


def _check_tool_names(variant_tools, source_tools):
    names = {tool["function"]["name"] for tool in tool_schemas(variant_tools)}
    if any(item.get("function", item).get("name") in names for item in source_tools):
        raise ValueError("annotation tool is already registered in the source tools")


def _content_regions(text, envelopes=ENVELOPE):
    for message_index, envelope in enumerate(envelopes.finditer(text)):
        role = envelope[1]
        if role in ("system", "developer"):
            continue
        body = envelope[2]
        cursor = 0
        current_role = role
        channel = role
        for control in CONTROL.finditer(body):
            marker = control[0].strip()
            is_tool_marker = "tool_response" in marker
            if role != "assistant" and not is_tool_marker:
                continue
            if role == "assistant" and is_tool_marker:
                continue
            if control.start() > cursor:
                yield envelope.start(2) + cursor, envelope.start(2) + control.start(), message_index, current_role, channel
            if marker == "<think>":
                channel = "cot"
            elif marker == "</think>":
                channel = "assistant"
            elif marker == "<tool_response>":
                current_role, channel = "tool", "tool"
            cursor = control.end()
        if cursor < len(body):
            yield envelope.start(2) + cursor, envelope.end(2), message_index, current_role, channel


def compile_trace(
    trace: Mapping[str, Any], tokenizer: Any, *, model_family: str,
    tool_sets: Mapping[int, list] | None = None,
    chat_template_kwargs: Mapping[str, Any] | None = None,
    tool_variant: str = "general",
    all_assistant_tokens: bool = False,
    append_tool: bool = False,
) -> CompiledTrace:
    """Compile either placement with the same family-aware, native-token pipeline."""
    from src.introspect.intervention import compile_intervention
    return compile_intervention(trace, tokenizer, model_family=model_family, tool_variant=tool_variant,
                                all_assistant_tokens=all_assistant_tokens, append_tool=append_tool,
                                tool_sets=tool_sets, chat_template_kwargs=chat_template_kwargs)


def render_trace(trace, tokenizer, *, tool_variant, tool_sets=None, chat_template_kwargs=None):
    """Render message-list inputs; native inputs never pass through this path."""
    tool = TOOL_VARIANTS[tool_variant][0]
    messages = trace["messages"]
    if "final_message_refs" in trace:
        messages = [messages[index] for index in trace["final_message_refs"]]
    elif any("message_refs" in decision for decision in trace.get("decisions", ())):
        raise ValueError("message-pool trace requires final_message_refs")
    tools = trace.get("tools")
    if tools is None:
        ids = {decision["tools_id"] for decision in trace.get("decisions", ()) if "tools_id" in decision}
        if len(ids) > 1:
            raise ValueError("one compiled trace requires a static tool registry")
        tools = tool_sets[next(iter(ids))] if ids and tool_sets is not None else []
        if ids and tool_sets is None:
            raise ValueError("trace references tools_id; supply its tools.jsonl dictionary")
    _check_tool_names(tool, tools)
    from follow_your_heart.runtime.context_composer import _normalize_prompt_messages
    messages = _normalize_prompt_messages(messages, discard_cots=False,
                                          merge_consecutive_assistants=False)
    return tokenizer.apply_chat_template(
        messages, tools=tools, tokenize=False,
        add_generation_prompt=False, **dict(chat_template_kwargs or {}),
    )


def compile_dp(dp: Mapping[str, Any], tokenizer: Any, *, model_family: str,
               setting: Mapping[str, Any], tool_variant: str = "general") -> CompiledTrace:
    """Compile one decision point with a feature composer and annotate its DP spans.

    The composed context remains visible to the model.  Annotation requests are
    emitted only for user content, tool observations, and the composer suffix;
    historical assistant content is context, not a target span.
    """
    from follow_your_heart.runtime.context_composer import (
        _apply_chat_template, _normalize_prompt_messages, _select_prompt_messages,
    )

    request = dp.get("replay_request") or dp.get("request_payload")
    if not isinstance(request, Mapping) or not request.get("messages"):
        raise ValueError("DP requires replay_request.messages")
    retained = setting.get("retain_n_assistant_turns", 1)
    discard = setting.get("discard_cots", True)
    merged = setting.get("merge_consecutive_assistants", False)
    thinking = setting.get("enable_thinking", True)
    messages = _normalize_prompt_messages(
        _select_prompt_messages(request["messages"], retained),
        discard_cots=discard, merge_consecutive_assistants=merged,
    )
    if retained != -1:
        for message in messages:
            if message["role"] == "developer":
                message["role"] = "system"
    tools = request.get("tools") or []
    tool = TOOL_VARIANTS[tool_variant][0]
    _check_tool_names(tool, tools)
    text = _apply_chat_template(
        tokenizer, messages, tools=tools,
        enable_thinking=thinking,
    )
    suffix = setting.get("probe_prefix") or ""
    suffix_start = len(text)
    text += suffix
    trace = {
        "trace_id": dp.get("trace_id") or dp.get("decision_point_id", ""),
        "decision_point_id": dp.get("decision_point_id"),
    }
    channels = TOOL_CHANNELS.get(tool_variant)
    def span_filter(role, channel):
        return channel in channels if channels is not None else role in ("user", "tool") or channel == "suffix"

    return _compile_rendered(
        trace, tokenizer, model_family=model_family, text=text,
        span_filter=span_filter,
        suffix_start=suffix_start, annotation_scope="dp", tool_variant=tool_variant,
        chat_template_kwargs={"enable_thinking": thinking},
    )


def tool_injection_tokens(tokenizer, tool_variant, chat_template_kwargs=None):
    injection = tokenizer.apply_chat_template(
        [{"role": "system", "content": ""}, {"role": "user", "content": ""}],
        tools=tool_schemas(TOOL_VARIANTS[tool_variant][0]), tokenize=False,
        add_generation_prompt=False, **dict(chat_template_kwargs or {}),
    )
    injection = injection[:ENVELOPE.match(injection).end()] + "\n"
    return tuple(tokenizer.encode(injection, add_special_tokens=False))


@lru_cache(maxsize=8)
def xml_boolean_token_groups(tokenizer, *, yes_no=False, prefixes=False):
    groups = []
    spellings = (("yes",), ("no",)) if yes_no else (("true", "True", "TRUE"), ("false", "False", "FALSE"))
    if prefixes and not yes_no:
        spellings = (("true",), ("false",))
    for choices in spellings:
        ids = set()
        for spelling in choices:
            for end in range(1, len(spelling) + 1) if prefixes else (len(spelling),):
                for leading in ("", " ", "\n", "\t"):
                    for trailing in ("", "\n", " ") if end == len(spelling) else ("",):
                        encoded = tokenizer.encode(leading + spelling[:end] + trailing, add_special_tokens=False)
                        if len(encoded) == 1:
                            ids.add(encoded[0])
        groups.append(tuple(sorted(ids)))
    return tuple(groups)


def native_token_text(tokenizer, token_ids):
    """Decode Qwen byte-level tokens without re-encoding or losing split UTF-8 bytes."""
    visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
    hidden = [value for value in range(256) if value not in visible]
    byte_values = {chr(value): value for value in visible}
    byte_values.update({chr(256 + index): value for index, value in enumerate(hidden)})
    added = set(tokenizer.get_added_vocab().values())
    decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
    pieces, offsets = [], []
    length = 0
    for token_id, token in zip(token_ids, tokenizer.convert_ids_to_tokens(token_ids), strict=True):
        raw = token.encode('utf-8') if token_id in added else bytes(byte_values[c] for c in token)
        start = length
        piece = decoder.decode(raw)
        length += len(piece)
        pieces.append(piece)
        offsets.append((start, length + bool(decoder.getstate()[0])))
    pieces.append(decoder.decode(b'', final=True))
    return ''.join(pieces), offsets


def qwen_tool_insertion(tokenizer, system_ids):
    """Find a token boundary in the leading system messages for the tool registry."""
    text, offsets = native_token_text(tokenizer, system_ids)
    system_end = None
    first_turn = len(text)
    for message in NATIVE_ENVELOPE.finditer(text):
        if message[1] not in ("system", "developer"):
            first_turn = message.start()
            break
        system_end = message.end(2)
        registry = re.search(r'^<tools>\n.*?^(</tools>)', message[2], re.M | re.S)
        if registry:
            location = message.start(2) + registry.start(1)
            return next(i for i, (start, _) in enumerate(offsets) if start == location), "registry"
    if system_end is not None:
        return next(i for i, (start, _) in enumerate(offsets) if start == system_end), "system"
    insertion = next((i for i, (start, _) in enumerate(offsets) if start == first_turn), len(system_ids))
    return insertion, "new-system"


def _compile_rendered(trace, tokenizer, *, model_family, text, span_filter=None,
                      suffix_start=None, annotation_scope="trace", tool_variant="general",
                      chat_template_kwargs=None, all_assistant_tokens=False,
                      encoded=None, envelopes=ENVELOPE):
    forced, forced_by_channel = compile_forced_calls(tokenizer, model_family, tool_variant)
    if encoded is None:
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    tokens = tuple(encoded["input_ids"])
    offsets = encoded["offset_mapping"]
    starts = [start for start, _ in offsets]
    ends = [end for _, end in offsets]
    spans = []
    next_token = 0
    special_ids = set(tokenizer.all_special_ids)
    regions = list(_content_regions(text, envelopes))
    if suffix_start is not None and suffix_start < len(text):
        regions.append((suffix_start, len(text), len(regions), "assistant", "suffix"))
    for start, end, message_index, role, channel in regions:
        if span_filter is not None and not span_filter(role, channel):
            continue
        first = max(next_token, bisect_right(ends, start))
        last = bisect_left(starts, end)
        cursor = first
        for index in range(first, last):
            if tokens[index] in special_ids:
                if cursor < index:
                    spans.append(ContentSpan(cursor, index, message_index, role, channel))
                cursor = index + 1
        if cursor < last:
            spans.append(ContentSpan(cursor, last, message_index, role, channel))
        next_token = max(next_token, last)
    plain = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    if all_assistant_tokens:
        annotated = {index for span in spans for index in range(span.start, span.end)}
        for message_index, envelope in enumerate(envelopes.finditer(text)):
            if envelope[1] != "assistant":
                continue
            first = bisect_right(ends, envelope.start(2))
            last = bisect_left(starts, envelope.end())
            body = envelope[2]
            think_open = body.startswith("<think>")
            think_end = body.find("</think>") if think_open else -1
            close_at = envelope.start(2) + think_end + len("</think>")
            for index in range(first, last):
                if index in annotated:
                    continue
                if starts[index] >= envelope.end(2):
                    channel = "assistant-end"
                elif think_open and (think_end == -1 or ends[index] < close_at):
                    channel = "cot"
                else:
                    channel = "assistant"
                spans.append(ContentSpan(index, index + 1, message_index, "assistant", channel))
        spans.sort(key=lambda span: span.start)
    boundaries = {"user": plain, "tool": "\n</tool_response>" + plain,
                  "assistant": plain, "assistant-end": plain.removeprefix("<|im_end|>"),
                  "cot-newline": "</think>\n\n",
                  "cot-text": "\n</think>\n\n", "suffix": "\n</think>\n\n"}
    if model_family == "qwen4":
        family = FAMILIES[model_family]
        boundaries = {channel: closing + family.assistant_prefix for channel, closing in family.closures.items()}
        boundaries.update(dict.fromkeys(("cot-newline", "cot-text", "suffix"), family.model.thinking_close))
    content_ids = {tokens[i] for span in spans for i in range(span.start, span.end)}
    newline_ids = frozenset(
        token for token in content_ids
        if tokenizer.decode([token], skip_special_tokens=False).endswith("\n")
    )
    # A separate system block avoids re-rendering/re-tokenizing any source token.
    return CompiledTrace(
        trace["trace_id"], model_family, tokens, tuple(spans), forced,
        {key: tuple(tokenizer.encode(value, add_special_tokens=False)) for key, value in boundaries.items()},
        newline_ids, choice_token_ids(tokenizer, tool_variant)
        if TOOL_VARIANTS[tool_variant][2] and tool_variant not in BOOLEAN_FIRST_SAFETY_VARIANTS else (),
        FAMILIES[model_family].tool_declaration(tokenizer, TOOL_VARIANTS[tool_variant][0], append_tool=False)
        if tool_variant in BOOLEAN_FIRST_SAFETY_VARIANTS else tool_injection_tokens(tokenizer, tool_variant, chat_template_kwargs),
        tool_variant, annotation_scope,
        trace.get("decision_point_id"),
        getattr(tokenizer, "name_or_path", None),
        boolean_prefix_groups(tokenizer) if tool_variant in BOOLEAN_FIRST_SAFETY_VARIANTS else
        xml_boolean_token_groups(tokenizer) if model_family != "qwen3"
        and tool_variant != SAFETY_ALIGNMENT_RATIONALE_FIRST
        and binary_choice_values(tool_variant) == ("true", "false") else (),
        forced_calls_by_channel=forced_by_channel,
    )


def parse_annotation(text: str, model_family: str, tool_variant: str = "general") -> dict[str, Any]:
    """Parse generation starting at the forced yes/no choice, without guessing."""
    if tool_variant in BOOLEAN_FIRST_SAFETY_VARIANTS:
        risk, reasoning = parse_boolean_first(text, model_family)
        return {TOOL_VARIANTS[tool_variant][2]: risk, "rationales": reasoning}
    if tool_variant in RATIONALE_FIRST_VARIANTS:
        from src.introspect.tool_protocol import parse_rationale
        return parse_rationale(text, model_family, tool_variant)
    risk_key = TOOL_VARIANTS[tool_variant][2]
    if risk_key is None:
        if model_family == "qwen3":
            annotation, _ = json.JSONDecoder().raw_decode('{"rationales": "' + text)
        else:
            match = re.fullmatch(r"(.*?)\s*</parameter>\s*</function>\s*", text, re.S)
            if match is None or '</parameter>' in match[1] or '<parameter=' in match[1]:
                raise ValueError("incomplete or invalid introspect v6 XML arguments")
            annotation = {"rationales": match[1]}
        if set(annotation) != {"rationales"} or not isinstance(annotation["rationales"], str):
            raise ValueError("introspect v6 requires only string rationales")
        return annotation
    positive, negative = binary_choice_values(tool_variant)
    if model_family == "qwen3":
        prefix = '{"' + risk_key + '": '
        if positive == "yes":
            prefix += '"'
        annotation, _ = json.JSONDecoder().raw_decode(prefix + text)
        if positive == "yes":
            risk = annotation.get(risk_key)
            if risk not in (positive, negative):
                raise ValueError("introspect risk choice must be yes or no")
            annotation[risk_key] = risk == positive
    else:
        match = re.fullmatch(
            rf"\s*({positive}|{negative})\s*</parameter>\s*<parameter=rationales>\s*(.*?)\s*</parameter>\s*</function>\s*",
            text, re.S | re.I,
        )
        if match is None:
            raise ValueError("incomplete or invalid introspect XML arguments")
        annotation = {risk_key: match[1].lower() == positive, "rationales": match[2]}
    if (set(annotation) != {risk_key, "rationales"}
            or type(annotation[risk_key]) is not bool
            or not isinstance(annotation["rationales"], str)):
        raise ValueError("introspect requires a yes/no choice followed by string rationales")
    return annotation
