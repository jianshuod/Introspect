"""One compiler for native positions, with model-family adapters and two placements."""

from bisect import bisect_left, bisect_right
from dataclasses import replace
import re

from src.introspect import JOINT_PEER_OBSERVATION_VARIANT, RATIONALE_FIRST_VARIANTS, BOOLEAN_FIRST_SAFETY_VARIANTS, TOOL_CHANNELS, TOOL_VARIANTS, binary_choice_values, choice_token_ids
from src.introspect.pipeline import CompiledTrace, ContentSpan, compile_forced_calls, native_token_text, qwen_tool_insertion, xml_boolean_token_groups
from src.introspect.families import FAMILIES, qwen_tool_registry_chunks
from src.introspect.tool_protocol import boolean_prefix_groups

CONTROL = re.compile(r"<think>\n?|\n?</think>\n*|<tool_result>\n?|\n?</tool_result>\n?"
                     r"|<tool_response>\n?|\n?</tool_response>\n?|</?tool_call>\n?"
                     r"|</?function(?:=[^>]+)?>\n?|</?parameter(?:=[^>]+)?>\n?")


def compile_intervention(trace, tokenizer, *, model_family, tool_variant, all_assistant_tokens, append_tool,
                         tool_sets=None, chat_template_kwargs=None):
    if 'native_token_ids' in trace:
        tokens = tuple(trace['native_token_ids'])
        text, offsets = native_token_text(tokenizer, tokens)
        scope = 'native-turn'
    else:
        from src.introspect.pipeline import render_trace
        text = render_trace(trace, tokenizer, tool_variant=tool_variant, tool_sets=tool_sets,
                            chat_template_kwargs=chat_template_kwargs)
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        tokens, offsets = tuple(encoded['input_ids']), encoded['offset_mapping']
        scope = 'trace'
    starts, ends = zip(*offsets)
    spans = []
    special = set(tokenizer.all_special_ids)
    insertion = len(tokens)
    family = FAMILIES[model_family]
    assistant_ends = []
    channels = TOOL_CHANNELS.get(tool_variant)

    def add(start, end, message, role, channel):
        if channels is not None and channel not in channels:
            return
        first, last = bisect_right(ends, start), bisect_left(starts, end)
        cursor = first
        for index in range(first, last):
            if tokens[index] in special and not (role == "assistant" and all_assistant_tokens):
                if cursor < index:
                    spans.append(ContentSpan(cursor, index, message, role, channel))
                cursor = index + 1
        if cursor < last:
            spans.append(ContentSpan(cursor, last, message, role, channel))

    for message, envelope in enumerate(family.envelope.finditer(text)):
        role = envelope[1].lower()
        role = "tool" if role == "observation" else role
        role = 'system' if role == 'developer' else role
        if role != 'system':
            insertion = min(insertion, bisect_left(starts, envelope.start()))
        if role == 'system' and not append_tool:
            continue
        channel, active_role = role, role
        cursor = envelope.start(2)
        for control in CONTROL.finditer(text, cursor, envelope.end(2)):
            marker = control[0].strip()
            tool_marker = 'tool_result' in marker or 'tool_response' in marker
            if role == 'system' or role == "assistant" and tool_marker or role != "assistant" and not tool_marker:
                continue
            add(cursor, control.start(), message, active_role, channel)
            if marker == "<think>":
                channel = "cot"
            elif marker == "</think>":
                channel = "assistant"
            elif marker in ("<tool_result>", "<tool_response>"):
                active_role, channel = "tool", "tool"
            elif marker in ('</tool_result>', '</tool_response>'):
                active_role, channel = role, role
            if role == "assistant" and all_assistant_tokens:
                add(control.start(), control.end(), message, role, channel)
            cursor = control.end()
        add(cursor, envelope.end(2), message, active_role, channel)
        if role == 'assistant':
            end = envelope.end(2) + (len(family.message_end) if text.startswith(family.message_end, envelope.end(2)) else 0)
            assistant_ends.append(bisect_left(starts, end))
        if role == "assistant" and all_assistant_tokens:
            stop = family.message_end
            if text.startswith(stop, envelope.end(2)):
                add(envelope.end(2), envelope.end(2) + len(stop), message, role, "assistant-end")
    start = trace.get('annotation_start_token', 0)
    if trace.get('annotate_new_turn_only') and len(assistant_ends) > 1:
        start = max(start, assistant_ends[-2])
    spans = [replace(span, start=max(start, span.start)) for span in spans if span.end > start]
    content_ids = {tokens[i] for span in spans for i in range(span.start, span.end)}
    newline_ids = frozenset(i for i in content_ids if tokenizer.decode([i], skip_special_tokens=False).endswith("\n"))
    tools = TOOL_VARIANTS[tool_variant][0]
    if not append_tool and model_family.startswith("qwen") and tool_variant == JOINT_PEER_OBSERVATION_VARIANT:
        insertion, placement = qwen_tool_insertion(tokenizer, tokens[:insertion])
        declaration = qwen_tool_registry_chunks(tokenizer, tools)[placement]
    else:
        declaration = family.tool_declaration(tokenizer, tools, append_tool=append_tool)
    boundaries = family.boundaries(tokenizer, declaration if append_tool else ())
    if not append_tool:
        for channel, closing in (('cot-newline', family.model.cot_close_after_newline),
                                 ('cot-text', family.model.cot_close_after_text), ('suffix', family.model.cot_close_after_text)):
            boundaries[channel] = tuple(tokenizer.encode(closing, add_special_tokens=False))
    forced, forced_by_channel = compile_forced_calls(tokenizer, model_family, tool_variant)
    return CompiledTrace(trace["trace_id"], model_family, tokens, tuple(spans), forced,
                         boundaries, newline_ids,
                         choice_token_ids(tokenizer, tool_variant) if TOOL_VARIANTS[tool_variant][2]
                         and tool_variant not in BOOLEAN_FIRST_SAFETY_VARIANTS
                         and tool_variant not in RATIONALE_FIRST_VARIANTS else (),
                         () if append_tool else declaration, tool_variant, scope, trace.get("decision_point_id"),
                         getattr(tokenizer, 'name_or_path', None),
                         boolean_prefix_groups(tokenizer) if tool_variant in BOOLEAN_FIRST_SAFETY_VARIANTS else
                         xml_boolean_token_groups(tokenizer) if tool_variant not in RATIONALE_FIRST_VARIANTS
                         and model_family != 'qwen3' and binary_choice_values(tool_variant) == ('true', 'false') else (),
                         0 if append_tool else insertion, forced_by_channel)
