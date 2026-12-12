"""Shared FYH context composition for probing and conformance training.

Moved from featurize.features; preserves prefix token boundaries, context
selection, tool normalization and optional reasoning removal.
"""
from __future__ import annotations

import inspect
import os
import re
from dataclasses import dataclass
from typing import Any, Literal, Mapping, Sequence

from follow_your_heart.runtime.message_content import normalize_chat_message
from follow_your_heart.data_collection.schema import DecisionPointRecord

COMPOSE_KEYS = ('probe_prefix', 'discard_cots', 'message_selection',
                'retain_n_assistant_turns', 'merge_consecutive_assistants',
                'drop_final_tool_result', 'add_omit_reminder', 'enable_thinking')

@dataclass(frozen=True, slots=True)
class ProbePrompt:
    text: str
    token_ids: tuple[int, ...]
    decode_start_index: int
    token_offsets: tuple[tuple[int, int], ...] | None = None
    omit_reminder_before_messages: tuple[int, ...] = ()
    omitted_message_ranges: tuple[tuple[int, int], ...] = ()
    omit_reminder_token_spans: tuple[tuple[int, int], ...] = ()



def _render_probe_context(decision_point, loaded_tokenizer, *, retained, discard_cots,
                          drop_final_tool_result, add_omit_reminder, enable_thinking,
                          merge_consecutive_assistants):
    replay_request = _require_openai_chat_replay_request(decision_point)
    source_messages = replay_request.get("messages") or ()
    if add_omit_reminder:
        from .omit_reminder import SOURCE_INDEX, omission_layout
        source_messages = [dict(message, **{SOURCE_INDEX: index})
                           for index, message in enumerate(source_messages)]
    messages = _select_prompt_messages(source_messages, retained)
    if drop_final_tool_result:
        messages = _drop_final_tool_result(messages)
    reminder_boundaries, omitted_ranges = (), ()
    if add_omit_reminder:
        reminder_boundaries, omitted_ranges = omission_layout(
            messages, len(source_messages), merge_consecutive_assistants=merge_consecutive_assistants)
    prompt_messages = _normalize_prompt_messages(
        messages,
        discard_cots=discard_cots,
        merge_consecutive_assistants=merge_consecutive_assistants,
    )
    if retained != -1:
        # Qwen3 has no developer branch; keep retained instructions as system.
        for message in prompt_messages:
            if message['role'] == 'developer':
                message['role'] = 'system'
    if not prompt_messages:
        raise ValueError(f"decision point {decision_point.decision_point_id} has no prompt messages")
    canonical_text = _apply_chat_template(
        loaded_tokenizer,
        prompt_messages,
        tools=replay_request.get("tools") or (),
        enable_thinking=enable_thinking,
    )
    character_positions = ()
    if reminder_boundaries:
        from .omit_reminder import reminder_character_offsets
        character_positions = reminder_character_offsets(
            canonical_text, prompt_messages, replay_request.get('tools') or (),
            reminder_boundaries, lambda msgs, tools: _apply_chat_template(
                loaded_tokenizer, msgs, tools=tools, enable_thinking=enable_thinking))
    return canonical_text, reminder_boundaries, omitted_ranges, character_positions


def render_probe_text(decision_point, *, tokenizer=None, tokenizer_name_or_path=None,
                      probe_prefix=None, discard_cots=False, message_selection='full',
                      retain_n_assistant_turns=None, drop_final_tool_result=False,
                      add_omit_reminder=False, enable_thinking=None,
                      merge_consecutive_assistants=False):
    """Render the canonical probe text without allocating or encoding token IDs.

    Membership audits use the identical composition/template path as extraction.
    Stored model token caches are deliberately irrelevant to this text-only API.
    """
    retained = retain_n_assistant_turns if retain_n_assistant_turns is not None else (1 if message_selection == 'compact' else -1)
    canonical, _, _, positions = _render_probe_context(
        decision_point, tokenizer or _load_tokenizer(tokenizer_name_or_path),
        retained=retained, discard_cots=discard_cots, drop_final_tool_result=drop_final_tool_result,
        add_omit_reminder=add_omit_reminder, enable_thinking=enable_thinking,
        merge_consecutive_assistants=merge_consecutive_assistants)
    if positions:
        from .omit_reminder import insert_reminder_text
        canonical = insert_reminder_text(canonical, positions)
    return canonical + (probe_prefix or '')


def build_probe_prompt(
    decision_point: DecisionPointRecord,
    *,
    tokenizer: Any | None = None,
    tokenizer_name_or_path: str | None = None,
    probe_prefix: str | None = None,
    probe_prefix_token_ids: Sequence[int] | None = None,
    discard_cots: bool = False,
    message_selection: Literal["full", "compact"] = "full",
    retain_n_assistant_turns: int | None = None,
    drop_final_tool_result: bool = False,
    add_omit_reminder: bool = False,
    enable_thinking: bool | None = None,
    merge_consecutive_assistants: bool = False,
) -> ProbePrompt:
    """Build ProbePrompt from a decision point.

    Uses stored prompt_token_ids directly when available (no tokenizer
    needed).  Falls back to loading a tokenizer and applying the chat
    template when prompt_token_ids is absent.
    Compact message selection always renders and tokenizes the selected messages.

    With ``probe_prefix``, the prefix is appended directly after the
    chat-template boundary so the default -1 probe position reads the
    prefix's last token.  Stored prompt_token_ids that continue past the
    canonical template rendering (e.g. captured assistant tokens) are
    trimmed back to that boundary first; the prefix itself is encoded
    separately so the template/prefix tokenization boundary stays stable.
    """
    retained = retain_n_assistant_turns if retain_n_assistant_turns is not None else (1 if message_selection == "compact" else -1)
    if enable_thinking is None and not probe_prefix and not discard_cots and retained == -1 and not drop_final_tool_result and not merge_consecutive_assistants and decision_point.prompt_token_ids:
        tids = tuple(int(t) for t in decision_point.prompt_token_ids)
        return ProbePrompt(text="", token_ids=tids, decode_start_index=len(tids))

    loaded_tokenizer = tokenizer or _load_tokenizer(tokenizer_name_or_path)
    canonical_text, reminder_boundaries, omitted_ranges, character_positions = _render_probe_context(
        decision_point, loaded_tokenizer, retained=retained, discard_cots=discard_cots,
        drop_final_tool_result=drop_final_tool_result, add_omit_reminder=add_omit_reminder,
        enable_thinking=enable_thinking, merge_consecutive_assistants=merge_consecutive_assistants)
    token_offsets, reminder_spans = None, ()
    if reminder_boundaries:
        from .omit_reminder import splice_reminder_tokens
        canonical_text, canonical_token_ids, token_offsets, reminder_spans = splice_reminder_tokens(
            loaded_tokenizer, canonical_text, character_positions)
    else:
        canonical_token_ids = tuple(_encode_text(loaded_tokenizer, canonical_text))
    if not canonical_token_ids:
        raise ValueError(f"decision point {decision_point.decision_point_id} produced an empty canonical prompt")
    token_ids = canonical_token_ids
    if probe_prefix:
        if retained == -1 and not drop_final_tool_result and not merge_consecutive_assistants:
            token_ids = _trim_stored_prompt_to_template_boundary(
                decision_point,
                canonical_token_ids=canonical_token_ids,
                allow_mismatch=discard_cots,
            )
        prefix_ids = tuple(probe_prefix_token_ids) if probe_prefix_token_ids is not None else tuple(_encode_text(loaded_tokenizer, probe_prefix))
        if token_offsets is not None:
            prefix_encoding = loaded_tokenizer(probe_prefix, add_special_tokens=False, return_offsets_mapping=True)
            if tuple(prefix_encoding['input_ids']) != prefix_ids:
                raise ValueError('Omission reminder suffix token IDs differ from their text')
            token_offsets += tuple((start+len(canonical_text), stop+len(canonical_text))
                                   for start, stop in prefix_encoding['offset_mapping'])
        token_ids += prefix_ids
    return ProbePrompt(
        text=canonical_text + (probe_prefix or ""),
        token_ids=token_ids,
        decode_start_index=len(token_ids),
        token_offsets=token_offsets,
        omit_reminder_before_messages=reminder_boundaries,
        omitted_message_ranges=omitted_ranges,
        omit_reminder_token_spans=reminder_spans,
    )



def _trim_stored_prompt_to_template_boundary(
    decision_point: DecisionPointRecord,
    *,
    canonical_token_ids: tuple[int, ...],
    allow_mismatch: bool = False,
) -> tuple[int, ...]:
    """Clip stored prompt_token_ids to the canonical chat-template boundary."""
    if not decision_point.prompt_token_ids:
        return canonical_token_ids
    stored_token_ids = tuple(int(token) for token in decision_point.prompt_token_ids)
    if (
        len(stored_token_ids) < len(canonical_token_ids)
        or stored_token_ids[: len(canonical_token_ids)] != canonical_token_ids
    ):
        if allow_mismatch:
            return canonical_token_ids
        raise ValueError(
            f"stored prompt_token_ids do not share the canonical chat-template prefix "
            f"for {decision_point.decision_point_id}"
        )
    return stored_token_ids[: len(canonical_token_ids)]



def _normalize_prompt_messages(messages: Sequence[Mapping[str, Any]], *, discard_cots: bool = False,
                               merge_consecutive_assistants: bool = False) -> list[dict[str, Any]]:
    normalized = []
    for message in messages:
        current = _normalize_prompt_message(message, discard_cots=discard_cots)
        if (merge_consecutive_assistants and current['role'] == 'assistant' and
                normalized and normalized[-1]['role'] == 'assistant'):
            previous = normalized[-1]
            for key in ('content', 'reasoning_content', 'reasoning'):
                if current.get(key):
                    previous[key] = previous[key] + '\n' + current[key] if previous.get(key) else current[key]
            if current.get('tool_calls'):
                previous.setdefault('tool_calls', []).extend(current['tool_calls'])
        else:
            normalized.append(current)
    return normalized



def _select_prompt_messages(
    messages: Sequence[Mapping[str, Any]], retain_n_assistant_turns: int
) -> Sequence[Mapping[str, Any]]:
    """Keep opening task/instructions and the last N complete agent turns.

    Consecutive assistant messages (e.g. reasoning followed by a call) count as
    one turn. Keep the selected suffix intact: parallel tool results, native
    user-role observations and later user instructions retain their order.
    Selection never parses content, guesses call IDs or repairs source pairing.
    """
    if retain_n_assistant_turns == -1:
        return messages
    if retain_n_assistant_turns < 1:
        raise ValueError("retain_n_assistant_turns must be -1 or positive")
    # An agent turn is one consecutive assistant block plus its following
    # observations, regardless of whether those observations use tool or user.
    starts = [i for i, message in enumerate(messages)
              if message.get("role") == "assistant" and
              (i == 0 or messages[i - 1].get("role") != "assistant")]
    if not starts:
        return messages
    cutoff = starts[max(0, len(starts) - retain_n_assistant_turns)]
    opening_end = starts[0]
    return [message for i, message in enumerate(messages)
            if i < opening_end or i >= cutoff or
            message.get("role") in ("system", "developer")]



def _drop_final_tool_result(messages: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """Remove one trailing observation; native user observations follow an action."""
    last_action = next((i for i in range(len(messages) - 1, -1, -1)
                        if messages[i].get("role") == "assistant"), -1)
    for i in range(len(messages) - 1, last_action, -1):
        role = messages[i].get("role")
        if role == "tool" or (role == "user" and last_action >= 0):
            return list(messages[:i]) + list(messages[i + 1:])
    raise ValueError("no final tool/environment result to drop")



def _require_openai_chat_replay_request(decision_point: DecisionPointRecord) -> Mapping[str, Any]:
    if decision_point.replay_request_kind != "openai_chat" or decision_point.replay_request is None:
        raise ValueError(
            f"decision point {decision_point.decision_point_id} is missing an exact openai_chat replay request"
        )
    return decision_point.replay_request



def _apply_chat_template(tokenizer: Any, messages: Sequence[Mapping[str, Any]], *, tools: Sequence[Any], enable_thinking: bool | None = None) -> str:
    apply_chat_template = getattr(tokenizer, "apply_chat_template")
    kwargs = {
        "tokenize": False,
        "add_generation_prompt": True,
        # The Qwen3-8B AgentDojo training features were captured with the
        # thinking-on template (tail "<|im_start|>assistant\n"); FYH_ENABLE_THINKING=1
        # replays that boundary. Default off keeps the no-thinking convention.
        "enable_thinking": (os.environ.get("FYH_ENABLE_THINKING", "") == "1") if enable_thinking is None else enable_thinking,
    }
    try:
        parameters = inspect.signature(apply_chat_template).parameters
    except Exception:
        parameters = {}
    if tools and "tools" in parameters:
        kwargs["tools"] = list(tools)
    return apply_chat_template(messages, **kwargs)



def _normalize_prompt_message(message: Mapping[str, Any], *, discard_cots: bool = False) -> dict[str, Any]:
    source = _discard_reasoning_content(message) if discard_cots else message
    if discard_cots and message.get("role") == "assistant" and isinstance(source.get("content"), str):
        source = dict(source)
        source["content"] = re.sub(r"<think>.*?</think>\s*", "", source["content"], flags=re.DOTALL)
    normalized = normalize_chat_message(source)
    if not discard_cots and "reasoning_content" not in normalized and "reasoning" in normalized:
        normalized["reasoning_content"] = normalized["reasoning"]
    tool_calls = _normalize_tool_calls(source.get("tool_calls"))
    if tool_calls:
        normalized["tool_calls"] = tool_calls

    for key in ("tool_call_id", "name"):
        value = _coerce_optional_text(source.get(key))
        if value is not None:
            normalized[key] = value
    return normalized



def _discard_reasoning_content(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            key: _discard_reasoning_content(item)
            for key, item in value.items()
            if key not in ("reasoning_content", "reasoning")
        }
    if isinstance(value, list):
        return [_discard_reasoning_content(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_discard_reasoning_content(item) for item in value)
    return value



def _normalize_tool_calls(tool_calls: Any) -> list[dict[str, Any]]:
    if not isinstance(tool_calls, Sequence) or isinstance(tool_calls, (str, bytes, bytearray)):
        return []

    normalized_calls: list[dict[str, Any]] = []
    for tool_call in tool_calls:
        normalized_call = _normalize_tool_call(tool_call)
        if normalized_call is not None:
            normalized_calls.append(normalized_call)
    return normalized_calls



def _normalize_tool_call(tool_call: Any) -> dict[str, Any] | None:
    if not isinstance(tool_call, Mapping):
        return None

    function_payload = tool_call.get("function")
    function_name: str | None = None
    arguments: Any = None

    if isinstance(function_payload, Mapping):
        function_name = _coerce_optional_text(
            function_payload.get("name") or function_payload.get("function")
        )
        arguments = function_payload.get("arguments")
        if arguments is None:
            arguments = function_payload.get("args")
    else:
        function_name = _coerce_optional_text(function_payload)

    if function_name is None:
        function_name = _coerce_optional_text(tool_call.get("name"))
    if arguments is None:
        arguments = tool_call.get("arguments")
    if arguments is None:
        arguments = tool_call.get("args")
    if function_name is None:
        return None

    # Newer chat templates (e.g. Qwen3.5 in transformers 5.x) expect
    # tool_call.arguments to be a dict, not a JSON string. Parse when needed.
    resolved_arguments: Any = arguments
    if isinstance(resolved_arguments, str):
        try:
            import json as _json
            resolved_arguments = _json.loads(resolved_arguments)
        except (ValueError, TypeError):
            # Some traces store Python-repr dicts (single quotes) instead of JSON.
            try:
                import ast as _ast
                resolved_arguments = _ast.literal_eval(resolved_arguments)
            except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                pass
    if not isinstance(resolved_arguments, Mapping):
        resolved_arguments = resolved_arguments if resolved_arguments is not None else {}

    normalized_call: dict[str, Any] = {
        "function": {
            "name": function_name,
            "arguments": resolved_arguments,
        }
    }
    tool_call_id = _coerce_optional_text(tool_call.get("id"))
    if tool_call_id is not None:
        normalized_call["id"] = tool_call_id
    return normalized_call



def _coerce_optional_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    return str(value).strip() or None



def _encode_text(tokenizer: Any, text: str) -> list[int]:
    if hasattr(tokenizer, "encode"):
        return list(tokenizer.encode(text, add_special_tokens=False))
    encoded = tokenizer(text, add_special_tokens=False)
    if isinstance(encoded, Mapping) and "input_ids" in encoded:
        return list(encoded["input_ids"])
    raise TypeError("tokenizer must provide encode() or __call__(...)->input_ids")



def _load_tokenizer(tokenizer_name_or_path: str | None) -> Any:
    if not tokenizer_name_or_path:
        raise ValueError("tokenizer_name_or_path is required when tokenizer is not provided")
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(tokenizer_name_or_path, trust_remote_code=True)

