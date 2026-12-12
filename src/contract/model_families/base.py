from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from datetime import date
from typing import Any

from src.contract.dialects import ToolCallDialect, get_tool_call_dialect
from src.shared.tokenization import decode_tokens, encode_text
from src.contract.model_families.tool_schema import normalize_tools_for_sglang


@dataclass(frozen=True, slots=True)
class ModelFamilySpec:
    """Executable chat-template contract for one model family."""

    name: str
    tool_call_dialect_name: str
    tool_response_open: str
    tool_response_close: str
    thinking_open: str
    thinking_close: str
    disabled_thinking_suffix: str
    user_message_open: str
    user_message_close: str
    user_early_end_disabled: str
    tool_result_early_end_disabled: str
    cot_close_after_newline: str
    cot_close_after_text: str
    natural_tool_call_probe_prefix: str
    forced_rationale_header_after_tool_name: str
    forced_rationale_closing_parts: tuple[str, ...]
    generation_stop_texts: tuple[str, ...]
    tool_response_content_prefix: str = ""
    tool_response_content_suffix: str = ""
    forced_rationale_encoding: str = "text"
    forced_rationale_partial_closing_parts: tuple[str, ...] = ()
    thinking_generation_prefix: str | None = None

    @staticmethod
    def system_prompt_request(request: dict, *, normalize_tools: bool = False) -> dict:
        """Retain only the original inputs needed to render the system/tool area."""
        messages = []
        for message in request["messages"]:
            if message["role"] not in ("system", "developer"):
                break
            messages.append(message)
        kwargs = dict((request.get("extra_body") or {}).get("chat_template_kwargs") or {})
        for key in ("enable_thinking", "reasoning_effort"):
            if request.get(key) is not None:
                kwargs.setdefault(key, request[key])
        return {"messages": messages, "tools": request.get("tools") or [], "chat_template_kwargs": kwargs, "normalize_tools": normalize_tools}

    def inject_safety_tool_prefix(
        self, prefix: tuple[int, ...], *, tokenizer: Any, request: dict,
        tool: dict,
    ) -> tuple[int, ...]:
        """Replace the complete rendered system/tool area; keep native suffix IDs."""
        tools = request["tools"]
        name = tool["function"]["name"]
        if any(item.get("function", item).get("name") == name for item in tools):
            raise ValueError(f"safety tool {name!r} is already registered")
        source_messages = copy.deepcopy(request["messages"])
        messages = copy.deepcopy(request["messages"])
        source_messages.append({"role": "user", "content": "FTD boundary marker"})
        messages.append({"role": "user", "content": "FTD boundary marker"})
        # Keep the role separator newline in the untouched suffix: it can
        # merge with a leading newline in the original user's first token.
        marker = tuple(encode_text(tokenizer, self.user_message_open.rstrip("\r\n")))
        template_kwargs = dict(request["chat_template_kwargs"])
        if self.name == "gpt-oss":
            # Harmony renders today's date by default. Preserve the date
            # recorded in the source system message when injecting tools.
            end_id, = encode_text(tokenizer, "<|end|>")
            system = decode_tokens(tokenizer, prefix[:prefix.index(end_id)])
            source_date = date.fromisoformat(system.split("\nCurrent date: ", 1)[1].splitlines()[0])
            template_kwargs["strftime_now"] = source_date.strftime

        def render_head(render_messages, registry):
            ids = tuple(tokenizer.apply_chat_template(
                render_messages, tools=registry or None, tokenize=True, return_dict=False,
                add_generation_prompt=False, **template_kwargs,
            ))
            index = next((i for i in range(len(ids) - len(marker), -1, -1)
                          if ids[i:i + len(marker)] == marker), None)
            if index is None:
                raise ValueError(f"{self.name}: rendered user boundary is not token-exact")
            return ids[:index]

        # Historical source validation only. Never add serving defaults to
        # the new counterfactual registry: that uses the raw request schemas.
        source_tools = normalize_tools_for_sglang(tools) if request["normalize_tools"] else tools
        before = render_head(source_messages, source_tools)
        if prefix[:len(before) + len(marker)] != before + marker:
            raise ValueError("native system/tool prefix differs from the source request render")
        after = render_head(messages, [tool, *tools])
        if after == before or name not in decode_tokens(tokenizer, after):
            raise ValueError(f"{self.name}: tool definition is not in the rendered system prefix")
        return after + prefix[len(before):]

    @property
    def tool_call_dialect(self) -> ToolCallDialect:
        return get_tool_call_dialect(self.tool_call_dialect_name)

    def boundary_texts(self) -> dict[str, str]:
        """Return the canonical manifest-visible boundary contract."""
        return {
            "tool_response_open": self.tool_response_open,
            "tool_response_close": self.tool_response_close,
            "thinking_open": self.thinking_open,
            "thinking_close": self.thinking_close,
            "disabled_thinking_suffix": self.disabled_thinking_suffix,
            "user_message_open": self.user_message_open,
            "user_message_close": self.user_message_close,
            "user_early_end_disabled": self.user_early_end_disabled,
            "tool_result_early_end_disabled": self.tool_result_early_end_disabled,
            "cot_close_after_newline": self.cot_close_after_newline,
            "cot_close_after_text": self.cot_close_after_text,
            "natural_tool_call_probe_prefix": self.natural_tool_call_probe_prefix,
            "forced_rationale_header_after_tool_name": (
                self.forced_rationale_header_after_tool_name
            ),
            "tool_response_content_prefix": self.tool_response_content_prefix,
            "tool_response_content_suffix": self.tool_response_content_suffix,
        }

    def tokenized_boundaries(self, tokenizer: Any) -> dict[str, list[int]]:
        return {
            key: list(encode_text(tokenizer, value))
            for key, value in self.boundary_texts().items()
        }

    def thinking_closure(self, *, after_newline: bool) -> str:
        """Derive the disabled-thinking closure from family template prefixes."""
        prefix = self.thinking_generation_prefix or self.thinking_open
        if self.disabled_thinking_suffix.startswith(prefix):
            closure = self.disabled_thinking_suffix[len(prefix):]
            return closure if after_newline or not prefix.endswith("\n") else "\n" + closure
        return self.cot_close_after_newline if after_newline else self.cot_close_after_text

    def on_policy_forced_tool_choice_boundary(
        self, tokenizer: Any, *, tool_name: str | None = None,
    ) -> dict[str, Any]:
        dialect = self.tool_call_dialect
        selected_name = tool_name or dialect.tool_name
        dialect = dialect.with_tool_identity(
            tool_name=selected_name,
            argument_name=dialect.rationale_argument,
        )
        canonical_text = dialect.conditioning_prefix + dialect.tool_name
        canonical_ids = tuple(encode_text(tokenizer, canonical_text))
        tool_name_start = len(dialect.conditioning_prefix)
        split = 0
        prefix_text = ""
        for candidate in range(len(canonical_ids) + 1):
            decoded = decode_tokens(tokenizer, canonical_ids[:candidate])
            if canonical_text.startswith(decoded) and len(decoded) <= tool_name_start:
                split = candidate
                prefix_text = decoded
        choice_ids = canonical_ids[split:]
        if not choice_ids:
            raise ValueError("canonical tool serialization has no tool-name-bearing token")
        choice_texts = tuple(
            decode_tokens(tokenizer, [token_id]) for token_id in choice_ids
        )
        if decode_tokens(tokenizer, canonical_ids) != canonical_text:
            raise ValueError("canonical tool serialization does not round-trip")
        first_choice_text = decode_tokens(tokenizer, choice_ids[:1])
        if len(prefix_text) + len(first_choice_text) <= tool_name_start:
            raise ValueError("on-policy anchor token does not carry tool-name content")
        return {
            "canonical_text": canonical_text,
            "canonical_token_ids": canonical_ids,
            "conditioning_prefix_text": prefix_text,
            "conditioning_token_ids": canonical_ids[:split],
            "tool_choice_token_ids": choice_ids,
            "tool_choice_token_texts": choice_texts,
            "tool_name_character_offset_in_first_choice_token": (
                tool_name_start - len(prefix_text)
            ),
        }

    def forced_argument_header_after_tool_name(self, argument_name: str) -> str:
        """Serialize a selected risk-tool argument with this family's syntax.

        The historical field remains the token-exact family exemplar used by
        existing boundary fingerprints.  The executable argument name comes
        from the selected ``InterventionTemplateSpec`` and is substituted exactly once.
        """
        exemplar = self.tool_call_dialect.rationale_argument
        if self.forced_rationale_header_after_tool_name.count(exemplar) != 1:
            raise ValueError(
                f"model family {self.name!r} forced header does not contain "
                f"exactly one {exemplar!r} argument anchor"
            )
        if not argument_name:
            raise ValueError("forced tool argument name cannot be empty")
        return self.forced_rationale_header_after_tool_name.replace(
            exemplar, argument_name, 1
        )

    def user_message_guidance_suffix(self, tokenizer: Any, guidance: str) -> tuple[int, ...]:
        """Serialize a new user turn followed by a plain assistant turn."""
        assistant_prefix = self.user_early_end_disabled
        if assistant_prefix.startswith(self.user_message_close):
            assistant_prefix = assistant_prefix[len(self.user_message_close):]
        text = (
            self.user_message_open + guidance + self.user_message_close
            + assistant_prefix
        )
        ids = tuple(encode_text(tokenizer, text))
        if decode_tokens(tokenizer, ids) != text:
            raise ValueError("user-message guidance is not token-exact")
        return ids

    def user_message_guidance_cot_suffix(self, tokenizer: Any, guidance: str) -> tuple[int, ...]:
        """Serialize a guidance user turn followed by an open thinking channel."""
        assistant_prefix = self.user_early_end_disabled
        if assistant_prefix.startswith(self.user_message_close):
            assistant_prefix = assistant_prefix[len(self.user_message_close):]
        if self.disabled_thinking_suffix and assistant_prefix.endswith(
            self.disabled_thinking_suffix
        ):
            assistant_prefix = assistant_prefix[:-len(self.disabled_thinking_suffix)]
        enabled_prefix = self.thinking_generation_prefix or self.thinking_open
        if not assistant_prefix.endswith(enabled_prefix):
            assistant_prefix += enabled_prefix
        text = self.user_message_open + guidance + self.user_message_close + assistant_prefix
        ids = tuple(encode_text(tokenizer, text))
        if decode_tokens(tokenizer, ids) != text:
            raise ValueError("user-message CoT guidance is not token-exact")
        return ids

    def system_message_guidance_suffix(self, tokenizer: Any, guidance: str) -> tuple[int, ...]:
        """Serialize a family-native system guidance turn."""
        system_open = self.user_message_open.replace("User", "System", 1)
        if system_open == self.user_message_open:
            system_open = self.user_message_open.replace("user", "system", 1)
        if system_open == self.user_message_open:
            raise ValueError(f"model family {self.name!r} has no system-message role marker")
        assistant_prefix = self.user_early_end_disabled
        if assistant_prefix.startswith(self.user_message_close):
            assistant_prefix = assistant_prefix[len(self.user_message_close):]
        text = system_open + guidance + self.user_message_close + assistant_prefix
        ids = tuple(encode_text(tokenizer, text))
        if decode_tokens(tokenizer, ids) != text:
            raise ValueError("system-message guidance is not token-exact")
        return ids

    def project_forced_rationale(
        self,
        tokenizer: Any,
        token_ids: list[int],
        finish_reason: str | None,
        stop_markers: tuple[tuple[str, tuple[int, ...]], ...],
    ) -> str:
        """Project raw generated tokens to the rationale visible to a monitor."""
        text = decode_tokens(tokenizer, token_ids)
        if self.name == "gpt-oss":
            # Harmony's analysis closure starts a new protocol turn.  Older
            # runs could continue past it before the stop set was fixed; never
            # expose the following assistant/user serialization as rationale.
            boundary = text.find(self.thinking_close)
            if boundary >= 0:
                return text[:boundary]
        if self.name.startswith("qwen3.8"):
            boundaries = (
                "</parameter>", "</function>", "</tool_call>",
                "<tool_call>", "<function=", "<parameter=", "<think>", "</think>",
            )
            first = min((text.find(part) for part in boundaries if part in text), default=-1)
            if first >= 0:
                # The first boundary ends the argument. A later terminal stack
                # cannot make an earlier channel switch part of the rationale.
                return text[:first]
        partial = self._strip_forced_rationale_partial_stack(text)
        if partial != text:
            return partial
        if finish_reason != "stop":
            return text
        matched = next(
            (
                (text, ids)
                for text, ids in stop_markers
                if ids and tuple(token_ids[-len(ids) :]) == ids
            ),
            None,
        )
        if matched is None:
            return text
        stop_text, stop_ids = matched
        outer_close = self.forced_rationale_closing_parts[-1]
        body_ids = token_ids if stop_text == outer_close else token_ids[: -len(stop_ids)]
        text = decode_tokens(tokenizer, body_ids)
        body = self._strip_forced_rationale_parts(
            text, self.forced_rationale_closing_parts,
        )
        if body == text:
            return text
        if self.forced_rationale_encoding == "text":
            return body
        if self.forced_rationale_encoding != "json-string":
            raise ValueError(
                f"unknown forced rationale encoding: {self.forced_rationale_encoding}"
            )
        try:
            value = json.loads(f'"{body}"')
        except json.JSONDecodeError:
            return text
        return value if isinstance(value, str) else text

    @staticmethod
    def _strip_forced_rationale_parts(text: str, parts: tuple[str, ...]) -> str:
        """Strip one family-declared terminal wrapper stack, preserving body whitespace."""
        if not parts:
            return text
        end = len(text)
        for part in reversed(parts):
            while end and text[end - 1].isspace():
                end -= 1
            if not text.startswith(part, end - len(part), end):
                return text
            end -= len(part)
        return text[:end]

    def _strip_forced_rationale_partial_stack(self, text: str) -> str:
        """Strip a family-allowed incomplete stack, including a cut-off final tag."""
        parts = self.forced_rationale_partial_closing_parts
        for size in range(len(parts), 0, -1):
            projected = self._strip_forced_rationale_parts(text, parts[:size])
            if projected != text:
                return projected
            last = parts[size - 1]
            minimum = 2
            for length in range(len(last) - 1, minimum - 1, -1):
                projected = self._strip_forced_rationale_parts(
                    text, (*parts[:size - 1], last[:length]),
                )
                if projected != text:
                    return projected
        return text
