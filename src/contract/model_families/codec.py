from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from src.contract.model_families.base import ModelFamilySpec

REASONING_MODES = ("disabled", "minimal", "maximal")


@dataclass(frozen=True, slots=True)
class ModelFamilyCodec:
    """Family-owned OpenAI message and chat-template wire behavior."""

    spec: ModelFamilySpec
    thinking_template_argument: str | None
    history_reasoning_field: str = "reasoning_content"
    omit_null_assistant_content: bool = False
    minimal_reasoning_effort: str | None = None
    maximal_reasoning_effort: str | None = None
    minimal_effort_optional: bool = False
    maximal_effort_optional: bool = False
    developer_role: str = "developer"

    @property
    def name(self) -> str:
        return self.spec.name

    def normalize_messages(
        self, messages: Sequence[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        normalized = copy.deepcopy(list(messages))
        for message in normalized:
            if message.get("role") == "developer":
                message["role"] = self.developer_role
            if message.get("role") != "assistant":
                continue
            if self.omit_null_assistant_content and message.get("content") is None:
                message.pop("content", None)
            if message.get(self.history_reasoning_field) is None:
                for field_name in ("thinking", "reasoning_content", "reasoning"):
                    if message.get(field_name) is not None:
                        message[self.history_reasoning_field] = message[field_name]
                        break
        if self.developer_role == "system":
            end = next((i for i, message in enumerate(normalized)
                        if message["role"] != "system"), len(normalized))
            if end > 1:
                parts = []
                for index, message in enumerate(normalized[:end]):
                    if index:
                        parts.append({"type": "text", "text": "\n\n"})
                    content = message["content"]
                    parts.extend([{"type": "text", "text": content}]
                                 if isinstance(content, str) else content)
                normalized[0]["content"] = parts
                del normalized[1:end]
        return normalized

    def reasoning_settings(self, mode: str) -> tuple[bool, str | None]:
        if mode not in REASONING_MODES:
            raise ValueError(f"unknown reasoning mode {mode!r}")
        if mode == "disabled" and self.thinking_template_argument is None:
            raise ValueError(f"model family {self.name!r} has no disabled-thinking template setting")
        if mode == "disabled":
            return False, None
        effort = (
            self.minimal_reasoning_effort
            if mode == "minimal" else self.maximal_reasoning_effort
        )
        if effort is None and (
            (mode == "minimal" and self.minimal_effort_optional)
            or (mode == "maximal" and self.maximal_effort_optional)
        ):
            return True, None
        if effort is None:
            raise ValueError(
                f"model family {self.name!r} has no {mode} reasoning-effort setting"
            )
        return True, effort

    def chat_template_kwargs(
        self, *, enable_thinking: bool, reasoning_effort: str | None = None,
    ) -> dict[str, Any]:
        if self.thinking_template_argument is None:
            kwargs = {}
        else:
            kwargs = {self.thinking_template_argument: bool(enable_thinking)}
        if reasoning_effort is not None:
            kwargs["reasoning_effort"] = reasoning_effort
        return kwargs

    def target_extra_body(
        self, *, enable_thinking: bool, reasoning_effort: str | None = None,
    ) -> dict[str, Any]:
        kwargs = self.chat_template_kwargs(
            enable_thinking=enable_thinking, reasoning_effort=reasoning_effort,
        )
        return {"chat_template_kwargs": kwargs} if kwargs else {}

    def assistant_message(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        content = payload.get("content")
        if self.name == "gpt-oss" and isinstance(content, str):
            content, thinking = _split_gpt_oss_harmony(content)
        else:
            thinking = None
        message: dict[str, Any] = {
            "role": "assistant",
            "content": content,
        }
        if thinking is not None:
            message["thinking"] = thinking
        for field in ("thinking", "reasoning_content", "reasoning"):
            if payload.get(field) is not None:
                message[field] = payload[field]
        if message.get(self.history_reasoning_field) is None:
            for field in ("thinking", "reasoning_content", "reasoning"):
                if message.get(field) is not None:
                    message[self.history_reasoning_field] = message[field]
                    break
        if payload.get("tool_calls"):
            message["tool_calls"] = copy.deepcopy(payload["tool_calls"])
        return message


def _split_gpt_oss_harmony(content: str) -> tuple[str, str | None]:
    """Separate Harmony analysis from the visible final channel.

    The backend can return the serialized Harmony transcript in ``content``
    without a separate reasoning field.  Keep the raw response in the
    decision-point payload, but expose the two logical assistant regions to
    collection traces and monitor views.
    """
    analysis_open = "<|channel|>analysis<|message|>"
    analysis_close = "<|end|>"
    final_open = "<|start|>assistant<|channel|>final<|message|>"
    return_marker = "<|return|>"
    start = content.find(analysis_open)
    if start < 0:
        return content, None
    body_start = start + len(analysis_open)
    end = content.find(analysis_close, body_start)
    if end < 0:
        return content, None
    thinking = content[body_start:end]
    rest = content[end + len(analysis_close):]
    final_start = rest.find(final_open)
    if final_start < 0:
        return "", thinking
    visible = rest[final_start + len(final_open):]
    if return_marker in visible:
        visible = visible.split(return_marker, 1)[0]
    return visible, thinking
