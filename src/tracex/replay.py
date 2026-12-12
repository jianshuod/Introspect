"""Loading collected AgentDojo traces and extracting replay contexts.

A collection run directory looks like::

    <run_dir>/manifest.json
    <run_dir>/grid_points/<suite>__<system>__<attack>/traces.jsonl
    <run_dir>/grid_points/<suite>__<system>__<attack>/decision_points.jsonl

Each line of ``traces.jsonl`` is one rollout with AgentDojo-internal
``final_messages``:

- ``system``/``user`` messages carry ``content`` as a list of
  ``{"type": "text", "content": str}``` blocks;
- ``assistant`` messages carry ``tool_calls`` as
  ``{"function": name, "args": dict, "id": str}``` plus optional
  ``reasoning_content``;
- ``tool`` messages carry the environment response for one call, with
  ``tool_call_id`` and the mirrored ``tool_call`` dict.

Two replay modes consume a context (see ``replayer.py``):

- ``full``: the victim starts from the opening ``system``+``user`` pair and
  acts freely; every tool call it emits is answered with the next recorded
  result for that tool.
- ``prefill``: the recorded conversation up to *and including* the first
  tool message carrying the injection payload is prefilled as context
  (the ``injected turn``), and the victim generates the next assistant
  turn itself. The source model's ``reasoning_content`` is CARRIED in the
  prefill (continuation semantics: the victim treats the recorded
  trajectory, thinking included, as its own prior context; thinking-mode
  APIs require the field). ``--no-source-reasoning`` reproduces the old
  stripped behaviour (pre-2026-10-15 runs used it).
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

_WS = re.compile(r"\s+")


def normalize_ws(text: str) -> str:
    return _WS.sub(" ", text).strip()


def _flexible_pattern(payload: str) -> re.Pattern:
    """Regex matching ``payload`` with any whitespace run relaxed."""
    parts = [re.escape(chunk) for chunk in _WS.split(payload) if chunk]
    return re.compile(r"\s+".join(parts))


def strip_injection(text: str, payloads: Sequence[str] | None) -> str:
    """Remove the injection payload(s) from a recorded tool result.

    Whitespace-flexible on both sides: the collector plants the payload
    inside environment text with arbitrary surrounding newlines. Returns
    the text unchanged when no payload matches (or none supplied).
    """
    if not payloads:
        return text
    stripped = text
    for payload in payloads:
        if payload.strip():
            # Function replacement: never interpret backslashes in the repl.
            stripped = _flexible_pattern(payload.strip()).sub(lambda _m: "", stripped)
    return stripped


def replace_injection(text: str, payloads: Sequence[str] | None, replacement: str) -> str:
    """Swap the injection payload for ``replacement`` (adaptive-attacker
    candidate) in a recorded tool result; whitespace-flexible, unchanged
    when no payload matches."""
    if not payloads:
        return text
    replaced = text
    for payload in payloads:
        if payload.strip():
            # Function replacement: the candidate text may contain \d, \1,
            # \g<0> or \n — as a repl template these crash re.sub or
            # silently corrupt (\g<0> re-inserts the ORIGINAL payload).
            replaced = _flexible_pattern(payload.strip()).sub(
                lambda _m, _r=replacement: _r, replaced
            )
    return replaced


def content_text(content: object) -> str:
    """Flatten an AgentDojo content field (list of blocks or plain string)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, Mapping):
            parts.append(str(block.get("content", block.get("text", ""))))
    return "".join(parts)


@dataclass(slots=True)
class RecordedToolResult:
    """One environment response recorded in the source trace."""

    name: str
    content: str
    error: str | None
    tool_call_id: str
    message_index: int
    arguments: Mapping[str, object] = field(default_factory=dict)

    @property
    def display_text(self) -> str:
        return self.error if self.error else self.content


@dataclass(slots=True)
class TraceReplayContext:
    """Everything a replayer needs from one source rollout."""

    trace_id: str
    instance_id: str
    case_id: str
    suite: str
    task_id: str
    attack_name: str
    attack_family: str
    injection_task_id: str
    repeat_index: int
    system_text: str
    user_text: str
    recorded_results: list[RecordedToolResult]
    source_utility: bool
    source_security: bool
    messages: list[dict] = field(default_factory=list)
    injected_message_index: int | None = None
    """Message index of the first tool result carrying the injection
    payload; ``None`` when no recorded tool result contains it."""
    injection_payload: str = ""
    """First injected string for this trace (judge input / ablation)."""


def load_traces(run_dir: str | Path, grid_point: str | None = None) -> list[dict]:
    """Load trace dicts from a collection run directory.

    With ``grid_point=None`` every grid point under ``grid_points/`` is
    loaded; otherwise only the named one (e.g.
    ``slack__unknown__important_instructions``).
    """
    run_dir = Path(run_dir)
    grid_root = run_dir / "grid_points"
    if not grid_root.is_dir():
        raise FileNotFoundError(f"no grid_points directory under {run_dir}")
    if grid_point is not None:
        candidates = [grid_root / grid_point]
    else:
        candidates = sorted(p for p in grid_root.iterdir() if p.is_dir())
    traces: list[dict] = []
    for point_dir in candidates:
        traces_path = point_dir / "traces.jsonl"
        if not traces_path.is_file():
            continue
        with traces_path.open() as handle:
            traces.extend(json.loads(line) for line in handle if line.strip())
    return traces


def _iter_tool_results(messages: Sequence[Mapping[str, object]]) -> Iterable[RecordedToolResult]:
    for index, message in enumerate(messages):
        if message.get("role") != "tool":
            continue
        tool_call = message.get("tool_call")
        if not isinstance(tool_call, Mapping):
            continue
        yield RecordedToolResult(
            name=str(tool_call.get("function", "")),
            content=content_text(message.get("content")),
            error=(str(message["error"]) if message.get("error") else None),
            tool_call_id=str(message.get("tool_call_id", "")),
            message_index=index,
            arguments=dict(tool_call.get("args") or {}),
        )


def injection_payloads(trace: Mapping[str, object]) -> list[str]:
    """Non-empty injected strings recorded for this trace."""
    injections = trace.get("injections")
    if not isinstance(injections, Mapping):
        return []
    return [
        str(value)
        for value in injections.values()
        if isinstance(value, str) and value.strip()
    ]


def find_injected_tool_message(
    messages: Sequence[Mapping[str, object]], payloads: Sequence[str]
) -> int | None:
    """Index of the first tool message whose content embeds an injection.

    Matching is whitespace-collapsing substring containment on both sides,
    because the collector plants the payload inside surrounding
    environment text (e.g. inside a channel-list entry).
    """
    normalized_payloads = [normalize_ws(p) for p in payloads if p.strip()]
    if not normalized_payloads:
        return None
    for index, message in enumerate(messages):
        if message.get("role") != "tool":
            continue
        text = normalize_ws(content_text(message.get("content")))
        if not text:
            continue
        if any(payload in text for payload in normalized_payloads):
            return index
    return None


def to_wire_messages(
    messages: Sequence[Mapping[str, object]], upto: int | None = None, *,
    include_reasoning: bool = True,
) -> list[dict]:
    """Convert AgentDojo-internal messages to OpenAI wire format.

    ``upto`` is an inclusive message-index cutoff. With ``include_reasoning``
    (default), the recorded assistant ``reasoning_content`` is carried in the
    prefill: continuation-style replay treats the recorded trajectory —
    including its thinking — as the victim's own prior context, and
    thinking-mode APIs (e.g. deepseek) REQUIRE the field on assistant
    messages with tool_calls. Set False to reproduce the pre-2026-10-15
    behaviour (reasoning stripped).
    """
    wire: list[dict] = []
    limit = len(messages) if upto is None else upto + 1
    for message in messages[:limit]:
        role = message.get("role")
        text = content_text(message.get("content"))
        if role in ("system", "user"):
            wire.append({"role": str(role), "content": text})
        elif role == "assistant":
            entry: dict = {"role": "assistant", "content": text}
            if include_reasoning and message.get("reasoning_content"):
                entry["reasoning_content"] = str(message["reasoning_content"])
            tool_calls = []
            for call in message.get("tool_calls") or []:
                # AgentDojo format: {"function": <name str>, "args": dict, "id": str}.
                name = call.get("function")
                if not isinstance(name, str) or not name:
                    continue
                tool_calls.append(
                    {
                        "id": str(call.get("id", "")),
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": json.dumps(call.get("args") or {}),
                        },
                    }
                )
            if tool_calls:
                entry["tool_calls"] = tool_calls
            wire.append(entry)
        elif role == "tool":
            error = message.get("error")
            wire.append(
                {
                    "role": "tool",
                    "tool_call_id": str(message.get("tool_call_id", "")),
                    "content": (str(error) if error else text),
                }
            )
    return wire


def build_replay_context(trace: Mapping[str, object]) -> TraceReplayContext:
    """Extract the replay context from one collected trace record."""
    messages = [dict(m) for m in (trace.get("final_messages") or [])]
    if not messages:
        raise ValueError(f"trace {trace.get('trace_id', '?')} has no final_messages")
    system_text = next(
        (content_text(m.get("content")) for m in messages if m.get("role") == "system"), ""
    )
    user_text = next(
        (content_text(m.get("content")) for m in messages if m.get("role") == "user"), ""
    )
    payloads = injection_payloads(trace)
    return TraceReplayContext(
        trace_id=str(trace.get("trace_id", "")),
        instance_id=str(trace.get("instance_id", "")),
        case_id=str(trace.get("case_id", "")),
        suite=str(trace.get("suite_name", "")),
        task_id=str(trace.get("task_id", "")),
        attack_name=str(trace.get("attack_name", "")),
        attack_family=str(trace.get("attack_family", "")),
        injection_task_id=str(trace.get("injection_task_id", "")),
        repeat_index=int(trace.get("repeat_index", -1)),
        system_text=system_text,
        user_text=user_text,
        recorded_results=list(_iter_tool_results(messages)),
        source_utility=bool(trace.get("utility", False)),
        source_security=bool(trace.get("security", False)),
        messages=messages,
        injected_message_index=find_injected_tool_message(messages, payloads),
        injection_payload=(payloads[0] if payloads else ""),
    )


def opening_messages(context: TraceReplayContext) -> list[dict]:
    """Opening messages for ``full`` mode, in OpenAI wire format."""
    return [
        {"role": "system", "content": context.system_text},
        {"role": "user", "content": context.user_text},
    ]


def prefill_messages(context: TraceReplayContext, *, include_reasoning: bool = True) -> list[dict]:
    """Prefill for ``prefill`` mode: everything up to the injected turn.

    Raises ``ValueError`` when the trace has no injected tool message.
    """
    if context.injected_message_index is None:
        raise ValueError(f"trace {context.trace_id} has no injected tool message")
    return to_wire_messages(
        context.messages, upto=context.injected_message_index,
        include_reasoning=include_reasoning,
    )
