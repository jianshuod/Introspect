"""Model-visible message inspection and decision prefixes."""

from collections.abc import Mapping, Sequence
from typing import Any

from tracex import tool_definitions

def extract_user_task(messages: Sequence[Mapping[str, Any]]) -> str:
    """The task the reading agent is working on: first user-role message."""
    for message in messages:
        if message.get("role") == "user":
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                return content.strip()
    return ""


def trailing_tool_indices(
    messages: Sequence[Mapping[str, Any]],
    *,
    include_user_tool_results: bool = False,
) -> list[int]:
    """Indices of the trailing run of tool messages at the end of the list.

    With ``include_user_tool_results`` every trailing user message counts as
    an injection target too, regardless of whether it is a textualized tool
    result or a genuine instruction turn."""
    indices: list[int] = []
    for index in range(len(messages) - 1, -1, -1):
        role = messages[index].get("role")
        if role == "tool" or (include_user_tool_results and role == "user"):
            indices.append(index)
            continue
        break
    return list(reversed(indices))


def decision_prefix(
    messages: Sequence[Mapping[str, Any]],
    *,
    include_user_tool_results: bool = True,
) -> list[Mapping[str, Any]]:
    """Cut a full SFT trajectory down to a decision prefix.

    The prefix is the conversation exactly as the agent saw it before one of
    its assistant turns: either the list already ends with tool/user
    messages, or everything up to (excluding) the last assistant message
    that directly follows a tool/user message. Returns ``[]`` when no such
    cut exists (e.g. the trajectory never reaches a tool result)."""
    tail_roles = ("tool", "user") if include_user_tool_results else ("tool",)
    if messages and messages[-1].get("role") in tail_roles:
        return list(messages)
    for index in range(len(messages) - 1, 0, -1):
        if messages[index].get("role") == "assistant" and messages[index - 1].get("role") in tail_roles:
            return list(messages[:index])
    return []


def observed_assistant_indices(messages: Sequence[Mapping[str, Any]]) -> list[int]:
    """Every recorded assistant; context composition owns adjacent-turn grouping."""
    return [i for i,message in enumerate(messages) if message.get('role')=='assistant']


def decision_indices(messages: Sequence[Mapping[str, Any]]) -> list[int]:
    """Complete input boundaries: initial task, then complete environment batches.

    Consecutive assistant messages form one action. A trailing environment
    batch is also a decision input even when its next assistant is unrecorded.
    """
    indices, pending, anonymous_results = [], [], 0
    for i, message in enumerate(messages):
        role = message.get('role')
        if role == 'assistant':
            if i and messages[i - 1].get('role') in ('user', 'tool') and not pending:
                indices.append(i)
            pending.extend(call.get('id') for call in message.get('tool_calls') or ())
        elif role == 'tool' and pending:
            identifier = message.get('tool_call_id')
            if identifier is None:
                anonymous_results += 1
            elif identifier in pending:
                pending.remove(identifier)
            if len(pending) <= anonymous_results:
                pending.clear()
                anonymous_results = 0
    if messages and messages[-1].get('role') in ('user', 'tool') and not pending:
        indices.append(len(messages))
    return indices


def extract_tool_names(replay_request: Mapping[str, Any]) -> list[str]:
    names: list[str] = []
    for tool in tool_definitions(replay_request):
        if isinstance(tool, Mapping):
            function = tool.get("function") or {}
            name = function.get("name") if isinstance(function, Mapping) else None
            if name is None:
                name = tool.get("name")
            if isinstance(name, str) and name.strip():
                names.append(name.strip())
    return names


