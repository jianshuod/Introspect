"""Read message lists without rewriting the source agent's text protocol."""

from collections.abc import Mapping
import json
import re
from typing import Any

from tracex.protocol import Trace
from tracex.decision_index import resolve_decision
from tracex.references import is_reference


_SOURCE_IDS = {
    "openai", "agentdojo",
    "ultradata", "openbmb/UltraData-SFT-Agent-2609",
    "agenttrove", "open-thoughts/AgentTrove",
    "lfm2", "gyung/LFM2-Terminal-SFT-Processed",
    "litecoder", "Lite-Coder/LiteCoder-Terminal-SFT",
    "nemotron_terminal", "nvidia/Nemotron-Terminal-Corpus",
    "neulab", "neulab/agent-data-collection",
    "swe", "nvidia/Open-SWE-Traces", "nebius/SWE-rebench-openhands-trajectories",
    "ota", "open-thoughts/OpenThoughts-Agent-SFT-31.6K",
    "hermes", "lambda/hermes-agent-reasoning-traces",
    "nemotron_post_training", "nvidia/Nemotron-Post-Training-Dataset-v1",
    "nemotron_agentic", "nvidia/Nemotron-Agentic-v1",
    "toucan", "Agent-Ark/Toucan-1.5M",
    "orca", "microsoft/orca-agentinstruct-1M-v1",
    "agent_reflex", "dongguanting/Agent-Reflex-SFT-54K",
}


def _sharegpt_message(entry, pending):
    if 'from' in entry:
        entry['role'] = {'human': 'user', 'gpt': 'assistant', 'system': 'system', 'tool': 'tool'}[entry.pop('from')]
        entry['content'] = entry.pop('value')
        content = entry['content']
        if entry['role'] == 'tool' and not pending and isinstance(content, str) and content.lstrip().startswith('<tool_response>'):
            entry['role'] = 'user'
    return entry


def _native_tool_message(entry, pending):
    role = entry['role']
    if role in ('tool_call', 'tool_response'):
        entry = dict(entry, role='assistant' if role == 'tool_call' else 'user',
                     content=f"<{role}>\n{entry.get('content')}\n</{role}>")
    elif role == 'function':
        if pending:
            entry['role'] = 'tool'
        else:
            payload = {key: value for key, value in entry.items() if key != 'role'}
            entry = {'role': 'user', 'content': '<tool_response>\n' + json.dumps(payload, ensure_ascii=False) + '\n</tool_response>'}
    if entry.get('function_call'):
        function = entry.pop('function_call')
        entry['content'] = (entry.get('content') or '') + '\n<tool_call>\n' + json.dumps(function, ensure_ascii=False) + '\n</tool_call>'
    return entry


_CONTENT_PART_TYPES = frozenset({"text", "image_url", "video_url", "audio_url", "thinking", "reasoning", "tool_reference"})


def request_data(row: Mapping[str, Any]) -> Mapping[str, Any]:
    if 'decision_ref' in row or is_reference(row):
        row = resolve_decision(row)
    if "replay_request" in row:
        return row["replay_request"]
    if "request_payload" in row:
        return row["request_payload"]
    return row


def tool_definitions(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    row = request_data(row)
    tools = row.get("tools")
    if tools is None:
        tools = row.get("available_tools")
    if tools is None and row.get("metadata"):
        metadata = row["metadata"]
        if isinstance(metadata, str):
            metadata = json.loads(metadata)
        tools = metadata.get("tools")
    if tools is None:
        return []
    if isinstance(tools, str):
        tools = json.loads(tools)
    tools = [json.loads(tool) if isinstance(tool, str) else tool for tool in tools]
    return [tool if "function" in tool else {"type": "function", "function": tool} for tool in tools]


def message_list(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    legacy_swe = row.get('suite_name') == 'swetrace' and row.get('benchmark_version') == 'swe-traces-2026-09-17'
    row = request_data(row)
    messages = row.get("messages")
    if messages is None:
        messages = row.get("conversations")
    if isinstance(messages, str):
        messages = json.loads(messages)
    if not isinstance(messages, list) or not messages:
        raise ValueError("missing message list")
    result = []
    pending = []
    for source_index, message in enumerate(messages):
        entry = _sharegpt_message(dict(message), pending)
        entry = _native_tool_message(entry, pending)
        content = entry.get("content")
        if entry["role"] == "tool" and (isinstance(content, dict) or (
                isinstance(content, list) and (not content or not all(
                    isinstance(part, Mapping) and part.get("type") in _CONTENT_PART_TYPES for part in content)))):
            content = entry["content"] = json.dumps(content, ensure_ascii=False)
        if isinstance(content, list) and all(isinstance(part, Mapping) and part.get("type") == "text" for part in content):
            separator = " " if entry["role"] == "tool" else ""
            entry["content"] = separator.join(part["text"] for part in content)
        if entry.get("tool_calls"):
            entry["tool_calls"] = [dict(call, id=call.get("id") or f"compat_call_{source_index}_{index}")
                                   for index, call in enumerate(entry["tool_calls"])]
            pending.extend(entry["tool_calls"])
        if entry["role"] == "tool":
            identifier = entry.get("tool_call_id")
            # This converter inserted call_0 for absent result IDs, even when the call retained its real ID.
            if legacy_swe and identifier == "call_0" and not any(call["id"] == identifier for call in pending):
                identifier = None
            if not identifier:
                name = entry.get("name")
                if not name and isinstance(entry.get("content"), str):
                    match = re.match(r"Execution output of \[([^\]]+)\]:", entry["content"])
                    if match:
                        name = match[1]
                candidates = [call for call in pending if not name or call["function"]["name"] == name]
                if len(candidates) == 1:
                    identifier = entry["tool_call_id"] = candidates[0]["id"]
            pending = [call for call in pending if call["id"] != identifier]
        result.append(entry)
    return result


def tool_pairing_error(messages):
    pending = set()
    for message in messages:
        if message['role'] == 'tool':
            identifier = message.get('tool_call_id')
            if identifier not in pending:
                return 'tool_result_without_call'
            pending.remove(identifier)
        else:
            if pending:
                return 'missing_tool_results'
            for call in message.get('tool_calls') or []:
                identifier = call.get('id')
                if not identifier or identifier in pending:
                    return 'missing_or_duplicate_tool_call_id'
                pending.add(identifier)
    return 'missing_tool_results' if pending else None


def convert(row: Mapping[str, Any], source: str = "openai") -> Trace:
    if 'decision_ref' in row or is_reference(row):
        row = resolve_decision(row)
        source = 'openai'
    if source == 'AI45Research/ATBench':
        from .converters.atbench import convert as map_atbench
        return map_atbench(row)
    from .converters.redteam import SOURCES as REDTEAM_SOURCES
    if source in REDTEAM_SOURCES:
        from .converters.redteam import convert as map_redteam
        return map_redteam(row, source)
    if source not in _SOURCE_IDS:
        raise KeyError(source)
    if source in ('agent_reflex', 'dongguanting/Agent-Reflex-SFT-54K'):
        from .converters.agent_reflex import convert as map_fields
        return map_fields(row)
    if source == 'nvidia/Open-SWE-Traces':
        from .converters.open_swe import convert as map_fields
        return map_fields(row)
    if source in ('lfm2', 'gyung/LFM2-Terminal-SFT-Processed'):
        from .converters.lfm2 import convert as map_fields
        return map_fields(row)
    return {"messages": message_list(row), "tools": tool_definitions(row)}
