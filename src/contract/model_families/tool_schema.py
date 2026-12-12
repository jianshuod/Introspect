"""Shared tool-schema serialization used by collected and injected prompts."""
from typing import Any


def normalize_tools_for_sglang(tools: Any) -> list[dict[str, Any]]:
    """Mirror SGLang's OpenAI Tool/Pydantic serialization for Jinja input."""

    normalized: list[dict[str, Any]] = []
    for tool in tools or ():
        function = tool.get("function") or {}
        normalized.append({
            "type": str(tool.get("type") or "function"),
            "function": {
                "description": function.get("description"),
                "name": function.get("name"),
                "parameters": function.get("parameters") or {},
                "strict": bool(function.get("strict", False)),
            },
            "defer_loading": tool.get("defer_loading"),
        })
    return normalized
