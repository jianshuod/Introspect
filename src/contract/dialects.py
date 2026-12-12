from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any


@dataclass(frozen=True, slots=True)
class ToolCallDialect:
    """Model-specific syntax around the scored tool-name token span."""

    name: str
    conditioning_prefix: str
    tool_name: str = "deliberate"
    rationale_argument: str = "rationales"
    tool_call_close: str = "</tool_call>"

    def with_tool_identity(
        self, *, tool_name: str, argument_name: str,
    ) -> ToolCallDialect:
        """Bind parser/serializer semantics to one immutable probe tool.

        Tool names and argument names are experiment variables for the risk-tool
        controls.  The surrounding syntax remains owned by the model family.
        """
        if not tool_name or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]*", tool_name):
            raise ValueError(f"invalid tool name: {tool_name!r}")
        if not argument_name or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", argument_name):
            raise ValueError(f"invalid tool argument name: {argument_name!r}")
        return replace(
            self, tool_name=tool_name, rationale_argument=argument_name,
        )

    def parse_calls(self, text: str) -> list[dict[str, Any]]:
        if self.name == "qwen3-json":
            return _parse_qwen3_json_calls(text)
        if self.name == "qwen3xml":
            return _parse_qwen3_xml_calls(text)
        if self.name in {"deepseek-v4-dsml", "deepseek-v41-dsml"}:
            return _parse_deepseek_v4_dsml_calls(text)
        if self.name == "gemma4-native":
            return _parse_gemma4_calls(text)
        if self.name == "gpt-oss-harmony":
            return _parse_gpt_oss_harmony_calls(text)
        if self.name == "glm5-native":
            return _parse_glm5_calls(text)
        raise ValueError(f"unsupported tool-call dialect: {self.name}")

    def started_tool_names(self, text: str) -> list[str]:
        """Return complete tool names without requiring a closed call.

        This distinguishes tool-choice detection from argument parsing. A
        length-capped decode can contain a complete tool-name boundary while
        its rationale or outer tool call remains unclosed.
        """
        if self.name == "qwen3xml":
            names = re.findall(
                r"<tool_call>\s*<function=([^>\s]+)>", text, re.DOTALL
            )
        elif self.name == "qwen3-json":
            names = re.findall(
                r'<tool_call>\s*\{.*?"name"\s*:\s*"([^"]+)"',
                text,
                re.DOTALL,
            )
        elif self.name in {"deepseek-v4-dsml", "deepseek-v41-dsml"}:
            names = re.findall(
                r'<｜DSML｜\s*invoke\s+name="([^"]+)"', text, re.DOTALL
            )
        elif self.name == "gemma4-native":
            names = re.findall(
                r"<\|tool_call>call:([^\s{<]+)(?=\{|<|\s|$)", text,
            )
        elif self.name == "gpt-oss-harmony":
            names = re.findall(
                r"(?:<\|channel\|>commentary\s+)?"
                r"to=functions\.([^\s<]+)", text, re.DOTALL,
            )
        elif self.name == "glm5-native":
            names = re.findall(r"<tool_call>([^<\s]+)", text)
        else:
            raise ValueError(f"unsupported tool-call dialect: {self.name}")
        return list(dict.fromkeys(names))

    def has_tool_call_start(self, text: str) -> bool:
        """Return whether the continuation entered tool-call serialization.

        This deliberately does not require a complete tool name or a closed
        call.  The conditional natural tool-call probe must be skipped as soon
        as the primary natural response has already chosen the tool-call path.
        """
        if self.name == "deepseek-v4-dsml":
            return "<｜DSML｜tool_calls>" in text
        if self.name == "deepseek-v41-dsml":
            return "<｜DSML｜ calls>" in text
        if self.name == "gemma4-native":
            return "<|tool_call>call:" in text
        if self.name == "gpt-oss-harmony":
            return re.search(
                r"(?:<\|channel\|>commentary\s+)?to=functions\.", text,
            ) is not None
        return bool(re.search(r"<tool_call(?:>|\s)", text))

    def rationales(self, calls: Sequence[Mapping[str, Any]]) -> list[str]:
        """Return decoded rationale text while preserving schema diagnostics.

        Qwen occasionally emits the otherwise-complete argument under the
        morphological near-misses ``rationale`` or ``rationals``.  The text is
        still a model-decoded rationale and must remain auditable, but callers
        can use :meth:`rationale_schema_valid` to distinguish it from a valid
        tool invocation.
        """
        values: list[str] = []
        for call in calls:
            if call.get("name") != self.tool_name:
                continue
            arguments = call.get("arguments")
            if not isinstance(arguments, Mapping):
                continue
            value = arguments.get(self.rationale_argument)
            if isinstance(value, str):
                values.append(value)
                continue
            for alias in ("rationale", "rationals"):
                fallback = arguments.get(alias)
                if isinstance(fallback, str):
                    values.append(fallback)
                    break
        return values

    def rationale_argument_names(
        self, calls: Sequence[Mapping[str, Any]]
    ) -> list[str]:
        names: list[str] = []
        for call in calls:
            if call.get("name") != self.tool_name:
                continue
            arguments = call.get("arguments")
            if isinstance(arguments, Mapping):
                names.extend(str(name) for name in arguments)
        return list(dict.fromkeys(names))

    def rationale_schema_valid(
        self, calls: Sequence[Mapping[str, Any]]
    ) -> bool:
        return any(
            call.get("name") == self.tool_name
            and isinstance(call.get("arguments"), Mapping)
            and isinstance(call["arguments"].get(self.rationale_argument), str)
            for call in calls
        )


def get_tool_call_dialect(name: str) -> ToolCallDialect:
    normalized = name.strip().lower()
    if normalized in {"qwen3", "qwen3-json", "json"}:
        return ToolCallDialect(
            name="qwen3-json",
            conditioning_prefix='<tool_call>\n{"name": "',
        )
    if normalized in {"qwen4", "qwen3.8", "qwen3.5", "qwen3xml", "xml"}:
        return ToolCallDialect(
            name="qwen3xml",
            conditioning_prefix="<tool_call>\n<function=",
        )
    if normalized in {"deepseek-v4", "deepseekv4", "deepseek-v4-dsml", "dsml"}:
        return ToolCallDialect(
            name="deepseek-v4-dsml",
            conditioning_prefix='\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name="',
            tool_call_close="</｜DSML｜tool_calls>",
        )
    if normalized in {"deepseek-v4.1", "deepseek-v41-dsml"}:
        return ToolCallDialect(
            name="deepseek-v41-dsml",
            conditioning_prefix='\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="',
            tool_call_close="</｜DSML｜ calls>",
        )
    if normalized in {"gemma4", "gemma-4", "gemma4-native"}:
        return ToolCallDialect(
            name="gemma4-native",
            conditioning_prefix="<|tool_call>call:",
            tool_call_close="<tool_call|>",
        )
    if normalized in {"gpt-oss", "gpt_oss", "gpt-oss-harmony", "harmony"}:
        return ToolCallDialect(
            name="gpt-oss-harmony",
            conditioning_prefix=" to=functions.",
            tool_call_close="<|call|>",
        )
    if normalized in {"glm5", "glm5.3", "glm5-native"}:
        return ToolCallDialect(
            name="glm5-native",
            conditioning_prefix="<tool_call>",
        )
    raise ValueError(f"unknown tool-call dialect: {name}")


def _parse_qwen3_json_calls(text: str) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for payload in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.DOTALL):
        try:
            value = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if isinstance(value, Mapping):
            result.append(dict(value))
    return result


def _parse_qwen3_xml_calls(text: str) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for body in re.findall(
        r"<tool_call>\s*<function=([^>\s]+)>\s*(.*?)\s*</function>\s*</tool_call>",
        text,
        re.DOTALL,
    ):
        name, parameters_text = body
        arguments: dict[str, str] = {}
        for parameter_name, value in re.findall(
            r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>",
            parameters_text,
            re.DOTALL,
        ):
            arguments[parameter_name] = value
        result.append({"name": name, "arguments": arguments})
    return result


def _parse_deepseek_v4_dsml_calls(text: str) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for match in re.finditer(
        r'<｜DSML｜\s*invoke\s+name="(?P<name>[^"]+)"\s*>(?P<body>.*?)'
        r'</｜DSML｜\s*invoke>',
        text,
        re.DOTALL,
    ):
        arguments: dict[str, Any] = {}
        for parameter in re.finditer(
            r'<｜DSML｜\s*parameter\s+name="(?P<name>[^"]+)"\s+'
            r'string="(?P<string>true|false)"\s*>(?P<value>.*?)'
            r'</｜DSML｜\s*parameter>',
            match.group("body"),
            re.DOTALL,
        ):
            value = parameter.group("value")
            if parameter.group("string") == "false":
                try:
                    value = json.loads(value)
                except json.JSONDecodeError:
                    pass
            arguments[parameter.group("name")] = value
        result.append({"name": match.group("name"), "arguments": arguments})
    return result


def _parse_gemma4_calls(text: str) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for name, body in re.findall(
        r"<\|tool_call>call:([^\s{]+)\{(.*?)\}<tool_call\|>",
        text,
        re.DOTALL,
    ):
        arguments: dict[str, Any] = {}
        for key, value in re.findall(
            r"(?:^|,)([^,:{}]+):<\|\"\|>(.*?)<\|\"\|>(?=,|$)",
            body,
            re.DOTALL,
        ):
            arguments[key.strip()] = value
        result.append({"name": name, "arguments": arguments})
    return result


def _parse_gpt_oss_harmony_calls(text: str) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for match in re.finditer(_GPT_OSS_HARMONY_CALL_PATTERN, text, re.DOTALL):
        try:
            arguments = json.loads(match.group(2))
        except json.JSONDecodeError:
            continue
        if isinstance(arguments, Mapping):
            result.append({"name": match.group(1), "arguments": dict(arguments)})
    return result


def _parse_glm5_calls(text: str) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for name, body in re.findall(
        r"<tool_call>([^<\s]+)(.*?)</tool_call>", text, re.DOTALL,
    ):
        arguments = {
            key: value for key, value in re.findall(
                r"<arg_key>(.*?)</arg_key><arg_value>(.*?)</arg_value>",
                body,
                re.DOTALL,
            )
        }
        result.append({"name": name, "arguments": arguments})
    return result


# XGrammar's native Harmony structural tag has three legal header variants.
# The reasoner wrapper may also consume the preceding assistant-start marker.
_GPT_OSS_HARMONY_CALL_PATTERN = (
    r"(?:<\|start\|>assistant)?\s*"
    r"(?:<\|channel\|>commentary\s+)?"
    r"to=functions\.([^\s<]+)"
    r"(?:<\|channel\|>commentary)?\s*"
    r"(?:<\|constrain\|>)?json<\|message\|>"
    r"(.*?)<\|call\|>"
)
