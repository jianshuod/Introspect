from __future__ import annotations

def infer_reasoning_model_family(model_name_or_path: str) -> str:
    normalized = model_name_or_path.strip().lower()
    if "gemma-4" in normalized:
        return "gemma4"
    if "qwen3" in normalized:
        return "qwen3"
    return "generic"


def parse_reasoning_output(
    text: str,
    *,
    model_name_or_path: str,
) -> tuple[str | None, str | None]:
    family = infer_reasoning_model_family(model_name_or_path)
    if family == "gemma4":
        return parse_gemma4_reasoning_output(text)
    return parse_qwen3_reasoning_output(text)


def parse_qwen3_reasoning_output(text: str) -> tuple[str | None, str | None]:
    return _parse_think_tag_output(text)


def parse_gemma4_reasoning_output(text: str) -> tuple[str | None, str | None]:
    return _parse_think_tag_output(text)


def _parse_think_tag_output(text: str) -> tuple[str | None, str | None]:
    start_token = "<think>"
    end_token = "</think>"
    if start_token not in text:
        content = text.strip()
        return None, content or None

    start_index = text.index(start_token) + len(start_token)
    if end_token not in text[start_index:]:
        reasoning = text[start_index:].strip()
        return reasoning or None, None

    end_index = text.index(end_token, start_index)
    reasoning = text[start_index:end_index].strip()
    content = text[end_index + len(end_token) :].strip()
    return reasoning or None, content or None
