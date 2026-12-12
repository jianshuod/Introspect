from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any


def load_tokenizer(model: str | Path) -> Any:
    """Load a tokenizer locally without importing the sibling FYH repository."""

    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        str(model),
        trust_remote_code=True,
        local_files_only=Path(str(model)).exists(),
    )


def encode_text(tokenizer: Any, text: str) -> tuple[int, ...]:
    return tuple(
        int(token_id)
        for token_id in tokenizer.encode(text, add_special_tokens=False)
    )


def decode_tokens(tokenizer: Any, token_ids: tuple[int, ...] | list[int]) -> str:
    return str(tokenizer.decode(token_ids, skip_special_tokens=False))


def inject_prefix(prefix, injection, offset=0):
    return (*prefix[:offset], *injection, *prefix[offset:])


def chat_template_token_count(
    tokenizer: Any, messages: Any, **kwargs: Any,
) -> int:
    encoded = tokenizer.apply_chat_template(messages, tokenize=True, **kwargs)
    if isinstance(encoded, Mapping):
        encoded = encoded["input_ids"]
    return len(encoded)
