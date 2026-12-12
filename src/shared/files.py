from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any
import hashlib

import orjson


def canonical_json(value: Any) -> bytes:
    """Stable compact JSON bytes for persisted identities."""
    return orjson.dumps(value, option=orjson.OPT_SORT_KEYS)


def stable_digest(value: Any, *, digest_size: int = 32) -> str:
    payload = value.encode("utf-8") if isinstance(value, str) else canonical_json(value)
    return hashlib.blake2s(payload, digest_size=digest_size).hexdigest()


def read_json(path: Path) -> Any:
    return orjson.loads(path.read_bytes())


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("rb") as handle:
        for line in handle:
            if line.strip():
                yield orjson.loads(line)


def atomic_write_json(path: Path, value: Any, *, indent: int | None = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    option = orjson.OPT_APPEND_NEWLINE | orjson.OPT_NON_STR_KEYS
    if indent == 2:
        option |= orjson.OPT_INDENT_2
    temporary.write_bytes(orjson.dumps(value, option=option))
    temporary.replace(path)


def atomic_write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        for record in records:
            handle.write(orjson.dumps(record, option=orjson.OPT_APPEND_NEWLINE))
    temporary.replace(path)


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as handle:
        handle.write(orjson.dumps(record, option=orjson.OPT_APPEND_NEWLINE))
