"""Dependency-free loading and redaction helpers for the repository `.env`."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path

from src.shared.format_helper import csv_values

ROOT_ENV = Path(__file__).resolve().parents[2] / ".env"


def load_env(path: Path = ROOT_ENV, *, override: bool = False) -> dict[str, str]:
    """Load simple dotenv assignments without adding a python-dotenv dependency."""
    path = Path(path)
    if not path.is_file():
        return {}
    loaded: dict[str, str] = {}
    for number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            raise ValueError(f"{path}:{number}: expected KEY=VALUE")
        key, value = line.split("=", 1)
        key = key.strip()
        if not key or not key.replace("_", "").isalnum() or key[0].isdigit():
            raise ValueError(f"{path}:{number}: invalid environment key {key!r}")
        value = _value(value.strip())
        if override or key not in os.environ:
            os.environ[key] = value
        loaded[key] = value
    return loaded


def env_file_from_argv(argv: Sequence[str] | None, *, default: Path = ROOT_ENV) -> Path:
    values = list(argv or ())
    for index, value in enumerate(values):
        if value == "--env-file":
            if index + 1 >= len(values):
                raise ValueError("--env-file requires a path")
            return Path(values[index + 1])
        if value.startswith("--env-file="):
            return Path(value.split("=", 1)[1])
    return default


def csv_env(name: str) -> tuple[str, ...]:
    return csv_values(os.getenv(name, ""))


def configured_secret(name: str, environment: Mapping[str, str] | None = None) -> bool:
    value = (environment or os.environ).get(name, "").strip()
    return secret_value_configured(value)


def secret_value_configured(value: str | None) -> bool:
    value = (value or "").strip()
    return bool(value and value.upper() not in {"EMPTY", "CHANGEME", "YOUR_API_KEY"})


def _value(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        value = value[1:-1]
    if " #" in value and not value.startswith(('"', "'")):
        value = value.split(" #", 1)[0].rstrip()
    return value.replace("\\n", "\n")
