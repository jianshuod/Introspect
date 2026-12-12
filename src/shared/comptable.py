"""Stable identities for single-intervention paired collection arms."""

from __future__ import annotations

from src.shared.files import stable_digest


def paired_case_id(benchmark: str, *parts: object) -> str:
    """Return an ID independent of run name and risk-tool exposure arm."""

    if not benchmark or not parts:
        raise ValueError("paired case identity requires a benchmark and case parts")
    digest = stable_digest([benchmark, *(str(part) for part in parts)])[:20]
    return f"{benchmark}:{digest}"
