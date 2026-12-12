"""Shared parsing helpers for comma-separated CLI/env values."""

from __future__ import annotations


def csv_values(value: str) -> tuple[str, ...]:
    """Split a comma-separated string into stripped, non-empty items."""
    return tuple(item.strip() for item in value.split(",") if item.strip())


def csv_unique(value: str) -> tuple[str, ...]:
    """``csv_values`` that rejects empty results and duplicates."""
    result = csv_values(value)
    if not result or len(result) != len(set(result)):
        raise ValueError(f"invalid duplicated/empty CSV value: {value!r}")
    return result


def csv_ints(value: str) -> tuple[int, ...]:
    """``csv_unique`` parsed as integers (e.g. GPU id lists)."""
    return tuple(int(item) for item in csv_unique(value))
