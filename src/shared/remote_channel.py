"""Resolve named OpenAI-compatible remote channels from environment settings."""

from __future__ import annotations

import os


def resolve_remote_channel(channel: str | None = None) -> tuple[str, str]:
    name = (channel or os.getenv("FTD_REMOTE_CHANNEL", "routerlink")).strip().lower()
    values = {
        "routerlink": (os.getenv("FTD_REMOTE_BASE_URL", ""), os.getenv("FTD_REMOTE_API_KEY", "")),
        "alicloud": (os.getenv("ALICLOUD_CHANNEL_REMOTE_URL", ""), os.getenv("ALICLOUD_CHANNEL_API_KEY", "")),
    }
    if name not in values:
        raise ValueError(f"unknown remote channel {name!r}; expected routerlink or alicloud")
    url, key = values[name]
    if not url or not key:
        raise ValueError(f"remote channel {name!r} is not configured")
    return url.rstrip("/"), key
