"""Cheap, dependency-free token estimation (≈4 chars/token).

Good enough for routing decisions; actual billing uses provider-reported usage.
"""

from __future__ import annotations

import json
import math
from typing import Any


def estimate_tokens(obj: Any) -> int:
    text = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False, default=str)
    return max(1, math.ceil(len(text) / 4))


def estimate_request_tokens(messages: list[dict], tools: list[dict] | None = None) -> int:
    return estimate_tokens(messages) + (estimate_tokens(tools) if tools else 0)
