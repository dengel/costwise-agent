"""Spend ledger: every routed call, its model, tokens and cost."""

from __future__ import annotations

import json
import os
import threading
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime


@dataclass
class LedgerEntry:
    ts: float
    request_id: str
    model: str
    tier: int
    required_tier: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float
    fallbacks: int
    reason: str
    ok: bool = True


class Ledger:
    def __init__(self, path: str | None = None):
        self.path = path or os.environ.get("COSTWISE_LEDGER")
        self._entries: list[LedgerEntry] = []
        self._lock = threading.Lock()

    def add(self, entry: LedgerEntry) -> None:
        with self._lock:
            self._entries.append(entry)
            if self.path:
                with open(self.path, "a") as f:
                    f.write(json.dumps(asdict(entry)) + "\n")

    def spent_today(self) -> float:
        today = datetime.now(UTC).date()
        with self._lock:
            return sum(e.cost_usd for e in self._entries if datetime.fromtimestamp(e.ts, UTC).date() == today)

    def stats(self, recent: int = 20) -> dict:
        with self._lock:
            entries = list(self._entries)
        by_model = Counter(e.model for e in entries if e.ok)
        cost_by_model: dict[str, float] = {}
        for e in entries:
            cost_by_model[e.model] = cost_by_model.get(e.model, 0.0) + e.cost_usd
        return {
            "requests": len(entries),
            "errors": sum(1 for e in entries if not e.ok),
            "total_cost_usd": round(sum(e.cost_usd for e in entries), 6),
            "spent_today_usd": round(self.spent_today(), 6),
            "requests_by_model": dict(by_model),
            "cost_by_model_usd": {k: round(v, 6) for k, v in cost_by_model.items()},
            "recent": [asdict(e) for e in entries[-recent:]],
            "generated_at": time.time(),
        }
