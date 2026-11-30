"""Cost-based router.

Two steps per request:

1. **Classify** how much capability the request needs (tier 1-3) from cheap,
   explainable signals: prompt size, agent-loop depth, reasoning keywords and
   number of distinct asks. Callers can raise the floor with a header.
2. **Select** the cheapest eligible model: tier >= required, supports tools if
   tools are present, fits the context window, breaker closed, provider
   credentials present, and estimated cost under the per-request ceiling.
   Remaining candidates (sorted by cost) become the fallback chain.

Budget pressure: once daily spend passes 80% of the budget the router caps the
required tier at 1; at 100% it refuses.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from .catalog import Catalog, ModelSpec
from .tokens import estimate_request_tokens

REASONING_PATTERNS = [
    r"\banaly[sz]e\b",
    r"\bcompare\b",
    r"\btrade-?offs?\b",
    r"\bstep[- ]by[- ]step\b",
    r"\bplan\b",
    r"\bdesign\b",
    r"\bexplain why\b",
    r"\bdebug\b",
    r"\bprove\b",
    r"\broot cause\b",
    r"\bstrategy\b",
]
_REASONING_RE = [re.compile(p, re.I) for p in REASONING_PATTERNS]


class BudgetExceeded(Exception):
    pass


class NoEligibleModel(Exception):
    pass


@dataclass
class Classification:
    tier: int
    signals: dict[str, int]
    input_tokens_est: int


@dataclass
class RouteDecision:
    chain: list[ModelSpec]  # chosen model first, then fallbacks
    required_tier: int
    signals: dict[str, int]
    input_tokens_est: int
    est_cost_usd: float
    reason: str

    @property
    def model(self) -> ModelSpec:
        return self.chain[0]


@dataclass
class CircuitBreaker:
    failures_to_open: int = 3
    cooldown_s: float = 60.0
    _failures: dict[str, int] = field(default_factory=dict)
    _opened_at: dict[str, float] = field(default_factory=dict)

    def is_open(self, model_id: str) -> bool:
        opened = self._opened_at.get(model_id)
        if opened is None:
            return False
        if time.monotonic() - opened >= self.cooldown_s:
            # half-open: allow one trial request
            self._opened_at.pop(model_id, None)
            self._failures[model_id] = self.failures_to_open - 1
            return False
        return True

    def record_success(self, model_id: str) -> None:
        self._failures.pop(model_id, None)
        self._opened_at.pop(model_id, None)

    def record_failure(self, model_id: str) -> None:
        n = self._failures.get(model_id, 0) + 1
        self._failures[model_id] = n
        if n >= self.failures_to_open:
            self._opened_at[model_id] = time.monotonic()


def _last_user_text(messages: list[dict]) -> str:
    for m in reversed(messages):
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, str):
                return c
            if isinstance(c, list):
                return " ".join(p.get("text", "") for p in c if isinstance(p, dict))
    return ""


def classify(messages: list[dict], tools: list[dict] | None = None) -> Classification:
    text = _last_user_text(messages)
    tokens = estimate_request_tokens(messages, tools)
    tool_turns = sum(1 for m in messages if m.get("role") == "tool")

    signals = {
        "long_context": int(tokens > 8_000) + int(tokens > 50_000),
        "deep_agent_loop": int(tool_turns >= 6),
        "reasoning_keywords": min(1, sum(1 for r in _REASONING_RE if r.search(text))),
        "multi_ask": int(text.count("?") >= 3),
    }
    # EXPERIMENT: aggressive. A request needs two signals, not one, to leave tier 1.
    tier = max(1, min(3, sum(signals.values())))
    return Classification(tier=tier, signals=signals, input_tokens_est=tokens)


class Router:
    def __init__(self, catalog: Catalog, *, live: bool = True):
        self.catalog = catalog
        self.live = live
        p = catalog.policy
        self.breaker = CircuitBreaker(p.breaker_failures, p.breaker_cooldown_s)

    def _credentials_ok(self, m: ModelSpec) -> bool:
        if not self.live:
            return True  # mock mode: every model is "reachable"
        return bool(self.catalog.providers[m.provider].api_key)

    def route(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        *,
        requested_model: str = "auto",
        min_tier: int | None = None,
        max_cost_usd: float | None = None,
        spent_today_usd: float = 0.0,
    ) -> RouteDecision:
        policy = self.catalog.policy
        cls = classify(messages, tools)
        out_est = policy.expected_output_tokens
        ceiling = min(max_cost_usd or policy.max_cost_per_request_usd, policy.max_cost_per_request_usd)

        if spent_today_usd >= policy.daily_budget_usd:
            raise BudgetExceeded(
                f"daily budget ${policy.daily_budget_usd:.2f} exhausted (spent ${spent_today_usd:.4f})"
            )

        # Explicit model: honour it, fall back to the cost-ordered pool if it fails.
        if requested_model not in ("auto", "", None):
            pinned = self.catalog.get(requested_model)
            if pinned is None:
                raise NoEligibleModel(f"unknown model {requested_model!r}")
            rest = sorted(
                (m for m in self.catalog.models if m.id != pinned.id and m.tier >= pinned.tier),
                key=lambda m: m.cost(cls.input_tokens_est, out_est),
            )
            return RouteDecision(
                chain=[pinned, *[m for m in rest if self._credentials_ok(m)]],
                required_tier=pinned.tier,
                signals=cls.signals,
                input_tokens_est=cls.input_tokens_est,
                est_cost_usd=pinned.cost(cls.input_tokens_est, out_est),
                reason=f"pinned:{pinned.id}",
            )

        required = max(cls.tier, min_tier or 1)
        reason_bits = [f"classified tier {cls.tier}"]
        if min_tier and min_tier > cls.tier:
            reason_bits.append(f"floor raised to {min_tier} by caller")
        if spent_today_usd >= 0.8 * policy.daily_budget_usd and required > 1:
            required = 1
            reason_bits.append("budget pressure (>80% of daily) -> tier 1")

        def eligible(m: ModelSpec, tier: int) -> bool:
            return (
                m.tier >= tier
                and (m.supports_tools or not tools)
                and m.context_window >= cls.input_tokens_est + out_est
                and self._credentials_ok(m)
                and not self.breaker.is_open(m.id)
            )

        pool = sorted(
            (m for m in self.catalog.models if eligible(m, required)),
            key=lambda m: (m.cost(cls.input_tokens_est, out_est), -m.tier),
        )
        affordable = [m for m in pool if m.cost(cls.input_tokens_est, out_est) <= ceiling]

        if not affordable:
            # Downgrade: cheapest model of ANY tier that fits the ceiling.
            fallback_pool = sorted(
                (m for m in self.catalog.models if eligible(m, 1)),
                key=lambda m: m.cost(cls.input_tokens_est, out_est),
            )
            affordable = [m for m in fallback_pool if m.cost(cls.input_tokens_est, out_est) <= ceiling]
            if not affordable:
                raise NoEligibleModel(f"no model can serve ~{cls.input_tokens_est} tokens under ${ceiling:.4f}")
            reason_bits.append(f"downgraded to fit ${ceiling:.4f} ceiling")

        chosen = affordable[0]
        reason_bits.append(f"cheapest eligible: {chosen.id}")
        return RouteDecision(
            chain=affordable,
            required_tier=required,
            signals=cls.signals,
            input_tokens_est=cls.input_tokens_est,
            est_cost_usd=chosen.cost(cls.input_tokens_est, out_est),
            reason="; ".join(reason_bits),
        )
