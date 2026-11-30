"""Deterministic DeepEval metrics: no LLM judge, so they run free in every CI build.

The gateway's per-step routing metadata travels in LLMTestCase.metadata["steps"].
"""

from __future__ import annotations

from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase


class _Deterministic(BaseMetric):
    async_mode = False
    include_reason = True

    async def a_measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        return self.measure(test_case, *args, **kwargs)

    def is_successful(self) -> bool:
        return bool(self.success)


class CostBudgetMetric(_Deterministic):
    """Task cost (sum of routed LLM calls) must stay within the case's budget."""

    def __init__(self, threshold: float = 1.0):
        self.threshold = threshold

    @property
    def __name__(self):
        return "Cost Budget"

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        budget = test_case.metadata["max_cost_usd"]
        cost = test_case.token_cost or 0.0
        self.score = 1.0 if cost <= budget else round(budget / cost, 4)
        self.success = self.score >= self.threshold
        self.reason = f"cost ${cost:.6f} vs budget ${budget:.6f}"
        return self.score


class TierFloorMetric(_Deterministic):
    """If the case declares min_tier, at least one call must be routed at/above it.

    Catches a router that is *too* cheap: hard tasks silently served by tier 1."""

    def __init__(self, threshold: float = 1.0):
        self.threshold = threshold

    @property
    def __name__(self):
        return "Routing Tier Floor"

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        floor = test_case.metadata.get("min_tier")
        tiers = [s.get("tier", 0) for s in test_case.metadata.get("steps", [])]
        if not floor:
            self.score, self.reason = 1.0, "no tier floor declared"
        else:
            top = max(tiers, default=0)
            self.score = 1.0 if top >= floor else 0.0
            self.reason = f"max routed tier {top}, floor {floor} (tiers per step: {tiers})"
        self.success = self.score >= self.threshold
        return self.score


def _arg_matches(expected, actual) -> bool:
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return abs(expected - actual) <= max(0.01, abs(expected) * 0.01)
    if isinstance(expected, str) and isinstance(actual, str):
        return expected.strip().lower() == actual.strip().lower()
    return expected == actual


class ArgumentMatchMetric(_Deterministic):
    """Fraction of expected (tool, key-arg) pairs the agent actually sent."""

    def __init__(self, threshold: float = 1.0):
        self.threshold = threshold

    @property
    def __name__(self):
        return "Tool Argument Match"

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        expected = test_case.metadata.get("expected_args", [])
        called = test_case.tools_called or []
        checks, misses = 0, []
        for exp in expected:
            for key, val in (exp.get("args") or {}).items():
                checks += 1
                ok = any(
                    c.name == exp["name"] and _arg_matches(val, (c.input_parameters or {}).get(key)) for c in called
                )
                if not ok:
                    misses.append(f"{exp['name']}.{key}={val!r}")
        self.score = 1.0 if checks == 0 else round((checks - len(misses)) / checks, 4)
        self.success = self.score >= self.threshold
        self.reason = "all key arguments matched" if not misses else f"missing/mismatched: {', '.join(misses)}"
        return self.score


class StepEfficiencyMetric(_Deterministic):
    """Penalise redundant tool calls beyond the expected set.

    Allows `slack` extra calls by default; a case can override it with `step_slack`."""

    def __init__(self, threshold: float = 1.0, slack: int = 1):
        self.threshold, self.slack = threshold, slack

    @property
    def __name__(self):
        return "Step Efficiency"

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        n_exp = len(test_case.expected_tools or [])
        n_act = len(test_case.tools_called or [])
        slack = (test_case.metadata or {}).get("step_slack")
        allowed = n_exp + (self.slack if slack is None else slack)
        self.score = 1.0 if n_act <= allowed else round(allowed / n_act, 4)
        self.success = self.score >= self.threshold
        self.reason = f"{n_act} tool calls (expected {n_exp}, allowed {allowed})"
        return self.score
