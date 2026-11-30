"""The eval metrics must actually fail when the agent misbehaves."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))

from deepeval.test_case import LLMTestCase, ToolCall  # noqa: E402
from metrics import ArgumentMatchMetric, CostBudgetMetric, StepEfficiencyMetric, TierFloorMetric  # noqa: E402


def case(**kw) -> LLMTestCase:
    meta = {"max_cost_usd": 0.001, "min_tier": None, "expected_args": [], "steps": []}
    meta.update(kw.pop("meta", {}))
    return LLMTestCase(input="q", actual_output="a", metadata=meta, **kw)


def test_cost_budget():
    assert CostBudgetMetric().measure(case(token_cost=0.0005)) == 1.0
    m = CostBudgetMetric()
    assert m.measure(case(token_cost=0.004)) == 0.25 and not m.success


def test_tier_floor():
    m = TierFloorMetric()
    m.measure(case(meta={"min_tier": 2, "steps": [{"tier": 1}, {"tier": 1}]}))
    assert not m.success
    m.measure(case(meta={"min_tier": 2, "steps": [{"tier": 1}, {"tier": 2}]}))
    assert m.success


def test_argument_match():
    expected = [{"name": "convert", "args": {"amount": 100.0, "to": "EUR"}}]
    good = [ToolCall(name="convert", input_parameters={"amount": 100.4, "to": "eur"})]
    bad = [ToolCall(name="convert", input_parameters={"amount": 120, "to": "EUR"})]
    m = ArgumentMatchMetric()
    assert m.measure(case(tools_called=good, meta={"expected_args": expected})) == 1.0
    assert m.measure(case(tools_called=bad, meta={"expected_args": expected})) == 0.5 and not m.success


def test_step_efficiency():
    m = StepEfficiencyMetric()
    calls = [ToolCall(name="t")] * 4
    m.measure(case(tools_called=calls, expected_tools=[ToolCall(name="t")]))
    assert not m.success


def test_step_efficiency_per_case_slack():
    m = StepEfficiencyMetric()
    calls = [ToolCall(name="t")] * 4
    expected = [ToolCall(name="t")] * 2
    m.measure(case(tools_called=calls, expected_tools=expected, meta={"step_slack": 2}))
    assert m.success and m.reason == "4 tool calls (expected 2, allowed 4)"
    m.measure(case(tools_called=calls, expected_tools=expected, meta={"step_slack": 0}))
    assert not m.success


def test_cost_regression_uses_shared_tasks_only():
    from run_evals import cost_regression

    base = {"cases": [{"name": "a", "cost_usd": 1.0}, {"name": "b", "cost_usd": 1.0}]}
    # New expensive task "c" must not count as a regression; shared tasks are unchanged.
    now = {"cases": [{"name": "a", "cost_usd": 1.0}, {"name": "b", "cost_usd": 1.0}, {"name": "c", "cost_usd": 9.0}]}
    assert cost_regression(base, now) == (1.0, 1.0, 2)
    now["cases"][0]["cost_usd"] = 3.0
    assert cost_regression(base, now) == (1.0, 2.0, 2)
    assert cost_regression(base, {"cases": [{"name": "z", "cost_usd": 1.0}]}) is None
