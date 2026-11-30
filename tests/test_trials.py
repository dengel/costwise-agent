import os
import sys
from pathlib import Path
from types import SimpleNamespace as NS

os.environ.setdefault("COSTWISE_MODE", "mock")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
from run_evals import aggregate_case  # noqa: E402

CASE = {"name": "t", "input": "q", "expected_tools": [{"name": "lookup_order"}]}


def result(cost, answer="a"):
    return NS(
        answer=answer, cost_usd=cost, latency_s=1.0, steps=[{"model": "m", "cost_usd": cost}],
        models_used=["m"], tool_calls=[],
    )  # fmt: skip


def rows(*metrics):
    return [{"name": n, "score": s, "threshold": 0.7, "success": ok, "reason": f"{n}:{s}", "error": None}
            for n, s, ok in metrics]  # fmt: skip


def test_majority_passes_and_marks_flaky():
    trials = [
        (result(0.001, "first"), rows(("Correct", 0.9, True), ("Cost", 1.0, True))),
        (result(0.003, "second"), rows(("Correct", 0.4, False), ("Cost", 1.0, True))),
        (result(0.002, "third"), rows(("Correct", 0.8, True), ("Cost", 1.0, True))),
    ]
    row = aggregate_case(CASE, trials)
    assert row["passed"] and row["flaky"] and row["trial_passed"] == [True, False, True]
    assert row["cost_usd"] == 0.002  # per-trial average, comparable with 1-trial runs
    correct = row["metrics"][0]
    assert correct["score"] == 0.8 and correct["success"] and correct["trial_scores"] == [0.9, 0.4, 0.8]
    assert row["answer"] == "first"  # shown answer comes from a trial matching the majority


def test_majority_fails():
    trials = [
        (result(0.001), rows(("Correct", 0.9, True))),
        (result(0.001, "bad"), rows(("Correct", 0.3, False))),
        (result(0.001, "bad"), rows(("Correct", 0.2, False))),
    ]
    row = aggregate_case(CASE, trials)
    assert not row["passed"] and row["flaky"] and row["answer"] == "bad"
    assert row["metrics"][0]["reason"] == "Correct:0.3"


def test_even_split_passes_with_ceil_half():
    trials = [(result(0.001), rows(("Correct", 0.9, True))), (result(0.001), rows(("Correct", 0.1, False)))]
    assert aggregate_case(CASE, trials)["passed"]


def test_single_trial_is_unchanged():
    row = aggregate_case(CASE, [(result(0.004), rows(("Correct", 0.6, False)))])
    assert row["trials"] == 1 and not row["passed"] and not row["flaky"] and row["cost_usd"] == 0.004
    assert "trial_scores" not in row["metrics"][0]


def test_errored_metric_has_no_score():
    trials = [(result(0.001), [{**rows(("J", None, False))[0], "error": "bad json"}])] * 3
    m = aggregate_case(CASE, trials)["metrics"][0]
    assert m["score"] is None and not m["success"] and m["error"] == "bad json"
