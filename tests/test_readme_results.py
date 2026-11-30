import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
from readme_results import END, START, rewrite  # noqa: E402

RUN = {
    "mode": "live",
    "git_sha": "1e8a2e7",
    "timestamp": "2026-11-30T02:45:29+00:00",
    "judge_model": "gateway/claude-sonnet-5-5",
    "gate": {"min_pass_rate": 0.8},
    "summary": {
        "cases": 13, "passed": 13, "total_cost_usd": 0.0167, "avg_cost_per_case_usd": 0.001286,
        "always_frontier_cost_usd": 0.2262, "always_frontier_model": "claude-opus-5-5", "savings_vs_frontier": 0.9261,
        "routing": {"claude-haiku-5-5": 23, "gpt-6.1-terra": 12}, "judge_cost_usd": 0.2496, "avg_latency_s": 3.55,
    },
}  # fmt: skip
README = f"# x\n\nintro\n\n{START}\nold numbers\n{END}\n\nkept paragraph\n"


def test_rewrites_only_the_marked_block():
    out = rewrite(README, RUN)
    assert out.startswith("# x\n\nintro\n\n") and out.endswith(f"{END}\n\nkept paragraph\n")
    assert "old numbers" not in out
    assert "| Golden-set pass rate | **13/13** (gate: 80%) |" in out
    assert "routing saves **93%**" in out and "23 Haiku, 12 `gpt-6.1-terra`" in out and "`1e8a2e7`" in out
    assert rewrite(out, RUN) == out  # idempotent


def test_refuses_mock_results_and_missing_markers():
    with pytest.raises(ValueError, match="mock"):
        rewrite(README, {**RUN, "mode": "mock"})
    with pytest.raises(ValueError, match="no"):
        rewrite("# no markers\n", RUN)
