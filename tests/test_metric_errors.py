"""A judge reply that stays malformed fails its metric instead of aborting the run."""

import sys
from pathlib import Path

from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, SingleTurnParams

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
from judge import MAX_FORMAT_RETRIES, GatewayJudge  # noqa: E402
from judge_cache import CachedJudgeMetric, JudgeCache  # noqa: E402
from run_evals import metric_errors, metric_rows, run_evaluation_for_test  # noqa: E402
from summary_md import errors_lines, judge_line  # noqa: E402


def broken_judge() -> GatewayJudge:
    j = GatewayJudge("claude-haiku-5-5")

    async def never_json(messages):
        j.calls += 1
        return "I think it is fine."

    j._complete = never_json
    return j


def geval(judge) -> GEval:
    return GEval(
        name="Correctness",
        criteria="Is the answer correct?",
        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
        model=judge,
        async_mode=True,
    )


def test_malformed_judge_reply_fails_the_metric_not_the_run():
    judge, cache = broken_judge(), JudgeCache()
    cases = [LLMTestCase(name=n, input=f"question {n}", actual_output="answer") for n in ("a", "b")]
    result = run_evaluation_for_test(cases, [CachedJudgeMetric(geval(judge), cache)])

    for tr in result.test_results:
        (row,) = metric_rows(tr)
        assert row["success"] is False and row["score"] is None
        assert "invalid JSON" in row["error"]
    assert judge.format_failures == 2 and judge.calls == 2 * (MAX_FORMAT_RETRIES + 1)
    assert cache.entries == {}  # errors are not cached, so the next run re-judges


def test_metric_errors_lists_each_trial():
    ok = {"name": "Cost", "success": True, "error": None}
    bad = {"name": "Correctness [GEval]", "success": False, "error": "ValueError: invalid JSON"}
    errs = metric_errors([("refund", [ok, bad]), ("refund", [ok, ok]), ("refund", [bad])])
    assert [(e["trial"], e["metric"]) for e in errs] == [(0, "Correctness [GEval]"), (2, "Correctness [GEval]")]


def test_summary_mentions_errors_and_malformed_replies():
    run = {
        "judge_model": "gateway/claude-haiku-5-5",
        "summary": {"judge_calls": 9, "judge_cost_usd": 0.01, "judge_format_failures": 1},
    }
    assert "1 malformed reply recorded as failed metrics" in judge_line(run)
    run["summary"]["judge_format_failures"] = 0
    assert "malformed" not in judge_line(run)
    lines = errors_lines([{"case": "refund", "metric": "Correctness [GEval]", "trial": 0, "error": "x"}])
    assert lines[0].startswith("**Metric errors:** 1") and "refund / Correctness [GEval]" in lines[0]
    assert errors_lines([]) == []
