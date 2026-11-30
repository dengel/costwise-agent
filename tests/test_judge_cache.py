import json
import os
import sys
from pathlib import Path

os.environ.setdefault("COSTWISE_MODE", "mock")
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
from deepeval.test_case import LLMTestCase  # noqa: E402
from judge import GatewayJudge  # noqa: E402
from judge_cache import JudgeCache, cache_key  # noqa: E402
from run_evals import build_metrics, metric_rows, run_evaluation_for_test  # noqa: E402


class FakeJudge(GatewayJudge):
    """Answers every judge prompt with JSON that fits GEval's step and score schemas."""

    async def _complete(self, messages):
        self.calls += 1
        return json.dumps({"steps": ["Check the facts."], "score": 8, "reason": "Facts match."})


def cases(answer="ORD-1 ships tomorrow."):
    return [
        LLMTestCase(
            name=f"t{i}",
            input=f"Where is ORD-{i + 1}?",
            actual_output=answer,
            expected_output="ORD-1 ships tomorrow.",
            context=["lookup_order -> ships tomorrow"],
            metadata={"max_cost_usd": 1, "min_tier": None, "step_slack": None, "expected_args": [], "steps": []},
        )
        for i in range(2)
    ]


def judged(cache, judge):
    return [m for m in build_metrics(True, judge, [], judging=True, cache=cache) if "[GEval]" in m.__name__]


def test_second_run_on_unchanged_answers_makes_no_judge_calls(tmp_path):
    first = FakeJudge("claude-sonnet-5-5")
    cache = JudgeCache()
    ev = run_evaluation_for_test(cases(), judged(cache, first))
    assert first.calls > 0 and not cache.hits
    rows = [r for tr in ev.test_results for r in metric_rows(tr, cache.hits)]
    assert len(rows) == 4 and all(r["score"] == 0.8 and r["success"] and "cached" not in r for r in rows)
    cache.dump(tmp_path / "judge-cache.json")

    second = FakeJudge("claude-sonnet-5-5")
    cache2 = JudgeCache.load(tmp_path / "judge-cache.json")
    ev2 = run_evaluation_for_test(cases(), judged(cache2, second))
    assert second.calls == 0
    rows2 = [r for tr in ev2.test_results for r in metric_rows(tr, cache2.hits)]
    assert all(r["cached"] and r["score"] == 0.8 and r["reason"] == "Facts match." for r in rows2)


def test_changed_answer_or_judge_misses_the_cache():
    cache = JudgeCache()
    run_evaluation_for_test(cases(), judged(cache, FakeJudge("claude-sonnet-5-5")))
    j = FakeJudge("claude-sonnet-5-5")
    run_evaluation_for_test(cases("ORD-1 ships next week."), judged(cache, j))
    assert j.calls > 0
    m = judged(cache, FakeJudge("claude-sonnet-5-5"))[0].inner
    other = judged(cache, FakeJudge("claude-haiku-5-5"))[0].inner
    assert cache_key(m, cases()[0]) != cache_key(other, cases()[0])


def test_no_judge_builds_no_judged_metrics():
    names = [m.__name__ for m in build_metrics(True, FakeJudge("x"), [], judging=False)]
    assert not any("GEval" in n for n in names) and len(names) == 5
