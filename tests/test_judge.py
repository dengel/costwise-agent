import asyncio
import sys
from pathlib import Path

from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
from judge import MAX_FORMAT_RETRIES, GatewayJudge  # noqa: E402


class Score(BaseModel):
    score: float
    reason: str


def judge_with(replies: list[str]) -> tuple[GatewayJudge, list[list[dict]]]:
    j = GatewayJudge("claude-haiku-5-5")
    seen: list[list[dict]] = []

    async def fake(messages):
        seen.append(list(messages))
        return replies[len(seen) - 1]

    j._complete = fake
    return j, seen


def test_valid_reply_parses_to_schema():
    j, seen = judge_with(['```json\n{"score": 8, "reason": "ok"}\n```'])
    out = asyncio.run(j.a_generate("p", schema=Score))
    assert out == Score(score=8, reason="ok") and len(seen) == 1 and j.format_retries == 0


def test_malformed_reply_is_reasked():
    j, seen = judge_with(['{"rating": 8}', '{"score": 7, "reason": "fixed"}'])
    out = asyncio.run(j.a_generate("p", schema=Score))
    assert out.score == 7 and j.format_retries == 1 and j.format_failures == 0
    assert "score, reason" in seen[1][-1]["content"]


def test_gives_up_after_max_retries():
    bad = ['{"rating": 8}'] * (MAX_FORMAT_RETRIES + 1)
    j, seen = judge_with(bad)
    out = asyncio.run(j.a_generate("p", schema=Score))
    assert out == bad[-1] and j.format_failures == 1 and len(seen) == MAX_FORMAT_RETRIES + 1


def test_no_schema_returns_text():
    j, _ = judge_with(["plain"])
    assert asyncio.run(j.a_generate("p")) == "plain"


def test_experiment_matches_geval_metric_names():
    from types import SimpleNamespace as NS

    from experiment import judged_scores

    md = lambda name, score, ok: NS(name=name, score=score, success=ok)  # noqa: E731
    ev = NS(
        test_results=[
            NS(name="t1", metrics_data=[md("Groundedness [GEval]", 0.5, False), md("Cost Budget", 1.0, True)]),
            NS(name="t2", metrics_data=[md("Answer Correctness [GEval]", None, False)]),
        ]
    )
    assert judged_scores(ev) == {("t1", "Groundedness"): (0.5, False), ("t2", "Answer Correctness"): (None, False)}


def test_experiment_comparison_tables():
    from types import SimpleNamespace as NS

    from experiment import comparison

    ok, bad = True, False
    scores = {
        "sonnet": {("t1", "Groundedness"): (0.9, ok), ("t2", "Groundedness"): (0.8, ok)},
        "haiku": {("t1", "Groundedness"): (0.9, ok), ("t2", "Groundedness"): (0.5, bad)},
        "haiku-strict #1": {("t1", "Groundedness"): (1.0, ok), ("t2", "Groundedness"): (0.5, bad)},
        "haiku-strict #2": {("t1", "Groundedness"): (1.0, ok), ("t2", "Groundedness"): (1.0, ok)},
        "haiku-strict #3": {("t1", "Groundedness"): (1.0, ok), ("t2", "Groundedness"): (None, bad)},
    }
    judges = {k: NS(total_cost_usd=0.01, format_retries=1, format_failures=0) for k in scores}
    out = comparison(scores, judges)
    agree, moves = out["tables"][0]["rows"], out["tables"][1]["rows"]
    assert agree[0][3] == "2/2" and agree[1][3] == "1/2" and agree[4][2] == "1 / 0 / 1"
    assert [r[0] for r in moves] == ["t2 · Groundedness"] and moves[0][-1] == "0.50 flip"
    assert "1 pass/fail flips" in out["note"] and "2 judged verdicts" in out["note"]
