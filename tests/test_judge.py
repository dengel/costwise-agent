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
