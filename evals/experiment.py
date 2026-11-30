"""EXPERIMENT: can a cheaper judge (Haiku) replace the Sonnet judge?

Runs the agent ONCE, then scores the same answers with several judge setups, so
judge variance is not mixed with agent variance:

    sonnet            claude-sonnet-5-5, current criteria   (reference)
    haiku             claude-haiku-5-5,  current criteria   (isolates the model change)
    haiku-strict #1-3 claude-haiku-5-5,  stricter criteria  (explicit rubric steps, x3 repeats)

Writes results/latest.json in run_evals.py's format, scored by haiku-strict #1,
plus an "experiment" key with the comparison tables for the dashboard.
Live mode only: in mock mode there is no judge to compare.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from deepeval.metrics import GEval  # noqa: E402
from deepeval.test_case import SingleTurnParams  # noqa: E402
from judge import GatewayJudge  # noqa: E402
from run_evals import (  # noqa: E402
    ROOT,
    build_metrics,
    build_run,
    finish,
    run_agent,
    run_evaluation,
    to_test_case,
)

from costwise.gateway.app import create_app, is_mock_mode  # noqa: E402

JUDGED = ("Answer Correctness", "Groundedness")
REPEATS = 3


def strict_metrics(judge: GatewayJudge) -> list:
    """Same two checks, but with an explicit rubric instead of free-form criteria."""
    return [
        GEval(
            name="Answer Correctness",
            evaluation_steps=[
                "List every fact in the expected output: order ids, amounts, currencies, dates, eligibility.",
                "For each fact, check the actual output states the same value. Paraphrase is fine.",
                "Any expected fact that is missing or has a different value is an error.",
                "Score 1.0 if there are no errors, 0.5 for one minor error, 0.0 if eligibility or an amount is wrong.",
            ],
            evaluation_params=[
                SingleTurnParams.INPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
                SingleTurnParams.EXPECTED_OUTPUT,
            ],
            model=judge,
            threshold=0.7,
        ),
        GEval(
            name="Groundedness",
            evaluation_steps=[
                "List every number, date, status, policy and time window stated in the actual output.",
                "For each, find support in the context (tool calls, their outputs, and tool descriptions).",
                "A value derived by simple arithmetic from supported values counts as supported.",
                "Score 1.0 if all are supported, 0.5 if one is unsupported, 0.0 if two or more are.",
            ],
            evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.CONTEXT],
            model=judge,
            threshold=0.7,
        ),
    ]


def metric_base_name(name: str) -> str:
    """DeepEval reports GEval metrics as e.g. 'Groundedness [GEval]'."""
    return name.split(" [", 1)[0]


def judged_scores(evaluation) -> dict[tuple[str, str], tuple[float | None, bool]]:
    out = {}
    for tr in evaluation.test_results:
        for md in tr.metrics_data or []:
            name = metric_base_name(md.name)
            if name in JUDGED:
                out[(tr.name, name)] = (md.score, bool(md.success))
    return out


def comparison(scores: dict[str, dict], judges: dict[str, GatewayJudge]) -> dict:
    """Dashboard note + tables comparing each judge setup with the Sonnet reference."""
    ref = scores["sonnet"]
    keys = sorted(ref)

    def case_pass_rate(s: dict) -> float:
        names = {k[0] for k in s}
        return sum(all(s[(n, m)][1] for m in JUDGED if (n, m) in s) for n in names) / max(1, len(names))

    agree_rows = []
    for label, s in scores.items():
        common = [k for k in keys if k in s]
        agree = sum(s[k][1] == ref[k][1] for k in common)
        diffs = [abs(s[k][0] - ref[k][0]) for k in common if s[k][0] is not None and ref[k][0] is not None]
        j = judges[label]
        errored = sum(s[k][0] is None for k in common)
        agree_rows.append(
            [
                label,
                f"${j.total_cost_usd:.4f}",
                f"{j.format_retries} / {j.format_failures} / {errored}",
                f"{agree}/{len(common)}",
                f"{sum(diffs) / max(1, len(diffs)):.2f}",
                f"{case_pass_rate(s):.0%}",
            ]
        )

    strict_labels = [f"haiku-strict #{i}" for i in range(1, REPEATS + 1)]
    spread_rows, flips, max_spread = [], 0, 0.0
    for k in keys:
        vals = [scores[lbl].get(k, (None, None)) for lbl in strict_labels]
        nums = [v[0] for v in vals if v[0] is not None]
        spread = (max(nums) - min(nums)) if nums else 0.0
        flipped = len({v[1] for v in vals}) > 1
        flips += flipped
        max_spread = max(max_spread, spread)
        disagrees = any(scores[lbl].get(k, (None, None))[1] != ref[k][1] for lbl in ["haiku", *strict_labels])
        if spread > 0 or flipped or disagrees:
            fmt = lambda v: "-" if v is None else f"{v:.2f}"  # noqa: E731
            spread_rows.append(
                [
                    f"{k[0]} · {k[1]}",
                    fmt(ref[k][0]),
                    fmt(scores["haiku"].get(k, (None,))[0]),
                    *[fmt(v[0]) for v in vals],
                    f"{spread:.2f}{' flip' if flipped else ''}",
                ]
            )

    total_judge = sum(j.total_cost_usd for j in judges.values())
    return {
        "note": (
            f"One agent run, scored by {len(judges)} judge setups ({len(keys)} judged verdicts each). "
            f"Headline numbers use haiku-strict #1. Across {REPEATS} strict repeats: {flips} pass/fail flips, "
            f"max score spread {max_spread:.2f}. Total judge spend this run ${total_judge:.4f}."
        ),
        "tables": [
            {
                "title": "Judge setups vs. the Sonnet reference",
                "columns": [
                    "Setup",
                    "Judge $",
                    "JSON re-asks / still bad / errored verdicts",
                    "Verdicts agreeing with Sonnet",
                    "Mean |score diff|",
                    "Tasks passing",
                ],
                "rows": agree_rows,
            },
            {
                "title": "Verdicts that differ or move (score per setup)",
                "columns": ["Task · metric", "sonnet", "haiku", *strict_labels, "Spread"],
                "rows": spread_rows or [["none: every setup agreed exactly", "", "", *[""] * REPEATS, ""]],
            },
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(ROOT / "evals" / "dataset.yaml"))
    ap.add_argument("--out", default=str(ROOT / "results" / "latest.json"))
    ap.add_argument("--baseline")
    ap.add_argument("--min-pass-rate", type=float, default=0.8)
    ap.add_argument("--max-cost-regression", type=float, default=0.25)
    args = ap.parse_args()
    if is_mock_mode():
        print("judge experiment needs COSTWISE_MODE=live", file=sys.stderr)
        return 2

    cases = yaml.safe_load(Path(args.dataset).read_text())["cases"]
    app = create_app()
    t0 = time.perf_counter()
    agent_results, available_tools = asyncio.run(run_agent(cases, app))
    agent_wall = time.perf_counter() - t0
    tool_docs = {t.name: t.description or "" for t in available_tools}
    test_cases = [to_test_case(c, r, tool_docs) for c, r in zip(cases, agent_results, strict=True)]

    def judged_only(metrics: list) -> list:
        return [m for m in metrics if getattr(m, "name", None) in JUDGED]

    # Reference and model-only change: the current criteria.
    setups: dict[str, tuple[GatewayJudge, object]] = {}
    for label, model in (("sonnet", "claude-sonnet-5-5"), ("haiku", "claude-haiku-5-5")):
        j = GatewayJudge(model, app=app)
        setups[label] = (
            j,
            run_evaluation(test_cases, judged_only(build_metrics(True, j, available_tools)), True, ignore_errors=True),
        )
        print(f"{label}: judge ${j.total_cost_usd:.4f}")

    # Primary run: full metric set with the strict Haiku judge (repeat #1).
    primary_judge = GatewayJudge("claude-haiku-5-5", app=app)
    deterministic = [
        m for m in build_metrics(True, primary_judge, available_tools) if getattr(m, "name", None) not in JUDGED
    ]
    primary_eval = run_evaluation(test_cases, deterministic + strict_metrics(primary_judge), True, ignore_errors=True)
    setups["haiku-strict #1"] = (primary_judge, primary_eval)
    for i in range(2, REPEATS + 1):
        j = GatewayJudge("claude-haiku-5-5", app=app)
        setups[f"haiku-strict #{i}"] = (j, run_evaluation(test_cases, strict_metrics(j), True, ignore_errors=True))
    for label, (j, _) in setups.items():
        print(f"{label}: judge ${j.total_cost_usd:.4f}")

    scores = {label: judged_scores(ev) for label, (_, ev) in setups.items()}
    run = build_run(
        cases,
        [agent_results],
        primary_eval,
        app=app,
        judge=primary_judge,
        live=True,
        judging=True,
        cache=None,
        agent_wall=agent_wall,
    )
    run["experiment"] = comparison(scores, {label: j for label, (j, _) in setups.items()})
    return finish(run, args, judge=primary_judge)


if __name__ == "__main__":
    sys.exit(main())
