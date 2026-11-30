"""Run the golden dataset through agent -> gateway -> MCP and score it with DeepEval.

    python evals/run_evals.py                          # mode from COSTWISE_MODE (default mock)
    python evals/run_evals.py --baseline prev.json     # also gate on cost regression

Mock mode: deterministic metrics only (tool correctness, args, cost, routing, steps).
Live mode: adds LLM-judged metrics (GEval correctness + groundedness), judged
through the gateway itself.

Writes results/latest.json and exits non-zero if the quality or cost gate fails.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evals"))

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "1")

from deepeval import evaluate  # noqa: E402
from deepeval.evaluate.configs import AsyncConfig, DisplayConfig  # noqa: E402
from deepeval.metrics import GEval, ToolCorrectnessMetric  # noqa: E402
from deepeval.test_case import LLMTestCase, SingleTurnParams, ToolCall  # noqa: E402
from judge import GatewayJudge  # noqa: E402
from metrics import ArgumentMatchMetric, CostBudgetMetric, StepEfficiencyMetric, TierFloorMetric  # noqa: E402

from costwise.agent.agent import Agent, AgentResult, gateway_client, mcp_session  # noqa: E402
from costwise.gateway.app import create_app, is_mock_mode  # noqa: E402


def git_sha() -> str:
    sha = os.environ.get("GITHUB_SHA")
    if sha:
        return sha[:7]
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "local"


async def run_agent(cases: list[dict], app) -> tuple[list[AgentResult], list[ToolCall]]:
    results = []
    async with gateway_client(app=app) as http, mcp_session() as session:
        listed = await session.list_tools()
        available = [ToolCall(name=t.name, description=t.description) for t in listed.tools]
        agent = Agent(http)
        for case in cases:
            results.append(await agent.run(case["input"], session))
    return results, available


def to_test_case(case: dict, res: AgentResult, tool_docs: dict[str, str] | None = None) -> LLMTestCase:
    tool_context = [
        f"{t.name}({json.dumps(t.arguments)}) -> {json.dumps(t.output, default=str)}" for t in res.tool_calls
    ]
    # The agent sees each tool's description, so facts it states from them are grounded.
    for name in dict.fromkeys(t.name for t in res.tool_calls):
        if (tool_docs or {}).get(name):
            tool_context.append(f"tool description of {name}: {tool_docs[name]}")
    return LLMTestCase(
        name=case["name"],
        input=case["input"],
        actual_output=res.answer or "(no answer)",
        expected_output=case.get("expected_output"),
        context=tool_context or ["(no tools called)"],
        tools_called=[ToolCall(name=t.name, input_parameters=t.arguments, output=t.output) for t in res.tool_calls],
        expected_tools=[ToolCall(name=t["name"]) for t in case.get("expected_tools") or []],
        token_cost=res.cost_usd,
        input_token_count=res.input_tokens,
        output_token_count=res.output_tokens,
        completion_time=res.latency_s,
        metadata={
            "max_cost_usd": case["max_cost_usd"],
            "min_tier": case.get("min_tier"),
            "step_slack": case.get("step_slack"),
            "expected_args": case.get("expected_tools") or [],
            "steps": res.steps,
        },
    )


def build_metrics(live: bool, judge: GatewayJudge, available_tools: list[ToolCall]) -> list:
    deterministic = [
        # Scores tool *names* deterministically. It requires a model object at init; the
        # judge is only actually called in live mode, where available_tools enables
        # DeepEval's LLM-judged tool-selection check on top.
        ToolCorrectnessMetric(
            threshold=1.0 if not live else 0.7,
            model=judge,
            available_tools=available_tools if live else None,
            include_reason=live,
            async_mode=False,
        ),
        ArgumentMatchMetric(),
        CostBudgetMetric(),
        TierFloorMetric(),
        StepEfficiencyMetric(),
    ]
    if not live:
        return deterministic
    judged = [
        GEval(
            name="Answer Correctness",
            criteria=(
                "Does the actual output convey the same facts (ids, amounts, currencies, dates, "
                "eligibility) as the expected output? Paraphrasing is fine; missing or wrong facts are not."
            ),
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
            criteria=(
                "Every number, date and status in the actual output must be supported by the context "
                "(the tool outputs). Penalise any invented figure."
            ),
            evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.CONTEXT],
            model=judge,
            threshold=0.7,
        ),
    ]
    return deterministic + judged


def cost_regression(base: dict, run: dict) -> tuple[float, float, int] | None:
    """Average cost per task (baseline, now, n) over the tasks both runs have.

    Comparing only shared tasks keeps the gate honest when the golden set changes:
    adding expensive tasks isn't a regression, and removing them isn't a saving."""
    base_cost = {c["name"]: c["cost_usd"] for c in base.get("cases", [])}
    now_cost = {c["name"]: c["cost_usd"] for c in run.get("cases", [])}
    shared = sorted(base_cost.keys() & now_cost.keys())
    if not shared:
        return None
    b = sum(base_cost[n] for n in shared) / len(shared)
    a = sum(now_cost[n] for n in shared) / len(shared)
    return b, a, len(shared)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(ROOT / "evals" / "dataset.yaml"))
    ap.add_argument("--out", default=str(ROOT / "results" / "latest.json"))
    ap.add_argument("--baseline", help="previous latest.json to gate cost regressions against")
    ap.add_argument("--min-pass-rate", type=float, default=float(os.environ.get("EVAL_MIN_PASS_RATE", "0.9")))
    ap.add_argument("--max-cost-regression", type=float, default=0.25, help="allowed avg-cost increase (fraction)")
    args = ap.parse_args()

    live = not is_mock_mode()
    cases = yaml.safe_load(Path(args.dataset).read_text())["cases"]
    app = create_app()
    judge = GatewayJudge(app=app)

    t0 = time.perf_counter()
    agent_results, available_tools = asyncio.run(run_agent(cases, app))
    agent_wall = time.perf_counter() - t0

    tool_docs = {t.name: t.description or "" for t in available_tools}
    test_cases = [to_test_case(c, r, tool_docs) for c, r in zip(cases, agent_results, strict=True)]
    metrics = build_metrics(live, judge, available_tools)
    evaluation = evaluate(
        test_cases=test_cases,
        metrics=metrics,
        async_config=AsyncConfig(run_async=live, max_concurrent=4),
        display_config=DisplayConfig(print_results=False, show_indicator=False),
    )

    by_name = {tr.name: tr for tr in evaluation.test_results}
    case_rows, metric_totals = [], {}
    for case, res, tc in zip(cases, agent_results, test_cases, strict=True):
        tr = by_name[tc.name]
        mrows = []
        for md in tr.metrics_data or []:
            mrows.append(
                {
                    "name": md.name,
                    "score": md.score,
                    "threshold": md.threshold,
                    "success": bool(md.success),
                    "reason": md.reason,
                    "error": md.error,
                }
            )
            t = metric_totals.setdefault(md.name, [0, 0])
            t[0] += int(bool(md.success))
            t[1] += 1
        case_rows.append(
            {
                "name": case["name"],
                "input": case["input"],
                "answer": res.answer,
                "passed": all(m["success"] for m in mrows),
                "cost_usd": round(res.cost_usd, 8),
                "latency_s": round(res.latency_s, 3),
                "llm_calls": len(res.steps),
                "models": res.models_used,
                "tools_called": [{"name": t.name, "arguments": t.arguments} for t in res.tool_calls],
                # Models that failed before the one that served the call (gateway fallback chain).
                "fallback_errors": [e for s in res.steps for e in s.get("fallback_errors") or []],
                "expected_tools": [t["name"] for t in case.get("expected_tools") or []],
                "metrics": mrows,
            }
        )

    routing: dict[str, int] = {}
    cost_by_model: dict[str, float] = {}
    for r in agent_results:
        for s in r.steps:
            routing[s["model"]] = routing.get(s["model"], 0) + 1
            cost_by_model[s["model"]] = cost_by_model.get(s["model"], 0.0) + s["cost_usd"]

    # Counterfactual: what would the same token volume cost on the priciest model?
    catalog = app.state.catalog
    priciest = max(catalog.models, key=lambda m: m.price_in + m.price_out)
    in_tok = sum(r.input_tokens for r in agent_results)
    out_tok = sum(r.output_tokens for r in agent_results)
    total_cost = sum(r.cost_usd for r in agent_results)
    passed = sum(c["passed"] for c in case_rows)
    summary = {
        "cases": len(case_rows),
        "passed": passed,
        "pass_rate": round(passed / len(case_rows), 4),
        "total_cost_usd": round(total_cost, 8),
        "avg_cost_per_case_usd": round(total_cost / len(case_rows), 8),
        "always_frontier_cost_usd": round(priciest.cost(in_tok, out_tok), 8),
        "always_frontier_model": priciest.id,
        "savings_vs_frontier": round(1 - total_cost / priciest.cost(in_tok, out_tok), 4) if in_tok else 0,
        "judge_cost_usd": round(judge.total_cost_usd, 8),
        "avg_latency_s": round(sum(r.latency_s for r in agent_results) / len(agent_results), 3),
        "agent_wall_s": round(agent_wall, 2),
        "llm_calls": sum(routing.values()),
        "routing": routing,
        "cost_by_model_usd": {k: round(v, 8) for k, v in cost_by_model.items()},
        "metric_pass_rates": {k: round(v[0] / v[1], 4) for k, v in metric_totals.items()},
    }
    run = {
        "run_id": os.environ.get("GITHUB_RUN_ID", f"local-{int(time.time())}"),
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "ref": os.environ.get("GITHUB_REF_NAME", "local"),
        "mode": "live" if live else "mock",
        "judge_model": judge.get_model_name() if live else None,
        "summary": summary,
        "cases": case_rows,
    }

    # ---- gates -----------------------------------------------------------
    failures = []
    if summary["pass_rate"] < args.min_pass_rate:
        failures.append(f"pass rate {summary['pass_rate']:.0%} < required {args.min_pass_rate:.0%}")
    if args.baseline and not Path(args.baseline).exists():
        print(f"baseline: none ({args.baseline} missing); cost gate skipped")
    if args.baseline and Path(args.baseline).exists():
        base = json.loads(Path(args.baseline).read_text())
        print(
            f"baseline: {base.get('git_sha')} ({base.get('mode')} mode, run {base.get('run_id')}, "
            f"{base.get('timestamp')})"
        )
        if base.get("mode") != run["mode"]:
            print(f"baseline is {base.get('mode')} but this run is {run['mode']}: cost gate skipped")
        if base.get("mode") == run["mode"]:
            regression = cost_regression(base, run)
            if regression is not None:
                b, a, n = regression
                if b > 0 and (a - b) / b > args.max_cost_regression:
                    failures.append(
                        f"avg cost/case on {n} shared tasks regressed {(a - b) / b:+.0%} (${b:.6f} -> ${a:.6f})"
                    )
    run["gate"] = {"passed": not failures, "failures": failures, "min_pass_rate": args.min_pass_rate}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(run, indent=2, default=str))

    print(f"\n{'case':<24}{'pass':<6}{'cost $':>12}  models")
    for c in case_rows:
        mark = "ok" if c["passed"] else "FAIL"
        print(f"{c['name']:<24}{mark:<6}{c['cost_usd']:>12.6f}  {','.join(sorted(set(c['models'])))}")
        for m in c["metrics"]:
            if not m["success"]:
                print(f"{'':<4}x {m['name']}: {m['reason']}")
    print(
        f"\n[{run['mode']}] pass {passed}/{len(case_rows)}  cost ${total_cost:.6f}  "
        f"(always-{priciest.id}: ${summary['always_frontier_cost_usd']:.6f}, "
        f"saved {summary['savings_vs_frontier']:.0%})  -> {out}"
    )
    for f in failures:
        print(f"GATE FAILED: {f}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
