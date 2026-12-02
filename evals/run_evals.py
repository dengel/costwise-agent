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
import math
import os
import statistics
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
from deepeval.evaluate.configs import AsyncConfig, DisplayConfig, ErrorConfig  # noqa: E402
from deepeval.metrics import GEval, ToolCorrectnessMetric  # noqa: E402
from deepeval.test_case import LLMTestCase, SingleTurnParams, ToolCall  # noqa: E402
from fallbacks import fallback_report  # noqa: E402
from gate import case_hash, compare_costs, dataset_hash, format_report  # noqa: E402
from judge import GatewayJudge  # noqa: E402
from judge_cache import CachedJudgeMetric, JudgeCache  # noqa: E402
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


def to_test_case(
    case: dict, res: AgentResult, tool_docs: dict[str, str] | None = None, test_name: str | None = None
) -> LLMTestCase:
    tool_context = [
        f"{t.name}({json.dumps(t.arguments)}) -> {json.dumps(t.output, default=str)}" for t in res.tool_calls
    ]
    # The agent sees each tool's description, so facts it states from them are grounded.
    for name in dict.fromkeys(t.name for t in res.tool_calls):
        if (tool_docs or {}).get(name):
            tool_context.append(f"tool description of {name}: {tool_docs[name]}")
    return LLMTestCase(
        name=test_name or case["name"],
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


def build_metrics(
    live: bool,
    judge: GatewayJudge,
    available_tools: list[ToolCall],
    *,
    judging: bool | None = None,
    cache: JudgeCache | None = None,
) -> list:
    """Deterministic metrics always; LLM-judged ones only when `judging` (live by default).

    Without judging, ToolCorrectness scores tool names only (no LLM tool-selection check).
    With a cache, every judge-backed metric is wrapped so unchanged verdicts are reused.
    """
    judging = live if judging is None else judging

    def cached(m):
        return CachedJudgeMetric(m, cache) if cache is not None else m

    tool_correctness = ToolCorrectnessMetric(
        # It requires a model object at init; the judge is only called when judging, where
        # available_tools enables DeepEval's LLM-judged tool-selection check on top.
        threshold=0.7 if judging else 1.0,
        model=judge,
        available_tools=available_tools if judging else None,
        include_reason=judging,
        async_mode=False,
    )
    deterministic = [
        cached(tool_correctness) if judging else tool_correctness,
        ArgumentMatchMetric(),
        CostBudgetMetric(),
        TierFloorMetric(),
        StepEfficiencyMetric(),
    ]
    if not judging:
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
    return deterministic + [cached(m) for m in judged]


# A metric that raises (e.g. the judge's reply is still malformed after its re-asks) is
# recorded as a failed metric with its error, instead of aborting the whole run and
# losing every other verdict, the results artifact and the dashboard update.
METRIC_ERRORS = ErrorConfig(ignore_errors=True)


def metric_errors(case_trials: list[tuple[str, list[dict]]]) -> list[dict]:
    """Every metric that errored, per task and trial (a trial's rows from metric_rows)."""
    return [
        {"case": name, "trial": t, "metric": r["name"], "error": str(r["error"])[:300]}
        for t, (name, rows) in enumerate(case_trials)
        for r in rows
        if r.get("error")
    ]


def run_evaluation_for_test(test_cases: list[LLMTestCase], metrics: list):
    """evaluate() as the live suite runs it (async), without the agent; used by tests."""
    return evaluate(
        test_cases=test_cases,
        metrics=metrics,
        async_config=AsyncConfig(run_async=True, max_concurrent=4),
        display_config=DisplayConfig(print_results=False, show_indicator=False),
        error_config=METRIC_ERRORS,
    )


def metric_rows(test_result, cached: set[tuple[str, str]] | None = None) -> list[dict]:
    rows = []
    for md in test_result.metrics_data or []:
        row = {
            "name": md.name,
            "score": md.score,
            "threshold": md.threshold,
            "success": bool(md.success),
            "reason": md.reason,
            "error": md.error,
        }
        if cached is not None and (test_result.name, md.name) in cached:
            row["cached"] = True
        rows.append(row)
    return rows


def aggregate_case(case: dict, trials: list[tuple[AgentResult, list[dict]]]) -> dict:
    """Fold N trials of one task into one row.

    Pass/fail: the task passes when at least ceil(N/2) trials pass every metric; each
    metric's success uses the same majority rule. Displayed metric scores are the
    median across trials. Cost, latency and LLM calls are per-trial averages, so an
    N-trial run stays comparable with a 1-trial run. The answer and tools shown come
    from the first trial whose outcome matches the majority.
    """
    n = len(trials)
    need = math.ceil(n / 2)
    trial_passed = [all(m["success"] for m in rows) for _, rows in trials]
    passed = sum(trial_passed) >= need
    rep_idx = next(i for i, p in enumerate(trial_passed) if p == passed)
    rep_res, rep_rows = trials[rep_idx]

    metrics = []
    for i, m in enumerate(rep_rows):
        per_trial = [rows[i] for _, rows in trials if i < len(rows) and rows[i]["name"] == m["name"]]
        scores = [r["score"] for r in per_trial if r["score"] is not None]
        ok = sum(r["success"] for r in per_trial) >= need
        why = next((r for r in per_trial if r["success"] == ok), m)
        metrics.append(
            {
                **m,
                "score": statistics.median(scores) if scores else None,
                "success": ok,
                "reason": why["reason"],
                "error": why["error"],
                **({"trial_scores": [r["score"] for r in per_trial]} if n > 1 else {}),
                **({"cached": True} if all(r.get("cached") for r in per_trial) else {}),
            }
        )

    results = [r for r, _ in trials]
    return {
        "name": case["name"],
        "hash": case_hash(case),
        "input": case["input"],
        "answer": rep_res.answer,
        "passed": passed,
        "trials": n,
        "trial_passed": trial_passed,
        "flaky": len(set(trial_passed)) > 1,
        "cost_usd": round(statistics.fmean(r.cost_usd for r in results), 8),
        "latency_s": round(statistics.fmean(r.latency_s for r in results), 3),
        "llm_calls": round(statistics.fmean(len(r.steps) for r in results), 2),
        "models": rep_res.models_used,
        "tools_called": [{"name": t.name, "arguments": t.arguments} for t in rep_res.tool_calls],
        # Models that failed before the one that served the call (gateway fallback chain).
        "fallback_errors": [e for r in results for s in r.steps for e in s.get("fallback_errors") or []],
        "expected_tools": [t["name"] for t in case.get("expected_tools") or []],
        "metrics": metrics,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(ROOT / "evals" / "dataset.yaml"))
    ap.add_argument("--out", default=str(ROOT / "results" / "latest.json"))
    ap.add_argument("--baseline", help="previous latest.json to gate cost regressions against")
    ap.add_argument("--min-pass-rate", type=float, default=float(os.environ.get("EVAL_MIN_PASS_RATE", "0.9")))
    ap.add_argument(
        "--max-cost-regression",
        type=float,
        default=0.25,
        help="allowed rise in summed cost of matched tasks (fraction)",
    )
    ap.add_argument("--trials", type=int, default=1, help="run each task N times; majority decides pass/fail")
    ap.add_argument(
        "--judge",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="run LLM-judged metrics (default: on in live mode; needs live mode)",
    )
    ap.add_argument("--judge-cache-in", help="judge-cache.json from a previous run to reuse verdicts from")
    ap.add_argument("--judge-cache-out", help="where to write the cache (default: next to --out)")
    args = ap.parse_args()
    if args.trials < 1:
        ap.error("--trials must be >= 1")

    live = not is_mock_mode()
    cases = yaml.safe_load(Path(args.dataset).read_text())["cases"]
    app = create_app()
    judge = GatewayJudge(app=app)
    judging = live if args.judge is None else args.judge
    if judging and not live:
        print("--judge needs live mode (mock has no model to judge with): judged metrics skipped")
        judging = False
    cache = JudgeCache.load(args.judge_cache_in) if judging else None

    t0 = time.perf_counter()
    trial_results: list[list[AgentResult]] = []
    for _ in range(args.trials):
        results, available_tools = asyncio.run(run_agent(cases, app))
        trial_results.append(results)
    agent_wall = time.perf_counter() - t0
    n_trials = args.trials

    def tc_name(case: dict, t: int) -> str:
        return case["name"] if n_trials == 1 else f"{case['name']}#{t + 1}"

    tool_docs = {t.name: t.description or "" for t in available_tools}
    test_cases = [
        to_test_case(c, r, tool_docs, test_name=tc_name(c, t))
        for t, results in enumerate(trial_results)
        for c, r in zip(cases, results, strict=True)
    ]
    metrics = build_metrics(live, judge, available_tools, judging=judging, cache=cache)
    evaluation = evaluate(
        test_cases=test_cases,
        metrics=metrics,
        async_config=AsyncConfig(run_async=live, max_concurrent=4),
        display_config=DisplayConfig(print_results=False, show_indicator=False),
        error_config=METRIC_ERRORS,
    )

    by_name = {tr.name: tr for tr in evaluation.test_results}
    case_rows, metric_totals, errors = [], {}, []
    for i, case in enumerate(cases):
        trials = [
            (trial_results[t][i], metric_rows(by_name[tc_name(case, t)], cache.hits if cache else None))
            for t in range(n_trials)
        ]
        errors += metric_errors([(case["name"], rows) for _, rows in trials])
        row = aggregate_case(case, trials)
        for m in row["metrics"]:
            tot = metric_totals.setdefault(m["name"], [0, 0])
            tot[0] += int(m["success"])
            tot[1] += 1
        case_rows.append(row)

    # Routing and token counts are per-trial averages, comparable with 1-trial runs.
    agent_results = [r for results in trial_results for r in results]
    routing: dict[str, float] = {}
    cost_by_model: dict[str, float] = {}
    for r in agent_results:
        for s in r.steps:
            routing[s["model"]] = routing.get(s["model"], 0) + 1 / n_trials
            cost_by_model[s["model"]] = cost_by_model.get(s["model"], 0.0) + s["cost_usd"] / n_trials
    routing = {k: (round(v, 2) if n_trials > 1 else int(round(v))) for k, v in routing.items()}

    # Counterfactual: what would the same token volume cost on the priciest model?
    catalog = app.state.catalog
    priciest = max(catalog.models, key=lambda m: m.price_in + m.price_out)
    in_tok = sum(r.input_tokens for r in agent_results) / n_trials
    out_tok = sum(r.output_tokens for r in agent_results) / n_trials
    total_cost = sum(c["cost_usd"] for c in case_rows)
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
        "judge_calls": judge.calls,
        "judge_cache_hits": len(cache.hits) if cache else 0,
        "judge_cache_lookups": cache.lookups if cache else 0,
        "judge_format_failures": judge.format_failures,
        "metric_errors": len(errors),
        "avg_latency_s": round(statistics.fmean(c["latency_s"] for c in case_rows), 3),
        "agent_wall_s": round(agent_wall, 2),
        "trials": n_trials,
        "flaky": [c["name"] for c in case_rows if c["flaky"]],
        "llm_calls": round(sum(routing.values()), 2),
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
        "dataset_hash": dataset_hash(cases),
        "metric_errors": errors,
        "fallbacks": fallback_report([s for r in agent_results for s in r.steps]),
        "judge_model": judge.get_model_name() if judging else None,
        "summary": summary,
        "cases": case_rows,
    }

    # ---- gates -----------------------------------------------------------
    failures = list(run["fallbacks"]["failures"])
    for m in run["fallbacks"]["flaky"]:
        v = run["fallbacks"]["models"][m]
        print(f"fallback warning: {m} failed {v['failures']} calls (served {v['served']}): {v['sample_error'][:160]}")
    for e in errors:
        print(f"metric error (recorded as a failure): {e['case']} / {e['metric']}: {e['error'][:160]}")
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
            report = compare_costs(base, run, max_regression=args.max_cost_regression)
            run["cost_gate"] = report
            failures.extend(report["failures"])
            print(format_report(report))
    run["gate"] = {"passed": not failures, "failures": failures, "min_pass_rate": args.min_pass_rate}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(run, indent=2, default=str))
    if cache is not None:
        cache.dump(args.judge_cache_out or out.parent / "judge-cache.json")
        print(f"judge: {judge.calls} calls, ${judge.total_cost_usd:.4f}, cache {len(cache.hits)}/{cache.lookups} hits")

    print(f"\n{'case':<30}{'pass':<14}{'cost $':>12}  models")
    for c in case_rows:
        mark = "ok" if c["passed"] else "FAIL"
        if n_trials > 1:
            mark += f" {sum(c['trial_passed'])}/{n_trials}" + (" flaky" if c["flaky"] else "")
        print(f"{c['name']:<30}{mark:<14}{c['cost_usd']:>12.6f}  {','.join(sorted(set(c['models'])))}")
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
