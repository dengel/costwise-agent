"""Render results/latest.json as Markdown (for $GITHUB_STEP_SUMMARY or PR comments)."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def judge_line(run: dict) -> str:
    s = run["summary"]
    if not run.get("judge_model"):
        return "**Judge:** off (deterministic metrics only)."
    look, hits = s.get("judge_cache_lookups", 0), s.get("judge_cache_hits", 0)
    rate = f"{hits / look:.0%}" if look else "n/a"
    bad = s.get("judge_format_failures", 0)
    return (
        f"**Judge:** `{run['judge_model']}`, {s.get('judge_calls', '?')} calls, "
        f"${s['judge_cost_usd']:.4f}, cache hits {hits}/{look} ({rate})."
        + (f" {bad} malformed {'reply' if bad == 1 else 'replies'} recorded as failed metrics." if bad else "")
    )


def errors_lines(errors: list[dict]) -> list[str]:
    """Metrics that raised instead of scoring; each counts as a failed metric."""
    if not errors:
        return []
    shown = ", ".join(sorted({f"{e['case']} / {e['metric']}" for e in errors})[:5])
    return [f"**Metric errors:** {len(errors)}, recorded as failures ({shown}).", ""]


def fallback_section(report: dict | None) -> list[str]:
    if not report or not report["models"]:
        return []
    out = [
        "",
        "### Provider fallbacks",
        "",
        f"{report['fallback_calls']} LLM calls fell back to another model.",
        "",
        "| Model | Failed calls | Calls served | Status | Example error |",
        "|---|---|---|---|---|",
    ]
    for m, v in report["models"].items():
        status = "❌ broken" if m in report["broken"] else "⚠️ intermittent"
        err = v["sample_error"].replace("\n", " ").replace("|", "/")[:160]
        out.append(f"| `{m}` | {v['failures']} | {v['served']} | {status} | {err} |")
    return out


def cost_section(report: dict | None) -> list[str]:
    if not report:
        return ["", "### Cost vs baseline", "", "_No baseline in the same mode: cost gate skipped._"]
    out = [
        "",
        "### Cost vs baseline",
        "",
        f"Baseline `{report['baseline_sha']}` (run {report['baseline_run_id']}): "
        f"{report['matched']} matched tasks, ${report['base_total_usd']:.6f} → ${report['now_total_usd']:.6f} "
        f"(**{report['change']:+.0%}**). {'✅ within limits' if report['passed'] else '❌ regression'}",
    ]
    if report["movers"]:
        out += ["", "| Top movers | Baseline $ | Now $ | Δ $ |", "|---|---|---|---|"]
        out += [f"| `{m['name']}` | {m['base']:.6f} | {m['now']:.6f} | {m['delta']:+.6f} |" for m in report["movers"]]
    if report["unmatched"]:
        out += ["", "Not gated: " + ", ".join(f"`{u['name']}` ({u['why']})" for u in report["unmatched"])]
    return out


def render(run: dict, dashboard_url: str | None = None) -> str:
    s = run["summary"]
    gate = run.get("gate", {})
    icon = "✅" if gate.get("passed", True) else "❌"
    lines = [
        f"## {icon} Agent evals · {run['mode']} mode · `{run['git_sha']}`",
        "",
        "| Pass rate | Avg cost / task | Total cost | Saved vs. always-frontier | LLM calls |",
        "|---|---|---|---|---|",
        f"| **{s['pass_rate']:.0%}** ({s['passed']}/{s['cases']}) | ${s['avg_cost_per_case_usd']:.6f} "
        f"| ${s['total_cost_usd']:.6f} | {s['savings_vs_frontier']:.0%} vs `{s['always_frontier_model']}` "
        f"| {s['llm_calls']} |",
        "",
        "**Routing:** " + ", ".join(f"`{m}` × {n}" for m, n in sorted(s["routing"].items())),
        "",
        judge_line(run),
        "",
        *errors_lines(run.get("metric_errors") or []),
        "| Metric | Pass rate |",
        "|---|---|",
        *[f"| {k} | {v:.0%} |" for k, v in s["metric_pass_rates"].items()],
        "",
    ]
    if s.get("trials", 1) > 1:
        flaky = s.get("flaky") or []
        lines.append(
            f"**Trials:** {s['trials']} per task, majority decides. "
            + (f"**Flaky** (trials disagreed): {', '.join(f'`{n}`' for n in flaky)}" if flaky else "No flaky tasks.")
        )
        lines.append("")
    for f in gate.get("failures", []):
        lines.append(f"> **Gate failed:** {f}")
    lines += cost_section(run.get("cost_gate"))
    lines += fallback_section(run.get("fallbacks"))
    failed = [c for c in run["cases"] if not c["passed"]]
    if failed:
        lines += ["", "### Failing tasks", "", "| Task | Metric | Reason |", "|---|---|---|"]
        for c in failed:
            for m in c["metrics"]:
                if not m["success"]:
                    reason = (m.get("reason") or m.get("error") or "").replace("\n", " ").replace("|", "/")[:200]
                    lines.append(f"| `{c['name']}` | {m['name']} | {reason} |")
    if dashboard_url:
        lines += ["", f"[Open dashboard]({dashboard_url})"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "results/latest.json"
    url = sys.argv[2] if len(sys.argv) > 2 else None
    print(render(json.loads(Path(path).read_text()), url))
