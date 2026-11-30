"""Cost gate: compare this run's per-task cost with a baseline run, like with like.

A task is compared only when it exists in both runs with the same definition:
the same `hash` (sha256 of its normalized input + expected tools). Baselines
written before hashes existed are matched on name + normalized input instead.
New or changed tasks are reported as "no baseline" and never gated, so growing
or editing the golden set can't look like a regression.

Fails when
  * the summed cost of the matched tasks rises more than `max_regression`, or
  * any single matched task costs more than `case_factor`x its baseline AND
    more than `case_floor_usd` above it (the floor stops tiny tasks flapping).
"""

from __future__ import annotations

import hashlib
import json


def normalize(text: str) -> str:
    return " ".join((text or "").split()).lower()


def case_hash(case: dict) -> str:
    """Stable identity of a golden task's definition (not its name or budget)."""
    payload = {"input": normalize(case.get("input", "")), "expected_tools": case.get("expected_tools") or []}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def dataset_hash(cases: list[dict]) -> str:
    joined = "\n".join(f"{c['name']}:{case_hash(c)}" for c in sorted(cases, key=lambda c: c["name"]))
    return hashlib.sha256(joined.encode()).hexdigest()


def compare_costs(
    base: dict,
    run: dict,
    *,
    max_regression: float = 0.25,
    case_factor: float = 2.0,
    case_floor_usd: float = 0.001,
) -> dict:
    base_cases = {c["name"]: c for c in base.get("cases", [])}
    matched, unmatched = [], []
    for c in run.get("cases", []):
        b = base_cases.get(c["name"])
        if b is None:
            unmatched.append({"name": c["name"], "why": "new task, no baseline"})
            continue
        if "hash" in b:
            same = b["hash"] == c.get("hash")
        else:  # baseline predates per-task hashes
            same = normalize(b.get("input", "")) == normalize(c.get("input", ""))
        if not same:
            unmatched.append({"name": c["name"], "why": "task definition changed, no baseline"})
            continue
        bc, nc = float(b["cost_usd"]), float(c["cost_usd"])
        matched.append(
            {"name": c["name"], "base": bc, "now": nc, "delta": nc - bc, "ratio": (nc / bc) if bc > 0 else None}
        )

    base_total = sum(m["base"] for m in matched)
    now_total = sum(m["now"] for m in matched)
    change = (now_total - base_total) / base_total if base_total > 0 else 0.0
    failures = []
    if matched and change > max_regression:
        failures.append(
            f"cost of {len(matched)} matched tasks up {change:+.0%} "
            f"(${base_total:.6f} -> ${now_total:.6f}, limit {max_regression:+.0%})"
        )
    for m in matched:
        if m["now"] > case_factor * m["base"] and m["delta"] > case_floor_usd:
            failures.append(
                f"task {m['name']} cost {m['now'] / m['base'] if m['base'] else float('inf'):.1f}x baseline "
                f"(${m['base']:.6f} -> ${m['now']:.6f})"
            )
    movers = sorted((m for m in matched if m["delta"]), key=lambda m: abs(m["delta"]), reverse=True)[:3]
    return {
        "baseline_sha": base.get("git_sha"),
        "baseline_run_id": base.get("run_id"),
        "matched": len(matched),
        "base_total_usd": round(base_total, 8),
        "now_total_usd": round(now_total, 8),
        "change": round(change, 4),
        "movers": [{k: (round(v, 8) if isinstance(v, float) else v) for k, v in m.items()} for m in movers],
        "unmatched": unmatched,
        "failures": failures,
        "passed": not failures,
    }


def format_report(report: dict) -> str:
    lines = [
        f"cost vs baseline {report['baseline_sha']}: {report['matched']} matched tasks "
        f"${report['base_total_usd']:.6f} -> ${report['now_total_usd']:.6f} ({report['change']:+.0%})"
    ]
    if report["movers"]:
        lines.append(f"  {'top movers':<30}{'baseline $':>12}{'now $':>12}{'delta $':>12}")
        for m in report["movers"]:
            lines.append(f"  {m['name']:<30}{m['base']:>12.6f}{m['now']:>12.6f}{m['delta']:>+12.6f}")
    for u in report["unmatched"]:
        lines.append(f"  {u['name']}: {u['why']}")
    return "\n".join(lines)
