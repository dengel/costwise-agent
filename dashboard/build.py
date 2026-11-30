"""Build the static eval dashboard.

    python dashboard/build.py --latest results/latest.json \
        --history-in prev_history.json --out site

Appends the latest run's summary to the history (keeps the last 200 runs),
writes site/data/{history,latest,experiments}.json and site/index.html with
the data inlined, so the page works from GitHub Pages and from file:// alike.

With --experiment, the run is recorded in experiments.json instead, and
history.json / latest.json pass through unchanged.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAX_RUNS = 200
MAX_EXPERIMENTS = 50


def compact(run: dict) -> dict:
    return {k: run.get(k) for k in ("run_id", "timestamp", "git_sha", "ref", "mode", "judge_model")} | {
        "summary": run["summary"],
        "gate_passed": run.get("gate", {}).get("passed", True),
    }


def experiment_record(run: dict, *, label: str, branch: str, baseline: dict | None = None) -> dict:
    """An experiment run, kept apart from main's history and baseline."""
    cases = [
        {
            "name": c["name"],
            "passed": c["passed"],
            "models": sorted(set(c.get("models") or [])),
            "failed": [
                {"name": m["name"], "score": m.get("score"), "reason": (m.get("reason") or m.get("error") or "")[:400]}
                for m in c.get("metrics", [])
                if not m.get("success")
            ],
        }
        for c in run.get("cases", [])
    ]
    base = None
    if baseline and baseline.get("mode") == run.get("mode"):
        base = {"git_sha": baseline.get("git_sha"), "summary": baseline["summary"]}
    return compact(run) | {
        "label": label,
        "branch": branch,
        "cases": cases,
        "baseline": base,
        "extra": run.get("experiment"),
    }


def _load_list(path: str | None) -> list[dict]:
    if not path or not Path(path).exists():
        return []
    try:
        data = json.loads(Path(path).read_text() or "[]")
    except json.JSONDecodeError:
        return []
    return data if isinstance(data, list) else []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--latest", default="results/latest.json", help="main's latest run (the dashboard's headline)")
    ap.add_argument("--history-in", help="existing history.json (missing/empty is fine)")
    ap.add_argument("--experiments-in", help="existing experiments.json, carried forward (missing/empty is fine)")
    ap.add_argument("--experiment", help="results of an experiment run; recorded in experiments.json only")
    ap.add_argument("--experiment-baseline", help="main's run in the experiment's mode, to compare against")
    ap.add_argument("--label", default="", help="experiment label")
    ap.add_argument("--branch", default="", help="experiment branch")
    ap.add_argument("--out", default="site")
    a = ap.parse_args()

    latest = json.loads(Path(a.latest).read_text())
    history = _load_list(a.history_in)
    experiments = _load_list(a.experiments_in)
    if a.experiment:
        # Experiments never touch history.json or latest.json: latest.json is the cost-gate baseline.
        base = None
        if a.experiment_baseline and Path(a.experiment_baseline).exists():
            base = json.loads(Path(a.experiment_baseline).read_text())
        run = json.loads(Path(a.experiment).read_text())
        exp = experiment_record(run, label=a.label, branch=a.branch, baseline=base)
        # A rerun of the same experiment (branch + label + mode) replaces the earlier record.
        same = lambda e: (e.get("branch"), e.get("label"), e.get("mode")) == (exp["branch"], exp["label"], exp["mode"])  # noqa: E731
        experiments = [e for e in experiments if e.get("run_id") != exp.get("run_id") and not same(e)]
        experiments.append(exp)
        experiments = experiments[-MAX_EXPERIMENTS:]
    else:
        history = [h for h in history if h.get("run_id") != latest.get("run_id")]
        history.append(compact(latest))
        history = history[-MAX_RUNS:]

    out = Path(a.out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "data" / "history.json").write_text(json.dumps(history, indent=1))
    (out / "data" / "latest.json").write_text(json.dumps(latest, indent=1))
    (out / "data" / "experiments.json").write_text(json.dumps(experiments, indent=1))

    payload = json.dumps({"history": history, "latest": latest, "experiments": experiments}).replace("</", "<\\/")
    html = (HERE / "index.html").read_text().replace("/*__DATA__*/null", payload)
    (out / "index.html").write_text(html)
    print(f"dashboard: {len(history)} runs, {len(experiments)} experiments -> {out / 'index.html'}")


if __name__ == "__main__":
    main()
