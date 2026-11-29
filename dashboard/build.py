"""Build the static eval dashboard.

    python dashboard/build.py --latest results/latest.json \
        --history-in prev_history.json --out site

Appends the latest run's summary to the history (keeps the last 200 runs),
writes site/data/{history,latest}.json and site/index.html with the data
inlined, so the page works from GitHub Pages and from file:// alike.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAX_RUNS = 200


def compact(run: dict) -> dict:
    return {k: run.get(k) for k in ("run_id", "timestamp", "git_sha", "ref", "mode", "judge_model")} | {
        "summary": run["summary"],
        "gate_passed": run.get("gate", {}).get("passed", True),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--latest", default="results/latest.json")
    ap.add_argument("--history-in", help="existing history.json (missing/empty is fine)")
    ap.add_argument("--out", default="site")
    a = ap.parse_args()

    latest = json.loads(Path(a.latest).read_text())
    history: list[dict] = []
    if a.history_in and Path(a.history_in).exists():
        try:
            history = json.loads(Path(a.history_in).read_text() or "[]")
        except json.JSONDecodeError:
            history = []
    history = [h for h in history if h.get("run_id") != latest.get("run_id")]
    history.append(compact(latest))
    history = history[-MAX_RUNS:]

    out = Path(a.out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "data" / "history.json").write_text(json.dumps(history, indent=1))
    (out / "data" / "latest.json").write_text(json.dumps(latest, indent=1))

    payload = json.dumps({"history": history, "latest": latest}).replace("</", "<\\/")
    html = (HERE / "index.html").read_text().replace("/*__DATA__*/null", payload)
    (out / "index.html").write_text(html)
    print(f"dashboard: {len(history)} runs -> {out / 'index.html'}")


if __name__ == "__main__":
    main()
