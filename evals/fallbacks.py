"""Fallback report: which models failed during a run, and whether any is broken.

The gateway hides provider failures behind its fallback chain: a call that fails
on one model is retried on the next, the agent gets an answer, and the task can
pass. That is the point of the chain, but it also means a model that rejects
every request (a changed API, a revoked key, a removed model) leaves no trace in
the pass rate. That happened once already: gpt-6.1-terra 400'd on every call and
the run still scored 10/10 on Sonnet's answers.

Each gateway step records the errors of the models it fell back from, as
"<model id>: <status> <detail>". From those and the model that finally served
each call, this counts per model:

  failures  calls that model failed (and the gateway fell back from)
  served    calls that model answered

A model with failures and no served calls is BROKEN: it was tried and never
worked in this run. That fails the gate. Failures from a model that also served
calls are reported as a warning only (a transient blip, not an outage).
"""

from __future__ import annotations

from collections import Counter

MIN_FAILURES_FOR_BROKEN = 2  # one failed attempt alone is a blip, not an outage


def _model_of(error: str) -> str:
    return error.split(":", 1)[0].strip()


def fallback_report(steps: list[dict]) -> dict:
    """`steps`: the gateway metadata of every LLM call in the run (all trials)."""
    failures: Counter[str] = Counter()
    served: Counter[str] = Counter()
    sample: dict[str, str] = {}
    for s in steps:
        served[s["model"]] += 1
        for err in s.get("fallback_errors") or []:
            m = _model_of(err)
            failures[m] += 1
            sample.setdefault(m, err[:300])
    models = {m: {"failures": failures[m], "served": served[m], "sample_error": sample[m]} for m in sorted(failures)}
    broken = [m for m, v in models.items() if v["served"] == 0 and v["failures"] >= MIN_FAILURES_FOR_BROKEN]
    flaky = [m for m, v in models.items() if m not in broken]
    return {
        "fallback_calls": sum(1 for s in steps if s.get("fallback_errors")),
        "models": models,
        "broken": broken,
        "flaky": flaky,
        "failures": [
            f"model {m} failed all {v['failures']} calls it was tried on (served 0): {v['sample_error']}"
            for m, v in ((m, models[m]) for m in broken)
        ],
    }
