"""Cache LLM-judge verdicts so unchanged answers are never judged twice.

Key = sha256(metric name + criteria + judge model + input + actual output +
expected output + context [+ tools called/expected]). A hit reuses the stored
score, reason and success; the run records which verdicts were cached.

The cache file travels with the eval results artifact (results/judge-cache.json),
fetched from the last successful main run the same way as the cost baseline.

Live agent answers usually differ run to run, so hits mostly come from re-runs on
unchanged answers (re-tried CI jobs, reruns after a gate fix, identical replies on
simple tasks), not from every run.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from deepeval.metrics import BaseMetric
from deepeval.metrics.utils.metrics import copy_metrics
from deepeval.test_case import LLMTestCase

MAX_ENTRIES = 5000


def _criteria(metric: BaseMetric) -> str:
    steps = getattr(metric, "evaluation_steps", None)
    return json.dumps(
        {"criteria": getattr(metric, "criteria", None), "steps": steps, "threshold": metric.threshold}, sort_keys=True
    )


def _model_name(metric: BaseMetric) -> str:
    model = getattr(metric, "model", None)
    return model.get_model_name() if hasattr(model, "get_model_name") else str(model)


def _tools(calls) -> list:
    return [{"name": c.name, "args": c.input_parameters} for c in calls or []]


def cache_key(metric: BaseMetric, tc: LLMTestCase) -> str:
    payload = {
        "metric": metric.__name__,
        "criteria": _criteria(metric),
        "judge": _model_name(metric),
        "input": tc.input,
        "actual_output": tc.actual_output,
        "expected_output": tc.expected_output,
        "context": tc.context,
        "tools_called": _tools(tc.tools_called),
        "expected_tools": _tools(tc.expected_tools),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


class JudgeCache:
    def __init__(self, entries: dict | None = None):
        self.entries: dict[str, dict] = dict(entries or {})
        self.used: list[str] = []  # keys read or written this run, newest last
        self.hits: set[tuple[str, str]] = set()  # (test case name, metric name)
        self.lookups = 0

    @classmethod
    def load(cls, path: str | Path | None) -> JudgeCache:
        if path and Path(path).exists():
            try:
                return cls(json.loads(Path(path).read_text()).get("entries", {}))
            except (json.JSONDecodeError, AttributeError):
                pass
        return cls()

    def dump(self, path: str | Path) -> None:
        # Keep this run's entries first, then the most recent others, up to MAX_ENTRIES.
        keep = list(dict.fromkeys(reversed(self.used)))
        keep += [k for k in reversed(list(self.entries)) if k not in set(keep)]
        keep = keep[:MAX_ENTRIES]
        out = {k: self.entries[k] for k in reversed(keep)}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({"version": 1, "entries": out}, indent=0))

    def get(self, key: str) -> dict | None:
        self.lookups += 1
        hit = self.entries.get(key)
        if hit is not None:
            self.used.append(key)
        return hit

    def put(self, key: str, verdict: dict) -> None:
        self.entries[key] = verdict
        self.used.append(key)


class CachedJudgeMetric(BaseMetric):
    """Wraps a judge-backed metric. On a cache hit the inner metric (and judge) is skipped.

    Each miss runs on a fresh copy of the inner metric: DeepEval re-creates this wrapper
    per test case with the same `inner` object, and concurrent test cases must not share
    one metric's score/reason state.
    """

    def __init__(self, inner: BaseMetric, cache: JudgeCache):
        self.inner = inner
        self.cache = cache
        self.threshold = inner.threshold
        self.async_mode = getattr(inner, "async_mode", True)
        self.include_reason = True
        self.evaluation_model = getattr(inner, "evaluation_model", None)
        self.cached = False

    @property
    def __name__(self):
        return self.inner.__name__

    def _from_cache(self, tc: LLMTestCase) -> tuple[str, bool]:
        key = cache_key(self.inner, tc)
        hit = self.cache.get(key)
        if hit is None:
            return key, False
        self.score, self.reason, self.success = hit["score"], hit["reason"], hit["success"]
        self.error, self.evaluation_cost, self.cached = None, 0.0, True
        self.cache.hits.add((tc.name, self.__name__))
        return key, True

    def _store(self, key: str, m: BaseMetric) -> float:
        self.score, self.reason, self.error = m.score, m.reason, m.error
        self.success = m.is_successful()
        self.evaluation_cost = getattr(m, "evaluation_cost", None)
        if m.error is None and m.score is not None:
            self.cache.put(key, {"score": m.score, "reason": m.reason, "success": self.success})
        return self.score

    async def a_measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        key, hit = self._from_cache(test_case)
        if hit:
            return self.score
        m = copy_metrics([self.inner])[0]
        await m.a_measure(test_case, *args, **kwargs)  # errors propagate as without the cache
        return self._store(key, m)

    def measure(self, test_case: LLMTestCase, *args, **kwargs) -> float:
        key, hit = self._from_cache(test_case)
        if hit:
            return self.score
        m = copy_metrics([self.inner])[0]
        m.measure(test_case, *args, **kwargs)
        return self._store(key, m)

    def is_successful(self) -> bool:
        return bool(self.success) and self.error is None
