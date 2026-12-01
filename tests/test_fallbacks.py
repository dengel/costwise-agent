import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evals"))
from fallbacks import fallback_report  # noqa: E402
from summary_md import fallback_section  # noqa: E402

TERRA_400 = 'gpt-6.1-terra: 400 {"error": {"message": "Function tools with reasoning_effort are not supported"}}'


def step(model, *errors):
    return {"model": model, "fallback_errors": list(errors)}


def test_no_fallbacks_is_clean():
    r = fallback_report([step("claude-haiku-5-5"), step("gpt-6.1-terra")])
    assert r == {"fallback_calls": 0, "models": {}, "broken": [], "flaky": [], "failures": []}
    assert fallback_section(r) == []


def test_model_that_never_served_is_broken_and_fails_the_gate():
    # The real incident: every tier-2 call 400'd on terra and Sonnet answered.
    steps = [step("claude-haiku-5-5")] * 5 + [step("claude-sonnet-5-5", TERRA_400)] * 3
    r = fallback_report(steps)
    assert r["broken"] == ["gpt-6.1-terra"] and r["fallback_calls"] == 3
    assert r["models"]["gpt-6.1-terra"] == {"failures": 3, "served": 0, "sample_error": TERRA_400}
    assert len(r["failures"]) == 1 and "failed all 3 calls" in r["failures"][0]
    assert "❌ broken" in "\n".join(fallback_section(r))


def test_intermittent_failures_only_warn():
    steps = [step("gpt-6.1-terra")] * 4 + [step("claude-sonnet-5-5", "gpt-6.1-terra: 529 overloaded")]
    r = fallback_report(steps)
    assert r["broken"] == [] and r["flaky"] == ["gpt-6.1-terra"] and r["failures"] == []
    assert r["models"]["gpt-6.1-terra"]["served"] == 4
    assert "⚠️ intermittent" in "\n".join(fallback_section(r))


def test_single_failure_with_no_other_use_is_not_an_outage():
    r = fallback_report([step("claude-haiku-5-5", "gpt-6-luna: None ReadTimeout()")])
    assert r["broken"] == [] and r["flaky"] == ["gpt-6-luna"]


def test_one_call_falling_back_twice_counts_both_models():
    r = fallback_report([step("claude-opus-5-5", TERRA_400, "claude-sonnet-5-5: 529 overloaded")] * 2)
    assert r["fallback_calls"] == 2 and r["broken"] == ["claude-sonnet-5-5", "gpt-6.1-terra"]
