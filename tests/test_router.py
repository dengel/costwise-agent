import pytest

from costwise.gateway.catalog import Catalog, ModelSpec, Provider, RoutingPolicy
from costwise.gateway.router import BudgetExceeded, NoEligibleModel, Router, classify


def catalog(**policy) -> Catalog:
    return Catalog(
        providers={"p": Provider("p", "http://x", "COSTWISE_TEST_KEY")},
        models=[
            ModelSpec("small", "p", 1, 0.1, 0.5, context_window=10_000),
            ModelSpec("mid", "p", 2, 2.0, 10.0),
            ModelSpec("big", "p", 3, 4.0, 20.0),
        ],
        policy=RoutingPolicy(**policy),
    )


def user(text: str) -> list[dict]:
    return [{"role": "user", "content": text}]


def test_simple_request_goes_to_cheapest_model():
    d = Router(catalog(), live=False).route(user("Where is ORD-1?"))
    assert d.model.id == "small"
    assert [m.id for m in d.chain] == ["small", "mid", "big"]  # fallbacks ordered by cost


def test_reasoning_request_raises_tier():
    c = classify(user("Analyze and compare the trade-offs of these two plans"))
    assert c.tier == 2
    d = Router(catalog(), live=False).route(user("Analyze and compare the trade-offs of these two plans"))
    assert d.model.id == "mid"


def test_caller_min_tier_floor():
    d = Router(catalog(), live=False).route(user("hi"), min_tier=3)
    assert d.model.id == "big"


def test_context_window_excludes_small_model():
    long = "x " * 30_000  # ~15k tokens > small's 10k window
    d = Router(catalog(), live=False).route(user(long))
    assert d.model.id != "small"


def test_budget_pressure_forces_tier_1():
    d = Router(catalog(daily_budget_usd=1.0), live=False).route(
        user("Analyze the root cause step by step"), spent_today_usd=0.85
    )
    assert d.model.id == "small"
    assert "budget pressure" in d.reason


def test_budget_exhausted_refuses():
    with pytest.raises(BudgetExceeded):
        Router(catalog(daily_budget_usd=1.0), live=False).route(user("hi"), spent_today_usd=1.0)


def test_cost_ceiling_downgrades():
    # tier-3 request but a ceiling only the small model fits
    d = Router(catalog(), live=False).route(user("hi"), min_tier=3, max_cost_usd=0.0005)
    assert d.model.id == "small"
    assert "downgraded" in d.reason


def test_cost_ceiling_impossible():
    with pytest.raises(NoEligibleModel):
        Router(catalog(), live=False).route(user("hi"), max_cost_usd=1e-9)


def test_circuit_breaker_skips_failing_model():
    r = Router(catalog(breaker_failures=2), live=False)
    r.breaker.record_failure("small")
    r.breaker.record_failure("small")
    assert r.route(user("hi")).model.id == "mid"
    r.breaker.record_success("small")
    assert r.route(user("hi")).model.id == "small"


def test_live_mode_requires_credentials(monkeypatch):
    monkeypatch.delenv("COSTWISE_TEST_KEY", raising=False)
    with pytest.raises(NoEligibleModel):
        Router(catalog(), live=True).route(user("hi"))
    monkeypatch.setenv("COSTWISE_TEST_KEY", "k")
    assert Router(catalog(), live=True).route(user("hi")).model.id == "small"


def test_pinned_model_is_honoured():
    d = Router(catalog(), live=False).route(user("hi"), requested_model="mid")
    assert d.model.id == "mid" and d.reason == "pinned:mid"
    with pytest.raises(NoEligibleModel):
        Router(catalog(), live=False).route(user("hi"), requested_model="nope")


def test_default_catalog_loads():
    c = Catalog.load()
    assert {m.tier for m in c.models} == {1, 2, 3}


def test_openai_models_in_catalog_routing():
    """EXPERIMENT: OpenAI models compete on price/tier like any other model."""
    r = Router(Catalog.load(), live=False)
    # Price tie at tier 1 (Haiku vs gpt-6-luna): catalog order breaks it, OpenAI is first fallback.
    assert [m.id for m in r.route(user("hi")).chain[:2]] == ["claude-haiku-5-5", "gpt-6-luna"]
    # Tier 2: gpt-6.1-terra ($1/$5) undercuts Sonnet ($2/$10).
    assert r.route(user("Analyze and compare the trade-offs")).chain[0].id == "gpt-6.1-terra"


def test_openai_models_skipped_without_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    chain = Router(Catalog.load(), live=True).route(user("Analyze and compare the trade-offs")).chain
    assert all(not m.id.startswith("gpt-") for m in chain)
