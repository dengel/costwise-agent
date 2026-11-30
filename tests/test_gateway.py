import httpx
import pytest

from costwise.gateway.app import create_app
from costwise.gateway.providers import ProviderError


@pytest.fixture
def app():
    return create_app(mock=True)


async def post(app, body, headers=None):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        return await c.post("/v1/chat/completions", json=body, headers=headers or {})


async def test_auto_routes_and_reports_cost(app):
    r = await post(app, {"model": "auto", "messages": [{"role": "user", "content": "hello"}]})
    assert r.status_code == 200
    assert r.headers["x-costwise-model"] == "claude-haiku-5-5"
    meta = r.json()["costwise"]
    assert meta["cost_usd"] > 0 and meta["tier"] == 1
    assert app.state.ledger.stats()["requests"] == 1


async def test_min_tier_header(app):
    r = await post(app, {"messages": [{"role": "user", "content": "hello"}]}, {"x-costwise-min-tier": "3"})
    assert r.headers["x-costwise-model"] == "claude-opus-5-5"


async def test_fallback_on_provider_error(app, monkeypatch):
    calls = []
    from costwise.gateway import providers as prov_mod

    orig = prov_mod.ProviderClient.complete

    async def flaky(self, model, body):
        calls.append(model.id)
        if model.id == "claude-haiku-5-5":
            raise ProviderError(model.id, 529, "overloaded")
        return await orig(self, model, body)

    monkeypatch.setattr(prov_mod.ProviderClient, "complete", flaky)
    r = await post(app, {"messages": [{"role": "user", "content": "hello"}]})
    assert r.status_code == 200
    # First choice fails, the next model in the chain serves it (whichever the catalog puts next).
    assert calls[0] == "claude-haiku-5-5" and len(calls) == 2 and calls[1] != calls[0]
    assert r.json()["costwise"]["fallbacks"] == 1
    assert app.state.ledger.stats()["errors"] == 1


async def test_streaming_rejected(app):
    r = await post(app, {"stream": True, "messages": []})
    assert r.status_code == 400


async def test_models_and_stats(app):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        ids = [m["id"] for m in (await c.get("/v1/models")).json()["data"]]
        assert ids[0] == "auto" and "claude-sonnet-5-5" in ids
        assert (await c.get("/healthz")).json()["mode"] == "mock"


async def test_model_params_merged_into_provider_request(monkeypatch):
    """Per-model params from the catalog reach the provider payload; the caller can't override model/stream."""
    import httpx

    from costwise.gateway.catalog import Catalog
    from costwise.gateway.providers import ProviderClient

    catalog = Catalog.load()
    model = catalog.get("gpt-6.1-terra")
    assert model.params == {"reasoning_effort": "none"}
    sent = {}

    async def fake_post(self, url, json, headers):
        sent.update(json)
        return httpx.Response(200, json={"choices": []}, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    client = ProviderClient(catalog, mock=False)
    await client.complete(model, {"messages": [], "model": "auto", "stream": True})
    assert sent["reasoning_effort"] == "none" and sent["model"] == "gpt-6.1-terra" and sent["stream"] is False
