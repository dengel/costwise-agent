"""OpenAI-compatible LLM gateway with cost-based routing.

    POST /v1/chat/completions   model="auto" -> routed; any catalog id -> pinned
    GET  /v1/models             catalog
    GET  /stats                 spend + routing ledger
    GET  /healthz

Optional request headers:
    x-costwise-min-tier: 1|2|3     raise the capability floor
    x-costwise-max-cost: 0.01      per-request USD ceiling (cannot exceed policy)

Every response carries x-costwise-* headers and a `costwise` object in the body
describing the routing decision and actual cost.
"""

from __future__ import annotations

import os
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse

from .catalog import Catalog
from .ledger import Ledger, LedgerEntry
from .providers import ProviderClient, ProviderError
from .router import BudgetExceeded, NoEligibleModel, Router


def is_mock_mode() -> bool:
    return os.environ.get("COSTWISE_MODE", "mock").lower() == "mock"


def create_app(catalog: Catalog | None = None, *, mock: bool | None = None) -> FastAPI:
    catalog = catalog or Catalog.load()
    mock = is_mock_mode() if mock is None else mock
    router = Router(catalog, live=not mock)
    ledger = Ledger()
    providers = ProviderClient(catalog, mock=mock)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        await providers.aclose()

    app = FastAPI(title="costwise gateway", version="0.1.0", lifespan=lifespan)
    app.state.router, app.state.ledger, app.state.catalog = router, ledger, catalog

    @app.get("/healthz")
    async def healthz():
        return {"ok": True, "mode": "mock" if mock else "live"}

    @app.get("/v1/models")
    async def list_models():
        data = [{"id": "auto", "object": "model", "owned_by": "costwise"}]
        data += [
            {
                "id": m.id,
                "object": "model",
                "owned_by": m.provider,
                "tier": m.tier,
                "price_in_per_mtok": m.price_in,
                "price_out_per_mtok": m.price_out,
            }
            for m in catalog.models
        ]
        return {"object": "list", "data": data}

    @app.get("/stats")
    async def stats():
        return ledger.stats()

    @app.post("/v1/chat/completions")
    async def chat_completions(
        request: Request,
        x_costwise_min_tier: int | None = Header(default=None),
        x_costwise_max_cost: float | None = Header(default=None),
    ):
        body = await request.json()
        if body.get("stream"):
            raise HTTPException(400, "streaming is not supported by this gateway yet")
        messages = body.get("messages") or []
        tools = body.get("tools")
        request_id = f"cw-{uuid.uuid4().hex[:12]}"

        try:
            decision = router.route(
                messages,
                tools,
                requested_model=body.get("model", "auto"),
                min_tier=x_costwise_min_tier,
                max_cost_usd=x_costwise_max_cost,
                spent_today_usd=ledger.spent_today(),
            )
        except BudgetExceeded as e:
            raise HTTPException(429, str(e)) from e
        except NoEligibleModel as e:
            raise HTTPException(400, str(e)) from e

        errors: list[str] = []
        for attempt, model in enumerate(decision.chain):
            started = time.perf_counter()
            try:
                resp = await providers.complete(model, body)
            except ProviderError as e:
                router.breaker.record_failure(model.id)
                errors.append(str(e))
                ledger.add(
                    LedgerEntry(
                        ts=time.time(),
                        request_id=request_id,
                        model=model.id,
                        tier=model.tier,
                        required_tier=decision.required_tier,
                        input_tokens=0,
                        output_tokens=0,
                        cost_usd=0.0,
                        latency_ms=(time.perf_counter() - started) * 1000,
                        fallbacks=attempt,
                        reason=decision.reason,
                        ok=False,
                    )
                )
                continue

            router.breaker.record_success(model.id)
            latency_ms = (time.perf_counter() - started) * 1000
            usage = resp.get("usage") or {}
            in_tok = int(usage.get("prompt_tokens", decision.input_tokens_est))
            out_tok = int(usage.get("completion_tokens", 0))
            cost = model.cost(in_tok, out_tok)
            ledger.add(
                LedgerEntry(
                    ts=time.time(),
                    request_id=request_id,
                    model=model.id,
                    tier=model.tier,
                    required_tier=decision.required_tier,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    cost_usd=cost,
                    latency_ms=latency_ms,
                    fallbacks=attempt,
                    reason=decision.reason,
                )
            )
            meta = {
                "request_id": request_id,
                "model": model.id,
                "tier": model.tier,
                "required_tier": decision.required_tier,
                "signals": decision.signals,
                "reason": decision.reason,
                "fallbacks": attempt,
                "fallback_errors": errors,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "cost_usd": round(cost, 8),
                "latency_ms": round(latency_ms, 1),
            }
            resp["costwise"] = meta
            return JSONResponse(
                resp,
                headers={
                    "x-costwise-request-id": request_id,
                    "x-costwise-model": model.id,
                    "x-costwise-tier": str(model.tier),
                    "x-costwise-cost-usd": f"{cost:.8f}",
                    "x-costwise-fallbacks": str(attempt),
                },
            )

        raise HTTPException(502, {"message": "all candidate models failed", "errors": errors})

    return app


def main() -> None:  # pragma: no cover
    import uvicorn

    uvicorn.run(
        "costwise.gateway.app:create_app",
        factory=True,
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "4000")),
    )
