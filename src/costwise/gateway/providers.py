"""Provider adapters. Everything speaks the OpenAI chat-completions wire format."""

from __future__ import annotations

import asyncio
import weakref

import httpx

from .catalog import Catalog, ModelSpec
from .mock_llm import mock_completion


class ProviderError(Exception):
    def __init__(self, model: str, status: int | None, detail: str):
        super().__init__(f"{model}: {status} {detail}")
        self.model, self.status, self.detail = model, status, detail


class ProviderClient:
    def __init__(self, catalog: Catalog, *, mock: bool, timeout: float = 120.0):
        self.catalog = catalog
        self.mock = mock
        self.timeout = timeout
        # One pooled client per event loop: the app may be driven from several loops
        # (e.g. the agent run and DeepEval's judge threads in run_evals).
        self._clients: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient] = (
            weakref.WeakKeyDictionary()
        )

    def _http(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        client = self._clients.get(loop)
        if client is None or client.is_closed:
            client = self._clients[loop] = httpx.AsyncClient(timeout=self.timeout)
        return client

    async def complete(self, model: ModelSpec, body: dict) -> dict:
        if self.mock:
            return mock_completion(model.id, body)

        prov = self.catalog.providers[model.provider]
        payload = {**body, **model.params, "model": model.id, "stream": False}
        try:
            r = await self._http().post(
                f"{prov.base_url.rstrip('/')}/chat/completions",
                json=payload,
                headers={"Authorization": f"Bearer {prov.api_key}", "x-api-key": prov.api_key or ""},
            )
        except httpx.HTTPError as e:
            raise ProviderError(model.id, None, repr(e)) from e
        if r.status_code >= 400:
            raise ProviderError(model.id, r.status_code, r.text[:500])
        return r.json()

    async def aclose(self) -> None:
        client = self._clients.pop(asyncio.get_running_loop(), None)
        if client is not None:
            await client.aclose()
