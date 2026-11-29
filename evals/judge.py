"""DeepEval judge model that calls through the costwise gateway.

Dogfooding: eval spend is routed, budgeted and ledgered like any other traffic.
The judge pins a model (default claude-sonnet-5-5) rather than using "auto" so
scores stay comparable across runs. Point COSTWISE_JUDGE_MODEL at a model from a
different family than the agent to reduce self-preference bias.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import os
from typing import Any

import httpx
from deepeval.models.base_model import DeepEvalBaseLLM


class GatewayJudge(DeepEvalBaseLLM):
    def __init__(self, model: str | None = None, *, app: Any = None, base_url: str | None = None):
        self._model_id = model or os.environ.get("COSTWISE_JUDGE_MODEL", "claude-sonnet-5-5")
        self._app = app
        self._base_url = base_url or os.environ.get("GATEWAY_URL", "http://localhost:4000")
        self.total_cost_usd = 0.0
        super().__init__(self._model_id)

    def load_model(self):
        return self._model_id

    def get_model_name(self) -> str:
        return f"gateway/{self._model_id}"

    def _client(self) -> httpx.AsyncClient:
        if self._app is not None:
            return httpx.AsyncClient(
                transport=httpx.ASGITransport(app=self._app), base_url="http://gateway", timeout=180
            )
        return httpx.AsyncClient(base_url=self._base_url, timeout=180)

    async def a_generate(self, prompt: str, schema: Any = None) -> str:
        messages = [
            {"role": "system", "content": "You are a strict evaluator. Reply with valid JSON only."},
            {"role": "user", "content": prompt},
        ]
        async with self._client() as c:
            r = await c.post(
                "/v1/chat/completions",
                json={"model": self._model_id, "messages": messages, "temperature": 0},
            )
            r.raise_for_status()
            data = r.json()
        self.total_cost_usd += data.get("costwise", {}).get("cost_usd", 0.0)
        return data["choices"][0]["message"]["content"] or ""

    def generate(self, prompt: str, schema: Any = None) -> str:
        # DeepEval may call the sync API from inside a running loop; isolate it.
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            return ex.submit(asyncio.run, self.a_generate(prompt, schema)).result()
