"""DeepEval judge model that calls through the costwise gateway.

Dogfooding: eval spend is routed, budgeted and ledgered like any other traffic.
The judge pins a model (default claude-sonnet-5-5) rather than using "auto" so
scores stay comparable across runs. Point COSTWISE_JUDGE_MODEL at a model from a
different family than the agent to reduce self-preference bias.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
from typing import Any

import httpx
from deepeval.models.base_model import DeepEvalBaseLLM

MAX_FORMAT_RETRIES = 2


def _extract_json(text: str) -> Any:
    """The outermost {...} in a reply, tolerating code fences and stray prose."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object in reply")
    return json.loads(text[start : end + 1])


class GatewayJudge(DeepEvalBaseLLM):
    def __init__(self, model: str | None = None, *, app: Any = None, base_url: str | None = None):
        self._model_id = model or os.environ.get("COSTWISE_JUDGE_MODEL", "claude-sonnet-5-5")
        self._app = app
        self._base_url = base_url or os.environ.get("GATEWAY_URL", "http://localhost:4000")
        self.total_cost_usd = 0.0
        self.calls = 0  # chat completions sent to the gateway (judge spend driver)
        self.format_retries = 0  # malformed JSON replies that a re-ask fixed
        self.format_failures = 0  # replies still malformed after MAX_FORMAT_RETRIES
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

    async def _complete(self, messages: list[dict]) -> str:
        self.calls += 1
        async with self._client() as c:
            r = await c.post(
                "/v1/chat/completions",
                json={"model": self._model_id, "messages": messages},
            )
            r.raise_for_status()
            data = r.json()
        self.total_cost_usd += data.get("costwise", {}).get("cost_usd", 0.0)
        return data["choices"][0]["message"]["content"] or ""

    async def a_generate(self, prompt: str, schema: Any = None) -> Any:
        messages = [
            {"role": "system", "content": "You are a strict evaluator. Reply with valid JSON only."},
            {"role": "user", "content": prompt},
        ]
        content = await self._complete(messages)
        if schema is None:
            return content
        # Validate against DeepEval's schema; re-ask on malformed JSON instead of crashing the run.
        for attempt in range(MAX_FORMAT_RETRIES + 1):
            try:
                return schema.model_validate(_extract_json(content))
            except (ValueError, TypeError) as e:  # pydantic.ValidationError is a ValueError
                if attempt == MAX_FORMAT_RETRIES:
                    self.format_failures += 1
                    return content  # DeepEval raises; run_evals records it as a failed metric
                self.format_retries += 1
                messages += [
                    {"role": "assistant", "content": content},
                    {
                        "role": "user",
                        "content": f"That reply did not match the required JSON ({e.__class__.__name__}). "
                        f"Reply again with only a JSON object with exactly these keys: "
                        f"{', '.join(schema.model_fields)}.",
                    },
                ]
                content = await self._complete(messages)
        return content

    def generate(self, prompt: str, schema: Any = None) -> str:
        # DeepEval may call the sync API from inside a running loop; isolate it.
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            return ex.submit(asyncio.run, self.a_generate(prompt, schema)).result()
