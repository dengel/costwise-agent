"""Tool-using agent: MCP tools in, gateway-routed LLM calls out.

The agent never talks to a provider directly. Every LLM call goes to the
gateway with model="auto", so routing, budgets, fallbacks and cost accounting
are enforced in one place, and every step's routing decision is captured for evals.
"""

from __future__ import annotations

import json
import os
import sys
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SYSTEM_PROMPT = (
    "You are a customer-support agent for an online store. Use the available tools to "
    "look up facts; never invent order, shipping, refund or currency figures. "
    "Call only the tools you need. When you have the facts, answer concisely and "
    "include the concrete numbers and dates the customer asked for.\n"
    "Rules:\n"
    "- Whenever the customer gives an order id, call lookup_order on it first, before any "
    "other order tool.\n"
    "- When the customer asks about a refund or return for a specific order, call "
    "calculate_refund for it, even if the order looks outside the return window. The tool "
    "decides eligibility and the amount; don't answer that from a policy or tool description.\n"
    "- State a policy, time window or supported list only if a tool result in this "
    "conversation contains it. If the customer only asks what you can do, name the kinds "
    "of help (order status, shipping, refunds, currency conversion, store policies) "
    "without details.\n"
    "- Restate tool facts with the meaning the tool gave them; for example "
    "days_since_purchase is days since purchase, not since delivery.\n"
    "- A currency_convert result is an equivalent, not what was charged. State the "
    "amount in the order's own currency first, then the conversion as 'about ...' "
    "(e.g. '249.00 USD, about 196.71 GBP')."
)


@dataclass
class ToolInvocation:
    name: str
    arguments: dict[str, Any]
    output: Any
    is_error: bool = False


@dataclass
class AgentResult:
    task: str
    answer: str
    tool_calls: list[ToolInvocation] = field(default_factory=list)
    steps: list[dict] = field(default_factory=list)  # gateway `costwise` metadata per LLM call
    latency_s: float = 0.0
    stopped_reason: str = "answered"

    @property
    def cost_usd(self) -> float:
        return sum(s.get("cost_usd", 0.0) for s in self.steps)

    @property
    def input_tokens(self) -> int:
        return sum(s.get("input_tokens", 0) for s in self.steps)

    @property
    def output_tokens(self) -> int:
        return sum(s.get("output_tokens", 0) for s in self.steps)

    @property
    def models_used(self) -> list[str]:
        return [s.get("model", "?") for s in self.steps]


def mcp_tool_to_openai(tool: Any) -> dict:
    schema = getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None) or {}
    schema = {k: v for k, v in schema.items() if k != "title"}
    return {
        "type": "function",
        "function": {"name": tool.name, "description": tool.description or "", "parameters": schema},
    }


def _tool_output(result: Any) -> tuple[Any, bool]:
    is_error = bool(getattr(result, "is_error", False) or getattr(result, "isError", False))
    texts = [c.text for c in getattr(result, "content", []) if getattr(c, "type", "") == "text"]
    raw = "\n".join(texts)
    try:
        return json.loads(raw), is_error
    except (json.JSONDecodeError, TypeError):
        structured = getattr(result, "structured_content", None)
        return (structured if structured is not None else raw), is_error


def default_server_params() -> StdioServerParameters:
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "costwise.mcp_server.server"],
        env={**os.environ},
    )


@asynccontextmanager
async def mcp_session(params: StdioServerParameters | None = None):
    async with stdio_client(params or default_server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session


class Agent:
    def __init__(
        self,
        http: httpx.AsyncClient,
        *,
        model: str = "auto",
        system_prompt: str = SYSTEM_PROMPT,
        max_steps: int = 8,
        min_tier: int | None = None,
    ):
        self.http = http
        self.model = model
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.min_tier = min_tier

    async def _chat(self, messages: list[dict], tools: list[dict]) -> dict:
        headers = {"x-costwise-min-tier": str(self.min_tier)} if self.min_tier else {}
        r = await self.http.post(
            "/v1/chat/completions",
            json={"model": self.model, "messages": messages, "tools": tools},
            headers=headers,
        )
        if r.is_error:
            # Keep the gateway's body: on 502 it carries each provider's error.
            raise httpx.HTTPStatusError(
                f"gateway returned {r.status_code}: {r.text[:2000]}", request=r.request, response=r
            )
        return r.json()

    async def run(self, task: str, session: ClientSession) -> AgentResult:
        started = time.perf_counter()
        listed = await session.list_tools()
        tools = [mcp_tool_to_openai(t) for t in listed.tools]
        messages: list[dict] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": task},
        ]
        result = AgentResult(task=task, answer="")

        for _ in range(self.max_steps):
            resp = await self._chat(messages, tools)
            result.steps.append(resp.get("costwise", {}))
            msg = resp["choices"][0]["message"]
            calls = msg.get("tool_calls") or []
            messages.append(
                {"role": "assistant", "content": msg.get("content"), **({"tool_calls": calls} if calls else {})}
            )
            if not calls:
                result.answer = msg.get("content") or ""
                break
            for call in calls:
                name = call["function"]["name"]
                try:
                    args = json.loads(call["function"].get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                try:
                    out, is_err = _tool_output(await session.call_tool(name, args))
                except Exception as e:  # tool transport errors are reported back to the model
                    out, is_err = {"error": str(e)}, True
                result.tool_calls.append(ToolInvocation(name, args, out, is_err))
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(out, default=str)})
        else:
            result.stopped_reason = "max_steps"

        result.latency_s = time.perf_counter() - started
        return result


def gateway_client(base_url: str | None = None, *, app: Any = None, timeout: float = 120.0) -> httpx.AsyncClient:
    """HTTP client for the gateway. Pass `app` to call it in-process (no server needed)."""
    if app is not None:
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway", timeout=timeout)
    url = base_url or os.environ.get("GATEWAY_URL", "http://localhost:4000")
    return httpx.AsyncClient(base_url=url, timeout=timeout)
