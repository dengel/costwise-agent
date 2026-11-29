"""Deterministic stand-in for an LLM, used when COSTWISE_MODE=mock.

It lets the whole stack (gateway -> agent -> MCP tools -> DeepEval) run in CI
with no API keys and zero spend. It's a tiny rule-based planner tuned to the
demo MCP server's tools; token usage is estimated so cost numbers stay
realistic for the model the router picked.

This is a test double, not a model. Live mode is the real thing.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

from .tokens import estimate_tokens

ORDER_RE = re.compile(r"\bORD-\d+\b", re.I)
CURRENCY_RE = re.compile(r"\b(?:in|to)\s+(EUR|GBP|JPY|CAD|USD)\b", re.I)


def _user_text(messages: list[dict]) -> str:
    for m in reversed(messages):
        if m.get("role") == "user" and isinstance(m.get("content"), str):
            return m["content"]
    return ""


def _tool_results(messages: list[dict]) -> dict[str, Any]:
    """Map tool name -> parsed result, using assistant tool_calls to resolve ids."""
    id_to_name: dict[str, str] = {}
    for m in messages:
        for tc in m.get("tool_calls") or []:
            id_to_name[tc["id"]] = tc["function"]["name"]
    out: dict[str, Any] = {}
    for m in messages:
        if m.get("role") == "tool":
            name = id_to_name.get(m.get("tool_call_id", ""), "unknown")
            try:
                out[name] = json.loads(m.get("content") or "null")
            except json.JSONDecodeError:
                out[name] = m.get("content")
    return out


def _next_call(text: str, tools: set[str], done: dict[str, Any]) -> tuple[str, dict] | None:
    t = text.lower()
    order = ORDER_RE.search(text)
    order_id = order.group(0).upper() if order else None

    if order_id and "lookup_order" in tools and "lookup_order" not in done:
        return "lookup_order", {"order_id": order_id}

    order_info = done.get("lookup_order") if isinstance(done.get("lookup_order"), dict) else {}

    wants_shipping = bool(re.search(r"\b(where|track\w*|ship\w*|arrive|eta)\b", t))
    if (
        wants_shipping
        and "get_shipping_status" in tools
        and "get_shipping_status" not in done
        and order_info.get("tracking_number")
    ):
        return "get_shipping_status", {"tracking_number": order_info["tracking_number"]}

    if "refund" in t and order_id and "calculate_refund" in tools and "calculate_refund" not in done:
        reason = next((r for r in ("damaged", "late", "wrong_item") if r.replace("_", " ") in t), "other")
        return "calculate_refund", {"order_id": order_id, "reason": reason}

    cur = CURRENCY_RE.search(text)
    if cur and "currency_convert" in tools and "currency_convert" not in done:
        refund = done.get("calculate_refund")
        amount = (
            refund.get("refund_amount")
            if isinstance(refund, dict) and "refund_amount" in refund
            else order_info.get("total")
        )
        if amount is not None:
            return "currency_convert", {
                "amount": amount,
                "from_currency": order_info.get("currency", "USD"),
                "to_currency": cur.group(1).upper(),
            }

    wants_policy = any(k in t for k in ("policy", "warranty", "return window", "can i return", "how long"))
    if wants_policy and "search_kb" in tools and "search_kb" not in done:
        return "search_kb", {"query": text}

    return None


def _final_answer(done: dict[str, Any]) -> str:
    if not done:
        return "I can help with orders, shipping, refunds, currency conversion and store policy. What do you need?"
    parts = []
    o = done.get("lookup_order")
    if isinstance(o, dict) and "error" not in o:
        parts.append(f"Order {o['order_id']} ({o['item']}) totals {o['total']} {o['currency']} and is {o['status']}.")
    elif isinstance(o, dict):
        parts.append(f"I couldn't find that order: {o['error']}.")
    s = done.get("get_shipping_status")
    if isinstance(s, dict) and "error" not in s:
        parts.append(f"Shipment {s['tracking_number']} is {s['status']} via {s['carrier']}, ETA {s['eta']}.")
    r = done.get("calculate_refund")
    if isinstance(r, dict) and "error" not in r:
        parts.append(f"You're eligible for a refund of {r['refund_amount']} {r['currency']} ({r['rule']}).")
    elif isinstance(r, dict):
        parts.append(f"Refund not possible: {r['error']}.")
    c = done.get("currency_convert")
    if isinstance(c, dict) and "error" not in c:
        parts.append(f"That's {c['converted']} {c['to_currency']}.")
    k = done.get("search_kb")
    if isinstance(k, dict) and k.get("results"):
        parts.append(f"Policy: {k['results'][0]['text']}")
    return " ".join(parts)


def mock_completion(model: str, body: dict) -> dict:
    messages = body.get("messages", [])
    tools = {t["function"]["name"] for t in body.get("tools") or [] if t.get("type") == "function"}
    done = _tool_results(messages)
    call = _next_call(_user_text(messages), tools, done)

    if call:
        name, args = call
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(args)},
                }
            ],
        }
        finish = "tool_calls"
    else:
        message = {"role": "assistant", "content": _final_answer(done)}
        finish = "stop"

    prompt_tokens = estimate_tokens(messages) + (estimate_tokens(body.get("tools")) if body.get("tools") else 0)
    completion_tokens = estimate_tokens(message)
    return {
        "id": f"chatcmpl-mock-{uuid.uuid4().hex[:10]}",
        "object": "chat.completion",
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }
