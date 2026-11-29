"""Demo MCP server: an e-commerce support toolset with deterministic data.

Run standalone:  python -m costwise.mcp_server.server   (stdio transport)

Swap these tools for your own; the agent discovers whatever the server exposes.
"""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer

ORDERS = {
    "ORD-1001": {
        "item": "Trail running shoes",
        "total": 129.99,
        "currency": "USD",
        "status": "shipped",
        "tracking_number": "1Z999AA10123456784",
        "days_since_purchase": 6,
    },
    "ORD-1002": {
        "item": "Espresso grinder",
        "total": 249.00,
        "currency": "USD",
        "status": "delivered",
        "tracking_number": "9400111899223344556677",
        "days_since_purchase": 21,
    },
    "ORD-1003": {
        "item": "Wool sweater",
        "total": 89.50,
        "currency": "USD",
        "status": "processing",
        "tracking_number": None,
        "days_since_purchase": 1,
    },
    "ORD-1004": {
        "item": "Noise-cancelling headphones",
        "total": 349.00,
        "currency": "USD",
        "status": "delivered",
        "tracking_number": "1Z999AA10987654321",
        "days_since_purchase": 45,
    },
}

SHIPMENTS = {
    "1Z999AA10123456784": {
        "carrier": "UPS",
        "status": "in transit",
        "eta": "2026-12-02",
        "last_scan": "Louisville, KY",
    },
    "9400111899223344556677": {"carrier": "USPS", "status": "delivered", "eta": "2026-11-12", "last_scan": "Tampa, FL"},
    "1Z999AA10987654321": {"carrier": "UPS", "status": "delivered", "eta": "2026-10-18", "last_scan": "Austin, TX"},
}

# Fixed demo rates (USD base) so evals are reproducible.
FX = {"USD": 1.0, "EUR": 0.92, "GBP": 0.79, "JPY": 151.2, "CAD": 1.39}

KB = [
    {
        "id": "kb-returns",
        "title": "Return policy",
        "text": "Items can be returned within 30 days of purchase for a full refund. "
        "After 30 days, returns are not accepted except for warranty claims.",
        "keywords": ["return", "refund", "30 days", "policy", "window"],
    },
    {
        "id": "kb-warranty",
        "title": "Warranty",
        "text": "Electronics carry a 1-year limited warranty covering manufacturing defects.",
        "keywords": ["warranty", "defect", "electronics", "broken"],
    },
    {
        "id": "kb-shipping",
        "title": "Shipping",
        "text": "Standard shipping takes 3-5 business days; express takes 1-2 business days.",
        "keywords": ["shipping", "delivery", "express", "how long"],
    },
]

REFUND_RULES = {
    "damaged": (1.0, "damaged items: 100% refund"),
    "wrong_item": (1.0, "wrong item: 100% refund"),
    "late": (0.15, "late delivery: 15% goodwill credit"),
    "other": (0.9, "change of mind: 100% minus 10% restocking fee"),
}

mcp = MCPServer(
    "costwise-support-tools",
    instructions="Customer-support tools: orders, shipping, refunds, FX and policy search.",
)


@mcp.tool()
def lookup_order(order_id: str) -> dict:
    """Look up an order by id (e.g. ORD-1001). Returns item, total, currency, status, tracking number."""
    order = ORDERS.get(order_id.strip().upper())
    if not order:
        return {"error": f"order {order_id} not found"}
    return {"order_id": order_id.strip().upper(), **order}


@mcp.tool()
def get_shipping_status(tracking_number: str) -> dict:
    """Get carrier, status, ETA and last scan location for a tracking number."""
    s = SHIPMENTS.get(tracking_number.strip())
    if not s:
        return {"error": f"tracking number {tracking_number} not found"}
    return {"tracking_number": tracking_number.strip(), **s}


@mcp.tool()
def calculate_refund(order_id: str, reason: str = "other") -> dict:
    """Calculate the refund for an order. reason: damaged | wrong_item | late | other.

    Orders older than 30 days are not refundable (warranty claims excepted)."""
    order = ORDERS.get(order_id.strip().upper())
    if not order:
        return {"error": f"order {order_id} not found"}
    if order["days_since_purchase"] > 30 and reason != "damaged":
        return {"error": "outside the 30-day return window", "order_id": order_id.upper()}
    pct, rule = REFUND_RULES.get(reason, REFUND_RULES["other"])
    return {
        "order_id": order_id.strip().upper(),
        "refund_amount": round(order["total"] * pct, 2),
        "currency": order["currency"],
        "rule": rule,
    }


@mcp.tool()
def currency_convert(amount: float, from_currency: str, to_currency: str) -> dict:
    """Convert an amount between USD, EUR, GBP, JPY and CAD using the store's fixed daily rates."""
    f, t = from_currency.upper(), to_currency.upper()
    if f not in FX or t not in FX:
        return {"error": f"unsupported currency pair {f}->{t}"}
    converted = round(amount / FX[f] * FX[t], 2)
    return {"amount": amount, "from_currency": f, "to_currency": t, "converted": converted}


@mcp.tool()
def search_kb(query: str, top_k: int = 2) -> dict:
    """Search the store's help-center articles (returns, warranty, shipping)."""
    q = query.lower()
    scored = sorted(
        ((sum(k in q for k in a["keywords"]), a) for a in KB),
        key=lambda x: -x[0],
    )
    hits = [{"id": a["id"], "title": a["title"], "text": a["text"]} for s, a in scored if s > 0][:top_k]
    return {"query": query, "results": hits}


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
