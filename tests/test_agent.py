"""End-to-end: agent -> in-process gateway (mock LLM) -> real MCP server over stdio."""

from costwise.agent.agent import Agent, gateway_client, mcp_session
from costwise.gateway.app import create_app
from costwise.mcp_server import server as tools


def test_tools_directly():
    assert tools.lookup_order("ord-1001")["tracking_number"] == "1Z999AA10123456784"
    assert "error" in tools.lookup_order("ORD-0")
    assert tools.calculate_refund("ORD-1002", "damaged")["refund_amount"] == 249.0
    assert "error" in tools.calculate_refund("ORD-1004", "other")  # 45 days old
    assert tools.currency_convert(100, "USD", "EUR")["converted"] == 92.0
    assert tools.search_kb("return policy")["results"][0]["id"] == "kb-returns"


async def test_agent_end_to_end():
    app = create_app(mock=True)
    async with gateway_client(app=app) as http, mcp_session() as session:
        res = await Agent(http).run("Where is my order ORD-1001?", session)
    assert [t.name for t in res.tool_calls] == ["lookup_order", "get_shipping_status"]
    assert "2026-12-02" in res.answer
    assert res.cost_usd > 0 and len(res.steps) == 3
    assert set(res.models_used) == {"claude-haiku-5-5"}
