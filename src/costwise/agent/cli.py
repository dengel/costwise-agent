"""Ask the agent something from the command line.

costwise-agent "Where is my order ORD-1001?"            # talks to $GATEWAY_URL
costwise-agent --in-process "Refund ORD-1002, it arrived damaged"
"""

from __future__ import annotations

import argparse
import asyncio
import json

from .agent import Agent, gateway_client, mcp_session


async def _run(task: str, in_process: bool, min_tier: int | None) -> None:
    app = None
    if in_process:
        from costwise.gateway.app import create_app

        app = create_app()
    async with gateway_client(app=app) as http, mcp_session() as session:
        res = await Agent(http, min_tier=min_tier).run(task, session)
    print(res.answer, "\n")
    for t in res.tool_calls:
        print(f"  tool  {t.name}({json.dumps(t.arguments)})")
    for s in res.steps:
        print(f"  llm   {s.get('model')} tier={s.get('tier')} cost=${s.get('cost_usd', 0):.6f}  [{s.get('reason')}]")
    print(f"\n  total ${res.cost_usd:.6f}  {res.latency_s:.2f}s  ({res.stopped_reason})")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task")
    p.add_argument("--in-process", action="store_true", help="run the gateway inside this process")
    p.add_argument("--min-tier", type=int, choices=[1, 2, 3])
    a = p.parse_args()
    asyncio.run(_run(a.task, a.in_process, a.min_tier))


if __name__ == "__main__":
    main()
