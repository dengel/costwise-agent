# costwise-agent

**An MCP tool-using agent behind an LLM gateway with cost-based routing, continuously evaluated with DeepEval in GitHub Actions, with a public eval dashboard.**

[![CI](../../actions/workflows/ci.yml/badge.svg)](../../actions/workflows/ci.yml)
[![Agent evals](../../actions/workflows/evals.yml/badge.svg)](../../actions/workflows/evals.yml)

**Live eval dashboard: https://dengel.github.io/costwise-agent/**

Most agent demos call one hard-coded frontier model and are checked by eyeballing a few outputs. This repo shows the production pattern instead:

- **Gateway, not SDK calls.** The agent never talks to a provider. Every LLM call goes to an OpenAI-compatible gateway with `model="auto"`. The gateway decides which model serves the call, enforces budgets, falls back on errors, and records what each call cost.
- **Cost-based routing.** Each request gets the *cheapest* model that clears the capability bar it needs. On the golden set, that comes to about **96% less** than sending every call to the frontier model, with no loss in pass rate. Models from different providers compete on price: OpenAI's `gpt-6.1-terra` currently wins tier 2.
- **MCP for tools.** Tools sit in an MCP server (stdio). The agent finds them at runtime, so you can swap the toolset without touching the agent.
- **Evals as a CI gate.** A DeepEval suite runs on every PR and blocks a merge if quality drops *or* cost per task rises more than 25%. It runs offline with no keys on PRs, and against real models on `main` and on a weekly schedule.
- **Dashboard.** Pass rate and cost per task over time, routing mix, per-metric and per-task results. It's a static page on GitHub Pages, rebuilt by every run on `main`.

```mermaid
flowchart LR
  subgraph CI[GitHub Actions]
    E[DeepEval suite<br/>evals/run_evals.py] -->|results.json| D[Dashboard build] --> P[(GitHub Pages)]
  end
  E -->|golden tasks| A[Agent]
  A <-->|stdio · MCP| M[MCP server<br/>orders · shipping · refunds · FX · KB]
  A -->|model=auto| G[Gateway<br/>/v1/chat/completions]
  E -. judge calls, pinned model .-> G
  G --> R{Cost router}
  R -->|tier 1| H[claude-haiku-5-5]
  R -->|tier 2| T[gpt-6.1-terra]
  R -.->|tier 2 fallback| S[claude-sonnet-5-5]
  R -->|tier 3| O[claude-opus-5-5]
  G --> L[(Spend ledger)]
```

## Results

The latest live run on `main` (30 Nov 2026, commit `dcc6424`), against real Anthropic and OpenAI models with a Sonnet judge. Current numbers and history are on the [dashboard](https://dengel.github.io/costwise-agent/).

| | |
|---|---|
| Golden-set pass rate | **10/10** (gate: 80%) |
| Agent cost, all 10 tasks | **$0.0078** ($0.00078 per task) |
| Same tokens on `claude-opus-5-5` | $0.191, so routing saves **96%** |
| Routing mix | 23 Haiku calls, 3 `gpt-6.1-terra`, 0 Sonnet, 0 Opus |
| Judge cost | $0.19 per run |
| Avg latency | 2.6 s per task |

Live runs aren't deterministic, because Claude 5.5 models don't accept `temperature`. The last seven runs on `main` scored 9/10 or 10/10; the misses are single tasks whose tool or judge scores land just under threshold. The judge is now nearly all of a live run's cost: a [Haiku judge experiment](https://github.com/dengel/costwise-agent/pull/6) was 95% cheaper but too noisy to gate on.

## Quickstart

```bash
pip install -e ".[dev]"

# Everything offline: mock LLM, real MCP server, real gateway, real DeepEval.
make test        # 23 unit + integration tests
make evals       # golden set -> results/latest.json
make dashboard   # -> site/index.html (open it in a browser)

# Ask the agent something (gateway runs in-process):
costwise-agent --in-process "Where is ORD-1001, and what's the total in EUR?"
```

Live mode, with real models:

```bash
export ANTHROPIC_API_KEY=...
export OPENAI_API_KEY=...                      # optional: without it, OpenAI models are skipped
export COSTWISE_MODE=live
make gateway                                   # :4000, OpenAI-compatible
costwise-agent "My order ORD-1002 arrived damaged. What refund do I get?"
curl localhost:4000/stats | jq                 # spend + routing ledger
make evals                                     # adds LLM-judged metrics
```

Any OpenAI client works against the gateway: point `base_url` at `http://localhost:4000/v1` and use `model="auto"`.

## How routing works

`src/costwise/gateway/router.py` does it in two steps per request:

1. **Classify.** Cheap, explainable signals pick the tier a request needs (1–3): prompt size, agent-loop depth, reasoning keywords (*analyze, compare, trade-offs, root cause…*) and the number of distinct questions. A caller can raise the floor with `x-costwise-min-tier`.
2. **Select.** The router keeps the models that meet all of these:
   - tier ≥ required
   - supports tools (if the request has tools)
   - fits the context window
   - circuit breaker closed
   - credentials present
   - estimated cost under the per-request ceiling (`x-costwise-max-cost`, capped by policy)

   It sorts them by estimated cost and takes the cheapest. The rest become the **fallback chain**.

**Policy** lives in [`config/models.yaml`](config/models.yaml):

- per-request ceiling
- daily budget: above 80% the router only uses tier 1; at 100% it returns HTTP 429
- circuit-breaker thresholds
- model prices

Add any OpenAI-compatible provider (OpenAI, Groq, vLLM, Ollama…) as a `providers:` entry and the router considers it right away. A model's `params:` are merged into every request to it, for provider-specific knobs. The OpenAI models set `reasoning_effort: none`, because Chat Completions rejects function tools with reasoning on.

Every response carries the routing decision:

```
x-costwise-model: claude-haiku-5-5        x-costwise-cost-usd: 0.00009400
x-costwise-tier: 1                        x-costwise-fallbacks: 0
```

The same data is in the JSON body under `costwise`: signals, reason, tokens and latency. The agent records it per step, and the evals score it.

> Prices in `config/models.yaml` are Anthropic list prices as of Nov 2026 (prompts ≤100K tokens). Check them against the provider's pricing page before trusting the cost numbers.

## The eval suite

[`evals/dataset.yaml`](evals/dataset.yaml) holds 13 golden support tasks: single- and multi-tool chains, error paths, a no-tool chat, and four reasoning-heavy tasks that *must* be escalated to tier 2 (three on reasoning keywords, one on the multi-question signal). [`evals/run_evals.py`](evals/run_evals.py) runs each one through agent → gateway → MCP and scores it with DeepEval:

| Metric | Type | Catches |
|---|---|---|
| Tool Correctness (DeepEval) | deterministic¹ | wrong or missing tools |
| Tool Argument Match | deterministic | wrong order id, amount, currency, refund reason |
| Cost Budget | deterministic | a task that got more expensive than its budget |
| Routing Tier Floor | deterministic | a router that's *too* cheap (hard tasks served by tier 1) |
| Step Efficiency | deterministic | redundant tool calls / loops |
| Answer Correctness (GEval) | LLM judge, live only | wrong facts vs. reference answer |
| Groundedness (GEval) | LLM judge, live only | numbers not supported by tool outputs |

¹ In live mode it also runs DeepEval's LLM-judged tool-*selection* check.

**The judge goes through the gateway too** ([`evals/judge.py`](evals/judge.py)). Eval spend is budgeted and logged like any other traffic. The judge pins a model so scores stay comparable between runs. To reduce self-preference bias, set the `COSTWISE_JUDGE_MODEL` repo variable to a model from a different family than the agent.

**Gates** (non-zero exit fails the build):
- pass rate below the threshold (100% in mock mode, 80% live)
- average cost per task up more than 25% against the last published run in the same mode, compared on the tasks both runs share (so adding tasks to the golden set isn't a regression)

Every run also reports the **counterfactual**: what the same tokens would have cost on the frontier model.

### Mock mode

`COSTWISE_MODE=mock` (the default) swaps the providers for a deterministic rule-based planner ([`mock_llm.py`](src/costwise/gateway/mock_llm.py)). Everything else stays real: routing, cost accounting (at real catalog prices), the MCP server over stdio, and DeepEval. PRs get a fast, free, flake-free regression check on routing logic, tool wiring and cost. Model quality is measured only in live mode.

## CI and the dashboard

| Workflow | When | What |
|---|---|---|
| [`ci.yml`](.github/workflows/ci.yml) | push, PR | ruff, pytest on Python 3.11 and 3.13 |
| [`evals.yml`](.github/workflows/evals.yml) | PR | mock evals, gate, job summary |
| | push to `main`, weekly, manual | live evals (if key present), gate, publish dashboard to Pages |

The weekly run catches provider-side drift even when the code hasn't changed. The dashboard keeps no database. Each run downloads the previously published `data/history.json` from Pages, appends to it and republishes. The dashboard still shows a failed gate's results, so regressions show up there.

**One-time setup after you push:**
1. **Settings → Pages → Source: GitHub Actions.**
2. **Settings → Secrets and variables → Actions:** add `ANTHROPIC_API_KEY` (optional; without it everything runs in mock mode) and `OPENAI_API_KEY` (optional; without it the router skips OpenAI models). You can also add the variable `COSTWISE_JUDGE_MODEL`.
3. Push to `main`. The dashboard appears at `https://<you>.github.io/<repo>/`.

## Layout

```
config/models.yaml            model catalog, prices, routing policy
src/costwise/gateway/         FastAPI gateway: router, providers, ledger, mock LLM
src/costwise/mcp_server/      MCP server (demo support tools)
src/costwise/agent/           MCP client + tool loop + CLI
evals/                        dataset, DeepEval metrics, gateway-routed judge, runner
dashboard/                    static dashboard template + builder
tests/                        router, gateway, agent e2e, metric tests
```

## Extending

- **Your own tools:** replace `mcp_server/server.py`, or point `mcp_session()` at any MCP server.
- **Your own tasks:** add cases to `evals/dataset.yaml`. Use `min_tier` to declare tasks the router must not under-serve.
- **Smarter routing:** the classifier is a heuristic on purpose, so it stays transparent and testable. Swap `classify()` for a small trained classifier or an embedding lookup, and the Routing Tier Floor and Cost Budget metrics will show whether it helped.
- **Streaming:** not implemented yet. The gateway returns 400 for `stream: true`.

## License

MIT
