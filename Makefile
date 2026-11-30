.PHONY: install test lint evals evals-live dashboard readme gateway mcp

install:
	pip install -e ".[dev]"

test:
	COSTWISE_MODE=mock pytest -q

lint:
	ruff check . && ruff format --check .

evals:
	python evals/run_evals.py

evals-live:
	COSTWISE_MODE=live python evals/run_evals.py

dashboard:
	python dashboard/build.py --latest results/latest.json --history-in site/data/history.json --out site
	@echo "open site/index.html"

# README results block from main's latest live run (downloads its results artifact; needs gh).
readme:
	d=$$(mktemp -d) && \
	GITHUB_REPOSITORY=$$(gh repo view --json nameWithOwner -q .nameWithOwner) evals/fetch_baseline.sh live $$d && \
	python evals/readme_results.py $$d/latest.json

gateway:
	costwise-gateway

mcp:
	costwise-mcp
