.PHONY: install test lint evals evals-live dashboard gateway mcp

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

gateway:
	costwise-gateway

mcp:
	costwise-mcp
