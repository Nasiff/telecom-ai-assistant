.PHONY: setup seed reset run cli test demo eval

setup:
	uv sync --python 3.12

seed:
	uv run python -m src.db.seed_db --db-path ./telecom_support.db --toml-path ./data/db.toml

reset:
	uv run python -m src.db.seed_db --db-path ./telecom_support.db --toml-path ./data/db.toml --reset

run:
	uv run uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload

cli:
	uv run python cli.py

test:
	uv run pytest -v

demo:
	uv run python scripts/run_scenarios.py

eval:
	uv run python scripts/run_evals.py --output evals/sample_results.md
