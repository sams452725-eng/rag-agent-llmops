.PHONY: install dev lint format test ingest serve ui eval eval-judge up down

install:
	pip install -r requirements.txt && pip install -e .

dev:
	pip install -r requirements-test.txt && pre-commit install

lint:
	ruff check src tests eval

format:
	ruff format src tests eval && ruff check --fix src tests eval

test:
	pytest

ingest:  ## index the sample documents
	python -c "from rag_agent.config import get_settings; from rag_agent.service import RAGService; print(RAGService(get_settings()).ingest(['data/sample']))"

serve:
	uvicorn rag_agent.api.main:app --reload --port 8000

ui:
	python -m rag_agent.ui.gradio_app

eval:
	python -m eval.run_eval --qa eval/sample_qa.jsonl --k 1 3 5

eval-judge:
	python -m eval.run_eval --qa eval/sample_qa.jsonl --judge

up:
	docker compose up -d --build

down:
	docker compose down
