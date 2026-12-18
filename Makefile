# Shortcuts for the commands in README.md. Run `make help` to list them.
# Everything runs inside a local virtualenv (.venv) so nothing touches system Python.

PYTHON ?= python3
VENV := .venv
BIN := $(VENV)/bin
DB := data/netflix.db
INDEX := data/index/vectors.npy
HOST ?= 127.0.0.1
PORT ?= 8000

.DEFAULT_GOAL := help
.PHONY: help install env ingest index setup run open test lint format check clean clean-all

help: ## List the available commands
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  make %-10s %s\n", $$1, $$2}'

# The stamp file means `pip install` only reruns when requirements.txt changes.
$(VENV)/.installed: requirements.txt
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -r requirements.txt
	touch $@

install: $(VENV)/.installed ## Create .venv and install pinned dependencies

env: ## Create .env from .env.example (never overwrites an existing .env)
	@if [ -f .env ]; then echo ".env already exists, leaving it alone"; \
	else cp .env.example .env && echo "created .env - put your LLM_API_KEY in it"; fi

# File targets: `make run` rebuilds the DB/index only if they're missing or out of date.
$(DB): data/netflix_titles.csv ingest.py $(VENV)/.installed
	$(BIN)/python ingest.py

$(INDEX): $(DB) rag/documents.py $(VENV)/.installed
	$(BIN)/python -m rag.build_index

ingest: install ## Clean the CSV into data/netflix.db (always reruns)
	$(BIN)/python ingest.py

index: install ## Embed every title into data/index/ (always reruns)
	$(BIN)/python -m rag.build_index

setup: install env $(INDEX) ## Install, create .env, ingest and build the index

run: $(INDEX) ## Start the API and dashboard (default http://127.0.0.1:8000)
	@echo "Dashboard: http://$(HOST):$(PORT)/   API docs: http://$(HOST):$(PORT)/docs"
	$(BIN)/uvicorn api.main:app --reload --host $(HOST) --port $(PORT)

open: ## Open the dashboard in your browser (run `make run` in another terminal first)
	@if command -v open >/dev/null; then open http://$(HOST):$(PORT)/; \
	else xdg-open http://$(HOST):$(PORT)/; fi

test: install ## Run the test suite (offline, ~1 s)
	$(BIN)/pytest

lint: install ## Check style and import order with ruff
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

format: install ## Auto-fix style and import order with ruff
	$(BIN)/ruff check --fix .
	$(BIN)/ruff format .

check: lint test ## Lint and test (run before every commit)

clean: ## Delete the generated DB, index and caches (keeps .venv and .env)
	rm -rf $(DB) data/index .pytest_cache .ruff_cache
	find . -path ./$(VENV) -prune -o -name __pycache__ -type d -exec rm -rf {} +

clean-all: clean ## Also delete .venv
	rm -rf $(VENV)
