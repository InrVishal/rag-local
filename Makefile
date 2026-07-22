# rag-local — developer task runner.
# Usage: `make <target>`. See `make help`.

BACKEND := backend
FRONTEND := frontend
PY := python

.DEFAULT_GOAL := help

.PHONY: help
help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

.PHONY: install
install: install-backend install-frontend ## Install backend + frontend deps

.PHONY: install-backend
install-backend: ## Create venv and install backend (editable, with dev extras)
	cd $(BACKEND) && $(PY) -m venv .venv && \
		.venv/bin/pip install --upgrade pip && \
		.venv/bin/pip install -e ".[dev]"

.PHONY: install-frontend
install-frontend: ## Install frontend deps
	cd $(FRONTEND) && npm install

.PHONY: backend
backend: ## Run the backend (reload)
	cd $(BACKEND) && .venv/bin/uvicorn main:app --reload --port 8000

.PHONY: frontend
frontend: ## Run the frontend dev server
	cd $(FRONTEND) && npm run dev

.PHONY: test
test: ## Run backend tests with coverage
	cd $(BACKEND) && .venv/bin/pytest

.PHONY: lint
lint: ## Lint backend (ruff) and frontend (eslint)
	cd $(BACKEND) && .venv/bin/ruff check . && .venv/bin/mypy .
	cd $(FRONTEND) && npm run lint && npm run typecheck

.PHONY: format
format: ## Auto-format backend (black+ruff) and frontend (prettier)
	cd $(BACKEND) && .venv/bin/black . && .venv/bin/ruff check --fix .
	cd $(FRONTEND) && npm run format

.PHONY: pull-models
pull-models: ## Pull the default Ollama model
	ollama pull llama3.1

.PHONY: docker-up
docker-up: ## Start the full stack via Docker Compose
	docker compose up --build

.PHONY: docker-down
docker-down: ## Stop the Docker Compose stack
	docker compose down

.PHONY: clean
clean: ## Remove caches and build artifacts
	rm -rf $(BACKEND)/.venv $(BACKEND)/.pytest_cache $(BACKEND)/.ruff_cache $(BACKEND)/.mypy_cache
	rm -rf $(FRONTEND)/.next $(FRONTEND)/node_modules
