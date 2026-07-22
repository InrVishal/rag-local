#!/usr/bin/env bash
# One-shot local setup: backend venv + deps, frontend deps, env files.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "==> Backend: creating virtualenv and installing (editable + dev)"
cd backend
python -m venv .venv
# shellcheck disable=SC1091
source .venv/Scripts/activate 2>/dev/null || source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
[ -f .env ] || cp ../.env.example .env
cd ..

echo "==> Frontend: installing dependencies"
cd frontend
npm install
[ -f .env.local ] || cp .env.local.example .env.local
cd ..

echo "==> Done. Next steps:"
echo "    1) ollama pull llama3.1"
echo "    2) (backend)  cd backend  && .venv/bin/uvicorn main:app --reload"
echo "    3) (frontend) cd frontend && npm run dev"
