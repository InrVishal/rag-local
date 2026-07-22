# One-shot local setup for Windows PowerShell.
# Usage:  ./scripts/setup.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

Write-Host "==> Backend: creating virtualenv and installing (editable + dev)"
Set-Location backend
py -3.12 -m venv .venv 2>$null; if (-not $?) { py -m venv .venv }
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -e ".[dev]"
if (-not (Test-Path .env)) { Copy-Item ..\.env.example .env }
Set-Location $root

Write-Host "==> Frontend: installing dependencies"
Set-Location frontend
npm install
if (-not (Test-Path .env.local)) { Copy-Item .env.local.example .env.local }
Set-Location $root

Write-Host "==> Done. Next steps:"
Write-Host "    1) ollama pull llama3.1"
Write-Host "    2) (backend)  cd backend;  .\.venv\Scripts\uvicorn main:app --reload"
Write-Host "    3) (frontend) cd frontend; npm run dev"
