#!/usr/bin/env bash
# Pull the LLM(s) used by rag-local into the local Ollama instance.
set -euo pipefail
MODELS=("${@:-llama3.1}")
for model in "${MODELS[@]}"; do
  echo "==> ollama pull ${model}"
  ollama pull "${model}"
done
echo "==> Done. Available models:"
ollama list
