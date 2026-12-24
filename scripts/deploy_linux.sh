#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$APP_DIR"

HOST="${D3MAS_HOST:-0.0.0.0}"
PORT="${D3MAS_PORT:-8000}"
WORKERS="${D3MAS_WORKERS:-2}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if command -v uv >/dev/null 2>&1; then
  uv venv --python 3.12 .venv || uv venv .venv
  uv pip install --python .venv/bin/python -e .
else
  "$PYTHON_BIN" -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -e .
fi

if [ ! -f ".env" ] && [ -f ".env.example" ]; then
  cp .env.example .env
  echo "Created .env from .env.example; set DEEPSEEK_API_KEY in .env before serving."
fi

if [ "${INSTALL_SYSTEMD:-0}" = "1" ]; then
  sed "s|/opt/d3mas|$APP_DIR|g" deploy/d3mas.service | sudo tee /etc/systemd/system/d3mas.service >/dev/null
  sudo systemctl daemon-reload
  sudo systemctl enable --now d3mas.service
  echo "Installed and started systemd service: d3mas.service"
  exit 0
fi

if [ "${START_SERVER:-1}" = "1" ]; then
  exec .venv/bin/uvicorn d3mas.server.app:app --host "$HOST" --port "$PORT" --workers "$WORKERS"
fi
