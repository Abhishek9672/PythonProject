#!/usr/bin/env bash
# Cross-platform test runner for macOS and Linux (Point 16).
# Works outside a pre-built Mac `.venv` via `uv` (preferred), `--docker`, or standard Python venv.
#
# Usage:
#   ./scripts/run_tests.sh            # auto-selects uv -> .venv -> python3
#   ./scripts/run_tests.sh --uv       # force isolated portable uv environment (Mac & Linux)
#   ./scripts/run_tests.sh --docker   # build & run full Linux container test stage
#   ./scripts/run_tests.sh --backend  # run Python lint, mypy & unittest only

set -euo pipefail
export NIFTYBOT_TEST_MODE=1   # explicit test-mode flag read by niftybot.config.is_test_runner

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

MODE="auto"
BACKEND_ONLY=0
for arg in "$@"; do
  case "$arg" in
    --uv) MODE="uv" ;;
    --docker) MODE="docker" ;;
    --backend) BACKEND_ONLY=1 ;;
    -h|--help)
      echo "Usage: ./scripts/run_tests.sh [--uv|--docker] [--backend]"
      exit 0
      ;;
  esac
done

if [[ "$MODE" == "docker" ]]; then
  echo "==> Running full Mac/Linux portable test suite inside Docker (python:3.12-slim + uv)..."
  docker build --target test -t niftybot-test:local .
  exec docker run --rm niftybot-test:local
fi

run_with_python() {
  local py_bin="$1"
  local ruff_cmd=("$py_bin" -m ruff)
  local mypy_cmd=("$py_bin" -m mypy)

  echo "==> [1/3] Ruff lint ($py_bin)..."
  "${ruff_cmd[@]}" check niftybot/ tests/

  echo "==> [2/3] Mypy static typecheck ($py_bin)..."
  "${mypy_cmd[@]}"

  echo "==> [3/3] Python unittest suite ($py_bin)..."
  "$py_bin" -m unittest discover -s tests -p "test_*.py" -q
}

if [[ "$MODE" == "uv" ]] || { [[ "$MODE" == "auto" ]] && [[ ! -x "$ROOT_DIR/.venv/bin/python" ]] && command -v uv >/dev/null 2>&1; }; then
  echo "==> Running Python checks via portable uv environment ($(uname -s)/$(uname -m))..."
  UV_ENV_DIR="${UV_PROJECT_ENVIRONMENT:-$ROOT_DIR/.uv-test-venv}"
  if [[ ! -x "$UV_ENV_DIR/bin/python" ]]; then
    uv venv "$UV_ENV_DIR"
    VIRTUAL_ENV="$UV_ENV_DIR" uv pip install -e ".[dev]"
  fi
  run_with_python "$UV_ENV_DIR/bin/python"
elif [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
  run_with_python "$ROOT_DIR/.venv/bin/python"
elif command -v uv >/dev/null 2>&1; then
  uv run --extra dev ruff check niftybot/ tests/
  uv run --extra dev mypy
  uv run --extra dev python -m unittest discover -s tests -p "test_*.py" -q
else
  PY_SYS="$(command -v python3 || command -v python)"
  run_with_python "$PY_SYS"
fi

if [[ "$BACKEND_ONLY" -eq 0 ]] && command -v npm >/dev/null 2>&1 && [[ -f "$ROOT_DIR/frontend/package.json" ]]; then
  echo "==> Running Frontend TypeScript typecheck, Vitest & Vite build..."
  if [[ ! -d "$ROOT_DIR/frontend/node_modules" ]]; then
    npm --prefix "$ROOT_DIR/frontend" ci
  fi
  npm --prefix "$ROOT_DIR/frontend" run typecheck
  npm --prefix "$ROOT_DIR/frontend" test
  npm --prefix "$ROOT_DIR/frontend" run build
fi

echo "==> All checks passed on $(uname -s) ($(uname -m))."
