#!/usr/bin/env bash
# Run on your Mac. Read-only on the server: copies /opt/niftybot code into a temp folder and compares it with this repo.
# Usage: bash scripts/diff_server_code.sh        -> prints a summary and writes exports/server_code_diff.txt
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KEY="${NIFTYBOT_DEPLOY_KEY:-$HOME/.ssh/niftybot_deploy}"
HOST="${NIFTYBOT_SERVER:-ec2-user@54.221.95.225}"
SSHO=(-i "$KEY" -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20)
TMP="$(mktemp -d)"; OUT="$ROOT/exports"; mkdir -p "$OUT"; REP="$OUT/server_code_diff.txt"
echo "[diff] pulling server code (read-only)"
rsync -az -e "ssh ${SSHO[*]}" --rsync-path="sudo rsync" \
  --include='niftybot/***' --include='tests/***' --include='scripts/***' --include='*.py' --include='pyproject.toml' \
  --include='.github/***' --exclude='*' --exclude='__pycache__' "$HOST:/opt/niftybot/" "$TMP/" 2>/dev/null || true
cd "$ROOT"
{
  echo "== server vs your working folder (python, tests, scripts) =="
  echo "-- only on server --";  diff -rq -x __pycache__ -x '*.pyc' "$TMP/niftybot" niftybot | grep "^Only in $TMP" || true
  echo "-- only in repo --";    diff -rq -x __pycache__ -x '*.pyc' "$TMP/niftybot" niftybot | grep "^Only in niftybot" || true
  echo "-- files that differ --"; diff -rq -x __pycache__ -x '*.pyc' "$TMP/niftybot" niftybot | grep "^Files" || true
  echo; echo "-- tests: only on server / differ --"
  diff -rq -x __pycache__ -x '*.pyc' "$TMP/tests" tests 2>/dev/null | grep -v "^Only in tests" || true
  echo; echo "== full diff of niftybot/ (server -> repo) =="
  diff -ru -x __pycache__ -x '*.pyc' "$TMP/niftybot" niftybot || true
  echo; echo "== git: local commits not on origin =="; git log --oneline origin/main..HEAD 2>/dev/null || true
  echo "== git: uncommitted changes =="; git status --short | head -40
} > "$REP"
sed -n '1,/== full diff/p' "$REP"
echo; echo "[diff] full report: $REP   (server copy kept in $TMP)"
