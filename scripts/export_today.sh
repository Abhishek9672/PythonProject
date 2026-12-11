#!/usr/bin/env bash
# Run on your Mac. Saves a consistent snapshot of EVERYTHING the bot did today into exports/<date>/ :
# live dashboard JSON (scalper state, trades, health), a safe copy of the trade database, and the logs.
# Claude reads that folder for the daily review. Usage: bash scripts/export_today.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
DAY="$(date +%F)"
OUT="$ROOT/exports/$DAY"
mkdir -p "$OUT"
PORT="${PORT:-8050}"

echo "[export] dashboard snapshots (needs the bot running)"
for ep in health api/state api/scalp; do
  f="$OUT/$(echo "$ep" | tr / _).json"
  curl -s --max-time 20 "http://127.0.0.1:$PORT/$ep" > "$f" || true
  [ -s "$f" ] && echo "  ok   $ep" || echo "  EMPTY $ep (dashboard not running?)"
done

echo "[export] consistent copy of data/trading.db"
PY="$ROOT/.venv/bin/python"; [ -x "$PY" ] || PY=python3
"$PY" - "$ROOT/data/trading.db" "$OUT/trading.db" <<'PY' || echo "  could not back up trading.db"
import sqlite3, sys
src = sqlite3.connect("file:%s?mode=ro" % sys.argv[1], uri=True)
dst = sqlite3.connect(sys.argv[2])
src.backup(dst)
dst.close()
print("  ok   trading.db")
PY

echo "[export] logs and reports"
for f in data/bot.log data/bot.jsonl data/decisions.csv data/scalp_log.csv data/scalp_blocked.csv \
         data/trade_log.csv data/m5_paper_trades.csv data/execution_mode.json data/practice_mode.json \
         data/bot_heartbeat.json autostart.log; do
  [ -f "$f" ] && cp "$f" "$OUT/$(basename "$f")"
done
[ -d data/reports ] && mkdir -p "$OUT/reports" && cp -R data/reports/. "$OUT/reports/" 2>/dev/null
ps aux | grep -E "niftybot|nifty50_bot|uvicorn" | grep -v grep > "$OUT/processes.txt" || true
find "$ROOT/exports" -mindepth 1 -maxdepth 1 -type d -mtime +30 -exec rm -rf {} + 2>/dev/null || true
echo "[export] done -> $OUT"
