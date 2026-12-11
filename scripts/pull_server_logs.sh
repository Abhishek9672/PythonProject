#!/usr/bin/env bash
# Run on your Mac. Copies today's server logs + a safe snapshot of the trade database into
#   <project>/server_data/<YYYY-MM-DD>/   so the daily review can read them next to the Mac bot's own data/.
# Usage: bash scripts/pull_server_logs.sh            (uses ~/.ssh/niftybot_deploy and ec2-user@54.221.95.225)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KEY="${NIFTYBOT_DEPLOY_KEY:-$HOME/.ssh/niftybot_deploy}"
HOST="${NIFTYBOT_SERVER:-ec2-user@54.221.95.225}"
DAY="$(date +%F)"
OUT="$ROOT/server_data/$DAY"
mkdir -p "$OUT"
SSHO=(-i "$KEY" -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20)

echo "[pull] journal (api + worker) since midnight"
ssh "${SSHO[@]}" "$HOST" "sudo journalctl -u niftybot-api -u niftybot-worker --since today --no-pager" > "$OUT/journal.log" || true
echo "[pull] health"
ssh "${SSHO[@]}" "$HOST" "curl -s --max-time 10 http://127.0.0.1:8050/health" > "$OUT/health.json" || true
echo "[pull] live dashboard state (scalper, today's trades, Angel mode/cash) - read-only GETs on the server"
for ep in api/scalp api/angel/status api/state; do
  ssh "${SSHO[@]}" "$HOST" "curl -s --max-time 60 http://127.0.0.1:8050/$ep" > "$OUT/$(echo "$ep" | tr / _).json" || true
done
ssh "${SSHO[@]}" "$HOST" "systemctl is-active niftybot-api niftybot-worker.timer; sudo systemctl list-timers niftybot-worker.timer --no-pager" > "$OUT/services.txt" 2>&1 || true

echo "[pull] consistent copy of trading.db (read-only backup on the server)"
ssh "${SSHO[@]}" "$HOST" "sudo /opt/niftybot/.venv/bin/python -" <<'PY' || true
import sqlite3
src = sqlite3.connect("file:/opt/niftybot/data/trading.db?mode=ro", uri=True)
dst = sqlite3.connect("/tmp/niftybot_snapshot.db")
src.backup(dst)
dst.close()
PY
ssh "${SSHO[@]}" "$HOST" "sudo chmod 644 /tmp/niftybot_snapshot.db" || true
scp "${SSHO[@]}" "$HOST:/tmp/niftybot_snapshot.db" "$OUT/trading.db" || true

echo "[pull] text logs, CSVs and reports from /opt/niftybot/data"
for f in bot.log bot.jsonl decisions.csv scalp_log.csv scalp_blocked.csv trade_log.csv m5_paper_trades.csv execution_mode.json practice_mode.json; do
  scp "${SSHO[@]}" "$HOST:/opt/niftybot/data/$f" "$OUT/$f" 2>/dev/null || true
done
rsync -az -e "ssh ${SSHO[*]}" --rsync-path="sudo rsync" "$HOST:/opt/niftybot/data/reports/" "$OUT/reports/" 2>/dev/null || true

echo "[pull] last ~6 days of Nifty 1-minute bars (for the stretch counterfactual)"
ssh "${SSHO[@]}" "$HOST" "f=/opt/niftybot/data/history_1m/NSEI.csv; sudo head -n 1 \$f; sudo tail -n 2300 \$f" > "$OUT/NSEI_1m_tail.csv" 2>/dev/null || true

# keep 30 days
find "$ROOT/server_data" -mindepth 1 -maxdepth 1 -type d -mtime +30 -exec rm -rf {} + 2>/dev/null || true
echo "[pull] done -> $OUT"
ls -la "$OUT"
