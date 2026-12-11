#!/usr/bin/env bash
# Runs ON THE SERVER after the new code has been copied to /opt/niftybot (called by the GitHub deploy workflow).
# - installs Python libraries only when pyproject.toml changed
# - restarts the dashboard service (skipped during NSE market hours unless "force" is passed)
# - checks /health and fails loudly if the app does not come up
set -euo pipefail
cd /opt/niftybot
FORCE="${1:-}"

HASH="$(sha256sum pyproject.toml | cut -d' ' -f1)"
if [ ! -f .deps.hash ] || [ "$(cat .deps.hash)" != "$HASH" ]; then
  echo "==> pyproject.toml changed: installing libraries"
  python3 - <<'PY' > /tmp/niftybot-req.txt
import re
t = open("pyproject.toml").read()
block = re.search(r"dependencies = \[(.*?)\n\]", t, re.S).group(1)
print("\n".join(re.findall(r'"([^"]+)"', block)))
PY
  .venv/bin/pip install --quiet -r /tmp/niftybot-req.txt
  echo "$HASH" > .deps.hash
else
  echo "==> libraries unchanged"
fi

mkdir -p data/backups logs config docs web
touch .env && chmod 600 .env
chown -R niftybot:niftybot /opt/niftybot/.deps.hash /opt/niftybot/logs /opt/niftybot/.env 2>/dev/null || true
cp deploy/systemd/niftybot-api.service deploy/systemd/niftybot-worker.service deploy/systemd/niftybot-worker.timer /etc/systemd/system/
systemctl daemon-reload

DOW="$(TZ=Asia/Kolkata date +%u)"; HM="$(TZ=Asia/Kolkata date +%H%M)"
if [ "$DOW" -le 5 ] && [ "$HM" -ge 0910 ] && [ "$HM" -le 1535 ] && [ "$FORCE" != "force" ]; then
  echo "!! NSE market hours (IST $HM): code is copied but the app was NOT restarted, to protect open trades."
  echo "!! Restart after 15:35 IST:  sudo systemctl restart niftybot-api   (or re-run the deploy with 'force')"
  exit 0
fi

echo "==> restarting niftybot-api"
systemctl restart niftybot-api
for i in $(seq 1 30); do
  if curl -fsS http://127.0.0.1:8050/health >/dev/null 2>&1; then echo "==> app is healthy"; exit 0; fi
  sleep 2
done
echo "!! app did not become healthy; last log lines:"
journalctl -u niftybot-api -n 25 --no-pager | grep -v "Could not save model" || true
exit 1
