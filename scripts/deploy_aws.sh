#!/usr/bin/env bash
# Deploy the NIFTY 50 terminal to an AWS EC2 server (Ubuntu/Debian or Amazon Linux).
# Run FROM YOUR MAC, inside the project folder:
#
#   ./scripts/deploy_aws.sh ~/Downloads/dmca_dev_server.pem 54.221.95.225 ubuntu [--with-env]
#
# Copies the code to /opt/niftybot (never .venv, logs, backups; .env only with --with-env),
# builds a Python venv, installs the systemd units and starts the dashboard on 127.0.0.1:8050
# (reach it through an SSH tunnel). The trading worker is NOT started automatically.
set -euo pipefail

KEY="${1:?usage: deploy_aws.sh <key.pem> <server-ip> [ssh-user] [--with-env]}"
HOST="${2:?server ip missing}"
USER_="${3:-ubuntu}"
WITH_ENV=0
for a in "$@"; do [ "$a" = "--with-env" ] && WITH_ENV=1; done
[ "$USER_" = "--with-env" ] && USER_="ubuntu"

chmod 400 "$KEY"
SSH=(ssh -i "$KEY" -o StrictHostKeyChecking=accept-new "$USER_@$HOST")
RSYNC_SSH="ssh -i $KEY -o StrictHostKeyChecking=accept-new"
cd "$(dirname "$0")/.."

echo "==> 1/5 checking login"
"${SSH[@]}" 'echo connected as $(whoami) on $(hostname); . /etc/os-release; echo $PRETTY_NAME'

echo "==> 2/5 installing system packages"
"${SSH[@]}" 'if command -v apt-get >/dev/null; then sudo apt-get update -y && sudo apt-get install -y python3 python3-venv python3-pip rsync curl; else sudo dnf install -y python3 python3-pip rsync; fi'

echo "==> 3/5 copying code to /opt/niftybot"
"${SSH[@]}" "sudo mkdir -p /opt/niftybot && sudo chown -R $USER_: /opt/niftybot"
EXCL=(--exclude .venv --exclude node_modules --exclude __pycache__ --exclude '*.pyc' --exclude logs --exclude backups
      --exclude backups_live --exclude .git --exclude .pytest_cache --exclude 'Claude outputs' --exclude autostart.log)
[ "$WITH_ENV" = 1 ] || EXCL+=(--exclude .env)
# Never carry the Mac's live-trading state to the server: saved "Angel live" mode, today's live confirmation,
# open stock positions, heartbeat/lock files. The server must start in PAPER and build its own state.
EXCL+=(--exclude execution_mode.json --exclude 'LIVE_CONFIRMED_*' --exclude bot_state.json --exclude 'live_*'
       --exclude 'bot_live.*' --exclude bot_heartbeat.json --exclude bot.lock --exclude '*.pid' --exclude 'trading_live.db*')
# Copy the data folder only on the very first deploy; later deploys must never overwrite the server's own live data.
if "${SSH[@]}" 'test -e /opt/niftybot/data/.deployed'; then EXCL+=(--exclude /data); echo "   (server data kept as is)"; fi
rsync -az "${EXCL[@]}" -e "$RSYNC_SSH" ./ "$USER_@$HOST:/opt/niftybot/"
"${SSH[@]}" 'mkdir -p /opt/niftybot/data && touch /opt/niftybot/data/.deployed' 

echo "==> 4/5 installing the app + systemd units"
"${SSH[@]}" 'bash -s' <<'REMOTE'
set -euo pipefail
cd /opt/niftybot
id niftybot >/dev/null 2>&1 || sudo useradd --system --home /opt/niftybot --shell /usr/sbin/nologin niftybot
python3 -m venv .venv
.venv/bin/pip install --quiet --upgrade pip
python3 - <<'PY' > /tmp/niftybot-req.txt
import re
t = open("pyproject.toml").read()
block = re.search(r"dependencies = \[(.*?)\n\]", t, re.S).group(1)
print("\n".join(re.findall(r'"([^"]+)"', block)))
PY
.venv/bin/pip install --quiet -r /tmp/niftybot-req.txt
mkdir -p data/backups config docs logs; rmdir backups backups_live 2>/dev/null || true
[ -f .env ] || touch .env
chmod 600 .env
sudo chown -R niftybot:niftybot /opt/niftybot
sudo cp deploy/systemd/niftybot-api.service deploy/systemd/niftybot-worker.service deploy/systemd/niftybot-worker.timer /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable niftybot-api.service
sudo systemctl restart niftybot-api.service
sleep 5
curl -fsS http://127.0.0.1:8050/health && echo
sudo systemctl --no-pager --lines=5 status niftybot-api.service || true
REMOTE

echo "==> 5/5 done"
cat <<EOF

Dashboard runs privately on the server (127.0.0.1:8050). Open it from your Mac through an SSH tunnel:

  ssh -i $KEY -L 8051:127.0.0.1:8050 $USER_@$HOST
  then browse to http://127.0.0.1:8051  (keep that terminal open)

The trading worker is NOT started. When you are ready:
  ssh -i $KEY $USER_@$HOST 'sudo systemctl enable --now niftybot-worker.timer'
EOF
