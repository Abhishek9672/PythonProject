#!/usr/bin/env bash
# Run once on your Mac:  bash scripts/install_daily_pull_mac.sh
# Installs a launchd job that pulls the server logs every weekday at 15:50 (Mac clock; runs on wake if the Mac was asleep).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PLIST="$HOME/Library/LaunchAgents/com.niftybot.pulllogs.plist"
mkdir -p "$HOME/Library/LaunchAgents" "$ROOT/logs"
{
cat <<XML
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>com.niftybot.pulllogs</string>
  <key>ProgramArguments</key><array><string>/bin/bash</string><string>$ROOT/scripts/daily_collect.sh</string></array>
  <key>StandardOutPath</key><string>$ROOT/logs/pull_server_logs.out</string>
  <key>StandardErrorPath</key><string>$ROOT/logs/pull_server_logs.err</string>
  <key>StartCalendarInterval</key><array>
XML
for d in 1 2 3 4 5; do echo "    <dict><key>Weekday</key><integer>$d</integer><key>Hour</key><integer>15</integer><key>Minute</key><integer>50</integer></dict>"; done
cat <<XML
  </array>
</dict></plist>
XML
} > "$PLIST"
launchctl unload "$PLIST" 2>/dev/null || true
launchctl load "$PLIST"
echo "Installed. Pulls server logs Mon-Fri 15:50 into $ROOT/server_data/<date>/"
echo "Test it now with:  bash $ROOT/scripts/pull_server_logs.sh"
