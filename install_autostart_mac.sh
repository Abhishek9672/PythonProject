#!/bin/bash
# Point 14, 18 & 25: Starts the Nifty 50 bot (PAPER mode) automatically at 8:55 AM (before 9:00 AM),
# Monday-Friday, under `caffeinate -dimsu` with App Nap disabled (`ProcessType=Interactive`),
# and automatically restarts if the process crashes (`SuccessfulExit=false`).
# The bot itself skips NSE holidays and exits cleanly (exit 0) after 3:35 PM.
# Run once from the project folder:   bash install_autostart_mac.sh
set -e

DIR="$(cd "$(dirname "$0")" && pwd)"
PY="$DIR/.venv/bin/python"
[ -x "$PY" ] || PY="$(command -v python3)"
LABEL="com.nifty50bot.paper"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"

if [ ! -f "$DIR/nifty50_bot.py" ]; then
  echo "nifty50_bot.py not found in $DIR - run this script from the project folder."; exit 1
fi
"$PY" -c "import yfinance, pandas" 2>/dev/null || {
  echo "Packages missing for $PY. Run:  pip install pandas numpy yfinance requests"; exit 1; }

# Disable App Nap for Python & Terminal on macOS (Point 18)
defaults write org.python.python NSAppSleepDisabled -bool YES 2>/dev/null || true
defaults write com.apple.Terminal NSAppSleepDisabled -bool YES 2>/dev/null || true

DAYS=""
for d in 1 2 3 4 5; do
  DAYS="$DAYS
    <dict><key>Weekday</key><integer>$d</integer><key>Hour</key><integer>8</integer><key>Minute</key><integer>55</integer></dict>"
done

mkdir -p "$HOME/Library/LaunchAgents" "$DIR/data"
cat > "$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key>
  <array>
    <string>/usr/bin/caffeinate</string>
    <string>-dimsu</string>
    <string>$PY</string>
    <string>$DIR/nifty50_bot.py</string>
    <string>run</string>
    <string>--auto</string>
  </array>
  <key>EnvironmentVariables</key>
  <dict>
    <key>NIFTYBOT_UNDER_CAFFEINATE</key><string>1</string>
  </dict>
  <key>ProcessType</key><string>Interactive</string>
  <key>KeepAlive</key>
  <dict>
    <key>SuccessfulExit</key><false/>
  </dict>
  <key>ThrottleInterval</key><integer>15</integer>
  <key>WorkingDirectory</key><string>$DIR</string>
  <key>StartCalendarInterval</key>
  <array>$DAYS
  </array>
  <key>StandardOutPath</key><string>$DIR/data/autostart.log</string>
  <key>StandardErrorPath</key><string>$DIR/data/autostart.log</string>
</dict>
</plist>
EOF

launchctl unload "$PLIST" 2>/dev/null || true
launchctl load "$PLIST"

HC_LABEL="com.nifty50bot.healthcheck"
HC_PLIST="$HOME/Library/LaunchAgents/$HC_LABEL.plist"
cat > "$HC_PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$HC_LABEL</string>
  <key>ProgramArguments</key>
  <array>
    <string>$PY</string>
    <string>-m</string>
    <string>niftybot.worker_service</string>
    <string>--healthcheck</string>
    <string>--notify</string>
  </array>
  <key>WorkingDirectory</key><string>$DIR</string>
  <key>StartInterval</key><integer>60</integer>
  <key>StandardOutPath</key><string>$DIR/data/autostart.log</string>
  <key>StandardErrorPath</key><string>$DIR/data/autostart.log</string>
</dict>
</plist>
EOF
launchctl unload "$HC_PLIST" 2>/dev/null || true
launchctl load "$HC_PLIST"

echo ""
echo "Done. The bot will start automatically at 8:55 AM every Monday-Friday under caffeinate -dimsu (paper trading, auto-restart on crash)."
echo "  Python : $PY"
echo "  Folder : $DIR"
echo ""
echo "Start it right now (e.g. during market hours today):  launchctl start $LABEL"
echo "Run pre-market Mac readiness check:                   ./bot mac-check"
echo "Run paper failure drills:                             ./bot drill"
echo "Is it running?                                        pgrep -fl nifty50_bot"
echo "Watch it live:                                        tail -f \"$DIR/bot.log\""
echo "Turn auto-start off:                                  bash uninstall_autostart_mac.sh"
echo ""
echo "Recommended macOS Energy & Update settings (Points 14-16):"
echo "  sudo pmset -c sleep 0 disksleep 0 displaysleep 0"
echo "  sudo pmset repeat wakeorpoweron MTWRF 08:50:00"
