#!/bin/bash
# Starts the Nifty 50 bot (PAPER mode) automatically at 9:05 AM, Monday-Friday.
# The bot itself skips NSE holidays and exits after 3:35 PM.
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

DAYS=""
for d in 1 2 3 4 5; do
  DAYS="$DAYS
    <dict><key>Weekday</key><integer>$d</integer><key>Hour</key><integer>9</integer><key>Minute</key><integer>5</integer></dict>"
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
    <string>-i</string>
    <string>$PY</string>
    <string>$DIR/nifty50_bot.py</string>
    <string>run</string>
    <string>--auto</string>
  </array>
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

echo ""
echo "Done. The bot will start by itself at 9:05 AM every Monday-Friday (paper trading)."
echo "  Python : $PY"
echo "  Folder : $DIR"
echo ""
echo "Start it right now (e.g. during market hours today):  launchctl start $LABEL"
echo "Is it running?                                        pgrep -fl nifty50_bot"
echo "Watch it live:                                        tail -f \"$DIR/bot.log\""
echo "Turn auto-start off:                                  bash uninstall_autostart_mac.sh"
echo ""
echo "Optional - wake the Mac at 9:00 AM on weekdays (asks for your Mac password):"
echo "  sudo pmset repeat wakeorpoweron MTWRF 09:00:00"
