#!/bin/bash
# Turns off the automatic daily start of the Nifty 50 bot.
LABEL="com.nifty50bot.paper"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
launchctl unload "$PLIST" 2>/dev/null
rm -f "$PLIST"
pkill -f "nifty50_bot.py run --auto" 2>/dev/null
echo "Auto-start removed. Open positions are kept in bot_state.json."
echo "To also cancel the 9:00 AM wake-up:  sudo pmset repeat cancel"
