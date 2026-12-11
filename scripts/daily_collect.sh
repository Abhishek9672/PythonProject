#!/usr/bin/env bash
# What the weekday 15:50 job runs: snapshot the Mac bot, then pull the AWS server logs.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
bash "$ROOT/scripts/export_today.sh"
bash "$ROOT/scripts/pull_server_logs.sh"
