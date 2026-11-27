"""Dedicated standalone Trading & Market-Data Worker Service.

Splits the order execution & market-data engine into its own OS process (`niftybot-worker`
or `python nifty50_bot.py worker`) so `niftybot-api` (FastAPI web UI) and `niftybot-worker`
(execution engine) can be deployed, restarted, and supervised independently via Docker or systemd."""
from __future__ import annotations

import argparse
import ipaddress
import json
import logging
import os
import signal
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

from . import config as _cfg
from .lakehouse import LAKEHOUSE
from .scheduler import TradingScheduler

log = logging.getLogger("niftybot.worker_service")


def _nb() -> Any:
    import nifty50_bot as nb
    return nb


def _detect_public_ip() -> str:
    req = urllib.request.Request("https://api.ipify.org", headers={"User-Agent": "niftybot/3.1"})
    with urllib.request.urlopen(req, timeout=5) as resp:
        return resp.read().decode("utf-8").strip()


def verify_live_worker_authorization(
    live: bool,
    auto: bool,
    env: Optional[Mapping[str, str]] = None,
    public_ip_fn: Optional[Callable[[], str]] = None,
) -> None:
    """Enforce strict live-trading authorization on non-interactive worker startups:
    1) Never allow `--live` with `--auto` (scheduled auto-start is strictly paper-only).
    2) Require explicit `NIFTYBOT_LIVE_CONFIRM=YES` in environment.
    3) Require `ANGEL_STATIC_IP` to be a valid IP matching the host's outbound static IP."""
    if not live:
        return
    if auto:
        raise PermissionError("Auto-start is strictly for paper trading; --live cannot be combined with --auto.")
    env_map: Mapping[str, str] = env if env is not None else os.environ
    if env_map.get("NIFTYBOT_LIVE_CONFIRM") != "YES":
        raise PermissionError(
            "Live worker refused: set NIFTYBOT_LIVE_CONFIRM=YES explicitly after completing paper checks."
        )
    expected_ip = (env_map.get("ANGEL_STATIC_IP") or "").strip()
    if not expected_ip:
        raise PermissionError(
            "Live worker refused: ANGEL_STATIC_IP must be set to your registered Angel One static IP."
        )
    try:
        ipaddress.ip_address(expected_ip)
    except ValueError as exc:
        raise PermissionError(f"Live worker refused: invalid ANGEL_STATIC_IP {expected_ip!r}") from exc

    ip_getter = public_ip_fn or _detect_public_ip
    try:
        actual_ip = ip_getter().strip()
    except Exception as exc:
        raise PermissionError(f"Live worker refused: could not verify static outbound IP ({exc})") from exc
    if actual_ip != expected_ip:
        raise PermissionError(
            f"Live worker refused: outbound IP {actual_ip!r} does not match ANGEL_STATIC_IP {expected_ip!r}"
        )


def run_worker_service(
    live: bool = False,
    broker: str = "angel",
    auto: bool = False,
    env: Optional[Mapping[str, str]] = None,
    public_ip_fn: Optional[Callable[[], str]] = None,
) -> None:
    verify_live_worker_authorization(live=live, auto=auto, env=env, public_ip_fn=public_ip_fn)
    nb = _nb()

    if live:
        nb.use_live_files()

    def _handle_stop(signum: int, _frame: Any) -> None:
        nb.STOP_REQUESTED.set()
        log.info("Worker received signal %s - shutting down safely after current step", signum)

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    if not nb.try_acquire_lock(live=live):
        log.error("Another %s worker already holds the process lock - exiting", "LIVE" if live else "PAPER")
        return

    sched = TradingScheduler()
    sched.scheduler.add_job(
        lambda: LAKEHOUSE.sync_all(force=False),
        "interval",
        seconds=30,
        id="worker_parquet_sync",
        replace_existing=True,
    )
    sched.start()
    try:
        bot = nb.Bot(live=live, broker=broker)
        bot.run(auto=auto)
    finally:
        sched.shutdown()


def check_worker_heartbeat_health(
    hb_path: Optional[Path] = None,
    max_age_s: float = 180.0,
    now_ts: Optional[float] = None,
) -> tuple[bool, str]:
    """Verify `bot_heartbeat.json` freshness for container/service HEALTHCHECK probes."""
    nb = _nb()
    target = hb_path if hb_path is not None else Path(nb.BOT_HEARTBEAT_FILE)
    if not target.exists():
        return False, f"heartbeat file missing: {target}"
    try:
        raw = json.loads(target.read_text())
    except Exception as exc:
        return False, f"heartbeat unreadable: {exc}"
    ts_val = float(raw.get("ts") or 0.0)
    if ts_val <= 0:
        return False, "heartbeat missing timestamp"
    cur_t = float(now_ts if now_ts is not None else time.time())
    age = max(0.0, cur_t - ts_val)
    now_ist = datetime.fromtimestamp(cur_t, _cfg.IST)
    in_session = bool(nb.is_nse_trading_session(now_ist, nb.CFG.market_open, nb.CFG.market_close))
    if in_session and age > max_age_s:
        return False, f"worker heartbeat stale ({age:.0f}s > {max_age_s:.0f}s)"
    return True, f"ok (status={raw.get('status', 'unknown')}, age={age:.1f}s)"


def main() -> None:
    ap = argparse.ArgumentParser(description="NIFTY 50 Standalone Trading Worker Service")
    ap.add_argument("--live", action="store_true", help="Place REAL broker orders (requires NIFTYBOT_LIVE_CONFIRM=YES + ANGEL_STATIC_IP)")
    ap.add_argument("--broker", choices=["angel", "zerodha"], default="angel")
    ap.add_argument("--auto", action="store_true", help="Exit cleanly on holidays and after market close (paper only)")
    ap.add_argument("--healthcheck", action="store_true", help="Verify bot_heartbeat.json health and exit 0/1")
    args = ap.parse_args()
    if args.healthcheck:
        ok, msg = check_worker_heartbeat_health()
        if not ok:
            print(f"UNHEALTHY: {msg}", file=sys.stderr)
            sys.exit(1)
        print(msg)
        return
    run_worker_service(live=args.live, broker=args.broker, auto=args.auto)


__all__ = ["check_worker_heartbeat_health", "main", "run_worker_service", "verify_live_worker_authorization"]

if __name__ == "__main__":
    main()
