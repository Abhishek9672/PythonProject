"""Dedicated standalone Trading & Market-Data Worker Service.

Splits the order execution & market-data engine into its own OS process (`niftybot-worker`
or `python nifty50_bot.py worker`) so `niftybot-api` (FastAPI web UI) and `niftybot-worker`
(execution engine) can be deployed, restarted, and supervised independently via Docker or systemd."""
from __future__ import annotations

import argparse
import logging
import signal
from typing import Any

from .lakehouse import LAKEHOUSE
from .scheduler import TradingScheduler

log = logging.getLogger("niftybot.worker_service")


def _nb() -> Any:
    import nifty50_bot as nb
    return nb


def run_worker_service(live: bool = False, broker: str = "angel", auto: bool = False) -> None:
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


def main() -> None:
    ap = argparse.ArgumentParser(description="NIFTY 50 Standalone Trading Worker Service")
    ap.add_argument("--live", action="store_true", help="Place REAL broker orders")
    ap.add_argument("--broker", choices=["angel", "zerodha"], default="angel")
    ap.add_argument("--auto", action="store_true", help="Exit cleanly on holidays and after market close")
    args = ap.parse_args()
    run_worker_service(live=args.live, broker=args.broker, auto=args.auto)


__all__ = ["main", "run_worker_service"]

if __name__ == "__main__":
    main()
