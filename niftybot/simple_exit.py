"""Simple exit for real-money scalps (from the 1-year backtest, 12-Dec-2026).

The 1-year test of the playbook trades that pass the momentum gate lost money with the strategy's own exits
(dead-money scratch, tight stops) and was slightly positive in both halves of the year with three plain rules:

1. Stop: a fixed number of NIFTY points from entry (default 30).
2. Trail: once NIFTY has moved `trail_arm_pts` in the trade's favour, exit when it gives back `trail_giveback`
   of the best move (default: from +15 pts, give back 40%).
3. Time: close after `max_hold_min` minutes (default 30), and never hold past 15:10.

Everything else (dead-money scratch, profit shield tiers, re-scoring, reversal exits) is skipped for these trades.
The stop is written to `pos['stop']`, so the Angel stop-loss order follows it through the normal ratchet.
Only positions marked `simple_exit` at entry use this; paper-only trades keep the strategy's exits.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

CUTOFF_HHMM = "15:10"


def settings() -> dict[str, Any]:
    from .governance import PROD_SCALP_CONFIG as C

    return {
        "mode": str(C.get("live_exit_mode", "strategy")),
        "stop_pts": float(C.get("simple_stop_pts", 30.0)),
        "trail_arm_pts": float(C.get("simple_trail_arm_pts", 15.0)),
        "trail_giveback": float(C.get("simple_trail_giveback", 0.40)),
        "max_hold_min": float(C.get("simple_max_hold_min", 30.0)),
    }


def enabled() -> bool:
    return settings()["mode"] == "simple"


# Paper playbook trades use the simple exit too, so the edge gate (edge_gate.py) scores the exit real money gets.
# The test suite's synthetic paper books keep the strategy exits unless a test turns this on.
PAPER_PRACTICE: bool | None = None


def for_paper_practice() -> bool:
    if PAPER_PRACTICE is not None:
        return bool(PAPER_PRACTICE)
    from . import config as _c

    return not _c.is_test_runner()


def applies(pos: dict | None) -> bool:
    return pos is not None and bool(pos.get("simple_exit"))


def arm(pos: dict, now: datetime, cfg: dict[str, Any] | None = None) -> None:
    """Mark a new position for the simple exit: fixed stop from entry and the time limit."""
    c = cfg or settings()
    sg = int(pos["sg"])
    entry = float(pos["entry"])
    stop = round(entry - sg * c["stop_pts"], 2)
    by = now + timedelta(minutes=c["max_hold_min"])
    cut = now.replace(hour=15, minute=10, second=0, microsecond=0)
    pos["simple_exit"] = True
    pos["stop"] = pos["init_stop"] = stop
    pos["stop_pts"] = c["stop_pts"]
    pos["simple_exit_by"] = min(by, cut).strftime("%Y-%m-%d %H:%M:%S")
    pos["exit_by"] = pos["hard_exit_by"] = pos["simple_exit_by"]


def tick(pos: dict, price: float, now: datetime, cfg: dict[str, Any] | None = None) -> str | None:
    """Exit reason for this tick, or None. Updates `mfe_pts` and ratchets `pos['stop']` up along the trail."""
    c = cfg or settings()
    sg = int(pos["sg"])
    entry = float(pos["entry"])
    pts = sg * (float(price) - entry)
    mfe = max(float(pos.get("mfe_pts") or 0.0), pts)
    pos["mfe_pts"] = mfe
    if mfe >= c["trail_arm_pts"]:
        keep = mfe * (1.0 - c["trail_giveback"])
        trail_stop = round(entry + sg * keep, 2)
        if sg * (trail_stop - float(pos["stop"])) > 0:
            pos["stop"] = trail_stop
            pos["trailed"] = True
            pos["stop_from_profit_trail"] = True
    if sg * (float(price) - float(pos["stop"])) <= 0:
        return "profit_trail" if pos.get("stop_from_profit_trail") and pts > 0 else "stop"
    if now.strftime("%Y-%m-%d %H:%M:%S") >= str(pos.get("simple_exit_by") or "9999") or now.strftime("%H:%M") >= CUTOFF_HHMM:
        return "time"
    return None
