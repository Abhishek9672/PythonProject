"""Edge gate: how much real money each playbook gets, from its own recent paper record after costs.

Every playbook ("trigger") trade still runs on paper. For each playbook, its last `window` closed paper trades since
`since` are scored per lot, after estimated charges and a slippage haircut (paper fills are better than real ones).
Levels: paper (no real money), probation (real money at the "lots until proven" size, 1-4, default 1), proven (the lots chosen in the
dashboard: at least `proven_trades` trades and average - proven_k x standard error above zero).

Three modes, chosen on the Today desk (`real_money_mode` in day_lock_settings.json):
- learning (default): every playbook trades real money at the probation size from day one; once it has `min_trades` trades and its
  record is clearly losing (average + cut_k x standard error below zero) it drops to paper, and it comes back when the
  record recovers. Real trades start at once and the cost of finding out stays small.
- strict: paper until the record is positive with confidence (average - k x standard error above zero).
- every: every playbook at the probation size whatever its record (only "proven" changes the size).

1-year walk-forward test at 1 lot with the momentum gate, day and month locks (Dec 2025 - Dec 2026): learning about
-Rs 12,000 to -13,000 on 63-92 trading days; strict Rs 0 (never traded); every (no edge gate) about -Rs 47,600.
At 3-4 lots with the caps raised 3-4x: anywhere from about break-even to -Rs 60,000 a year depending on small rule
choices, 3-14 days a year above +Rs 5,000, worst day about -Rs 4,000 to -6,000, worst month about -Rs 9,000 to -12,000.
No mode creates an edge, and no setting here can promise a profit in any month.
"""
from __future__ import annotations

import logging
import math
from datetime import datetime
from typing import Any

import pandas as pd

log = logging.getLogger("niftybot.edge_gate")

PLAYBOOKS = ("momentum_impulse", "ema12_pullback", "orb_breakout", "range_mean_rev", "vwap_bounce",
             "day_hl_breakout", "pdh_pdl_break", "vwap_reclaim_brk")

# The test suite builds engines with mock brokers and synthetic paper books; the gate is switched off there unless a
# test turns it on (as with the day lock).
ENFORCE: bool | None = None


def enforced() -> bool:
    if ENFORCE is not None:
        return bool(ENFORCE)
    from . import config as _c

    return not _c.is_test_runner()


def settings() -> dict[str, Any]:
    from .governance import PROD_SCALP_CONFIG as C

    return {
        "on": bool(C.get("edge_gate_on", True)),
        "since": str(C.get("edge_since", "2026-12-14")),
        "window": int(C.get("edge_window", 40)),
        "min_trades": int(C.get("edge_min_trades", 20)),
        "k": float(C.get("edge_k", 1.0)),
        "proven_trades": int(C.get("edge_proven_trades", 40)),
        "proven_k": float(C.get("edge_proven_k", 1.5)),
        "charges_rs": float(C.get("edge_charges_rs", 71.0)),
        "slip_pts": float(C.get("edge_slip_pts", 1.0)),
        "cut_k": float(C.get("edge_cut_k", 1.0)),
        "mode": _saved_mode(),
    }


def probe_lots() -> int:
    """Real-money lots per trade until a playbook is proven: the Today desk setting (1-4), else live_probe_lots."""
    try:
        from . import config as _c
        from . import day_lock as dl

        path = _c.BASE_DIR / "day_lock_settings.json"
        if path.exists():
            return int(dl.load_settings(path)["lots_until_proven"])
    except Exception as exc:
        log.warning("edge gate: trial size setting unreadable, using live_probe_lots: %s", exc)
    from .governance import PROD_SCALP_CONFIG

    return max(1, int(PROD_SCALP_CONFIG["live_probe_lots"]))


def _saved_mode() -> str:
    """The real-money mode chosen on the Today desk (saved with the day lock settings)."""
    try:
        from . import config as _c
        from . import day_lock as dl

        return str(dl.load_settings(_c.BASE_DIR / "day_lock_settings.json").get("real_money_mode") or "learning")
    except Exception as exc:
        log.warning("edge gate: real-money mode unreadable, using learning: %s", exc)
        return "learning"


def _lot() -> int:
    try:
        from .sizing import nifty_lot_size

        return int(nifty_lot_size())
    except Exception:
        return 65


def record(trades_df: Any, playbook: str, now: datetime, cfg: dict[str, Any] | None = None) -> list[float]:
    """Per-lot net rupees of the playbook's last `window` closed paper trades since `since`, oldest first."""
    c = cfg or settings()
    if trades_df is None or getattr(trades_df, "empty", True) or "trigger" not in trades_df.columns:
        return []
    t = trades_df
    if "kind" in t.columns:
        t = t[t["kind"].astype(str) == "practice"]
    t = t[t["trigger"].astype(str) == str(playbook)]
    if "valid" in t.columns and len(t):
        t = t[pd.to_numeric(t["valid"], errors="coerce").fillna(1).astype(int) == 1]
    if not len(t):
        return []
    et = t["entry_time"].astype(str)
    xt = t["exit_time"].astype(str) if "exit_time" in t.columns else et
    t = t[(et >= c["since"]) & (xt != "") & (xt != "nan") & (xt <= now.strftime("%Y-%m-%d %H:%M:%S"))]
    if not len(t):
        return []
    t = t.sort_values("entry_time")
    rs = pd.to_numeric(t["rs"], errors="coerce").fillna(0.0)
    lots = pd.to_numeric(t["lots"], errors="coerce").fillna(1.0).clip(lower=1.0) if "lots" in t.columns else 1.0
    per_lot = rs / lots - c["charges_rs"] - c["slip_pts"] * _lot()
    return [round(float(v), 2) for v in per_lot.tail(max(1, c["window"]))]


def verdict(trades_df: Any, playbook: str, now: datetime, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """{'level': 'paper'|'probation'|'proven', 'n', 'avg_rs', 'low_rs', 'reason'} for one playbook."""
    c = cfg or settings()
    mode = str(c.get("mode") or "strict")
    rec = record(trades_df, playbook, now, c)
    n = len(rec)
    out: dict[str, Any] = {"playbook": playbook, "n": n, "avg_rs": None, "low_rs": None, "level": "paper", "mode": mode}
    if not c["on"]:
        out.update(level="proven", reason="edge gate off")
        return out
    if n < c["min_trades"]:
        if mode in ("learning", "every"):
            out.update(level="probation", reason=f"{playbook}: learning ({n} of {c['min_trades']} trades so far)")
        else:
            out["reason"] = f"{playbook}: {n} of {c['min_trades']} paper trades since {c['since']} - not enough record yet"
        return out
    avg = sum(rec) / n
    sd = math.sqrt(sum((v - avg) ** 2 for v in rec) / (n - 1)) if n > 1 else 0.0
    se = sd / math.sqrt(n)
    low = avg - c["k"] * se
    out.update(avg_rs=round(avg, 0), low_rs=round(low, 0))
    if n >= c["proven_trades"] and avg - c["proven_k"] * se > 0:
        out.update(level="proven", reason=f"{playbook}: proven over {n} paper trades (Rs {avg:+,.0f}/lot after costs)")
        return out
    if mode == "every":
        out.update(level="probation", reason=f"{playbook}: every-signal mode (record Rs {avg:+,.0f}/lot)")
        return out
    if mode == "learning":
        if avg + float(c.get("cut_k", 1.0)) * se < 0:
            out["reason"] = (f"{playbook}: dropped to paper - last {n} trades lose Rs {avg:+,.0f}/lot after costs, "
                             "clearly below zero; it comes back when the record recovers")
        else:
            out.update(level="probation", reason=f"{playbook}: learning (last {n} trades Rs {avg:+,.0f}/lot)")
        return out
    if low <= 0:
        out["reason"] = (f"{playbook}: last {n} paper trades average Rs {avg:+,.0f}/lot after costs; "
                         f"not reliably above zero (low estimate Rs {low:+,.0f})")
        return out
    out.update(level="probation", reason=f"{playbook}: positive over {n} paper trades (Rs {avg:+,.0f}/lot) - probation size until proven")
    return out


def summary(trades_df: Any, now: datetime, cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    c = cfg or settings()
    names = list(PLAYBOOKS)
    if trades_df is not None and not getattr(trades_df, "empty", True) and "trigger" in trades_df.columns:
        for nm in trades_df["trigger"].dropna().astype(str).unique():
            if nm and nm not in names and nm != "nan":
                names.append(nm)
    return [verdict(trades_df, nm, now, c) for nm in names]
