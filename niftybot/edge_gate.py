"""Edge gate: real money only for playbooks whose own recent paper record is profitable after costs.

Every playbook ("trigger") trade still runs on paper. For each playbook, its last `window` closed paper trades since
`since` are scored per lot, after estimated charges and a slippage haircut (paper fills are better than real ones).
The playbook may use real money only while that record is positive with some confidence:

- paper:      fewer than `min_trades` trades, or (average - k x standard error) is not above zero
- probation:  real money at the probe size (`live_probe_lots`, 1 lot)
- proven:     at least `proven_trades` trades and (average - proven_k x standard error) above zero:
              the lots chosen in the dashboard

When a playbook stops working its record turns negative and it goes back to paper by itself; when it starts working
it earns its way back. This keeps real money out when there is no edge. It cannot create an edge, and no setting
here can promise a profit in any month.

The 1-year test (Dec 2025 - Dec 2026) found no playbook that kept a positive record, so expect this gate to keep
most or all real-money trades on paper until the forward paper record shows otherwise.
"""
from __future__ import annotations

import math
from datetime import datetime
from typing import Any

import pandas as pd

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
    }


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
    rec = record(trades_df, playbook, now, c)
    n = len(rec)
    out: dict[str, Any] = {"playbook": playbook, "n": n, "avg_rs": None, "low_rs": None, "level": "paper"}
    if not c["on"]:
        out.update(level="proven", reason="edge gate off")
        return out
    if n < c["min_trades"]:
        out["reason"] = f"{playbook}: {n} of {c['min_trades']} paper trades since {c['since']} - not enough record yet"
        return out
    avg = sum(rec) / n
    sd = math.sqrt(sum((v - avg) ** 2 for v in rec) / (n - 1)) if n > 1 else 0.0
    se = sd / math.sqrt(n)
    low = avg - c["k"] * se
    out.update(avg_rs=round(avg, 0), low_rs=round(low, 0))
    if low <= 0:
        out["reason"] = (f"{playbook}: last {n} paper trades average Rs {avg:+,.0f}/lot after costs; "
                         f"not reliably above zero (low estimate Rs {low:+,.0f})")
        return out
    if n >= c["proven_trades"] and avg - c["proven_k"] * se > 0:
        out.update(level="proven", reason=f"{playbook}: proven over {n} paper trades (Rs {avg:+,.0f}/lot after costs)")
    else:
        out.update(level="probation", reason=f"{playbook}: positive over {n} paper trades (Rs {avg:+,.0f}/lot) - 1 lot until proven")
    return out


def summary(trades_df: Any, now: datetime, cfg: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    c = cfg or settings()
    names = list(PLAYBOOKS)
    if trades_df is not None and not getattr(trades_df, "empty", True) and "trigger" in trades_df.columns:
        for nm in trades_df["trigger"].dropna().astype(str).unique():
            if nm and nm not in names and nm != "nan":
                names.append(nm)
    return [verdict(trades_df, nm, now, c) for nm in names]
