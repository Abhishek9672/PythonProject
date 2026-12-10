"""Moving-average trend filter for practice / paper entries.

A CALL is allowed only when the moving averages are stacked up (MA4 > MA9 > MA20 > MA50) and price is above the
average of those four MAs. A PUT needs the mirror image (stacked down, price below the average).

The MAs run on the bot's trigger-timeframe candles (the same bars the playbooks trade on).
While the Angel One real-money mirror is attached, the filter only records what it would have done
(`enforce_with_live_mirror=False`), so paper and Angel keep taking the same trades until you switch it on for live.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import pandas as pd

MA_FILTER: Dict[str, Any] = {
    "enabled": True,
    "periods": (4, 9, 20, 50),
    "kind": "ema",                      # "ema" or "sma"
    "require_price_vs_avg": True,       # price above (CALL) / below (PUT) the average of the MAs
    "enforce_with_live_mirror": False,  # False = paper first: observe-only while the Angel mirror is active
}


def _ma_last(closes: pd.Series, period: int, kind: str) -> float:
    if kind == "sma":
        return float(closes.tail(period).mean())
    return float(closes.ewm(span=period, adjust=False).mean().iloc[-1])


def ma_stack_values(closes: Optional[Sequence[float] | pd.Series], periods: Sequence[int] = MA_FILTER["periods"],
                    kind: str = MA_FILTER["kind"]) -> Optional[Dict[str, Any]]:
    """Latest MA values, their average and the stack direction, or None when there are too few candles."""
    if closes is None:
        return None
    s = pd.Series(closes, dtype="float64").dropna()
    periods = tuple(int(p) for p in periods)
    if not periods or len(s) < max(periods):
        return None
    mas = {p: round(_ma_last(s, p, kind), 2) for p in periods}
    vals = [mas[p] for p in sorted(periods)]
    up = all(a > b for a, b in zip(vals, vals[1:]))
    down = all(a < b for a, b in zip(vals, vals[1:]))
    return {
        "price": round(float(s.iloc[-1]), 2),
        "mas": mas,
        "avg": round(sum(vals) / len(vals), 2),
        "stack": "UP" if up else "DOWN" if down else "MIXED",
        "kind": kind,
    }


def ma_filter_check(closes: Optional[Sequence[float] | pd.Series], side: str,
                    cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """`{"ok", "detail", "values"}` for a CALL/PUT entry. Not enough candles -> ok=False (fail closed)."""
    cfg = {**MA_FILTER, **(cfg or {})}
    periods = tuple(cfg["periods"])
    label = f"{cfg['kind'].upper()} {'/'.join(str(p) for p in periods)}"
    v = ma_stack_values(closes, periods, cfg["kind"])
    if v is None:
        return {"ok": False, "detail": f"{label}: not enough candles yet (need {max(periods)})", "values": None}
    side = str(side or "").upper()
    want = "UP" if side == "CALL" else "DOWN"
    ma_txt = " ".join(f"{p}:{v['mas'][p]:.1f}" for p in periods)
    if v["stack"] != want:
        return {"ok": False, "values": v,
                "detail": f"{label} not stacked {want.lower()} for {side} ({v['stack'].lower()}: {ma_txt})"}
    if cfg["require_price_vs_avg"]:
        above = v["price"] > v["avg"]
        if (side == "CALL" and not above) or (side == "PUT" and above):
            rel = "above" if side == "CALL" else "below"
            return {"ok": False, "values": v,
                    "detail": f"price {v['price']:.1f} not {rel} MA average {v['avg']:.1f}"}
    return {"ok": True, "values": v,
            "detail": f"{label} stacked {want.lower()}, price {v['price']:.1f} vs MA avg {v['avg']:.1f}"}
