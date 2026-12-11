"""Intraday stock screener for the Swing desk (view only - it never places orders).

For each Nifty 50 stock it reads the last five sessions of 5-minute candles and scores how
cleanly the stock is trending today: price against VWAP and the 20-bar average, position in
the day's range, 30-minute momentum, and volume against the same time on earlier days.
A stock needs 4 of 6 points on one side to be listed as a setup. Stop and target levels come
from the stock's own recent daily range, so they differ per stock.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Any

import pandas as pd

log = logging.getLogger("niftybot.stock_movers")

CACHE_SECONDS = 60
MIN_SCORE = 4
RISK_RS = 1000.0     # sizing example shown in the table: quantity that risks this much per trade
REWARD_X = 1.5       # target distance as a multiple of the stop distance

_lock = threading.Lock()
_cache: dict[str, Any] = {"at": 0.0, "data": None}
_refreshing = threading.Event()


def _to_ist(df: pd.DataFrame) -> pd.DataFrame:
    idx = pd.DatetimeIndex(df.index)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx
    out = df.copy()
    out.index = idx.tz_convert("Asia/Kolkata")
    return out


def analyse_symbol(sym: str, raw: pd.DataFrame) -> dict | None:
    """Score one stock from 5-minute candles (columns Open/High/Low/Close/Volume). None if data is too thin."""
    if raw is None or raw.empty:
        return None
    df = raw.dropna(subset=["Close"])
    if df.empty:
        return None
    df = _to_ist(df)
    dates = pd.Series(pd.DatetimeIndex(df.index).date, index=df.index)
    session = dates.iloc[-1]
    today = df[dates == session]
    prior = df[dates < session]
    if len(today) < 7 or prior.empty:
        return None

    prev_close = float(prior["Close"].iloc[-1])
    last = float(today["Close"].iloc[-1])
    day_open = float(today["Open"].iloc[0])
    hi, lo = float(today["High"].max()), float(today["Low"].min())
    if prev_close <= 0 or last <= 0:
        return None
    day_pct = (last / prev_close - 1) * 100

    vol = today["Volume"].astype(float)
    vwap = None
    if vol.sum() > 0:
        typical = (today["High"] + today["Low"] + today["Close"]) / 3
        vwap = float((typical * vol).sum() / vol.sum())

    ema20 = float(df["Close"].ewm(span=20, adjust=False).mean().iloc[-1])
    n = len(today)
    ref = float(today["Close"].iloc[-7]) if n >= 7 else day_open
    mom30 = (last / ref - 1) * 100
    pos = (last - lo) / (hi - lo) if hi > lo else 0.5

    # Volume so far against the same number of candles on each of the previous sessions.
    cums = []
    prior_dates = pd.Series(pd.DatetimeIndex(prior.index).date, index=prior.index)
    for d in sorted(set(prior_dates))[-4:]:
        c = float(prior[prior_dates == d]["Volume"].astype(float).iloc[:n].sum())
        if c > 0:
            cums.append(c)
    rvol = float(vol.sum() / (sum(cums) / len(cums))) if cums and vol.sum() > 0 else None

    ranges = [float(g["High"].max() - g["Low"].min()) for _, g in prior.groupby(prior_dates)]
    avg_range = float(sum(ranges[-4:]) / len(ranges[-4:])) if ranges else 0.0

    bull = [day_pct >= 0.4, vwap is not None and last > vwap, last > ema20, pos >= 0.7, mom30 > 0.1,
            rvol is not None and rvol >= 1.2]
    bear = [day_pct <= -0.4, vwap is not None and last < vwap, last < ema20, pos <= 0.3, mom30 < -0.1,
            rvol is not None and rvol >= 1.2]
    # rvol counts for whichever side the price is moving; do not give it to a side the price opposes.
    if day_pct < 0:
        bull[5] = False
    if day_pct > 0:
        bear[5] = False
    sb, ss = sum(bull), sum(bear)
    side = "BUY" if sb > ss else "SELL" if ss > sb else "NONE"
    score = max(sb, ss)

    reasons: list[str] = []
    up = side == "BUY"
    if abs(day_pct) >= 0.4:
        reasons.append(f"{'up' if up else 'down'} {abs(day_pct):.1f}% on the day")
    if vwap is not None and ((last > vwap) == up):
        reasons.append(f"{'above' if up else 'below'} VWAP")
    if (last > ema20) == up:
        reasons.append(f"{'above' if up else 'below'} 20-bar average")
    if (pos >= 0.7 and up) or (pos <= 0.3 and not up):
        reasons.append("near the day's high" if up else "near the day's low")
    if (mom30 > 0.1 and up) or (mom30 < -0.1 and not up):
        reasons.append("30-minute momentum with the move")
    if rvol is not None and rvol >= 1.2 and day_pct != 0:
        reasons.append(f"volume {rvol:.1f}x normal")

    risk = max(0.3 * avg_range, last * 0.003)
    sign = 1 if up else -1
    stop = last - sign * risk
    target = last + sign * risk * REWARD_X
    qty = int(RISK_RS // risk) if risk > 0 else 0

    return {
        "symbol": sym, "side": side, "score": score, "setup": bool(score >= MIN_SCORE and side != "NONE"),
        "price": round(last, 2), "day_pct": round(day_pct, 2),
        "vs_vwap_pct": round((last / vwap - 1) * 100, 2) if vwap else None,
        "rvol": round(rvol, 2) if rvol is not None else None,
        "range_pos": round(pos * 100), "mom30_pct": round(mom30, 2),
        "stop": round(stop, 2), "target": round(target, 2), "risk_pts": round(risk, 2),
        "qty": qty, "reward_rs": round(qty * risk * REWARD_X), "risk_rs": round(qty * risk),
        "reasons": reasons, "session": str(session), "last_bar": df.index[-1].strftime("%H:%M"),
    }


def rank(rows: list[dict]) -> list[dict]:
    """Setups first, strongest score then biggest move; the rest follow by size of the day move."""
    return sorted(rows, key=lambda r: (not r["setup"], -r["score"], -abs(r["day_pct"])))


def _download(symbols: list[str]) -> dict[str, pd.DataFrame]:
    import yfinance as yf

    tickers = [f"{s}.NS" for s in symbols]
    raw = yf.download(tickers, period="5d", interval="5m", group_by="ticker", progress=False,
                      threads=True, auto_adjust=True)
    out: dict[str, pd.DataFrame] = {}
    for s, t in zip(symbols, tickers):
        try:
            d = raw[t].dropna(how="all") if t in raw.columns.get_level_values(0) else None
        except Exception:
            d = None
        if d is not None and not d.empty:
            out[s] = d
    return out


def _build() -> dict:
    from .config import get_nifty50_list

    symbols = list(get_nifty50_list())
    frames = _download(symbols)
    rows = []
    for s, df in frames.items():
        try:
            r = analyse_symbol(s, df)
        except Exception as e:  # one bad symbol must not hide the rest
            log.warning("screener skipped %s: %s", s, e)
            continue
        if r:
            rows.append(r)
    rows = rank(rows)
    session = rows[0]["session"] if rows else None
    return {"ok": bool(rows), "session": session, "as_of": max((r["last_bar"] for r in rows), default=None),
            "universe": len(symbols), "covered": len(rows), "min_score": MIN_SCORE,
            "risk_rs": RISK_RS, "reward_x": REWARD_X,
            "buy": [r for r in rows if r["setup"] and r["side"] == "BUY"],
            "sell": [r for r in rows if r["setup"] and r["side"] == "SELL"],
            "all": rows, "generated": time.time()}


def movers_report(force: bool = False) -> dict:
    """Cached for CACHE_SECONDS. A second caller during a refresh gets the previous result."""
    now = time.time()
    data = _cache["data"]
    if data is not None and not force and now - _cache["at"] < CACHE_SECONDS:
        return data
    if _refreshing.is_set() and data is not None:
        return data
    with _lock:
        _refreshing.set()
        try:
            data = _build()
            _cache.update(at=time.time(), data=data)
        except Exception as e:
            log.warning("intraday screener failed: %s", e)
            if _cache["data"] is None:
                return {"ok": False, "error": str(e)[:160], "buy": [], "sell": [], "all": []}
        finally:
            _refreshing.clear()
    return _cache["data"]
