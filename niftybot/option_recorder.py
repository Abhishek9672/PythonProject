"""Daily recorder of real NIFTY option 1-minute candles from Angel One (10-Dec).

Backtests so far had to *estimate* option prices from Nifty points (delta 0.5, fixed cost and decay). This job saves
the real ones: every trading day after the close it downloads 1-minute OHLCV for every NIFTY CE and PE strike the
day's price passed through (plus 2 strikes beyond each side), for the nearest expiry - and the next one on expiry day,
because the bot rolls to it after 14:00.

Angel only serves candles for contracts that are still listed, so this has to run every day; a run also fills in
up to 5 earlier missed days while those contracts are still alive. Output: data/option_candles/YYYY-MM-DD.csv
Run by hand:  python -m niftybot.option_recorder [--date 2026-12-10] [--force]
"""
from __future__ import annotations

import argparse
import math
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from . import config as _cfg
from .logs import log

OPT_CANDLE_DIR: Path = _cfg.DATA_DIR / "option_candles"
NIFTY_INDEX_TOKEN = "99926000"
STRIKE_STEP = 50
EXTRA_STRIKES = 2
REQUEST_GAP_S = 0.4          # Angel historical API allows ~3 requests/second
COLS = ["time", "expiry", "strike", "type", "symbol", "open", "high", "low", "close", "volume"]


def _parse_expiry(raw: str) -> Optional[date]:
    raw = str(raw or "").strip()
    for fmt in ("%d%b%Y", "%d-%b-%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(raw.title() if fmt == "%d%b%Y" else raw, fmt).date()
        except ValueError:
            continue
    return None


def _strike(r: Dict[str, Any]) -> float:
    try:
        k = float(r.get("strike") or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return k / 100.0 if k > 200000 else k


def pick_contracts(instruments: List[Dict[str, Any]], day: date, low: float, high: float,
                   extra: int = EXTRA_STRIKES) -> List[Dict[str, Any]]:
    """CE+PE contracts of the nearest expiry on/after `day` (and the next one on expiry day) for every strike from
    `extra` strikes below the day's low to `extra` strikes above its high."""
    k_lo = math.floor(low / STRIKE_STEP) * STRIKE_STEP - extra * STRIKE_STEP
    k_hi = math.ceil(high / STRIKE_STEP) * STRIKE_STEP + extra * STRIKE_STEP
    by_exp: Dict[date, List[Dict[str, Any]]] = {}
    for r in instruments:
        if str(r.get("instrumenttype", "OPTIDX")).upper() != "OPTIDX":
            continue
        sym = str(r.get("symbol") or r.get("tradingsymbol") or "").strip().upper()
        if not (sym.endswith("CE") or sym.endswith("PE")) or not r.get("token"):
            continue
        exp = _parse_expiry(r.get("expiry"))
        k = _strike(r)
        if exp is None or exp < day or not (k_lo <= k <= k_hi):
            continue
        by_exp.setdefault(exp, []).append({"symbol": sym, "token": str(r["token"]), "expiry": exp, "strike": int(round(k)),
                                           "type": sym[-2:]})
    exps = sorted(by_exp)[: (2 if by_exp and min(by_exp) == day else 1)]
    return [c for e in exps for c in sorted(by_exp[e], key=lambda c: (c["strike"], c["type"]))]


def _candles(api: Any, exchange: str, token: str, day: date) -> List[list]:
    r = api.getCandleData({"exchange": exchange, "symboltoken": token, "interval": "ONE_MINUTE",
                           "fromdate": f"{day:%Y-%m-%d} 09:15", "todate": f"{day:%Y-%m-%d} 15:30"})
    return list((r or {}).get("data") or []) if isinstance(r, dict) else []


def record_day(day: date, api: Any = None, instruments: Optional[List[Dict[str, Any]]] = None,
               force: bool = False, sleep_fn: Any = time.sleep) -> Dict[str, Any]:
    """Download and save one day's option candles. Returns a small summary dict."""
    OPT_CANDLE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OPT_CANDLE_DIR / f"{day.isoformat()}.csv"
    if out_path.exists() and out_path.stat().st_size > 200 and not force:
        return {"day": str(day), "ok": True, "skipped": "already recorded"}
    if api is None:
        from .history5m import AngelData

        api = AngelData().api
    if instruments is None:
        from .scalp_pipeline import _load_nfo_nifty_instruments

        instruments = _load_nfo_nifty_instruments()
    spot = _candles(api, "NSE", NIFTY_INDEX_TOKEN, day)
    if not spot:
        return {"day": str(day), "ok": False, "error": "no Nifty candles (holiday or not traded yet)"}
    lows = [float(c[3]) for c in spot]
    highs = [float(c[2]) for c in spot]
    contracts = pick_contracts(instruments or [], day, min(lows), max(highs))
    if not contracts:
        return {"day": str(day), "ok": False, "error": "no listed NIFTY option contracts for this day (expired?)"}
    rows: List[list] = []
    empty = 0
    for c in contracts:
        try:
            data = _candles(api, "NFO", c["token"], day)
        except Exception as exc:
            log.warning("Option candles %s failed: %s", c["symbol"], exc)
            data = []
        if not data:
            empty += 1
        for t, o, h, lo, cl, v in (x[:6] for x in data):
            rows.append([t, c["expiry"].isoformat(), c["strike"], c["type"], c["symbol"], o, h, lo, cl, v])
        sleep_fn(REQUEST_GAP_S)
    if not rows:
        return {"day": str(day), "ok": False, "error": f"Angel returned no option candles ({len(contracts)} contracts)"}
    df = pd.DataFrame(rows, columns=COLS)
    df.to_csv(out_path, index=False)
    log.info("Recorded %d option candles for %s (%d contracts, %d empty) -> %s",
             len(df), day, len(contracts), empty, out_path.name)
    return {"day": str(day), "ok": True, "rows": len(df), "contracts": len(contracts), "empty": empty}


def record_recent(today: Optional[date] = None, back_days: int = 5, api: Any = None, **kw: Any) -> List[Dict[str, Any]]:
    """Record today plus any of the last `back_days` weekdays that are missing (contracts permitting)."""
    from .config import today_ist

    today = today or today_ist()
    days = [today - timedelta(days=i) for i in range(back_days + 1)]
    days = [d for d in reversed(days) if d.weekday() < 5]
    out = []
    for d in days:
        try:
            out.append(record_day(d, api=api, **kw))
        except Exception as exc:
            log.warning("Option candle recording for %s failed: %s", d, exc)
            out.append({"day": str(d), "ok": False, "error": str(exc)[:160]})
    return out


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Save NIFTY option 1-minute candles from Angel One")
    ap.add_argument("--date", help="YYYY-MM-DD (default: today + missing recent days)")
    ap.add_argument("--force", action="store_true", help="re-download even if the file exists")
    a = ap.parse_args()
    if a.date:
        print(record_day(date.fromisoformat(a.date), force=a.force))
    else:
        for r in record_recent(force=a.force):
            print(r)


if __name__ == "__main__":
    _cli()
