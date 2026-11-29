"""Position sizing and Angel One instrument list."""
from __future__ import annotations

import json
import math
import threading

from .config import CFG, INSTRUMENTS_FILE, RiskConfig, today_ist
from .logs import log
from .signals import equity_drawdown_pct

# ---------------------------------------------------------------------------
# POSITION SIZING
# ---------------------------------------------------------------------------


def vix_multiplier(vix: float | None, rc: RiskConfig = CFG.risk) -> float:
    if vix is None:
        return 1.0
    for upto, mult in rc.vix_size_steps:
        if vix <= upto:
            return mult
    return rc.vix_size_steps[-1][1]


_DD_TLS = threading.local()


def drawdown_multiplier(drawdown_pct: float | None = None, rc: RiskConfig = CFG.risk) -> float:
    """Cut position size (default 0.5x) once portfolio equity drawdown reaches rc.drawdown_cut_pct (default 5%)."""
    if drawdown_pct is None:
        if getattr(_DD_TLS, "busy", False):
            return 1.0
        _DD_TLS.busy = True
        try:
            drawdown_pct = equity_drawdown_pct()
        except Exception as e:
            log.warning("Could not read drawdown for sizing multiplier: %s", e)
            drawdown_pct = 0.0
        finally:
            _DD_TLS.busy = False
    cut = float(getattr(rc, "drawdown_cut_pct", 5.0))
    if cut > 0 and float(drawdown_pct) >= cut:
        return float(getattr(rc, "drawdown_size_mult", 0.5))
    return 1.0


def position_size(price: float, capital: float, rc: RiskConfig = CFG.risk,
                  vix: float | None = None, atr_pct: float | None = None,
                  drawdown_pct: float | None = None) -> int:
    atr_mult = 1.0 if not atr_pct else max(0.4, min(1.0, rc.atr_ref_pct / atr_pct))
    dd_mult = drawdown_multiplier(drawdown_pct, rc)
    risk_amt = capital * rc.risk_per_trade_pct / 100 * vix_multiplier(vix, rc) * atr_mult * dd_mult
    per_share_risk = price * rc.stop_loss_pct / 100
    qty_risk = math.floor(risk_amt / per_share_risk)
    qty_cap = math.floor(capital * rc.max_position_pct / 100 * dd_mult / price)
    return max(0, min(qty_risk, qty_cap))


# ---------------------------------------------------------------------------
# INSTRUMENTS (Angel One public scrip master - no login needed)
# ---------------------------------------------------------------------------

SCRIP_MASTER_URL = "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"


_INST_CACHE: dict = {"path": None, "day": None, "data": None}


def load_instruments(force: bool = False) -> dict:
    """
    NSE equity tokens + tick sizes and the current NIFTY option lot size,
    cached once per day in memory and on disk. Returns {} if it cannot be downloaded.
    """
    today_s = today_ist().isoformat()
    if (not force and _INST_CACHE["data"] is not None
            and _INST_CACHE["day"] == today_s and _INST_CACHE["path"] == str(INSTRUMENTS_FILE)):
        return _INST_CACHE["data"]
    if INSTRUMENTS_FILE.exists() and not force:
        try:
            d = json.loads(INSTRUMENTS_FILE.read_text())
            if d.get("day") == today_s:
                _INST_CACHE.update(path=str(INSTRUMENTS_FILE), day=today_s, data=d)
                return d
        except Exception as e:
            log.warning("Instrument master cache unreadable (%s) - re-downloading", e)
    try:
        import requests
        log.info("Downloading instrument master (once per day)...")
        rows = requests.get(SCRIP_MASTER_URL, timeout=90).json()
    except Exception as e:
        log.warning("Instrument master unavailable (%s) - using config lot/tick sizes", e)
        fallback = json.loads(INSTRUMENTS_FILE.read_text()) if INSTRUMENTS_FILE.exists() else {}
        _INST_CACHE.update(path=str(INSTRUMENTS_FILE), day=today_s, data=fallback)
        return fallback
    eq, lots, nfo_opts = {}, [], []
    for r in rows:
        seg, sym = r.get("exch_seg"), str(r.get("symbol", ""))
        if seg == "NSE" and sym.endswith("-EQ"):
            eq[sym[:-3]] = {"token": r["token"], "tick": float(r.get("tick_size") or 5) / 100}
        elif seg == "NFO" and r.get("name") == "NIFTY" and r.get("instrumenttype") == "OPTIDX":
            try:
                lot_v = int(float(r["lotsize"]))
                lots.append(lot_v)
                nfo_opts.append({
                    "exch_seg": "NFO",
                    "name": "NIFTY",
                    "instrumenttype": "OPTIDX",
                    "symbol": sym,
                    "token": str(r.get("token") or ""),
                    "expiry": str(r.get("expiry") or ""),
                    "strike": r.get("strike"),
                    "lotsize": lot_v,
                })
            except Exception as e:
                log.debug("Invalid NIFTY lotsize entry in scrip master (%s): %s", r.get("lotsize"), e)
    d = {"day": today_s, "eq": eq, "nfo_nifty_opt": nfo_opts,
         "nifty_option_lot": max(set(lots), key=lots.count) if lots else None}
    INSTRUMENTS_FILE.write_text(json.dumps(d))
    _INST_CACHE.update(path=str(INSTRUMENTS_FILE), day=today_s, data=d)
    return d


def nifty_lot_size() -> int:
    lot = (load_instruments() or {}).get("nifty_option_lot")
    if lot and lot != CFG.options.lot_size:
        log.warning("NIFTY lot size is %d per exchange data (config says %d) - using %d",
                    lot, CFG.options.lot_size, lot)
    return int(lot or CFG.options.lot_size)
