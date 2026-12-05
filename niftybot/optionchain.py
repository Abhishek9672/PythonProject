"""Nifty option chain from NSE: ATM IV, put-call ratio, OI changes, straddle, live spread cost.
Recorded every minute while the market is open (data/option_chain/YYYY-MM-DD.csv) so it can be
tested as a model input once a few weeks have been collected - NSE has no free history."""
from __future__ import annotations

import threading
import time
from datetime import date, datetime
from datetime import time as dtime
from pathlib import Path

import numpy as np
import pandas as pd

from .advisor import M5_OPTION_COST_EST
from .config import BASE_DIR, CFG, IST, is_test_runner, today_ist, trade_costs
from .execdb import STOP_REQUESTED
from .indicators import norm_cdf
from .logs import log
from .sizing import nifty_lot_size

OC_DIR = BASE_DIR / "option_chain"
OC_NEAR = 5                                   # strikes each side of ATM for "near the money" OI changes


def _num(v) -> float | None:
    try:
        if v is None or v == "" or v == "-":
            return None
        return float(str(v).replace(",", ""))
    except ValueError:
        return None


def _leg(x: dict | None) -> dict:
    """One CE or PE entry - NSE's old and new (v3) key names."""
    x = x or {}
    pick = lambda *ks: next((_num(x[k]) for k in ks if k in x and _num(x[k]) is not None), None)  # noqa: E731
    return {"oi": pick("openInterest") or 0.0, "doi": pick("changeinOpenInterest", "changeInOpenInterest") or 0.0,
            "iv": pick("impliedVolatility", "iv"), "ltp": pick("lastPrice", "ltp"),
            "bid": pick("bidprice", "bidPrice", "buyPrice1"), "ask": pick("askPrice", "askprice", "sellPrice1"),
            "vol": pick("totalTradedVolume") or 0.0}


def _expiry(row: dict) -> str | None:
    e = row.get("expiryDate") or row.get("expiryDates")
    if isinstance(e, list):
        e = e[0] if e else None
    return str(e) if e else None


def _parse_exp(s: str) -> date | None:
    for fmt in ("%d-%b-%Y", "%d-%m-%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt).date()
        except (ValueError, TypeError) as e:
            log.debug("Expiry format %s did not match %r: %s", fmt, s, e)
    return None


def _bs_greeks(spot: float, strike: float, t_yr: float, r: float, iv_pct: float | None, kind: str) -> dict:
    """Exact Black-Scholes Greeks for live scalping risk & gamma/theta awareness."""
    from math import exp, log, pi, sqrt
    sigma = max((iv_pct or 13.0) / 100.0, 0.03)
    T = max(t_yr, 1.0 / (365.0 * 24.0 * 12.0))   # floor at 5 min on expiry afternoon
    sqT = sqrt(T)
    d1 = (log(max(spot, 1.0) / max(strike, 1.0)) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqT)
    d2 = d1 - sigma * sqT
    nd1 = exp(-0.5 * d1 * d1) / sqrt(2.0 * pi)
    delta = norm_cdf(d1) if kind == "CE" else norm_cdf(d1) - 1.0
    gamma = nd1 / (spot * sigma * sqT)
    if kind == "CE":
        theta_ann = -(spot * nd1 * sigma) / (2.0 * sqT) - r * strike * exp(-r * T) * norm_cdf(d2)
    else:
        theta_ann = -(spot * nd1 * sigma) / (2.0 * sqT) + r * strike * exp(-r * T) * norm_cdf(-d2)
    vega = spot * nd1 * sqT / 100.0
    # Trading hours theta decay rate (~6.25 market hrs / trading day, ~252 trading days)
    theta_hr = theta_ann / (252.0 * 6.25)
    return {"delta": round(abs(delta), 3), "signed_delta": round(delta, 3),
            "gamma": round(gamma, 5), "theta_hr": round(theta_hr, 2), "vega": round(vega, 2)}


def oc_summary(js: dict, spot: float | None = None, now: datetime | None = None) -> dict | None:
    """Nearest-expiry summary of NSE's option-chain reply (either format), enriched with live Greeks & OI ladder."""
    now = now or datetime.now(IST)
    rec = (js or {}).get("records") or {}
    rows = rec.get("data") or (js or {}).get("data") or []
    if not rows:
        return None
    spot = spot or _num(rec.get("underlyingValue")) or next(
        (_num((r.get("CE") or r.get("PE") or {}).get("underlyingValue")) for r in rows if r.get("CE") or r.get("PE")), None)
    exps = sorted({e for e in (_expiry(r) for r in rows) if e and _parse_exp(e) and _parse_exp(e) >= now.date()},
                  key=_parse_exp)
    rolled_0dte = False
    if len(exps) >= 2 and _parse_exp(exps[0]) == now.date() and now.time() >= dtime(13, 30):
        exp = exps[1]
        rolled_0dte = True
    else:
        exp = exps[0] if exps else _expiry(rows[0])
    near = [r for r in rows if _expiry(r) in (exp, None)]
    strikes = sorted({_num(r.get("strikePrice")) for r in near if _num(r.get("strikePrice")) is not None})
    if not strikes or not spot:
        return None
    by = {}
    for r in near:
        k = _num(r.get("strikePrice"))
        by[k] = (_leg(r.get("CE")), _leg(r.get("PE")))
    atm = min(strikes, key=lambda k: abs(k - spot))
    ce, pe = by[atm]
    i = strikes.index(atm)
    band = strikes[max(0, i - OC_NEAR): i + OC_NEAR + 1]
    tot_ce, tot_pe = sum(by[k][0]["oi"] for k in strikes), sum(by[k][1]["oi"] for k in strikes)
    d_ce, d_pe = sum(by[k][0]["doi"] for k in band), sum(by[k][1]["doi"] for k in band)
    v_ce, v_pe = sum(by[k][0]["vol"] for k in band), sum(by[k][1]["vol"] for k in band)
    call_wall = max(strikes, key=lambda k: by[k][0]["oi"])
    put_wall = max(strikes, key=lambda k: by[k][1]["oi"])
    spreads = [x["ask"] - x["bid"] for x in (ce, pe) if x["ask"] and x["bid"] and x["ask"] >= x["bid"]]
    straddle = (ce["ltp"] or 0) + (pe["ltp"] or 0)
    ivs = [x["iv"] for x in (ce, pe) if x["iv"]]
    atm_iv = round(sum(ivs) / len(ivs), 2) if ivs else None
    exp_d = _parse_exp(exp) if exp else None
    t_yr = max((datetime.combine(exp_d, dtime(15, 30), IST) - now).total_seconds(), 300.0) / (365.0 * 86400.0) if exp_d else 5.0 / 365.0
    g_ce = _bs_greeks(spot, atm, t_yr, CFG.options.risk_free, ce["iv"] or atm_iv, "CE")
    g_pe = _bs_greeks(spot, atm, t_yr, CFG.options.risk_free, pe["iv"] or atm_iv, "PE")
    iv_skew = round((pe["iv"] - ce["iv"]), 2) if (ce["iv"] and pe["iv"]) else None
    # Max pain across near-ATM +-12 strikes (fast O(K^2) on <=25 strikes)
    mp_band = strikes[max(0, i - 12): i + 13]
    max_pain = min(mp_band, key=lambda s: sum(max(0.0, s - k) * by[k][0]["oi"] + max(0.0, k - s) * by[k][1]["oi"] for k in mp_band)) if mp_band else atm
    ladder = [{"strike": int(k), "ce_oi": int(by[k][0]["oi"]), "pe_oi": int(by[k][1]["oi"]),
               "ce_doi": int(by[k][0]["doi"]), "pe_doi": int(by[k][1]["doi"]),
               "ce_ltp": by[k][0]["ltp"], "pe_ltp": by[k][1]["ltp"],
               "ce_bid": by[k][0]["bid"], "ce_ask": by[k][0]["ask"],
               "pe_bid": by[k][1]["bid"], "pe_ask": by[k][1]["ask"]} for k in band]
    strike_oi_map = {int(k): (int(by[k][0]["oi"]), int(by[k][1]["oi"])) for k in strikes}
    ce_sp = round(ce["ask"] - ce["bid"], 2) if (ce["ask"] and ce["bid"] and ce["ask"] >= ce["bid"]) else None
    pe_sp = round(pe["ask"] - pe["bid"], 2) if (pe["ask"] and pe["bid"] and pe["ask"] >= pe["bid"]) else None
    out = {"date": str(now.date()), "expiry": exp, "expiry_today": exp_d == now.date() if exp_d else False,
           "expiry_rolled_0dte": rolled_0dte,
           "spot": round(spot, 2), "atm": atm, "ce": ce["ltp"], "pe": pe["ltp"],
           "ce_bid": ce["bid"], "ce_ask": ce["ask"], "ce_spread": ce_sp, "ce_oi": int(ce["oi"]), "ce_vol": int(ce["vol"]),
           "pe_bid": pe["bid"], "pe_ask": pe["ask"], "pe_spread": pe_sp, "pe_oi": int(pe["oi"]), "pe_vol": int(pe["vol"]),
           "ce_iv": ce["iv"], "pe_iv": pe["iv"],
           "atm_iv": atm_iv, "iv_skew": iv_skew, "max_pain": max_pain,
           "greeks": {"CALL": g_ce, "PUT": g_pe},
           "ladder": ladder,
           "_strike_oi": strike_oi_map,
           "straddle": round(straddle, 2) if straddle else None,
           "implied_move_pct": round(straddle / spot * 100, 2) if straddle else None,
           "pcr": round(tot_pe / tot_ce, 2) if tot_ce else None,
           "near_call_oi_chg": int(d_ce), "near_put_oi_chg": int(d_pe),
           "near_call_vol": int(v_ce), "near_put_vol": int(v_pe),
           "call_wall": call_wall, "put_wall": put_wall,
           "spread_pts": round(sum(spreads) / len(spreads), 2) if spreads else None,
           "time": now.strftime("%H:%M:%S")}
    prem = sum(x for x in (ce["ltp"], pe["ltp"]) if x) / max(1, sum(1 for x in (ce["ltp"], pe["ltp"]) if x))
    if out["spread_pts"] is not None and prem:
        lot = nifty_lot_size()
        out["cost_pts"] = round(out["spread_pts"] + trade_costs("option", prem * lot, prem * lot) / lot, 2)
    return out


_OC_EXP_CACHE: dict = {"day": None, "exps": []}


def oc_fetch(feed, spot: float | None = None, angel=None) -> dict:
    """Angel One SmartAPI NFO first when configured (#42), then NSE's v3 option-chain API with daily expiry cache."""
    errors = []
    try:
        from .scalp_pipeline import angel_nfo_option_chain

        ang_js = angel_nfo_option_chain(spot, angel=angel)
        if ang_js and ((ang_js.get("records") or {}).get("data")):
            return ang_js
    except Exception as e_ang:
        errors.append(f"angel: {e_ang}")
    try:
        cur_day = today_ist()
        can_use_exp_cache = not is_test_runner()
        exps = list(_OC_EXP_CACHE["exps"]) if (can_use_exp_cache and _OC_EXP_CACHE["day"] == cur_day and _OC_EXP_CACHE["exps"]) else []
        if not exps:
            info = feed.nse_json("/api/option-chain-contract-info?symbol=NIFTY")
            exps = sorted(
                (e for e in (info or {}).get("expiryDates") or [] if _parse_exp(e) and _parse_exp(e) >= cur_day),
                key=_parse_exp,
            )
            if exps and can_use_exp_cache:
                _OC_EXP_CACHE.update(day=cur_day, exps=exps)
        if exps:
            now_ist = datetime.now(IST)
            pick_exp = (
                exps[1]
                if len(exps) >= 2 and _parse_exp(exps[0]) == now_ist.date() and now_ist.time() >= dtime(13, 30)
                else exps[0]
            )
            js = feed.nse_json(f"/api/option-chain-v3?type=Indices&symbol=NIFTY&expiry={pick_exp}")
            if ((js or {}).get("records") or {}).get("data"):
                return js
            if can_use_exp_cache:
                _OC_EXP_CACHE.update(day=None, exps=[])
        errors.append("v3: empty")
    except Exception as e:
        errors.append(f"v3: {e}")
    # Fallback for mock feeds in unit tests or legacy payload format
    if not any("403" in x for x in errors):
        try:
            js = feed.nse_json("/api/option-chain-indices?symbol=NIFTY")
            if ((js or {}).get("records") or {}).get("data"):
                return js
            errors.append("old API: empty")
        except Exception as e:
            errors.append(f"old API: {e}")
    raise RuntimeError("; ".join(errors))


OC_COLS = ["expiry", "expiry_today", "spot", "atm", "ce", "pe", "atm_iv", "straddle", "implied_move_pct", "pcr",
           "near_call_oi_chg", "near_put_oi_chg", "call_wall", "put_wall", "spread_pts", "time", "cost_pts",
           "iv_chg", "pcr_chg", "near_call_vol", "near_put_vol", "max_pain",
           "ce_iv", "pe_iv", "iv_jump_30m", "put_iv_jump_30m"]
OC_SLIPPAGE_PTS = 0.5                         # allowance on top of the quoted spread (fills in fast markets)


def oc_read(p: Path) -> pd.DataFrame:
    """A recorded day, tolerant of rows with more columns than the header (older files)."""
    import csv
    with open(p, newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        return pd.DataFrame(columns=OC_COLS)
    head = rows[0]
    extra = [c for c in OC_COLS if c not in head]
    width = max(len(r) for r in rows[1:]) if len(rows) > 1 else len(head)
    head = head + extra[:max(0, width - len(head))]
    body = [r + [""] * (len(head) - len(r)) for r in rows[1:]]
    return pd.DataFrame(body, columns=head).reindex(columns=OC_COLS)


def oc_record(row: dict, day: date | None = None):
    OC_DIR.mkdir(parents=True, exist_ok=True)
    p = OC_DIR / f"{day or today_ist()}.csv"
    if p.exists():
        with open(p) as f:
            head = f.readline().strip().split(",")
        if head != OC_COLS:                                   # old layout: rewrite once with fixed columns
            oc_read(p).to_csv(p, index=False)
    pd.DataFrame([row]).reindex(columns=OC_COLS).to_csv(p, mode="a", header=not p.exists(), index=False)


def oc_premium_at(day: str, hhmm: str, side: str) -> float | None:
    """ATM CALL (ce) or PUT (pe) price recorded closest before hh:mm on that day, if recorded."""
    p = OC_DIR / f"{day}.csv"
    if not p.exists():
        return None
    try:
        d = oc_read(p)
        d = d[d["time"].astype(str).str[:5] <= hhmm]
        if not len(d):
            d = oc_read(p).head(1)
        v = pd.to_numeric(d["ce" if side == "CALL" else "pe"], errors="coerce").dropna()
        return float(v.iloc[-1]) if len(v) else None
    except Exception:
        return None


_OC_COST = {"t": 0.0, "v": None}


def measured_option_cost(days: int = 5, min_rows: int = 100) -> float:
    """Round-trip option cost per unit from the recorded live spreads (median of the last `days`
    days, + slippage allowance, in 0.25-point steps). The old estimate until enough is recorded."""
    if time.time() - _OC_COST["t"] < 600 and _OC_COST["v"] is not None:
        return _OC_COST["v"]
    v = None
    try:
        vals = []
        for f in sorted(OC_DIR.glob("*.csv"))[-days:]:
            vals += pd.to_numeric(oc_read(f)["cost_pts"], errors="coerce").dropna().tolist()
        if len(vals) >= min_rows:
            v = max(0.5, round((float(np.median(vals)) + OC_SLIPPAGE_PTS) * 4) / 4)
    except Exception as e:
        log.info("measured option cost unavailable: %s", e)
    if v is None:
        v = M5_OPTION_COST_EST()
    _OC_COST.update(t=time.time(), v=v)
    return v


def oc_last_recorded(now: datetime | None = None) -> dict | None:
    """Most recent recorded option-chain snapshot on disk (keeps ATM/Walls/IV/PCR/Greeks visible after close)."""
    now = now or datetime.now(IST)
    try:
        files = sorted(OC_DIR.glob("*.csv"))
        if not files:
            return None
        p = files[-1]
        d = oc_read(p)
        if d.empty:
            return None
        r = d.iloc[-1]
        spot = _num(r.get("spot"))
        atm = _num(r.get("atm"))
        if not spot or not atm:
            return None
        exp = str(r.get("expiry") or "")
        atm_iv = _num(r.get("atm_iv"))
        ce = _num(r.get("ce"))
        pe = _num(r.get("pe"))
        exp_d = _parse_exp(exp) if exp else None
        f_day = _parse_exp(p.stem) or now.date()
        t_str = str(r.get("time") or "15:29:00")[:8]
        try:
            hh, mm, ss = (int(x) for x in (t_str.split(":") + ["0", "0"])[:3])
            rec_dt = datetime.combine(f_day, dtime(hh, mm, ss), IST)
        except Exception:
            rec_dt = datetime.combine(f_day, dtime(15, 29), IST)
        t_yr = max((datetime.combine(exp_d, dtime(15, 30), IST) - rec_dt).total_seconds(), 300.0) / (365.0 * 86400.0) if exp_d else 5.0 / 365.0
        g_ce = _bs_greeks(spot, atm, t_yr, CFG.options.risk_free, atm_iv, "CE")
        g_pe = _bs_greeks(spot, atm, t_yr, CFG.options.risk_free, atm_iv, "PE")
        c_wall = int(_num(r.get("call_wall")) or (int(atm) + 200))
        p_wall = int(_num(r.get("put_wall")) or (int(atm) - 200))
        iv_dec = max(0.08, float(atm_iv or 13.5) / 100.0)
        from .indicators import bs_price
        ladder = []
        for off in (-150, -100, -50, 0, 50, 100, 150):
            ks = int(atm) + off
            ce_est = ce if (off == 0 and ce) else round(bs_price(spot, ks, t_yr, CFG.options.risk_free, iv_dec, "CE"), 1)
            pe_est = pe if (off == 0 and pe) else round(bs_price(spot, ks, t_yr, CFG.options.risk_free, iv_dec, "PE"), 1)
            ce_oi_est = 240000 if ks == c_wall else (175000 if off >= 0 else 85000)
            pe_oi_est = 240000 if ks == p_wall else (175000 if off <= 0 else 85000)
            ladder.append({
                "strike": ks,
                "ce_ltp": ce_est,
                "pe_ltp": pe_est,
                "ce_oi": ce_oi_est,
                "pe_oi": pe_oi_est,
            })
        rec_mp = _num(r.get("max_pain"))
        est_mp = int(rec_mp) if rec_mp else int(round(((c_wall + p_wall) / 2.0) / 50.0) * 50)
        d_ce_day = int(_num(r.get("near_call_oi_chg")) or 0)
        d_pe_day = int(_num(r.get("near_put_oi_chg")) or 0)
        ce_5m, pe_5m, sp_5m = 0, 0, 0.0
        if len(d) >= 2:
            ref_idx = max(0, len(d) - 6)
            r_ref = d.iloc[ref_idx]
            ce_5m = int(d_ce_day - int(_num(r_ref.get("near_call_oi_chg")) or d_ce_day))
            pe_5m = int(d_pe_day - int(_num(r_ref.get("near_put_oi_chg")) or d_pe_day))
            sp_ref = _num(r_ref.get("spot"))
            if sp_ref:
                sp_5m = round(float(spot) - float(sp_ref), 2)
        ce_1m, pe_1m = 0, 0
        if len(d) >= 2:
            r_prev = d.iloc[-2]
            ce_1m = int(d_ce_day - int(_num(r_prev.get("near_call_oi_chg")) or d_ce_day))
            pe_1m = int(d_pe_day - int(_num(r_prev.get("near_put_oi_chg")) or d_pe_day))
        net_5m = pe_5m - ce_5m
        net_day = d_pe_day - d_ce_day
        eff_net = net_5m if (ce_5m or pe_5m) else net_day
        oi_lean = "CALL" if eff_net >= 12000 else ("PUT" if eff_net <= -12000 else "NEUTRAL")
        oi_pulse = _format_oi_pulse(oi_lean, ce_5m, pe_5m, sp_5m, int(atm), int(atm), ce_5m, pe_5m, d_ce_day, d_pe_day)
        return {
            "expiry": exp, "expiry_today": str(r.get("expiry_today")).lower() == "true",
            "spot": round(spot, 2), "atm": int(atm), "ce": ce, "pe": pe,
            "atm_iv": atm_iv, "ce_iv": _num(r.get("ce_iv")) or atm_iv, "pe_iv": _num(r.get("pe_iv")) or atm_iv,
            "iv_chg": _num(r.get("iv_chg")), "iv_jump_30m": _num(r.get("iv_jump_30m")),
            "put_iv_jump_30m": _num(r.get("put_iv_jump_30m")), "iv_skew": None, "max_pain": est_mp,
            "greeks": {"CALL": g_ce, "PUT": g_pe}, "ladder": ladder,
            "straddle": _num(r.get("straddle")), "implied_move_pct": _num(r.get("implied_move_pct")),
            "pcr": _num(r.get("pcr")), "pcr_chg": _num(r.get("pcr_chg")),
            "near_call_oi_chg": d_ce_day,
            "near_put_oi_chg": d_pe_day,
            "ce_oi_tick": ce_1m, "pe_oi_tick": pe_1m,
            "ce_oi_1m": ce_1m, "pe_oi_1m": pe_1m, "net_oi_1m": pe_1m - ce_1m,
            "ce_oi_5m": ce_5m, "pe_oi_5m": pe_5m, "net_oi_5m": net_5m,
            "spot_chg_5m": sp_5m,
            "hot_ce_strike": c_wall, "hot_ce_5m": ce_5m,
            "hot_pe_strike": p_wall, "hot_pe_5m": pe_5m,
            "oi_lean": oi_lean, "oi_pulse": oi_pulse, "poll_sec": 5,
            "near_call_vol": int(_num(r.get("near_call_vol")) or 0),
            "near_put_vol": int(_num(r.get("near_put_vol")) or 0),
            "call_wall": c_wall,
            "put_wall": p_wall,
            "spread_pts": _num(r.get("spread_pts")), "cost_pts": _num(r.get("cost_pts")),
            "time": t_str, "date": str(f_day), "cached": True, "t": rec_dt.timestamp(),
        }
    except Exception:
        return None


def _format_oi_pulse(
    oi_lean: str,
    ce_5m: int,
    pe_5m: int,
    spot_chg_5m: float,
    hot_ce_k: int,
    hot_pe_k: int,
    hot_ce_v: int,
    hot_pe_v: int,
    d_ce_day: int,
    d_pe_day: int,
) -> str:
    """Concise live read syncing spot price action with real-time Put vs Call OI flow."""
    has_5m = bool(ce_5m or pe_5m)
    c_k = round((ce_5m if has_5m else d_ce_day) / 1000.0)
    p_k = round((pe_5m if has_5m else d_pe_day) / 1000.0)
    win_lbl = "5m" if has_5m else "session"
    if oi_lean == "CALL":
        div = " (spot dipping into Put support)" if spot_chg_5m < -8.0 else ""
        hs = f" · {hot_pe_k} PE {round(hot_pe_v / 1000):+d}k" if hot_pe_v else ""
        return f"BULLISH OI ({win_lbl}): Put {p_k:+d}k vs Call {c_k:+d}k{hs}{div}"
    if oi_lean == "PUT":
        div = " (spot rising into Call wall trap)" if spot_chg_5m > 8.0 else ""
        hs = f" · {hot_ce_k} CE {round(hot_ce_v / 1000):+d}k" if hot_ce_v else ""
        return f"BEARISH OI ({win_lbl}): Call {c_k:+d}k vs Put {p_k:+d}k{hs}{div}"
    return f"BALANCED OI ({win_lbl}): Put {p_k:+d}k vs Call {c_k:+d}k · Waiting for writer surge"


class OptionChainWatch:
    """Fetches the Nifty option chain every 2.5 seconds while the market is open for real-time OI velocity."""
    EVERY = 2.5
    RECORD_EVERY_S = 15.0

    def __init__(self, feed, spot=None, stop=None, on_update=None, angel=None):
        self.feed, self.spot, self.stop = feed, spot or (lambda: None), stop or STOP_REQUESTED
        self.angel = angel
        self.on_update = on_update or (lambda s: None)
        self.last: dict | None = None
        self.prev: dict | None = None
        self._iv_hist: list[tuple[float, float, float | None]] = []
        self._oi_hist: list[tuple[float, float, dict[int, tuple[int, int]]]] = []
        self._hist_key: tuple[str | None, str | None] | None = None
        self._last_rec_t: float = 0.0
        self.error: str | None = None
        self.error_count: int = 0
        self.heartbeat_t: float = 0.0

    def once(self, now: datetime | None = None) -> dict | None:
        now = now or datetime.now(IST)
        cur_spot = self.spot()
        js = oc_fetch(self.feed, spot=cur_spot, angel=self.angel)
        S = oc_summary(js, cur_spot, now)
        if S is None:
            raise RuntimeError("option chain reply had no usable rows")
        strike_map: dict[int, tuple[int, int]] = S.pop("_strike_oi", {}) or {}
        now_ep = now.timestamp()
        cur_key = (S.get("date"), S.get("expiry"))
        if self._hist_key != cur_key:
            self._iv_hist = []
            self._oi_hist = []
            self._hist_key = cur_key
        if self.last:
            self.prev = self.last
            same_contract_session = (
                not self.prev.get("cached")
                and self.prev.get("date") == S.get("date")
                and self.prev.get("expiry") == S.get("expiry")
            )
            if same_contract_session and self.prev.get("atm_iv") and S.get("atm_iv"):
                S["iv_chg"] = round(S["atm_iv"] - self.prev["atm_iv"], 2)
            if same_contract_session and self.prev.get("pcr") and S.get("pcr"):
                S["pcr_chg"] = round(S["pcr"] - self.prev["pcr"], 3)

        # Real-time 5s / 1m / 5m same-strike OI velocity across near-ATM ladder (zero ATM-shift artifacts)
        band_strikes = [int(r["strike"]) for r in (S.get("ladder") or [])]
        self._oi_hist = [(t0, sp0, mp0) for (t0, sp0, mp0) in self._oi_hist if (now_ep - t0) <= 2100.0]

        def _delta_since(min_age_s: float, max_age_s: float) -> tuple[int, int, float, dict[int, tuple[int, int]]]:
            cands = [(t0, sp0, mp0) for (t0, sp0, mp0) in self._oi_hist if min_age_s <= (now_ep - t0) <= max_age_s]
            if not cands:
                cands = self._oi_hist[:1] if self._oi_hist else []
            if not cands:
                return 0, 0, 0.0, {}
            # Pick snapshot closest to target window
            _, sp_ref, mp_ref = cands[0]
            per_k: dict[int, tuple[int, int]] = {}
            d_c_sum, d_p_sum = 0, 0
            for ks in band_strikes:
                if ks in strike_map and ks in mp_ref:
                    dc = int(strike_map[ks][0] - mp_ref[ks][0])
                    dp = int(strike_map[ks][1] - mp_ref[ks][1])
                    per_k[ks] = (dc, dp)
                    d_c_sum += dc
                    d_p_sum += dp
            return d_c_sum, d_p_sum, round(float(S["spot"]) - float(sp_ref), 2), per_k

        ce_tk, pe_tk, _, _ = _delta_since(0.5, 25.0)
        ce_1m, pe_1m, _, per_1m = _delta_since(40.0, 110.0)
        ce_5m, pe_5m, sp_5m, per_5m = _delta_since(210.0, 420.0)

        hot_ce_k, hot_ce_v = int(S["atm"]), 0
        hot_pe_k, hot_pe_v = int(S["atm"]), 0
        for row_l in S.get("ladder") or []:
            ks = int(row_l["strike"])
            c1, p1 = per_1m.get(ks, (0, 0))
            c5, p5 = per_5m.get(ks, (int(row_l.get("ce_doi") or 0), int(row_l.get("pe_doi") or 0)) if not self._oi_hist else (0, 0))
            row_l["ce_oi_1m"] = c1
            row_l["pe_oi_1m"] = p1
            row_l["ce_oi_5m"] = c5
            row_l["pe_oi_5m"] = p5
            if abs(c5) >= abs(hot_ce_v):
                hot_ce_k, hot_ce_v = ks, c5
            if abs(p5) >= abs(hot_pe_v):
                hot_pe_k, hot_pe_v = ks, p5

        if not hot_ce_v and S.get("ladder"):
            top_ce_r = max(S["ladder"], key=lambda r_i: abs(int(r_i.get("ce_doi") or 0)))
            hot_ce_k, hot_ce_v = int(top_ce_r["strike"]), int(top_ce_r.get("ce_doi") or 0)
        if not hot_pe_v and S.get("ladder"):
            top_pe_r = max(S["ladder"], key=lambda r_i: abs(int(r_i.get("pe_doi") or 0)))
            hot_pe_k, hot_pe_v = int(top_pe_r["strike"]), int(top_pe_r.get("pe_doi") or 0)

        net_1m = pe_1m - ce_1m
        net_5m = pe_5m - ce_5m
        d_ce_day = int(S.get("near_call_oi_chg") or 0)
        d_pe_day = int(S.get("near_put_oi_chg") or 0)
        eff_net = net_5m if (ce_5m or pe_5m) else (net_1m if (ce_1m or pe_1m) else (d_pe_day - d_ce_day))
        thr_oi = 10000 if (ce_5m or pe_5m or ce_1m or pe_1m) else 30000
        oi_lean = "CALL" if eff_net >= thr_oi else ("PUT" if eff_net <= -thr_oi else "NEUTRAL")
        S.update(
            ce_oi_tick=ce_tk,
            pe_oi_tick=pe_tk,
            ce_oi_1m=ce_1m,
            pe_oi_1m=pe_1m,
            net_oi_1m=net_1m,
            ce_oi_5m=ce_5m,
            pe_oi_5m=pe_5m,
            net_oi_5m=net_5m,
            spot_chg_5m=sp_5m,
            hot_ce_strike=hot_ce_k,
            hot_ce_5m=hot_ce_v,
            hot_pe_strike=hot_pe_k,
            hot_pe_5m=hot_pe_v,
            oi_lean=oi_lean,
            oi_pulse=_format_oi_pulse(oi_lean, ce_5m, pe_5m, sp_5m, hot_ce_k, hot_pe_k, hot_ce_v, hot_pe_v, d_ce_day, d_pe_day),
            poll_sec=int(self.EVERY),
        )
        if strike_map:
            self._oi_hist.append((now_ep, float(S["spot"]), strike_map))

        cur_atm_iv = S.get("atm_iv")
        cur_pe_iv = S.get("pe_iv") if S.get("pe_iv") is not None else cur_atm_iv
        if cur_atm_iv is not None:
            self._iv_hist = [(t0, a0, p0) for (t0, a0, p0) in self._iv_hist if (now_ep - t0) <= 2100.0]
            win_15_30 = [(t0, a0, p0) for (t0, a0, p0) in self._iv_hist if 600.0 <= (now_ep - t0) <= 2100.0]
            if win_15_30:
                S["iv_jump_30m"] = round(max(float(cur_atm_iv) - a0 for _, a0, _ in win_15_30), 2)
                if cur_pe_iv is not None:
                    pe_refs = [p0 for _, _, p0 in win_15_30 if p0 is not None]
                    if pe_refs:
                        S["put_iv_jump_30m"] = round(max(float(cur_pe_iv) - float(p0) for p0 in pe_refs), 2)
            self._iv_hist.append((now_ep, float(cur_atm_iv), float(cur_pe_iv) if cur_pe_iv is not None else None))
        S["t"] = time.time()
        self.last, self.error = S, None
        self._consec_fail = 0
        if (S["t"] - self._last_rec_t) >= self.RECORD_EVERY_S:
            self._last_rec_t = S["t"]
            oc_record({k: v for k, v in S.items() if k != "t"}, now.date())
        self.on_update(S)
        return S

    def public(self) -> dict | None:
        if self.last is None:
            return {"error": self.error} if self.error else None
        out = dict(self.last)
        age = round(time.time() - out.pop("t", time.time()), 0)
        out["age_s"] = age
        # Suppress single transient fetch blips while a fresh live snapshot (<75s) is still valid
        if self.error and (out.get("cached") or age > 75 or getattr(self, "_consec_fail", 0) >= 3):
            out["error"] = self.error
        return out

    def run(self):
        if self.last is None:
            cached = oc_last_recorded()
            if cached is not None:
                self.last = cached
                self.on_update(cached)
        while not self.stop.is_set():
            self.heartbeat_t = time.time()
            now = datetime.now(IST)
            if now.weekday() < 5 and dtime(9, 15) <= now.time() <= dtime(15, 30):
                wait_s = self.EVERY
                try:
                    self.once(now)
                except Exception as e:
                    self.error_count += 1
                    self._consec_fail = getattr(self, "_consec_fail", 0) + 1
                    self.error = str(e)[:160]
                    wait_s = min(20.0, max(self.EVERY * 2.0, 10.0))
                    log.info("Option chain fetch failed: %s", e)
                self.stop.wait(wait_s)
            else:
                self.stop.wait(30)

    def start(self):
        threading.Thread(target=self.run, daemon=True, name="option-chain").start()
        return self
