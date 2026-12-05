"""Live money flow, every few seconds, from NSE's public pages (no broker login):

  stocks   all 50 Nifty stocks: rupees traded since the last look, counted as BUYING when the price
           ticked up and SELLING when it ticked down (unchanged = same as the last move);
           breadth (advancing vs declining) and which stocks are moving Nifty most (points).
  futures  Nifty futures order book: quantity waiting to buy vs sell (all levels and best level),
           microprice lean, trades at the ask (buyers) vs at the bid (sellers), open interest
           build-up (price up + OI up = long build-up, ...), futures - spot gap.

Everything is recorded (data/flow/YYYY-MM-DD.csv). NSE has no free history of this, so it can
only be TESTED once a few weeks are recorded (`flow-test`); until then it is shown, not used."""
from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from datetime import date, datetime
from datetime import time as dtime

import numpy as np
import pandas as pd

from .config import BASE_DIR, IST, get_nifty50_list, today_ist
from .execdb import STOP_REQUESTED
from .logs import log
from .optionchain import measured_option_cost
from .scalp import S1_SYMS, _daycode, _merge_prefer, _shift, s1_clean, s1_features, s1_history
from .scalp_pipeline import angel_nfo_futures_quote, compute_sector_breadth
from .volume import vol_verdict, vt_walk

FLOW_DIR = BASE_DIR / "flow"
FLOW_EVERY = 3.0                        # seconds between NSE looks (stocks and futures each)
FLOW_WINDOWS = {"1m": 60, "5m": 300, "30m": 1800}
FLOW_TEST_DAYS = 15                     # recorded days needed before the flow can be tested
FLOW_COLS = ["time", "spot", "fut", "basis", "obi", "top_imb", "micro_dev", "fut_buy_1m", "fut_buy_5m",
             "oi", "oi_chg_5m", "oi_chg_30m", "buildup_30m", "stk_buy_cr_1m", "stk_sell_cr_1m", "stk_buy_cr_5m",
             "stk_sell_cr_5m", "stk_buy_cr_30m", "stk_sell_cr_30m", "adv", "dec", "lean",
             "opt_call_share_5m", "opt_call_share_30m", "oi_put_minus_call_30m", "pcr", "stk_src"]
# NSE retired /api/equity-stockIndices (404 -> nseindia.in) and /api/quote-derivative in 2026; the
# NextApi market-watch page lists an index's stocks. Yahoo 1-minute candles are the backup.
FLOW_STOCK_PATHS = ("/api/NextApi/apiClient/marketWatchApi?functionName=getIndicesData&symbol=50",
                    "/api/NextApi/apiClient/marketWatchApi?functionName=getIndicesData&symbol=NIFTY%2050",
                    "/api/equity-stockIndices?index=NIFTY%2050")
_K = {"sym": ("symbol", "Symbol", "sym", "tradingSymbol", "indexSymbol"),
      "ltp": ("lastPrice", "ltp", "LTP", "lastTradedPrice", "lastprice", "last", "close"),
      "vol": ("totalTradedVolume", "totalTradedQuantity", "tradedVolume", "volume", "totTrdVol", "quantityTraded"),
      "pchg": ("pChange", "perChange", "percentChange", "pchange", "perchange", "pctChange"),
      "ffmc": ("ffmc", "ffmCap", "freeFloatMarketCap", "ffm")}


def _f(x) -> float | None:
    try:
        if x is None or x == "" or x == "-":
            return None
        return float(str(x).replace(",", ""))
    except ValueError:
        return None


def _pick(r: dict, kind: str):
    for k in _K[kind]:
        if k in r and r[k] not in (None, "", "-"):
            return r[k]
    return None


def _rows(js) -> list:
    """The first list of dicts in the reply that looks like stocks (symbol + price), searched anywhere."""
    if isinstance(js, list):
        if js and all(isinstance(x, dict) for x in js[:3]) and _pick(js[0], "sym") is not None \
                and _pick(js[0], "ltp") is not None:
            return js
        for x in js:
            r = _rows(x)
            if r:
                return r
    elif isinstance(js, dict):
        for k in ("data", "Data", "dataList", "stocks", "result"):
            if k in js:
                r = _rows(js[k])
                if r:
                    return r
        for v in js.values():
            if isinstance(v, (list, dict)):
                r = _rows(v)
                if r:
                    return r
    return []


def parse_stocks(js: dict) -> tuple[float | None, dict]:
    """NSE index constituents (old or NextApi layout) -> (index level, {symbol: fields})."""
    idx_px, out = None, {}
    for r in _rows(js):
        sym = str(_pick(r, "sym") or "")
        if not sym:
            continue
        ltp = _f(_pick(r, "ltp"))
        if sym.upper() in ("NIFTY 50", "NIFTY", "50") or r.get("priority") == 1:
            idx_px = ltp
            continue
        vol = _f(_pick(r, "vol"))
        if ltp and vol is not None:
            out[sym] = {"ltp": ltp, "vol": vol, "pchg": _f(_pick(r, "pchg")) or 0.0, "ffmc": _f(_pick(r, "ffmc")) or 0.0}
    return idx_px, out


def _shape(js, depth: int = 0) -> str:
    """Short description of an unexpected reply, for bot.log."""
    if isinstance(js, dict):
        if depth > 1:
            return "{...}"
        return "{" + ", ".join(f"{k}: {_shape(v, depth + 1)}" for k, v in list(js.items())[:8]) + "}"
    if isinstance(js, list):
        return f"[{len(js)} x {_shape(js[0], depth + 1) if js else ''}]"
    return type(js).__name__


def parse_futures(js: dict, today: date | None = None) -> dict | None:
    """NSE /api/liveEquity-derivatives?index=nse50_fut or legacy /api/quote-derivative -> nearest Nifty future."""
    today = today or today_ist()
    best = None
    for d in (js or {}).get("data") or []:
        if not isinstance(d, dict) or "fut" not in str(d.get("instrumentType", "")).lower():
            continue
        if str(d.get("underlying", "NIFTY")).upper() != "NIFTY":
            continue
        try:
            exp = datetime.strptime(str(d.get("expiryDate", "")), "%d-%b-%Y").date()
        except ValueError:
            continue
        if exp < today or (best and exp >= best[0]):
            continue
        best = (exp, {
            "expiry": d.get("expiryDate"),
            "identifier": d.get("identifier"),
            "ltp": _f(d.get("lastPrice")),
            "tbq": _f(d.get("totalBuyQuantity")) or 0.0,
            "tsq": _f(d.get("totalSellQuantity")) or 0.0,
            "bid": _f(d.get("bidPrice") or d.get("buyPrice1")),
            "bidq": _f(d.get("bidQty") or d.get("buyQuantity1")) or 0.0,
            "ask": _f(d.get("askPrice") or d.get("sellPrice1")),
            "askq": _f(d.get("askQty") or d.get("sellQuantity1")) or 0.0,
            "vol": _f(d.get("volume")) or _f(d.get("noOfTrades")),
            "oi": _f(d.get("openInterest")),
            "spot": _f(d.get("underlyingValue") or js.get("underlyingValue")),
        })
    if best:
        return best[1]
    for s in (js or {}).get("stocks") or []:
        md = s.get("metadata") or {}
        if "future" not in str(md.get("instrumentType", "")).lower():
            continue
        try:
            exp = datetime.strptime(md.get("expiryDate", ""), "%d-%b-%Y").date()
        except ValueError:
            continue
        if exp < today or (best and exp >= best[0]):
            continue
        ob = s.get("marketDeptOrderBook") or {}
        ti = ob.get("tradeInfo") or {}
        bid = (ob.get("bid") or [{}])[0] or {}
        ask = (ob.get("ask") or [{}])[0] or {}
        best = (exp, {"expiry": md.get("expiryDate"), "identifier": md.get("identifier"),
                      "ltp": _f(md.get("lastPrice")), "tbq": _f(ob.get("totalBuyQuantity")) or 0.0,
                      "tsq": _f(ob.get("totalSellQuantity")) or 0.0, "bid": _f(bid.get("price")),
                      "bidq": _f(bid.get("quantity")) or 0.0, "ask": _f(ask.get("price")),
                      "askq": _f(ask.get("quantity")) or 0.0,
                      "vol": _f(ti.get("tradedVolume")) or _f(md.get("numberOfContractsTraded")),
                      "oi": _f(ti.get("openInterest")), "spot": _f(s.get("underlyingValue") or js.get("underlyingValue"))})
    return best[1] if best else None


def buildup(dprice: float, doi: float) -> tuple[str, int]:
    """The usual futures reading of price and open interest moving together."""
    if dprice is None or doi is None or doi == 0 or dprice == 0:
        return "no clear build-up", 0
    if dprice > 0 and doi > 0:
        return "long build-up (price up, OI up)", 1
    if dprice < 0 and doi > 0:
        return "short build-up (price down, OI up)", -1
    if dprice > 0 and doi < 0:
        return "short covering (price up, OI down)", 1
    return "long unwinding (price down, OI down)", -1


class FlowTracker:
    """Turns successive NSE snapshots into money in / money out over 1, 5 and 30 minutes."""

    def __init__(self):
        self.prev: dict = {}                # symbol -> (vol, ltp)
        self.sign: dict = {}                # symbol -> last non-zero tick direction
        self._vwap_acc: dict = {}           # symbol -> [cum_turnover_rs, cum_vol] for exact session VWAP breadth
        self.stk = deque()                  # (t, buy_rs, sell_rs)
        self.fut = deque()                  # (t, buy_qty, sell_qty)
        self.oi = deque()                   # (t, oi, fut_price)
        self.fprev: dict | None = None
        self.snap: dict = {}
        self.day: date | None = None
        self.updated = 0.0

    def _new_day(self, t: float):
        d = datetime.fromtimestamp(t, IST).date()
        if d != self.day:
            self.__init__()
            self.day = d

    def _trim(self, t: float):
        for q in (self.stk, self.fut, self.oi):
            while q and t - q[0][0] > 1900:
                q.popleft()

    def on_stocks(self, js: dict, t: float | None = None):
        t = t or time.time()
        self._new_day(t)
        idx_px, rows = parse_stocks(js)
        buy = sell = 0.0
        for sym, r in rows.items():
            p = self.prev.get(sym)
            if p is None:
                v0 = max(0.0, float(r["vol"] or 0.0))
                self._vwap_acc[sym] = [v0 * float(r["ltp"]), v0]
            else:
                dv = r["vol"] - p[0]
                if dv > 0:
                    acc = self._vwap_acc.setdefault(sym, [0.0, 0.0])
                    acc[0] += dv * float(r["ltp"])
                    acc[1] += dv
                    sg = np.sign(r["ltp"] - p[1]) or self.sign.get(sym, 0)
                    if sg:
                        self.sign[sym] = sg
                    rs = dv * r["ltp"]
                    if sg > 0:
                        buy += rs
                    elif sg < 0:
                        sell += rs
                    else:
                        buy += rs / 2
                        sell += rs / 2
            self.prev[sym] = (r["vol"], r["ltp"])
        self.stk.append((t, buy, sell))
        vw_num = vw_den = 0.0
        for sym, r in rows.items():
            acc = self._vwap_acc.get(sym)
            if acc and acc[1] > 0:
                svwap = acc[0] / acc[1]
                w_s = acc[0]
                vw_den += w_s
                if float(r["ltp"]) > svwap:
                    vw_num += w_s
        vwap_br = round(vw_num / vw_den - 0.5, 4) if vw_den > 0 else None
        tot = sum(r["ffmc"] for r in rows.values()) or 0.0
        if idx_px and tot:
            contrib = sorted(((s, idx_px * r["ffmc"] / tot * r["pchg"] / 100) for s, r in rows.items()),
                             key=lambda x: -abs(x[1]))
        else:
            contrib = []
        self.snap.update(spot=idx_px, adv=sum(1 for r in rows.values() if r["pchg"] > 0),
                         dec=sum(1 for r in rows.values() if r["pchg"] < 0), n_stocks=len(rows),
                         vwap_breadth=vwap_br, sectors=compute_sector_breadth(rows),
                         movers=[{"sym": s, "pts": round(v, 1)} for s, v in contrib[:5]])
        self._trim(t)
        self.updated = t

    def on_minute_bars(self, bars: dict, t: float | None = None):
        """Yahoo 1-minute candles: {symbol: DataFrame Open/High/Low/Close/Volume (today)}. Each new
        completed minute adds its rupees as buying (close up) or selling (close down)."""
        t = t or time.time()
        self._new_day(t)
        seen = getattr(self, "_seen_min", {})
        self._seen_min = seen
        adds, rows = {}, {}
        for sym, d in bars.items():
            if d is None or not len(d):
                continue
            d = d.dropna(subset=["Close"])
            if len(d) < 2:
                continue
            done = d.iloc[:-1]                                  # the last candle may still be forming
            last = seen.get(sym)
            new = done[done.index > last] if last is not None else done.tail(1)
            prev = done["Close"].shift(1)
            for ts, r in new.iterrows():
                pc = prev.get(ts)
                if pc is None or np.isnan(pc):
                    continue
                sg = np.sign(r["Close"] - pc) or self.sign.get(sym, 0)
                if sg:
                    self.sign[sym] = sg
                rs = float(r["Volume"] or 0) * float(r["Close"])
                b, s_ = (rs, 0.0) if sg > 0 else (0.0, rs) if sg < 0 else (rs / 2, rs / 2)
                k = (ts + pd.Timedelta(minutes=1)).timestamp()
                adds.setdefault(k, [0.0, 0.0])
                adds[k][0] += b
                adds[k][1] += s_
            if len(done):
                seen[sym] = done.index[-1]
            o = float(d["Open"].iloc[0])
            v_col = d["Volume"].clip(lower=0).to_numpy(float) if "Volume" in d.columns else np.ones(len(d))
            c_col = d["Close"].to_numpy(float)
            tp_col = ((d["High"] + d["Low"] + d["Close"]) / 3.0).to_numpy(float) if "High" in d.columns else c_col
            v_sum = float(v_col.sum())
            vw_last = float((tp_col * v_col).sum() / v_sum) if v_sum > 0 else float(c_col[-1])
            turn_s = float((c_col * v_col).sum())
            rows[sym] = {
                "pchg": (float(c_col[-1]) / o - 1) * 100 if o else 0.0,
                "above_vwap": float(c_col[-1]) > vw_last,
                "turnover": turn_s,
            }
        for k in sorted(adds):
            self.stk.append((k, adds[k][0], adds[k][1]))
        if rows:
            w_tot = sum(r["turnover"] for r in rows.values())
            vw_br = round(sum(r["turnover"] for r in rows.values() if r["above_vwap"]) / w_tot - 0.5, 4) if w_tot > 0 else 0.0
            self.snap.update(adv=sum(1 for r in rows.values() if r["pchg"] > 0),
                             dec=sum(1 for r in rows.values() if r["pchg"] < 0), n_stocks=len(rows),
                             vwap_breadth=vw_br, sectors=compute_sector_breadth(rows),
                             breadth_basis="since today's open")
        self._trim(t)
        self.updated = t

    def on_chain(self, S: dict | None, t: float | None = None):
        """Option chain (every minute): calls vs puts traded near the money, and OI added."""
        if not S:
            return
        t = t or time.time()
        self._new_day(t)
        opt = getattr(self, "opt", None)
        if opt is None:
            opt = self.opt = deque()
        p = getattr(self, "chain_prev", None)
        cv, pv = S.get("near_call_vol"), S.get("near_put_vol")
        if p and cv is not None and pv is not None and p.get("near_call_vol") is not None:
            dc, dp = max(0, cv - p["near_call_vol"]), max(0, pv - p["near_put_vol"])
            opt.append((t, dc, dp, S.get("near_call_oi_chg", 0) - p.get("near_call_oi_chg", 0),
                        S.get("near_put_oi_chg", 0) - p.get("near_put_oi_chg", 0)))
        self.chain_prev = S
        while opt and t - opt[0][0] > 1900:
            opt.popleft()
        self.snap.update(pcr=S.get("pcr"), call_wall=S.get("call_wall"), put_wall=S.get("put_wall"),
                         atm_iv=S.get("atm_iv"))
        self.updated = t

    def on_futures(self, js: dict, t: float | None = None):
        t = t or time.time()
        self._new_day(t)
        F = parse_futures(js, datetime.fromtimestamp(t, IST).date())
        if not F or not F.get("ltp"):
            return
        p = self.fprev
        bq = sq = 0.0
        if p and F.get("vol") is not None and p.get("vol") is not None and F["vol"] > p["vol"]:
            dv = F["vol"] - p["vol"]
            mid = (F["bid"] + F["ask"]) / 2 if F.get("bid") and F.get("ask") else None
            if mid is not None and F["ltp"] != mid:
                sg = 1 if F["ltp"] > mid else -1                    # traded at/near the ask = buyers
            else:
                sg = int(np.sign(F["ltp"] - p["ltp"]))
            if sg > 0:
                bq = dv
            elif sg < 0:
                sq = dv
            else:
                bq = sq = dv / 2
        self.fut.append((t, bq, sq))
        if F.get("oi"):
            self.oi.append((t, F["oi"], F["ltp"]))
        self.fprev = F
        tb, ts_ = F["tbq"], F["tsq"]
        spot = F.get("spot") or self.snap.get("spot")
        mid = (F["bid"] + F["ask"]) / 2 if F.get("bid") and F.get("ask") else None
        micro = ((F["bid"] * F["askq"] + F["ask"] * F["bidq"]) / (F["bidq"] + F["askq"])
                 if mid is not None and F["bidq"] + F["askq"] > 0 else None)
        self.snap.update(fut=F["ltp"], expiry=F.get("expiry"), basis=round(F["ltp"] - spot, 2) if spot else None,
                         obi=round((tb - ts_) / (tb + ts_), 3) if tb + ts_ else None,
                         top_imb=round((F["bidq"] - F["askq"]) / (F["bidq"] + F["askq"]), 3) if F["bidq"] + F["askq"] else None,
                         micro_dev=round(micro - mid, 2) if micro is not None else None,
                         tbq=tb, tsq=ts_, oi=F.get("oi"))
        self._trim(t)
        self.updated = t

    def windows(self, now: float | None = None) -> dict:
        now = now or time.time()
        W = {}
        for k, sec in FLOW_WINDOWS.items():
            b = sum(x[1] for x in self.stk if now - x[0] <= sec)
            s = sum(x[2] for x in self.stk if now - x[0] <= sec)
            fb = sum(x[1] for x in self.fut if now - x[0] <= sec)
            fs = sum(x[2] for x in self.fut if now - x[0] <= sec)
            W[k] = {"buy_cr": round(b / 1e7, 2), "sell_cr": round(s / 1e7, 2), "net_cr": round((b - s) / 1e7, 2),
                    "buy_share": round(b / (b + s), 3) if b + s else None,
                    "fut_buy_share": round(fb / (fb + fs), 3) if fb + fs else None}
            opt = [x for x in getattr(self, "opt", ()) if now - x[0] <= sec]
            if opt:
                c_, p_ = sum(x[1] for x in opt), sum(x[2] for x in opt)
                W[k]["opt_call_share"] = round(c_ / (c_ + p_), 3) if c_ + p_ else None
                W[k]["oi_put_minus_call"] = int(sum(x[4] for x in opt) - sum(x[3] for x in opt))
            old = [x for x in self.oi if now - x[0] <= sec]
            if len(old) >= 2:
                doi, dpx = old[-1][1] - old[0][1], old[-1][2] - old[0][2]
                W[k]["oi_chg"], W[k]["fut_move"] = doi, round(dpx, 2)
                W[k]["buildup"], W[k]["buildup_sign"] = buildup(dpx, doi)
        return W

    def lean(self, W: dict) -> dict:
        """Simple count of what the flow says right now (NOT tested yet - shown, not used)."""
        votes = []
        s5 = W.get("5m", {}).get("buy_share")
        if s5 is not None and abs(s5 - 0.5) >= 0.05:
            votes.append(("stocks money 5 min", 1 if s5 > 0.5 else -1))
        obi = self.snap.get("obi")
        if obi is not None and abs(obi) >= 0.1:
            votes.append(("futures order book", 1 if obi > 0 else -1))
        f5 = W.get("5m", {}).get("fut_buy_share")
        if f5 is not None and abs(f5 - 0.5) >= 0.05:
            votes.append(("futures trades 5 min", 1 if f5 > 0.5 else -1))
        b30 = W.get("30m", {}).get("buildup_sign")
        if b30:
            votes.append(("open interest 30 min", b30))
        oi30 = W.get("30m", {}).get("oi_put_minus_call")
        if oi30 and self.snap.get("obi") is None:                 # no futures book: use option writers
            votes.append(("option writers 30 min", 1 if oi30 > 0 else -1))
        n = sum(v for _, v in votes)
        label = "BUYERS IN CONTROL" if n >= 2 else "SELLERS IN CONTROL" if n <= -2 else "MIXED"
        return {"label": label, "score": n, "votes": [{"what": w, "side": "BUY" if v > 0 else "SELL"} for w, v in votes]}

    def public(self, now: float | None = None) -> dict | None:
        if not self.updated:
            return None
        now = now or time.time()
        W = self.windows(now)
        return dict(self.snap, windows=W, lean=self.lean(W), age_s=round(now - self.updated, 0))

    def row(self, now: float | None = None) -> dict:
        now = now or time.time()
        P = self.public(now) or {}
        W = P.get("windows", {})
        g = lambda k, f: (W.get(k) or {}).get(f)  # noqa: E731
        return {"time": datetime.fromtimestamp(now, IST).strftime("%H:%M:%S"), "spot": P.get("spot"),
                "fut": P.get("fut"), "basis": P.get("basis"), "obi": P.get("obi"), "top_imb": P.get("top_imb"),
                "micro_dev": P.get("micro_dev"), "fut_buy_1m": g("1m", "fut_buy_share"),
                "fut_buy_5m": g("5m", "fut_buy_share"), "oi": P.get("oi"), "oi_chg_5m": g("5m", "oi_chg"),
                "oi_chg_30m": g("30m", "oi_chg"), "buildup_30m": g("30m", "buildup_sign"),
                "stk_buy_cr_1m": g("1m", "buy_cr"), "stk_sell_cr_1m": g("1m", "sell_cr"),
                "stk_buy_cr_5m": g("5m", "buy_cr"), "stk_sell_cr_5m": g("5m", "sell_cr"),
                "stk_buy_cr_30m": g("30m", "buy_cr"), "stk_sell_cr_30m": g("30m", "sell_cr"),
                "adv": P.get("adv"), "dec": P.get("dec"), "lean": (P.get("lean") or {}).get("score"),
                "opt_call_share_5m": g("5m", "opt_call_share"), "opt_call_share_30m": g("30m", "opt_call_share"),
                "oi_put_minus_call_30m": g("30m", "oi_put_minus_call"), "pcr": P.get("pcr"),
                "stk_src": P.get("stk_src")}


FLOW_SNAPSHOT_FILE = BASE_DIR / "flow_last.json"


def flow_record(row: dict, day: date | None = None):
    FLOW_DIR.mkdir(parents=True, exist_ok=True)
    p = FLOW_DIR / f"{day or today_ist()}.csv"
    pd.DataFrame([row]).reindex(columns=FLOW_COLS).to_csv(p, mode="a", header=not p.exists(), index=False)


def flow_save_last(pub: dict | None, now: datetime | None = None) -> None:
    """Point 30: Persist latest market-session flow snapshot so Options & Flow shows last session after hours."""
    if not pub or pub.get("cached"):
        return
    try:
        FLOW_SNAPSHOT_FILE.parent.mkdir(parents=True, exist_ok=True)
        now_dt = now or datetime.now(IST)
        snap = dict(pub, saved_date=str(now_dt.date()), saved_time=now_dt.strftime("%H:%M"))
        tmp = FLOW_SNAPSHOT_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(snap, default=str))
        os.replace(tmp, FLOW_SNAPSHOT_FILE)
    except Exception as exc:
        log.debug("Could not persist flow_last.json: %s", exc)


def flow_last_recorded() -> dict | None:
    """Point 30: Return cached last-session flow snapshot marked `cached=True` when live feed is idle/closed."""
    try:
        if not FLOW_SNAPSHOT_FILE.exists():
            return None
        raw = json.loads(FLOW_SNAPSHOT_FILE.read_text())
        if not isinstance(raw, dict):
            return None
        return {**raw, "cached": True}
    except Exception:
        return None


def flow_days() -> int:
    return len(list(FLOW_DIR.glob("*.csv"))) if FLOW_DIR.exists() else 0


class FlowWatch:
    """Looks every FLOW_EVERY seconds while the market is open; records every look.
    Stocks: NSE (NextApi market watch) when it answers in a known shape, else Yahoo 1-minute candles
    for all 50 stocks (once a minute). Derivatives: the option chain (calls vs puts near the money);
    the futures order book only if NSE's old page ever answers again."""
    YAHOO_EVERY = 60.0

    def __init__(self, feed, tracker: FlowTracker | None = None, stop=None, on_update=None, chain=None,
                 symbols=None):
        self.feed, self.T = feed, tracker or FlowTracker()
        self.stop = stop or STOP_REQUESTED
        self.on_update = on_update or (lambda: None)
        self.chain = chain                                   # OptionChainWatch (its .last summary)
        self.symbols = symbols                               # Nifty 50 symbols for Yahoo (default: config)
        self.error: dict = {}
        self._logged: dict = {}
        self.fut_id: str | None = None
        self.fut_off_day = None                              # NSE retired the futures page: stop asking today
        self.nse_path: str | None = None
        self.nse_fail = 0
        self.yahoo_t = 0.0
        self.src = None

    def _log(self, name: str, msg: str):
        if name not in self._logged or time.time() - self._logged[name] > 300:
            log.info("Money flow (%s): %s", name, msg[:300])
            self._logged[name] = time.time()

    def futures_json(self) -> dict:
        """One contract when its identifier is known (small reply), falling back to liveEquity-derivatives when quote-derivative 404s."""
        if getattr(self, "fut_nse_v2", False):
            return self.feed.nse_json("/api/liveEquity-derivatives?index=nse50_fut")
        try:
            if self.fut_id:
                from urllib.parse import quote
                js = self.feed.nse_json(f"/api/quote-derivative?symbol=NIFTY&identifier={quote(self.fut_id)}")
                if parse_futures(js):
                    return js
            js = self.feed.nse_json("/api/quote-derivative?symbol=NIFTY")
            F = parse_futures(js)
            if F:
                self.fut_id = F.get("identifier")
                return js
        except Exception as e:
            if "404" not in str(e):
                raise
            self.fut_nse_v2 = True
        return self.feed.nse_json("/api/liveEquity-derivatives?index=nse50_fut")

    def stocks_nse(self, now: float) -> bool:
        paths = [self.nse_path] if self.nse_path else list(FLOW_STOCK_PATHS)
        errs = []
        for p in paths:
            try:
                js = self.feed.nse_json(p)
            except Exception as e:
                errs.append(f"{p.split('?')[0].rsplit('/', 1)[-1]}: {str(e)[:80]}")
                continue
            idx_px, rows = parse_stocks(js)
            if len(rows) >= 20:
                self.T.on_stocks(js, now)
                self.nse_path, self.nse_fail, self.src = p, 0, "NSE"
                return True
            errs.append(f"{p.split('?')[0].rsplit('/', 1)[-1]}: unexpected reply {_shape(js)}")
        self.nse_path = None
        self.nse_fail += 1
        self.error["stocks (NSE)"] = "; ".join(errs)[:300]
        self._log("stocks NSE", "; ".join(errs))
        return False

    def stocks_yahoo(self, now: float) -> bool:
        if now - self.yahoo_t < self.YAHOO_EVERY:
            return self.src == "Yahoo"
        self.yahoo_t = now
        syms = self.symbols or get_nifty50_list()
        tick = {s: s + ".NS" for s in syms}
        df = self.feed.yf.download(" ".join(tick.values()), period="1d", interval="1m", group_by="ticker",
                                   auto_adjust=False, progress=False, threads=True)
        bars = {}
        for s, tk in tick.items():
            try:
                d = df[tk] if isinstance(df.columns, pd.MultiIndex) else df
                d = d.copy()
                if d.index.tz is None:
                    d.index = d.index.tz_localize("UTC")
                d.index = d.index.tz_convert(IST)
                bars[s] = d[["Open", "High", "Low", "Close", "Volume"]]
            except Exception:
                continue
        if len(bars) < 20:
            raise RuntimeError(f"Yahoo returned 1-minute candles for only {len(bars)} stocks")
        self.T.on_minute_bars(bars, now)
        self.src = "Yahoo"
        self.T.snap["stk_src"] = "Yahoo 1-minute candles (about 1 min behind)"
        return True

    def once(self, now: float | None = None):
        now = now or time.time()
        # stocks: NSE first (re-tried every 10 looks while on Yahoo), then Yahoo
        try:
            ok = False
            if self.src != "Yahoo" or self.nse_fail % 10 == 0:
                ok = self.stocks_nse(now)
                if ok:
                    self.T.snap["stk_src"] = "NSE, every 5 s"
            if not ok:
                ok = self.stocks_yahoo(now)
            if ok:
                self.error.pop("stocks", None)
        except Exception as e:
            self.error["stocks"] = str(e)[:140]
            self._log("stocks", str(e))
        # option chain (works when NSE's option-chain page answers)
        S = getattr(self.chain, "last", None) if self.chain is not None else None
        if S and time.time() - S.get("t", 0) < 180:
            self.T.on_chain(S, now)
            self.error.pop("options", None)
        elif self.chain is not None:
            self.error["options"] = (getattr(self.chain, "error", None) or "option chain not loaded yet")[:140]
        # futures order book: Angel One SmartAPI NFO depth first when configured (#42), else NSE (unless 404 today)
        today = datetime.fromtimestamp(now, IST).date()
        ang_fut = angel_nfo_futures_quote(spot=self.T.snap.get("spot"), angel=getattr(self, "angel", None), today=today)
        if ang_fut is not None:
            self.T.on_futures(ang_fut, now)
            self.error.pop("futures", None)
        elif self.fut_off_day != today:
            try:
                self.T.on_futures(self.futures_json(), now)
                self.error.pop("futures", None)
            except Exception as e:
                self.fut_id = None
                if "404" in str(e):
                    self.fut_off_day = today
                    self.error["futures"] = "NSE has retired its futures quote page (404) - using the option chain instead"
                else:
                    self.error["futures"] = str(e)[:140]
                self._log("futures", str(e))
        if self.T.updated:
            flow_record(self.T.row(now), today)
            flow_save_last(self.public(), datetime.fromtimestamp(now, IST))
        self.on_update()

    def public(self) -> dict | None:
        P = self.T.public()
        if P is None and not self.error:
            return None
        P = P or {}
        P["errors"] = dict(self.error)
        P["recorded_days"], P["test_days"] = flow_days(), FLOW_TEST_DAYS
        return P

    def run(self):
        while not self.stop.is_set():
            now = datetime.now(IST)
            if now.weekday() < 5 and dtime(9, 15) <= now.time() <= dtime(15, 30):
                t0 = time.time()
                self.once()
                self.stop.wait(max(0.5, FLOW_EVERY - (time.time() - t0)))
            else:
                self.stop.wait(30)

    def start(self):
        log.info("Money flow: NSE / Yahoo stocks + option chain every %.0f s in market hours (recorded in %s)",
                 FLOW_EVERY, FLOW_DIR)
        threading.Thread(target=self.run, daemon=True, name="money-flow").start()
        return self


# ---------------------------------------------------------------- testing the recorded flow
FLOW_FEATURES = ["obi", "top_imb", "micro_dev", "fut_buy_1m", "fut_buy_5m", "oi_chg_5m", "buildup_30m",
                 "stk_share_1m", "stk_share_5m", "stk_share_30m", "breadth", "basis_chg_5m",
                 "opt_call_share_5m", "opt_call_share_30m", "oi_put_minus_call_30m"]


def flow_minutes() -> pd.DataFrame | None:
    """All recorded days, as the last reading of each minute."""
    parts = []
    for p in sorted(FLOW_DIR.glob("*.csv")) if FLOW_DIR.exists() else []:
        try:
            d = pd.read_csv(p)
        except Exception:
            continue
        if not len(d):
            continue
        d.index = pd.to_datetime(p.stem + " " + d["time"].astype(str)).dt.tz_localize(IST)
        parts.append(d)
    if not parts:
        return None
    d = pd.concat(parts).sort_index()
    m = d.resample("1min").last().dropna(subset=["spot"])
    t = m.index.hour * 60 + m.index.minute
    m = m[(t >= 555) & (t <= 929)]
    for w in ("1m", "5m", "30m"):
        b, s = m[f"stk_buy_cr_{w}"], m[f"stk_sell_cr_{w}"]
        m[f"stk_share_{w}"] = (b / (b + s)).where(b + s > 0) - 0.5
    m["breadth"] = (m["adv"] - m["dec"]) / (m["adv"] + m["dec"]).replace(0, np.nan)
    m["basis_chg_5m"] = m["basis"] - m["basis"].groupby(m.index.date).shift(5)
    for k in ("fut_buy_1m", "fut_buy_5m", "opt_call_share_5m", "opt_call_share_30m"):
        if k in m:
            m[k] = pd.to_numeric(m[k], errors="coerce") - 0.5
    if "oi_put_minus_call_30m" in m:
        m["oi_put_minus_call_30m"] = np.sign(pd.to_numeric(m["oi_put_minus_call_30m"], errors="coerce"))
    return m


def flow_test(cost: float | None = None, min_days: int = FLOW_TEST_DAYS) -> dict:
    """With vs without the recorded money flow: next 1 minute and next 30 minutes, on unseen days."""
    m = flow_minutes()
    days = 0 if m is None else len(set(m.index.date))
    if days < min_days:
        return {"ok": False, "reason": f"money flow recorded on {days} of {min_days} days needed - keep the dashboard "
                                       f"running during market hours", "days": days}
    cost = measured_option_cost() if cost is None else float(cost)
    d = s1_clean(_merge_prefer(s1_history(S1_SYMS["nifty"]),
                               m[["spot"]].rename(columns={"spot": "Close"}).assign(
                                   Open=lambda x: x["Close"], High=lambda x: x["Close"], Low=lambda x: x["Close"])),
                 min_bars=200)
    d = d[np.isin(np.asarray(d.index.date), np.asarray(sorted(set(m.index.date))))]
    F, ex = s1_features(d)
    X = m.reindex(columns=FLOW_FEATURES).reindex(F.index).apply(pd.to_numeric, errors="coerce")
    X = X.loc[:, X.notna().mean() >= 0.5]                     # inputs that were actually recorded
    if X.shape[1] == 0:
        return {"ok": False, "reason": "no money-flow inputs were recorded on most minutes", "days": days}
    okrow = X.notna().sum(1).to_numpy() >= max(1, X.shape[1] // 2)
    X = X.fillna(0.0).to_numpy()
    c, day, tmin = d["Close"].to_numpy(float), _daycode(d.index), ex["tmin"].to_numpy()
    out = {"ok": True, "days": days, "cost_pts": round(cost, 2), "minutes": 1, "stocks": 50,
           "vol_days": days, "tests": {}}
    for h, name in ((1, "next 1 minute"), (30, "next 30 minutes")):
        ch = _shift(c, day, -h)
        rows = okrow & ~np.isnan(ch) & (ch != c) & (tmin >= 5) & (tmin <= 355)
        out["tests"][name] = vt_walk({"without volume": F.to_numpy(float)[rows],
                                      "with volume": np.c_[F.to_numpy(float), X][rows]},
                                     (ch < c).astype(float)[rows], (ch - c)[rows], np.asarray(d.index.date)[rows], cost,
                                     holdout_days=max(3, days // 3), folds=days, min_train=max(5, days // 3), fast=True)
    out["verdict"] = vol_verdict(out).replace("VOLUME", "MONEY FLOW")
    return out
