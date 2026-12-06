"""Shared test base, offline DataFeed/NSE stubs, scriptable FakeLiveBroker, and synthetic market generators."""
from __future__ import annotations

import copy
import os
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

os.environ["NIFTYBOT_TEST_MODE"] = "1"   # explicit test-mode flag (see config.is_test_runner)
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if "yfinance" not in sys.modules:
    try:
        import yfinance  # noqa: F401
    except ImportError:          # tests never download data, a stub is enough
        sys.modules["yfinance"] = types.ModuleType("yfinance")

import nifty50_bot as b  # noqa: E402

PKG_SOURCE = "\n".join(p.read_text() for p in sorted((ROOT / "niftybot").glob("*.py")))

IST = b.IST
REAL_SLEEP = b.time.sleep
_LOG_TMP = Path(tempfile.mkdtemp())
b.setup_file_logging(_LOG_TMP / "bot.log", _LOG_TMP / "bot.jsonl")   # never write the real logs


class Base(unittest.TestCase):
    """Every test gets its own empty folder for state, logs and database."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        for name in ["STATE_FILE", "TRADE_LOG", "KILL_FILE", "EVENTS_FILE", "DECISIONS_FILE",
                     "FII_HISTORY", "LOCK_FILE", "DB_FILE", "REPORTS_DIR", "INSTRUMENTS_FILE",
                     "HOLIDAY_FILE", "RISK_LOCK_FILE", "MEMBERSHIP_FILE", "VOLUME_PROFILE_FILE",
                     "RESULTS_FILE", "M5_LOG", "HIST5_DIR", "M5_POS_FILE", "M5_TRADES_FILE",
                     "HIST1_DIR", "S1_LOG_FILE", "S1_BLOCKED_FILE",
                     "S1_RETRAIN_LOG_FILE", "S1_CONTEXT_AUDIT_FILE", "BOT_HEARTBEAT_FILE",
                     "S1_SPEC_FREEZE_FILE", "S1_STABILITY_AUDIT_FILE", "S1_TF_BENCHMARK_FILE", "FLOW_SNAPSHOT_FILE",
                     "RISK_APPROVAL_LOCK_FILE", "RISK_RESERVATIONS_FILE",
                     "OC_DIR", "HISTORY_TRIES_FILE", "VOL_DIR", "FLOW_DIR"]:
            setattr(b, name, self.tmp / name.lower())
        b._M5_LAST_OPEN_TS = 0.0
        b.reset_bot_watchdog_state()
        b._HOLIDAY_MEM.update(path=None, mtime=None, dates=set())
        b.KNOWN_HOLIDAYS = None
        b.EVENTS_FILE.write_text("date,time,event,block_before_min,block_after_min\n")
        b.time.sleep = lambda s: None
        b.STOP_REQUESTED.clear()
        b.get_nifty50_list = lambda: ["ABC", "XYZ"]
        # never touch the internet in tests: previous closes come from a stub
        self._hist = b.DataFeed.history
        idx = pd.bdate_range(end=pd.Timestamp(b.today_ist()) - pd.Timedelta(days=1), periods=30)
        stub = pd.DataFrame({"Open": 100.0, "High": 101.0, "Low": 99.0, "Close": 100.0, "Volume": 1e6},
                            index=idx)
        b.DataFeed.history = lambda self, sym, period="2y": stub
        b.load_instruments = lambda force=False: {"nifty_option_lot": 65}
        self._oq, self._nse = b.option_quote, b.DataFeed.nse_json
        self._feeds = b.NEWS_FEEDS
        self._s1_rules = dict(b.S1_RULES)
        # Snapshot shared mutable settings so no test can leak practice lots / capital / risk limits into the next
        self._s1_practice = copy.deepcopy(b.S1_PRACTICE)
        from niftybot import angel_mode as _am

        _am._EVIDENCE_CACHE.update(t=0.0, res=None)          # no cached live-evidence verdict across tests
        self._cfg_parts = {k: copy.deepcopy(getattr(b.CFG, k)) for k in vars(b.CFG)}
        b._M5_SER.clear()
        b._M5_MODELS.clear()
        b._OC_COST.update(t=0.0, v=None)
        b.LIVE_PRICES.clear()
        b.IS_LIVE = False                       # a live-mode test elsewhere must not leak into the next one
        b._M5_EXT.update(day=None, data={}, t=0.0)
        b.fetch_news.__defaults__ = ([],) + b.fetch_news.__defaults__[1:]   # no internet in tests
        b.DataFeed.nse_json = lambda self, path, *a, **k: (_ for _ in ()).throw(
            ConnectionError("no internet in tests"))

    def tearDown(self):
        b.time.sleep = REAL_SLEEP
        b.DataFeed.history = self._hist
        b.option_quote = self._oq
        b.DataFeed.nse_json = self._nse
        b.S1_RULES.clear()
        b.S1_RULES.update(self._s1_rules)
        b.S1_PRACTICE.clear()
        b.S1_PRACTICE.update(self._s1_practice)
        for k, saved in self._cfg_parts.items():          # restore IN PLACE: modules may hold CFG.<section> refs
            cur = getattr(b.CFG, k)
            if hasattr(saved, "__dict__") and cur is not saved and type(cur) is type(saved):
                cur.__dict__.update(copy.deepcopy(saved.__dict__))
            else:
                setattr(b.CFG, k, saved)
        b.fetch_news.__defaults__ = (self._feeds,) + b.fetch_news.__defaults__[1:]
        shutil.rmtree(self.tmp, ignore_errors=True)

    @staticmethod
    def write_trades(rows):
        """rows: list of (pnl, 'YYYY-MM-DDTHH:MM')"""
        pd.DataFrame([{c: "" for c in b.TRADE_COLS} | {"symbol": "T", "pnl": p,
                       "exit_time": t + ":00+05:30"} for p, t in rows]).to_csv(b.TRADE_LOG, index=False)


class FakeLiveBroker(b.LiveOrders):
    """Scriptable broker. plan = list of behaviours for the next orders."""
    live = True
    TRIGGERED = ("SENTTOEXCHANGE",)
    ARMED = ("NEW", "ACTIVE")

    def __init__(self):
        self.orders, self.n, self.plan, self.submits = {}, 0, [], 0
        self.hold, self.gtts, self.gtt_ok, self.book_down, self.never_cancel = {}, [], True, False, False
        self.gtt_state, self.today, self.funds, self.hold_down, self.tags = {}, {}, 100000.0, False, {}

    def _tick(self, p, symbol=None):
        return round(p, 2)

    def _submit(self, symbol, side, qty, otype, limit, tag=None):
        self.submits += 1
        mode = self.plan.pop(0) if self.plan else "fill"
        self.n += 1
        boid = f"B{self.n}"
        filled = {"fill": qty, "partial": qty // 2, "reject": 0, "pending": 0, "lost": qty,
                  "lost_absent": 0}[mode]
        status = {"fill": "complete", "partial": "open", "reject": "rejected",
                  "pending": "open", "lost": "complete", "lost_absent": None}[mode]
        if mode == "lost_absent":            # error AND the broker never got it
            raise TimeoutError("network timeout")
        self.orders[boid] = {"symbol": symbol, "side": side, "qty": qty, "status": status,
                             "filled": filled, "avg": 101.0 if side == "BUY" else 109.0, "tag": tag}
        if mode == "lost":                     # broker got it, but our response is lost
            raise TimeoutError("network timeout")
        return boid

    def _status(self, boid):
        o = self.orders[boid]
        return o["status"], o["filled"], o["avg"], "test"

    def _cancel(self, boid):
        o = self.orders[boid]
        if not self.never_cancel:
            o["status"] = "cancelled"

    def _find(self, symbol, side, qty, known, tag=None):
        if self.book_down:
            raise ConnectionError("order book unreachable")
        if tag:
            return next((k for k, o in self.orders.items() if o.get("tag") == tag), None)
        for boid, o in self.orders.items():
            if o["symbol"] == symbol and o["side"] == side and o["qty"] == qty and boid not in known:
                return boid
        return None

    def holdings(self):
        if self.hold_down:
            raise b.HoldingsUnavailable("no data")
        return dict(self.hold)

    def today_positions(self):
        return dict(self.today)

    def available_funds(self):
        return self.funds

    def daily_candles(self, symbol, days=450):
        raise RuntimeError("no candles in tests")

    def gtt_states(self, pos):
        return [self.gtt_state.get(g, "ACTIVE") for g in (pos.gtt_id or [])]

    def open_orders(self):
        return [{"id": k, "symbol": o["symbol"], "side": o["side"], "qty": o["qty"], "status": o["status"]}
                for k, o in self.orders.items() if o["status"] not in ("complete", "rejected", "cancelled")]

    def external_sells(self, symbol, known):
        return [{"id": k, "status": o["status"], "filled": o["filled"], "avg": o["avg"]}
                for k, o in self.orders.items()
                if o["symbol"] == symbol and o["side"] == "SELL" and k not in known]

    def active_gtts(self):
        return [{"id": g, "symbol": "ABC"} for g in self.gtts]

    def last_sell_price(self, s):
        return 109.5

    def place_exit_orders(self, pos):
        if self.gtt_ok:
            self.n += 1
            ids = [f"G{self.n}a", f"G{self.n}b"]
            self.gtts = ids
            for g in ids:
                self.gtt_state[g] = "ACTIVE"
            return ids
        return []

    def exit_protection_ok(self, pos):
        return self.gtt_ok and bool(pos.gtt_id)

    def cancel_exit_orders(self, pos):
        for g in pos.gtt_id or []:
            if self.gtt_state.get(g, "ACTIVE") in self.ARMED:
                self.gtt_state[g] = "CANCELLED"

    def exit_triggered(self, pos):
        return False

    def ensure_session(self):
        pass

    def ltp(self, s):
        return 100.0


def five_min(days=45, seed=3, drift_signal=0.0):
    rng = np.random.default_rng(seed)
    idx = []
    for d in pd.bdate_range("2026-08-03", periods=days):
        idx += list(pd.date_range(f"{d.date()} 09:15", periods=75, freq="5min", tz=IST))
    idx = pd.DatetimeIndex(idx)
    r = rng.normal(0, 0.06, len(idx))
    if drift_signal:                                   # planted pattern: a down candle is followed by more down
        for i in range(1, len(r)):
            r[i] += drift_signal * np.sign(r[i - 1])
    c = 25000 * np.exp(np.cumsum(r / 100))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"Open": o, "High": np.maximum(o, c) * 1.0004, "Low": np.minimum(o, c) * 0.9996,
                         "Close": c}, index=idx)


def daily(n=2500, seed=4, plant=0.0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end=pd.Timestamp(b.today_ist()), periods=n)
    r = rng.normal(0.0004, 0.009, n)
    c = 20000 * np.exp(np.cumsum(r))
    gap = rng.normal(0, 0.003, n)
    if plant:                                             # planted: strong close -> gap up next day
        gap[1:] += plant * np.sign(r[:-1])
    o = np.r_[c[0], c[:-1]] * (1 + gap)
    return pd.DataFrame({"Open": o, "High": np.maximum(o, c) * 1.003, "Low": np.minimum(o, c) * 0.997,
                         "Close": c, "Volume": 0}, index=idx)


def one_min(days=60, seed=5, mom=0.0, start="2025-03-03"):
    """Synthetic 1-minute Nifty: random walk, optionally with planted 1-minute momentum."""
    rng = np.random.default_rng(seed)
    rows, idx, px = [], [], 22000.0
    for d in pd.bdate_range(start, periods=days):
        px *= 1 + rng.normal(0, 0.004)
        t0 = pd.Timestamp(d.date()).tz_localize(b.IST) + pd.Timedelta(hours=9, minutes=15)
        prev = 0.0
        for m in range(375):
            r = rng.normal(0, 0.0004) + mom * prev
            prev = r
            o, c = px, px * (1 + r)
            rows.append((o, max(o, c) * (1 + abs(rng.normal(0, 2e-4))), min(o, c) * (1 - abs(rng.normal(0, 2e-4))), c))
            idx.append(t0 + pd.Timedelta(minutes=m))
            px = c
    return pd.DataFrame(rows, index=pd.DatetimeIndex(idx), columns=["Open", "High", "Low", "Close"])


SMALL = {"holdout_days": 15, "min_days": 20, "folds": 4, "min_hold_trades": 30}


def chain_rows(fmt="old"):
    rows = []
    for k, (coi, poi) in zip(range(24800, 25250, 50), [(10, 90), (20, 80), (30, 120), (40, 60), (50, 50),
                                                         (90, 30), (70, 20), (200, 10), (60, 5)]):
        ce = {"openInterest": coi * 1000, "changeinOpenInterest": coi * 10, "impliedVolatility": 12.0, "lastPrice": 100 + (25000 - k) / 2}
        pe = {"openInterest": poi * 1000, "changeinOpenInterest": poi * 10, "impliedVolatility": 13.0, "lastPrice": 100 + (k - 25000) / 2}
        if fmt == "old":
            ce.update(bidprice=99.5, askPrice=100.5)
            pe.update(bidprice=99.0, askPrice=100.0)
            rows.append({"strikePrice": k, "expiryDate": "30-Dec-2099", "CE": ce, "PE": pe})
        else:
            ce.update(buyPrice1=99.5, sellPrice1=100.5)
            pe.update(buyPrice1=99.0, sellPrice1=100.0)
            rows.append({"strikePrice": k, "expiryDates": "30-Dec-2099", "CE": ce, "PE": pe})
    rows.append({"strikePrice": 25000, "expiryDate": "06-Jan-2100", "CE": {"openInterest": 1e9}, "PE": {}})  # later expiry
    return {"records": {"underlyingValue": 25010.0, "data": rows}}


def vol_market(days=120, k=0.0, seed=7, n_stocks=10):
    """Synthetic 5-min Nifty + heavyweights with volume; k > 0 plants 'buying volume now -> Nifty up next'."""
    rng = np.random.default_rng(seed)
    idx = []
    for d in pd.bdate_range("2024-01-01", periods=days):
        t0 = pd.Timestamp(d.date()).tz_localize(b.IST) + pd.Timedelta(hours=9, minutes=15)
        idx += [t0 + pd.Timedelta(minutes=5 * i) for i in range(75)]
    idx = pd.DatetimeIndex(idx)
    n = len(idx)
    bp = rng.normal(0, 1, n)
    tod = np.tile(np.arange(75), days)
    day = np.repeat(np.arange(days), 75)
    r = rng.normal(0, 0.0012, n)
    r[1:] += k * 0.0012 * bp[:-1] * (day[1:] == day[:-1])
    c = 22000 * np.exp(np.cumsum(r))
    o = np.r_[c[0], c[:-1]]
    nifty = pd.DataFrame({"Open": o, "High": np.maximum(o, c) * 1.0004, "Low": np.minimum(o, c) * 0.9996, "Close": c}, index=idx)
    stocks = {}
    for j, sym in enumerate(list(b.VOL_BASKET)[:n_stocks]):
        sr = 0.6 * r + rng.normal(0, 0.001, n) + 0.0008 * bp
        sc = 1000 * (j + 1) * np.exp(np.cumsum(sr))
        so = np.r_[sc[0], sc[:-1]]
        vol = (1.5 + np.cos(tod / 74 * 2 * np.pi)) * rng.lognormal(10, 0.3, n) * (1 + 0.4 * np.abs(bp))
        stocks[sym] = pd.DataFrame({"Open": so, "High": np.maximum(so, sc) * 1.001, "Low": np.minimum(so, sc) * 0.999,
                                    "Close": sc, "Volume": vol}, index=idx)
    return nifty, stocks


def nse_stocks(prices, vols, idx=25000.0):
    rows = [{"symbol": "NIFTY 50", "priority": 1, "lastPrice": idx}]
    for i, (p_, v_) in enumerate(zip(prices, vols)):
        base = 100.0 * (i + 1)
        rows.append({"symbol": f"S{i}", "priority": 0, "lastPrice": p_, "totalTradedVolume": v_,
                     "pChange": (p_ / base - 1) * 100, "ffmc": 1000.0 * (i + 1)})
    return {"data": rows}


def nse_fut(ltp, vol, oi, tbq=6000, tsq=4000, bid=None, ask=None, bidq=300, askq=100, spot=25000.0):
    bid = ltp - 0.5 if bid is None else bid
    ask = ltp + 0.5 if ask is None else ask

    def fut(exp, x):
        return {
            "metadata": {"instrumentType": "Index Futures", "expiryDate": exp, "identifier": f"FUTIDXNIFTY{exp}", "lastPrice": x},
            "underlyingValue": spot,
            "marketDeptOrderBook": {
                "totalBuyQuantity": tbq,
                "totalSellQuantity": tsq,
                "bid": [{"price": bid, "quantity": bidq}],
                "ask": [{"price": ask, "quantity": askq}],
                "tradeInfo": {"tradedVolume": vol, "openInterest": oi},
            },
        }

    return {"underlyingValue": spot, "stocks": [fut("30-Dec-2099", ltp + 50), fut("30-Nov-2099", ltp),
                                                {"metadata": {"instrumentType": "Index Options", "expiryDate": "30-Nov-2099"}}]}


def profit_reading(side: str = "CALL", price: float = 25000.0, ok: bool = True, reasons=None) -> dict:
    """A live scalp reading whose PROFIT-SIDE-FIRST gate picked `side` (used to arm manual tickets in tests)."""
    other = "PUT" if side == "CALL" else "CALL"
    ev = {side: 1.8, other: -0.9}
    return {
        "signal": f"BUY {side}" if ok else "WAIT", "best": side, "price": float(price), "cost_pts": 2.0,
        "regime": "UP" if side == "CALL" else "DOWN", "ev_best": 1.8, "ev_live": 1.8, "delta": 0.5,
        "atr_pts": 10.0, "bar": "10:04", "why": [] if ok else list(reasons or ["room to target too small"]),
        "setup": {"hold": 15, "target_pts": 35.0, "stop_pts": 18.0},
        "sides": {side: {"ev": 1.8, "ev_live": 1.8, "p_win": 0.6}, other: {"ev": -0.9, "ev_live": -0.9, "p_win": 0.4}},
        "profit_gate": {"side": side, "ok": ok, "reasons": [] if ok else list(reasons or ["room to target too small"]),
                        "ev_live": 1.8, "ev_live_by_side": ev},
    }
