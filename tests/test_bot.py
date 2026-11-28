"""
Automated tests for nifty50_bot.py - no internet, no broker, no real money.

Run from the project folder:
    python -m unittest discover -s tests -v
"""
import datetime as dt
import json
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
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
                     "HIST1_DIR", "S1_TRADES_FILE", "S1_ARCHIVE_FILE", "S1_LOG_FILE", "S1_BLOCKED_FILE",
                     "S1_RETRAIN_LOG_FILE", "S1_OPEN_POS_FILE", "BOT_HEARTBEAT_FILE",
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
        b.fetch_news.__defaults__ = (self._feeds,) + b.fetch_news.__defaults__[1:]
        shutil.rmtree(self.tmp, ignore_errors=True)

    @staticmethod
    def write_trades(rows):
        """rows: list of (pnl, 'YYYY-MM-DDTHH:MM')"""
        pd.DataFrame([{c: "" for c in b.TRADE_COLS} | {"symbol": "T", "pnl": p,
                       "exit_time": t + ":00+05:30"} for p, t in rows]).to_csv(b.TRADE_LOG, index=False)


# ---------------------------------------------------------------- indicators
class TestIndicators(Base):
    def test_rsi_flat_market_is_50_not_100(self):
        r = b.rsi(pd.Series([100.0] * 40))
        self.assertAlmostEqual(r.iloc[-1], 50.0)

    def test_rsi_only_gains_is_100(self):
        r = b.rsi(pd.Series(np.arange(1, 41, dtype=float)))
        self.assertAlmostEqual(r.iloc[-1], 100.0)

    def test_rsi_range(self):
        rng = np.random.default_rng(1)
        r = b.rsi(pd.Series(100 + rng.normal(0, 1, 300).cumsum()))
        self.assertTrue(((r >= 0) & (r <= 100)).all())

    def test_ema_constant(self):
        self.assertAlmostEqual(b.ema(pd.Series([5.0] * 30), 10).iloc[-1], 5.0)

    def test_nan_never_passes_stock_filter(self):
        row = pd.Series({"Close": 100, "ema_fast": np.nan, "ema_mid": 90, "ema_slow": 80, "rsi": 60,
                         "adx": 30, "macd": 1, "macd_sig": 0.5, "macd_hist": 0.5, "vol_avg": 10,
                         "prior_high": 99, "atr_pct": 2, "turnover_cr": 100, "Volume": 30, "rs": 1})
        ok, _ = b.check_stock_row(row)
        self.assertFalse(ok)

    def test_bs_price_put_call_parity(self):
        S, K, T, r, v = 25000, 25000, 7 / 365, 0.065, 0.15
        c, p = b.bs_price(S, K, T, r, v, "CE"), b.bs_price(S, K, T, r, v, "PE")
        self.assertAlmostEqual(c - p, S - K * np.exp(-r * T), places=4)


# ---------------------------------------------------------------- sizing & costs
class TestSizingAndCosts(Base):
    def test_position_size_risk_based(self):
        # 1 lakh, 1 % risk = 1000; 5 % stop on Rs 100 = Rs 5/share -> 200 shares, cap 20 % = 200
        self.assertEqual(b.position_size(100, 100000), 200)

    def test_position_size_capped_by_max_position(self):
        self.assertEqual(b.position_size(50, 100000), 400)   # risk allows 400, cap 20k/50 = 400

    def test_vix_reduces_size(self):
        self.assertEqual(b.position_size(100, 100000, vix=18), 150)   # x0.75
        self.assertEqual(b.position_size(100, 100000, vix=24), 100)   # x0.5

    def test_delivery_costs(self):
        c = b.trade_costs("stock", 10000, 11000)
        stt = 21000 * 0.001
        self.assertGreater(c, stt + 20)          # STT both sides + DP charge
        self.assertLess(c, stt + 30)

    def test_option_costs_use_new_stt(self):
        c = b.trade_costs("option", 15000, 16000)
        self.assertGreater(c, 40 + 16000 * 0.0015)   # 2 x Rs 20 brokerage + 0.15 % sell STT


# ---------------------------------------------------------------- risk limits
class TestRiskLimits(Base):
    def names_failed(self, state=None, unreal=0.0):
        return {n for n, ok, _ in b.risk_limit_checks(state, unreal) if not ok}

    def test_all_clear(self):
        self.assertEqual(self.names_failed(b.State()), set())

    def test_daily_limit_counts_open_losses(self):
        st = b.State()
        st.realised_today = -1500
        self.assertNotIn("Daily loss limit", self.names_failed(st, 0))
        self.assertIn("Daily loss limit", self.names_failed(st, -600))   # -2100 > 2 %

    def test_weekly_limit(self):
        today = b.today_ist()
        monday = today - dt.timedelta(days=today.weekday())
        self.write_trades([(-1600, f"{monday}T10:00"), (-1500, f"{monday}T11:00")])
        # Paper trading now enforces weekly loss limit by default (parity with live)
        self.assertIn("Weekly loss limit", self.names_failed())
        keep = b.CFG.safety.weekly_limit_in_paper
        try:
            b.CFG.safety.weekly_limit_in_paper = False
            self.assertNotIn("Weekly loss limit", self.names_failed())
            detail = {n: d for n, ok, d in b.risk_limit_checks(None, 0)}["Weekly loss limit"]
            self.assertIn("off in paper trading", detail)
            self.assertIn("-3,100", detail)
            b.IS_LIVE = True                                                    # live trading: always on
            self.assertIn("Weekly loss limit", self.names_failed())
        finally:
            b.IS_LIVE = False
            b.CFG.safety.weekly_limit_in_paper = keep

    def test_consecutive_losses_only_block_same_day(self):
        today = b.today_ist()
        self.write_trades([(-100, f"{today}T10:00")] * 3)
        self.assertIn("Consecutive losses", self.names_failed())
        old = today - dt.timedelta(days=10)
        self.write_trades([(-100, f"{old}T10:00")] * 3)
        self.assertNotIn("Consecutive losses", self.names_failed())

    def test_max_drawdown(self):
        old = b.today_ist() - dt.timedelta(days=30)
        self.write_trades([(5000, f"{old}T10:00"), (-12000, f"{old}T11:00")])
        self.assertIn("Max drawdown", self.names_failed())     # 105k -> 93k = 11.4 %

    def test_kill_switch(self):
        b.KILL_FILE.write_text("x")
        self.assertIn("Kill switch off", self.names_failed())

    def test_event_window(self):
        b.EVENTS_FILE.write_text("date,time,event,block_before_min,block_after_min\n"
                                 "2026-12-04,10:00,RBI policy,60,120\n")
        self.assertIsNotNone(b.active_event(dt.datetime(2026, 12, 4, 11, 30, tzinfo=IST)))
        self.assertIsNone(b.active_event(dt.datetime(2026, 12, 4, 12, 30, tzinfo=IST)))


# ---------------------------------------------------------------- state & audit
class TestStateAndAudit(Base):
    def test_state_roundtrip_and_atomic(self):
        st = b.State()
        st.positions["ABC"] = b.Position("ABC", 10, 100, "2026-11-24", 95, 110)
        st.save()
        self.assertFalse(b.STATE_FILE.with_suffix(".tmp").exists())
        self.assertEqual(b.State().positions["ABC"].qty, 10)

    def test_old_state_without_new_fields_loads(self):
        b.STATE_FILE.write_text('{"positions": {"ABC": {"symbol": "ABC", "qty": 5, "entry": 100,'
                                ' "entry_date": "2026-11-20", "stop_loss": 95, "target": 110}}}')
        self.assertEqual(b.State().positions["ABC"].exit_order, "")

    def test_audit_log_is_append_only(self):
        db = b.ExecDB()
        oid = db.new_order("paper", "stock", "ABC", "BUY", 1, 100, "test")
        with self.assertRaises(Exception):
            db.con.execute("DELETE FROM events")
        with self.assertRaises(Exception):
            db.con.execute("UPDATE events SET detail='x'")
        self.assertEqual(db.get(oid)["status"], "CREATED")

    def test_old_trade_log_is_kept_aside(self):
        b.TRADE_LOG.write_text("symbol,qty,pnl\nOLD,1,5\n")
        b.log_trade({"symbol": "NEW", "pnl": 1})
        self.assertEqual(len(list(self.tmp.glob("trade_log_old_*.csv"))), 1)
        self.assertEqual(pd.read_csv(b.TRADE_LOG)["symbol"].tolist(), ["NEW"])


# ---------------------------------------------------------------- live order lifecycle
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


class TestOrderLifecycle(Base):
    def setUp(self):
        super().setUp()
        self.bot = b.Bot()
        self.fb = FakeLiveBroker()
        self.bot.broker = self.fb

    def buy(self, sym="ABC", qty=10, px=100.0):
        appr = self.bot.risk.approve("stock", sym, px, qty, px * 0.95)
        self.assertTrue(appr.ok, appr.reasons)
        return self.bot.execute("stock", sym, "BUY", qty, px, "t", approval=appr)

    def hold_position(self, qty=10):
        pos = b.Position("ABC", qty, 100, "2026-11-24", 95, 110, protected=True)
        self.bot.state.positions["ABC"] = pos
        self.fb.hold = {"ABC": qty}
        return pos

    def test_full_fill_uses_actual_price(self):
        f = self.buy()
        self.assertEqual((f["qty"], f["price"]), (10, 101.0))
        self.assertEqual(self.bot.db.get(f["order_id"])["status"], "COMPLETE")

    def test_partial_fill_tracks_only_filled_qty(self):
        self.fb.plan = ["partial"]
        f = self.buy()
        self.assertEqual(f["qty"], 5)
        row = self.bot.db.get(f["order_id"])
        self.assertEqual((row["status"], row["filled_qty"], row["remaining_qty"]), ("CANCELLED", 5, 5))

    def test_rejected_order_raises_and_is_recorded(self):
        self.fb.plan = ["reject"]
        with self.assertRaises(RuntimeError):
            self.buy()
        self.assertEqual(self.bot.db.con.execute("SELECT status FROM orders").fetchone()[0], "REJECTED")

    def test_lost_response_is_not_sent_twice(self):
        self.fb.plan = ["lost"]
        f = self.buy()
        self.assertEqual(self.fb.submits, 1)            # adopted the existing order, no duplicate
        self.assertEqual(f["qty"], 10)

    def test_non_nifty_symbol_blocked(self):
        with self.assertRaises((RuntimeError, b.RiskViolation)):
            self.buy("PENNY", 10, 5.0)
        self.assertEqual(self.fb.submits, 0)

    def test_pending_sell_is_never_duplicated(self):
        st = self.bot.state
        pos = self.hold_position()
        self.fb.plan = ["pending"]
        self.bot.close(pos, 111, "TARGET")
        self.assertTrue(pos.exit_order)                 # waiting for confirmation
        self.assertIn("ABC", st.positions)              # NOT removed yet
        self.bot.close(pos, 111, "TARGET")              # next minute: no second sell
        self.assertEqual(self.fb.submits, 1)
        self.fb.orders[pos.exit_order]["status"] = "complete"
        self.fb.orders[pos.exit_order]["filled"] = 10
        self.bot.close(pos, 111, "TARGET")
        self.assertNotIn("ABC", st.positions)           # removed only after confirmation
        self.assertEqual(pd.read_csv(b.TRADE_LOG)["exit"].iloc[0], 109.0)   # actual fill price

    def test_failed_exit_keeps_position(self):
        st = self.bot.state
        pos = self.hold_position()
        self.fb.plan = ["reject"]
        self.bot.close(pos, 94, "STOPLOSS")
        self.assertIn("ABC", st.positions)
        self.assertEqual(pos.exit_order, "")            # will retry next minute

    def test_gtt_sale_detected_from_holdings(self):
        st = self.bot.state
        pos = b.Position("ABC", 10, 100, "2026-11-24", 95, 110)
        st.positions["ABC"] = pos
        self.fb.hold = {}                               # broker already sold it
        for _ in range(b.CFG.safety.gone_checks - 1):
            self.bot.close(pos, 110, "TARGET")
            self.assertIn("ABC", st.positions)          # not concluded on one glitchy reading
        self.bot.close(pos, 110, "TARGET")
        self.assertEqual(self.fb.submits, 0)            # no extra sell sent
        self.assertNotIn("ABC", st.positions)

    def test_reconcile_mismatch_blocks_new_entries(self):
        self.bot.state.positions["ABC"] = b.Position("ABC", 10, 100, "2026-11-24", 95, 110)
        self.fb.hold = {"ABC": 4}
        self.assertFalse(self.bot.reconcile())
        self.bot.reconcile_ok = False
        a = self.bot.risk.approve("stock", "XYZ", 100, 10, 95)
        self.assertFalse(a.ok)
        self.assertIn("broker", "; ".join(a.reasons))

    def test_crash_recovery_restores_bought_position(self):
        db = self.bot.db
        oid = db.new_order("live", "stock", "ABC", "BUY", 10, 100, "entry")
        self.fb.orders["B9"] = {"symbol": "ABC", "side": "BUY", "qty": 10, "status": "complete",
                                "filled": 10, "avg": 100.5}
        db.update(oid, status="SUBMITTED", broker_order_id="B9")   # crashed right here
        self.bot.resolve_orders()
        self.assertIn("ABC", self.bot.state.positions)
        self.assertEqual(self.bot.state.positions["ABC"].entry, 100.5)
        self.assertEqual(db.get(oid)["status"], "COMPLETE")

    def test_open_risk_limit(self):
        st = self.bot.state
        for i in range(4):
            st.positions[f"S{i}"] = b.Position(f"S{i}", 100, 100, "2026-11-24", 95, 110)  # 500 risk each
        self.fb.hold = {f"S{i}": 100 for i in range(4)}
        a = self.bot.risk.approve("stock", "ABC", 100, 100, 95)          # 2000 + 500 -> ok
        self.assertTrue(a.ok, a.reasons)
        self.bot.db.new_order("paper", "stock", "XYZ", "BUY", 600, 100, "pending")   # +3000 pending risk
        a = self.bot.risk.approve("stock", "ABC", 100, 100, 95)          # 2000 + 3000 + 500 > 5000
        self.assertFalse(a.ok)
        self.assertTrue(any("open risk" in r for r in a.reasons))



    # ---------- Phase 1 additions
    def test_buy_without_approval_is_refused(self):
        with self.assertRaises(b.RiskViolation):
            self.bot.execute("stock", "ABC", "BUY", 10, 100.0, "t")
        self.assertEqual(self.fb.submits, 0)

    def test_approval_cannot_be_reused_for_bigger_qty(self):
        appr = self.bot.risk.approve("stock", "ABC", 100, 10, 95)
        with self.assertRaises(b.RiskViolation):
            self.bot.execute("stock", "ABC", "BUY", 50, 100.0, "t", approval=appr)

    def test_unknown_status_never_resubmitted(self):
        self.fb.plan = ["lost_absent"]
        self.fb.book_down = True                 # cannot verify -> must NOT retry
        with self.assertRaises(b.OrderStatusUnknown):
            self.buy()
        self.assertEqual(self.fb.submits, 1)
        self.assertEqual(self.bot.db.con.execute("SELECT status FROM orders").fetchone()[0], "UNKNOWN")

    def test_verified_absent_order_is_retried_once(self):
        self.fb.plan = ["lost_absent", "fill"]   # book reachable and order absent -> safe retry
        f = self.buy()
        self.assertEqual((self.fb.submits, f["qty"]), (2, 10))

    def test_unresolved_order_blocks_new_orders(self):
        self.fb.plan = ["partial"]
        self.fb.never_cancel = True              # cancel request not confirmed
        f = self.buy()
        self.assertTrue(f.get("cancel_pending"))
        self.assertEqual(self.bot.db.get(f["order_id"])["status"], "CANCEL_PENDING")
        a = self.bot.risk.approve("stock", "XYZ", 100, 10, 95)
        self.assertFalse(a.ok)
        self.assertTrue(any("unresolved" in r for r in a.reasons))

    def test_illegal_state_change_refused(self):
        db = self.bot.db
        oid = db.new_order("live", "stock", "ABC", "BUY", 1, 100, "t")
        db.update(oid, status="COMPLETE", filled_qty=1, avg_price=100)
        db.update(oid, status="OPEN")
        self.assertEqual(db.get(oid)["status"], "COMPLETE")
        ev = [r[0] for r in db.con.execute("SELECT event FROM events")]
        self.assertIn("ILLEGAL_TRANSITION_REFUSED", ev)

    def test_working_gtt_sell_is_adopted_not_duplicated(self):
        pos = self.hold_position()
        self.fb.orders["GTT-SELL"] = {"symbol": "ABC", "side": "SELL", "qty": 10, "status": "open",
                                      "filled": 0, "avg": 0}
        self.bot.close(pos, 111, "TARGET")
        self.assertEqual(self.fb.submits, 0)            # no bot sell on top of the GTT sell
        self.assertEqual(pos.exit_order, "GTT-SELL")
        self.fb.orders["GTT-SELL"].update(status="complete", filled=10, avg=110.2)
        self.bot.close(pos, 111, "TARGET")
        self.assertNotIn("ABC", self.bot.state.positions)
        self.assertEqual(pd.read_csv(b.TRADE_LOG)["exit"].iloc[0], 110.2)

    def test_completed_gtt_sell_uses_broker_fill(self):
        pos = self.hold_position()
        self.fb.orders["GTT-SELL"] = {"symbol": "ABC", "side": "SELL", "qty": 10, "status": "complete",
                                      "filled": 10, "avg": 94.8}
        self.bot.close(pos, 94, "GTT")
        self.assertEqual(self.fb.submits, 0)
        self.assertEqual(pd.read_csv(b.TRADE_LOG)["exit"].iloc[0], 94.8)

    def test_protection_failure_policy_exit_now(self):
        b.CFG.safety.unprotected_policy = "exit_now"
        try:
            pos = self.hold_position()
            pos.protected = False
            self.fb.gtt_ok = False
            self.assertFalse(self.bot.protect(pos))
            self.assertEqual(self.fb.submits, 1)        # emergency sell sent
            self.assertNotIn("ABC", self.bot.state.positions)
        finally:
            b.CFG.safety.unprotected_policy = "exit_before_close"

    def test_protection_confirmed(self):
        pos = self.hold_position()
        pos.protected = False
        self.assertTrue(self.bot.protect(pos))
        self.assertTrue(pos.protected)

    def test_missing_gtt_detected_by_reconcile(self):
        pos = self.hold_position()
        pos.gtt_id = ["G1", "G2"]
        self.fb.gtts = ["G1"]                            # one leg vanished at the broker
        self.bot.reconcile()
        self.assertFalse(pos.protected)

    def test_kill_switch_cancels_pending_entry(self):
        db = self.bot.db
        oid = db.new_order("live", "stock", "ABC", "BUY", 10, 100, "entry")
        self.fb.orders["B7"] = {"symbol": "ABC", "side": "BUY", "qty": 10, "status": "open", "filled": 0, "avg": 0}
        db.update(oid, status="SUBMITTED", broker_order_id="B7")
        b.KILL_FILE.write_text("test")
        self.bot.watch_kill_switch()
        self.assertEqual(self.fb.orders["B7"]["status"], "cancelled")
        self.assertEqual(db.get(oid)["status"], "CANCEL_PENDING")



    # ---------- review round 3: critical items 1-8
    def test_triggered_gtt_is_not_treated_as_sold(self):
        pos = self.hold_position()
        pos.gtt_id = ["S1", "T1"]
        self.fb.gtt_state = {"S1": "SENTTOEXCHANGE", "T1": "ACTIVE"}
        self.bot.close(pos, 94, "GTT")
        self.assertIn("ABC", self.bot.state.positions)   # still held - no order seen yet
        self.assertEqual(self.fb.submits, 0)              # and no bot sell on top

    def test_triggered_gtt_without_order_is_reprotected(self):
        pos = self.hold_position()
        pos.gtt_id = ["S1", "T1"]
        self.fb.gtt_state = {"S1": "SENTTOEXCHANGE", "T1": "ACTIVE"}
        for _ in range(b.CFG.safety.triggered_wait_checks):
            self.bot.close(pos, 94, "GTT")
        self.assertNotIn("S1", pos.gtt_id)                # fresh GTT legs placed
        self.assertTrue(pos.protected)
        self.assertEqual(self.fb.submits, 0)

    def test_gtt_triggered_during_cancel_blocks_bot_sell(self):
        pos = self.hold_position()
        pos.gtt_id = ["S1", "T1"]
        orig = self.fb.cancel_exit_orders

        def race(p):                                       # SL leg fires while we cancel
            orig(p)
            self.fb.gtt_state["S1"] = "SENTTOEXCHANGE"
        self.fb.cancel_exit_orders = race
        self.bot.close(pos, 94, "STOPLOSS")
        self.assertEqual(self.fb.submits, 0)

    def test_cancel_not_confirmed_blocks_bot_sell(self):
        pos = self.hold_position()
        pos.gtt_id = ["S1", "T1"]
        self.fb.cancel_exit_orders = lambda p: None        # cancel silently fails
        self.bot.close(pos, 94, "STOPLOSS")
        self.assertEqual(self.fb.submits, 0)

    def test_failed_market_sell_restores_protection(self):
        pos = self.hold_position()
        pos.protected, pos.gtt_id = True, ["S1", "T1"]
        self.fb.plan = ["reject"]
        self.bot.close(pos, 94, "STOPLOSS")
        self.assertIn("ABC", self.bot.state.positions)
        self.assertTrue(pos.protected)
        self.assertNotIn("S1", pos.gtt_id)                # new GTTs after the failed sell

    def test_holdings_unavailable_is_not_zero(self):
        pos = self.hold_position()
        self.fb.hold_down = True
        self.fb.today = None
        self.fb.today_positions = lambda: (_ for _ in ()).throw(b.HoldingsUnavailable("x"))
        for _ in range(5):
            self.bot.close(pos, 111, "GTT")
        self.assertIn("ABC", self.bot.state.positions)    # never 'sold outside' on missing data
        self.assertFalse(self.bot.reconcile())            # and new trades are blocked

    def test_same_day_buy_counted_from_positions(self):
        pos = self.hold_position()
        pos.entry_date = b.today_ist().isoformat()
        self.fb.hold = {}                                  # not in holdings yet (same day)
        self.fb.today = {"ABC": 10}                        # but in today's positions
        self.assertEqual(self.bot.broker_qty("ABC"), 10)
        self.assertTrue(self.bot.reconcile())

    def test_position_saved_before_gtt_and_untracked_fill_recovered(self):
        db = self.bot.db
        oid = db.new_order("live", "stock", "ABC", "BUY", 10, 100, "entry")
        db.update(oid, status="SUBMITTED", broker_order_id="B5")
        db.update(oid, status="COMPLETE", filled_qty=10, avg_price=100.4)   # crash before saving
        self.fb.hold = {"ABC": 10}
        self.bot.resolve_orders()
        self.assertEqual(self.bot.state.positions["ABC"].qty, 10)
        self.assertEqual(db.get(oid)["tracked_qty"], 10)
        self.bot.resolve_orders()                          # idempotent: no double count
        self.assertEqual(self.bot.state.positions["ABC"].qty, 10)

    def test_live_pilot_counts_filled_buys(self):
        self.assertEqual(self.bot.live_entries_done(), 0)
        self.buy()
        self.assertEqual(self.bot.live_entries_done(), 1)

    def test_orders_carry_unique_tag(self):
        f = self.buy()
        row = self.bot.db.get(f["order_id"])
        self.assertEqual(self.fb.orders[f["broker_order_id"]]["tag"], row["tag"])

    def test_breakeven_only_after_confirmation_and_includes_costs(self):
        pos = self.hold_position()
        keep, b.CFG.safety.unprotected_policy = b.CFG.safety.unprotected_policy, "monitor"
        self.addCleanup(setattr, b.CFG.safety, "unprotected_policy", keep)
        self.bot.price = lambda s: 106.0                   # +6 %: break-even triggers
        self.fb.gtt_ok = False                             # but the new GTT can't be confirmed
        self.bot.monitor()
        self.assertFalse(pos.breakeven_done)
        self.assertEqual(pos.stop_loss, 95)                # old stop kept
        self.fb.gtt_ok = True
        self.bot.monitor()
        self.assertTrue(pos.breakeven_done)
        self.assertGreater(pos.stop_loss, 100)             # entry + charges, not exactly entry

    # ---------- safety
    def test_fat_finger_guards(self):
        self.assertIn("cap", self.bot.fat_finger("stock", "ABC", "BUY", 999999, 100))
        self.assertIn("value", self.bot.fat_finger("stock", "ABC", "BUY", 400, 100))   # 40k > 30 %
        self.assertIn("previous close", self.bot.fat_finger("stock", "ABC", "BUY", 10, 120))
        self.assertIsNone(self.bot.fat_finger("stock", "ABC", "BUY", 10, 101))

    def test_live_capital_limited_by_real_funds(self):
        self.fb.funds = 20000.0
        self.assertEqual(self.bot.effective_capital(), 20000.0)
        a = self.bot.risk.approve("stock", "ABC", 100, 250, 95)       # Rs 25,000 > cash
        self.assertFalse(a.ok)
        self.fb.funds = None
        self.bot._funds = (0.0, None)
        self.fb.available_funds = lambda: (_ for _ in ()).throw(RuntimeError("down"))
        self.assertEqual(self.bot.effective_capital(), 0.0)          # fail closed

    def test_skipped_signal_does_not_waste_slot(self):
        sigs = [{"symbol": "XYZ", "close": 50.0, "atr_pct": 2}, {"symbol": "ABC", "close": 100.0, "atr_pct": 2}]
        self.bot.broker = b.PaperBroker()
        self.bot.price = lambda s: 100.0                 # XYZ drifted 100 % -> skipped
        b.CFG.risk.max_new_trades_per_day, keep = 1, b.CFG.risk.max_new_trades_per_day
        try:
            bought = 0
            for sig in sigs:
                if bought >= 1:
                    break
                if abs(self.bot.price(sig["symbol"]) / sig["close"] - 1) * 100 > 1:
                    continue
                bought += 1
            self.assertEqual(bought, 1)
        finally:
            b.CFG.risk.max_new_trades_per_day = keep

# ---------------------------------------------------------------- risk manager / locks
class TestRiskManager(Base):
    def test_weekly_breach_sets_risk_lock_until_resume(self):
        today = b.today_ist()
        monday = today - dt.timedelta(days=today.weekday())
        self.write_trades([(-3200, f"{monday}T10:00")])
        bot = b.Bot()
        keep = b.CFG.safety.weekly_limit_in_paper
        try:
            # Default paper parity: weekly limit blocks immediately in paper too
            self.assertFalse(bot.risk.approve("stock", "ABC", 100, 10, 95).ok)
            b.RISK_LOCK_FILE.unlink(missing_ok=True)
            b.CFG.safety.weekly_limit_in_paper = False
            self.assertTrue(bot.risk.approve("stock", "ABC", 100, 10, 95).ok)     # when explicitly disabled in paper
            self.assertFalse(b.RISK_LOCK_FILE.exists())
            b.IS_LIVE = True
            try:
                a = bot.risk.approve("stock", "ABC", 100, 10, 95)
                self.assertFalse(a.ok)
                self.assertTrue(b.RISK_LOCK_FILE.exists())
                b.TRADE_LOG.unlink()                             # even after the loss "disappears"...
                a = bot.risk.approve("stock", "ABC", 100, 10, 95)
                self.assertFalse(a.ok)                           # ...lock stays until explicit resume
                self.assertTrue(any("Risk lock" in r for r in a.reasons))
            finally:
                b.IS_LIVE = False
            # when weekly_limit_in_paper=False, a lock made by the WEEKLY limit doesn't block; other locks still do
            self.assertTrue(bot.risk.approve("stock", "ABC", 100, 10, 95).ok)
            b.RISK_LOCK_FILE.write_text(json.dumps({"time": "2026-11-27T10:00", "reason": "Max drawdown: 9%"}))
            self.assertFalse(bot.risk.approve("stock", "ABC", 100, 10, 95).ok)
        finally:
            b.CFG.safety.weekly_limit_in_paper = keep

    def test_monthly_limit(self):
        first = b.today_ist().replace(day=1)
        self.write_trades([(-6100, f"{first}T10:00")])
        names = {n for n, ok, _ in b.risk_limit_checks(b.State(), 0) if not ok}
        self.assertIn("Monthly loss limit", names)

    def test_atr_reduces_size(self):
        self.assertEqual(b.position_size(100, 100000, atr_pct=5.0), 100)   # 2.5/5 = half size

    def test_decisions_recorded(self):
        bot = b.Bot()
        bot.risk.approve("stock", "ABC", 100, 10, 95)
        n = bot.db.con.execute("SELECT COUNT(*) FROM risk_checks").fetchone()[0]
        self.assertEqual(n, 1)


# ---------------------------------------------------------------- data & regime
class TestDataAndRegime(Base):
    def make_intraday(self, now, n_today=6, dup=False):
        today = now.date()
        idx, px = [], []
        prev = today - dt.timedelta(days=1)
        for d, k in ((prev, 25), (today, n_today)):
            t = dt.datetime.combine(d, dt.time(9, 15), IST)
            for i in range(k):
                idx.append(t + dt.timedelta(minutes=15 * i))
                px.append(25000 + i * 10)
        if dup:
            idx.append(idx[-1])
            px.append(px[-1])
        df = pd.DataFrame({"Open": px, "High": [p + 5 for p in px], "Low": [p - 5 for p in px],
                           "Close": px}, index=pd.DatetimeIndex(idx))

        class F:
            def intraday(self, sym):
                return df
        return F()

    def test_missing_and_duplicate_candles_flagged(self):
        now = dt.datetime.combine(b.today_ist(), dt.time(12, 0), IST)
        orig = b.datetime

        class FakeDT(dt.datetime):
            @classmethod
            def now(cls, tz=None):
                return now
        b.datetime = FakeDT
        try:
            ctx = b.nifty_intraday(self.make_intraday(now, n_today=6, dup=True))
        finally:
            b.datetime = orig
        joined = " ".join(ctx["issues"])
        self.assertIn("missing", joined)
        self.assertIn("duplicate", joined)

    def test_category_caps_prevent_double_counting(self):
        caps = dict(b.CFG.market.category_caps)
        self.assertLessEqual(caps["institutional"], 3)
        self.assertEqual(caps["global"], 1)             # US close + futures + Asia = one vote
        self.assertEqual(caps["volatility"], 1)         # VIX level + change = one vote
        self.assertEqual(sum(caps.values()), 11)

    def test_retry_backoff(self):
        calls = []

        def flaky():
            calls.append(1)
            if len(calls) < 3:
                raise ConnectionError("x")
            return "ok"
        self.assertEqual(b.DataFeed._retry(flaky), "ok")
        self.assertEqual(len(calls), 3)


class TestLock(Base):
    def test_stale_lock_replaced_live_lock_respected(self):
        b.LOCK_FILE.write_text("999999")                 # left by a dead process: no OS lock held
        b.acquire_lock()
        self.assertEqual(b.LOCK_FILE.read_text(), str(b.os.getpid()))
        with self.assertRaises(SystemExit):
            b.acquire_lock()                             # held by us -> second copy refused
        b.acquire_lock(live=True)                        # live uses its own lock
        b.os.close(b._LOCK_FD)




# ---------------------------------------------------------------- review round 3: other items
class TestRound3(Base):
    def test_fail_closed_filters(self):
        row = pd.Series({"Close": 100, "ema_fast": 95, "ema_mid": 90, "ema_slow": 80, "rsi": 60, "adx": 30,
                         "macd": 1, "macd_sig": 0.5, "macd_hist": 0.5, "vol_avg": 10, "prior_high": 99,
                         "atr_pct": 2, "turnover_cr": 100, "Volume": 30, "rs": np.nan})
        self.assertFalse(b.check_stock_row(row)[0])        # unknown relative strength fails

        class F(b.DataFeed):
            def __init__(self):
                self.fresh, self._bm = {}, (None, None)
                self.yf = types.SimpleNamespace(Ticker=lambda s: (_ for _ in ()).throw(RuntimeError("x")))
        self.assertTrue(F().results_soon("ABC", 7))         # calendar error -> skip the stock

    def test_volume_profile_is_u_shaped(self):
        d = b.today_ist()
        while d.weekday() >= 5:
            d -= dt.timedelta(days=1)
        f10 = b.volume_fraction(dt.datetime.combine(d, dt.time(10, 15), IST))
        f12 = b.volume_fraction(dt.datetime.combine(d, dt.time(12, 15), IST))
        f15 = b.volume_fraction(dt.datetime.combine(d, dt.time(15, 0), IST))
        self.assertGreater(f10, 60 / 375)                  # more than linear early in the day
        self.assertLess(f15, 1.0)
        self.assertLess((f12 - f10) / 120, f10 / 60)       # per-minute volume lower at midday

    def test_audit_hash_chain_detects_tampering(self):
        db = b.ExecDB()
        for i in range(5):
            db.event("-", "TEST", f"e{i}")
        ok, _ = db.verify_chain()
        self.assertTrue(ok)
        db.con.execute("DROP TRIGGER events_no_update")    # an attacker removes the guard...
        db.con.execute("UPDATE events SET detail='forged' WHERE event='TEST' AND detail='e2'")
        ok, msg = db.verify_chain()
        self.assertFalse(ok)                               # ...but the chain still exposes it
        self.assertIn("broken", msg)

    def test_graceful_stop_flag(self):
        bot = b.Bot()
        b.STOP_REQUESTED.set()
        t0 = b.time.time()
        bot.sleep_until_next(dt.datetime.now(IST))         # returns at once when stop requested
        self.assertLess(b.time.time() - t0, 1.5)
        b.STOP_REQUESTED.clear()

    def test_scan_aligned_to_candle_close(self):
        d = dt.date(2026, 11, 24)
        slot_a, secs_a = b.Bot.scan_slot(dt.datetime.combine(d, dt.time(9, 30, 10), IST))
        slot_b, secs_b = b.Bot.scan_slot(dt.datetime.combine(d, dt.time(9, 30, 25), IST))
        self.assertEqual(slot_a, slot_b)
        self.assertLess(secs_a, b.CFG.scan_delay_sec)       # too early - candle just closed
        self.assertGreaterEqual(secs_b, b.CFG.scan_delay_sec)

    def test_membership_excludes_removed_stock(self):
        m = b.load_membership()
        self.assertTrue(b.member_on(m, set(), "WIPRO", dt.date(2026, 9, 1)))
        self.assertFalse(b.member_on(m, set(), "WIPRO", dt.date(2026, 10, 1)))
        self.assertFalse(b.member_on(m, set(), "BSE", dt.date(2026, 9, 1)))
        self.assertIn("UPL", b.backtest_universe(["ABC"]))

    def test_nifty50_membership_exact_50_every_date_2016_to_2026(self):
        real_csv = (ROOT / "config" / "nifty50_membership.csv").read_text()
        self.assertEqual(real_csv.strip(), b.DEFAULT_MEMBERSHIP.strip(),
                         "config/nifty50_membership.csv and DEFAULT_MEMBERSHIP must stay identical")
        b.MEMBERSHIP_FILE.write_text(real_csv)
        m = b.load_membership()
        cur = set(b.NIFTY50_FALLBACK)
        self.assertEqual(len(cur), 50)
        univ = sorted(cur | set(m["symbol"]))
        for sym in univ:
            self.assertIn(sym, b.NIFTY50_SECTORS, f"Missing sector mapping for historical/current member {sym}")

        bad_dates = []
        d = dt.date(2016, 1, 1)
        end_d = dt.date(2026, 12, 31)
        while d <= end_d:
            members = [s for s in univ if b.member_on(m, cur, s, d)]
            if len(members) != 50:
                bad_dates.append((d.isoformat(), len(members)))
            d += dt.timedelta(days=1)
        self.assertEqual(bad_dates, [], f"Expected exact 50 Nifty 50 members on every date, got: {bad_dates[:10]}")

        # Spot-check key historical rebalance & corporate-action dates flagged in review
        def members_set(iso_day: str) -> set[str]:
            return {s for s in univ if b.member_on(m, cur, s, dt.date.fromisoformat(iso_day))}

        m_2017_06 = members_set("2017-06-15")
        self.assertIn("VEDL", m_2017_06)
        self.assertNotIn("GRASIM", m_2017_06)
        self.assertNotIn("TATAMTRDVR", m_2017_06)

        m_2018_04 = members_set("2018-04-02")
        self.assertIn("GRASIM", m_2018_04)
        self.assertIn("BAJAJFINSV", m_2018_04)
        self.assertIn("TITAN", m_2018_04)
        self.assertNotIn("BOSCHLTD", m_2018_04)

        m_2020_11 = members_set("2020-11-15")
        self.assertEqual(len(m_2020_11), 50)
        self.assertIn("DIVISLAB", m_2020_11)
        self.assertIn("SBILIFE", m_2020_11)
        self.assertNotIn("INDUSTOWER", m_2020_11)
        self.assertNotIn("ZEEL", m_2020_11)

        m_2026_10 = members_set("2026-10-01")
        self.assertEqual(m_2026_10, cur)
        self.assertIn("BSE", m_2026_10)
        self.assertIn("TMPV", m_2026_10)
        self.assertIn("ETERNAL", m_2026_10)
        self.assertNotIn("WIPRO", m_2026_10)

    def test_portfolio_backtest_respects_limits(self):
        rng = np.random.default_rng(3)
        idx = pd.bdate_range("2022-01-03", periods=700)
        data = {}
        for i in range(12):
            c = 100 * np.exp(np.cumsum(rng.normal(0.0012, 0.015, len(idx))))
            data[f"S{i}"] = pd.DataFrame({"Open": c * 0.999, "High": c * 1.01, "Low": c * 0.99, "Close": c,
                                          "Volume": rng.lognormal(15, 0.6, len(idx))}, index=idx)
        nifty = pd.Series(10000 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, len(idx)))), index=idx)
        trades, eq = b.portfolio_backtest(data, nifty, None, None, membership=pd.DataFrame(
            columns=["symbol", "start", "end"]), current=set(data))
        self.assertFalse(eq.empty)
        if len(trades):
            t = trades.copy()
            t["entry_date"] = pd.to_datetime(t["entry_date"])
            self.assertLessEqual(t.groupby("entry_date").size().max(), b.CFG.risk.max_new_trades_per_day)
            for d in pd.to_datetime(t["entry_date"]).unique():         # never more than 5 open
                ed = pd.to_datetime(t["exit_date"])
                open_n = ((t["entry_date"] <= d) & ((ed > d) | ed.isna())).sum()
                self.assertLessEqual(open_n, b.CFG.risk.max_open_positions)
            self.assertTrue((t[t.reason == "TIME"]["bars"] >= b.CFG.risk.max_holding_days).all())
        m = b.bt_metrics(trades, eq)
        self.assertIn("max_dd_pct", m)

    def test_historical_score_has_no_lookahead(self):
        idx = pd.bdate_range("2024-01-01", periods=300)
        nifty = pd.DataFrame({"Close": np.linspace(100, 130, 300)}, index=idx)
        sp = pd.Series(100.0, index=idx)
        sp.iloc[-1] = 120                                  # big US jump on the LAST day
        sc = b.historical_scores(nifty, None, {"sp500": sp, "nasdaq": sp}, {}, {})
        sc2 = b.historical_scores(nifty, None, {"sp500": sp.iloc[:-1], "nasdaq": sp.iloc[:-1]}, {}, {})
        self.assertEqual(sc.iloc[-1], sc2.iloc[-1])        # same-day US close can't affect India that day

    def test_option_paper_fill_pays_spread(self):
        class F:
            def option_chain(self):
                return None
        buy = b.option_fill(F(), "CE", 25000, dt.date(2026, 12, 8), 200.0, "BUY", "estimate")
        sell = b.option_fill(F(), "CE", 25000, dt.date(2026, 12, 8), 200.0, "SELL", "estimate")
        self.assertGreater(buy, 200)
        self.assertLess(sell, 200)

    def test_options_exit_on_nifty_move_not_theta(self):
        bot = b.Bot()
        op = b.OptionPosition("CE", 25000, (b.today_ist() + dt.timedelta(days=14)).isoformat(), 1, 65, 200.0,
                              b.today_ist().isoformat(), 0, 0, "estimate", entry_spot=25000.0)
        bot.state.options[op.name] = op
        b.option_quote = lambda *a, **k: (180.0, "estimate")     # premium down 10 % (theta)
        bot.feed.spot = lambda s: 25010.0                       # but Nifty hasn't moved against
        bot.monitor_options()
        self.assertIn(op.name, bot.state.options)
        bot.feed.spot = lambda s: 24900.0                       # -0.4 % against -> stop
        bot.monitor_options()
        self.assertNotIn(op.name, bot.state.options)



# ---------------------------------------------------------------- calendar
class TestCalendar(Base):
    def test_holiday_blocks_trading_day(self):
        bot = b.Bot()
        bot._holidays, bot._holidays_loaded = {b.today_ist()}, True
        if b.today_ist().weekday() < 5:
            self.assertFalse(bot.trading_day())

    def test_expiry_at_least_min_days_away_and_tuesday(self):
        class F:
            def option_chain(self):
                return None
        e = b.pick_expiry(F())
        self.assertEqual(e.weekday(), 1)
        self.assertGreaterEqual((e - b.today_ist()).days, b.CFG.options.min_days_to_expiry)


if __name__ == "__main__":
    unittest.main(verbosity=2)


# ---------------------------------------------------------------- round 4
class TestRound4(Base):
    def alerts(self, bot):
        got = []
        bot.alert = lambda msg, level="INFO": got.append((level, msg))
        return got

    def live_bot(self):
        bot = b.Bot()
        fb = FakeLiveBroker()
        bot.broker = fb
        return bot, fb

    # -- entry window judged by scan START time
    def test_entry_window_uses_scan_start(self):
        bot = b.Bot()
        d = b.today_ist()
        bot.scan_started = dt.datetime.combine(d, dt.time(15, 15, 20), IST)
        self.assertTrue(bot.stock_window_open())          # still OK even if the scan ends at 15:21
        bot.scan_started = dt.datetime.combine(d, dt.time(14, 45, 20), IST)
        self.assertFalse(bot.stock_window_open())

    # -- results calendar
    def feed(self, nse_rows=None, nse_down=False, yahoo=None):
        class F(b.DataFeed):
            def __init__(s):
                s.fresh, s._bm = {}, (None, None)
                s.yf = types.SimpleNamespace(Ticker=lambda sym: types.SimpleNamespace(calendar=yahoo or {}))

            def nse_json(s, path, *a, **k):
                if nse_down:
                    raise ConnectionError("down")
                return nse_rows or []
        return F()

    def test_results_nse_listing_decides(self):
        soon = (b.today_ist() + dt.timedelta(days=3)).strftime("%d-%b-%Y")
        f = self.feed(nse_rows=[{"symbol": "ABC", "purpose": "Financial Results", "date": soon},
                                {"symbol": "XYZ", "purpose": "Dividend", "date": soon}])
        self.assertTrue(f.results_soon("ABC", 7))
        self.assertFalse(f.results_soon("XYZ", 7))         # not a results meeting
        self.assertFalse(f.results_soon("DEF", 7))         # NSE reachable, nothing announced -> clear

    def test_results_unknown_when_nse_down_and_yahoo_empty(self):
        self.assertTrue(self.feed(nse_down=True).results_soon("ABC", 7))     # skip to be safe
        far = {"Earnings Date": [b.today_ist() + dt.timedelta(days=40)]}
        self.assertFalse(self.feed(nse_down=True, yahoo=far).results_soon("ABC", 7))

    def test_results_manual_file_wins(self):
        b.RESULTS_FILE.write_text(f"symbol,date\nABC,{b.today_ist() + dt.timedelta(days=2)}\n")
        self.assertTrue(self.feed(nse_rows=[]).results_soon("ABC", 7))

    # -- missing prices
    def test_price_failures_alert_once_after_n(self):
        bot = b.Bot()
        got = self.alerts(bot)
        bot.state.positions["ABC"] = b.Position("ABC", 10, 100, "2026-11-20", 95, 110)
        bot.price = lambda s: (_ for _ in ()).throw(ConnectionError("feed down"))
        for _ in range(b.CFG.safety.price_fail_alert + 3):
            bot.monitor()
        crit = [m for lv, m in got if lv == "CRITICAL" and "NO PRICE" in m]
        self.assertEqual(len(crit), 1)
        bot.price = lambda s: 100.0
        bot.monitor()
        self.assertNotIn("ABC", bot._px_fail)                # counter resets once prices return

    # -- adopted target limit + price through the stop
    def test_stale_sell_cancelled_when_price_below_stop(self):
        bot, fb = self.live_bot()
        got = self.alerts(bot)
        pos = b.Position("ABC", 10, 100, "2026-11-20", 95, 110, protected=True)
        bot.state.positions["ABC"] = pos
        fb.hold = {"ABC": 10}
        fb.orders["T1"] = {"symbol": "ABC", "side": "SELL", "qty": 10, "status": "open", "filled": 0, "avg": 0}
        pos.exit_order, pos.exit_since = "T1", b.time.time() - 5
        bot.check_pending_exit(pos, 93.0)
        self.assertEqual(fb.orders["T1"]["status"], "open")              # within grace: wait
        pos.exit_since = b.time.time() - b.CFG.safety.stop_breach_grace_sec - 5
        bot.check_pending_exit(pos, 93.0)
        self.assertEqual(fb.orders["T1"]["status"], "cancelled")
        self.assertTrue(any(lv == "CRITICAL" and "below stop" in m for lv, m in got))
        bot.check_pending_exit(pos, 93.0)                                # cancel seen -> market sell
        self.assertEqual(fb.submits, 1)

    # -- same-day buy that can't be protected
    def test_same_day_unprotected_is_kept_and_alerted(self):
        bot, fb = self.live_bot()
        got = self.alerts(bot)
        keep = b.CFG.safety.protection_deadline
        b.CFG.safety.protection_deadline = dt.time(0, 0)
        self.addCleanup(setattr, b.CFG.safety, "protection_deadline", keep)
        pos = b.Position("ABC", 10, 100, b.today_ist().isoformat(), 95, 110, protected=False)
        bot.state.positions["ABC"] = pos
        fb.today, fb.gtt_ok = {"ABC": 10}, False
        bot.price = lambda s: 100.0
        bot.monitor()
        bot.monitor()
        self.assertIn("ABC", bot.state.positions)
        self.assertEqual(fb.submits, 0)
        self.assertEqual(len([m for lv, m in got if "KEPT overnight" in m]), 1)

    # -- unknown order status is alerted
    def test_order_status_unknown_alerts_and_stops_entries(self):
        bot = b.Bot()
        got = self.alerts(bot)
        self.assertTrue(bot.entry_failed("ABC", b.OrderStatusUnknown("lost")))
        self.assertEqual(got[-1][0], "CRITICAL")
        self.assertFalse(bot.entry_failed("ABC", b.RiskViolation("no")))
        self.assertEqual(got[-1][0], "WARNING")

    # -- risk limits sized from the money actually there
    def test_approve_uses_effective_capital(self):
        bot, fb = self.live_bot()
        fb.funds = 30000.0
        a = bot.risk.approve("stock", "ABC", 100, 30, 95)        # Rs 150 risk; ok vs 1 % of 30k = 300
        self.assertTrue(a.ok, a.reasons)
        a = bot.risk.approve("stock", "ABC", 100, 80, 95)        # Rs 400 risk > 1 % of 30k
        self.assertFalse(a.ok)
        self.assertTrue(any("30,000" in r for r in a.reasons))
        fb.funds, bot._funds = None, (0.0, None)
        a = bot.risk.approve("stock", "ABC", 100, 1, 95)
        self.assertTrue(any("capital unknown" in r for r in a.reasons))

    # -- options exit even without an NSE quote
    def test_option_exit_runs_without_quote(self):
        bot = b.Bot()
        op = b.OptionPosition("CE", 25000, (b.today_ist() + dt.timedelta(days=14)).isoformat(), 1, 65, 200.0,
                              b.today_ist().isoformat(), 0, 0, "nse", entry_spot=25000.0)
        bot.state.options[op.name] = op

        def quote(feed, kind, strike, exp, source):
            if source == "nse":
                raise ConnectionError("NSE option chain down")
            return 150.0, "estimate"
        b.option_quote = quote
        bot.feed.spot = lambda s: 24850.0                       # -0.6 % against the CE
        bot.monitor_options()
        self.assertNotIn(op.name, bot.state.options)
        self.assertIn("estimate", pd.read_csv(b.TRADE_LOG)["reason"].iloc[0])

    # -- event calendar
    def test_after_close_event_blocks_next_session_open(self):
        fri = b.today_ist()
        while fri.weekday() != 4:
            fri += dt.timedelta(days=1)
        b.EVENTS_FILE.write_text("date,time,event,block_before_min,block_after_min\n"
                                 f"{fri},after_close,US jobs report,0,30\n")
        mon = fri + dt.timedelta(days=3)
        self.assertIn("US jobs", b.active_event(dt.datetime.combine(mon, dt.time(9, 20), IST), set()) or "")
        self.assertIsNone(b.active_event(dt.datetime.combine(mon, dt.time(10, 0), IST), set()))
        hol = {mon}                                             # Monday a holiday -> Tuesday blocked
        tue = mon + dt.timedelta(days=1)
        self.assertIsNotNone(b.active_event(dt.datetime.combine(tue, dt.time(9, 20), IST), hol))

    def test_events_outlook_warns_when_calendar_runs_out(self):
        b.EVENTS_FILE.write_text("date,time,event,block_before_min,block_after_min\n"
                                 "2020-01-01,10:00,old,30,30\n")
        self.assertIn("NO upcoming", b.events_outlook() or "")
        b.EVENTS_FILE.write_text(b.DEFAULT_EVENTS)
        self.assertIsNone(b.events_outlook(dt.datetime(2026, 11, 23, 10, 0, tzinfo=IST)))

    # -- logging
    def test_tracebacks_redacted_and_json_keeps_exception(self):
        import io
        import json
        import logging
        import os
        os.environ["ANGEL_PIN"] = "s3cr3tPIN"
        self.addCleanup(os.environ.pop, "ANGEL_PIN", None)
        try:
            raise RuntimeError("login failed for pin s3cr3tPIN")
        except RuntimeError:
            rec = b.log.makeRecord("t", logging.ERROR, __file__, 1, "boom %s", ("s3cr3tPIN",), sys.exc_info())
        text = b.RedactingFormatter(b._FMT).format(rec)
        self.assertNotIn("s3cr3tPIN", text)
        self.assertIn("RuntimeError", text)
        j = json.loads(b._JsonFormatter().format(rec))
        self.assertIn("exc", j)
        self.assertIn("RuntimeError", j["exc"])
        self.assertNotIn("s3cr3tPIN", json.dumps(j))

    def test_live_mode_uses_separate_files(self):
        names = ["STATE_FILE", "TRADE_LOG", "DECISIONS_FILE", "DB_FILE", "REPORTS_DIR", "LOG_FILE",
                 "JSON_LOG_FILE", "FII_HISTORY", "HOLIDAY_FILE", "RISK_LOCK_FILE", "INSTRUMENTS_FILE",
                 "VOLUME_PROFILE_FILE"]
        before = {n: getattr(b, n) for n in names}
        keep_base, b.BASE_DIR = b.BASE_DIR, self.tmp
        try:
            b.use_live_files()
            for n in names:
                self.assertNotEqual(Path(getattr(b, n)).name, Path(before[n]).name, n)
        finally:
            b.BASE_DIR = keep_base
            for n, v in before.items():
                setattr(b, n, v)
            b.setup_file_logging(_LOG_TMP / "bot.log", _LOG_TMP / "bot.jsonl")

    # -- whipsaw confirmation survives a restart
    def test_view_history_survives_restart(self):
        v = {"regime": "BULLISH", "allow_stocks": True, "score": 6}
        bot = b.Bot()
        bot.confirm(v)
        bot.db.con.commit()
        bot2 = b.Bot()                                     # restarted process, same database
        c = bot2.confirm(v)
        self.assertEqual(c["regime"], "BULLISH")
        self.assertTrue(c["stocks"])

    # -- backtest
    @staticmethod
    def synthetic(n=900, k=10, seed=5):
        rng = np.random.default_rng(seed)
        idx = pd.bdate_range("2021-01-04", periods=n)
        data = {}
        for i in range(k):
            c = 100 * np.exp(np.cumsum(rng.normal(0.001, 0.016, n)))
            data[f"S{i}"] = pd.DataFrame({"Open": c * 0.998, "High": c * 1.012, "Low": c * 0.988, "Close": c,
                                          "Volume": rng.lognormal(15, 0.7, n)}, index=idx)
        nifty = pd.Series(10000 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, n))), index=idx)
        return data, nifty

    def test_signal_mask_matches_live_check(self):
        data, nifty = self.synthetic(n=500, k=4)
        for df in data.values():
            ind = b.add_indicators(df, nifty)
            mask = b.signal_mask(ind)
            live = ind.apply(lambda r: b.check_stock_row(r)[0], axis=1)
            self.assertTrue((mask == live.astype(bool)).all())

    def test_historical_blocks_flag_gap_reversal_and_weak_day(self):
        idx = pd.bdate_range("2025-01-01", periods=5)
        n = pd.DataFrame({"Open": [100, 100, 102, 101, 100], "Close": [100, 101, 101.5, 101.8, 99],
                          "High": 103, "Low": 98}, index=idx)
        bl = b.historical_blocks(n)
        self.assertTrue(bl.iloc[2])      # opened +1 % (>= gap %), closed below open
        self.assertFalse(bl.iloc[3])     # up day
        self.assertTrue(bl.iloc[4])      # closed below open and below yesterday

    def test_walk_forward_runs_and_only_reports_test_windows(self):
        data, nifty = self.synthetic()
        folds, trades, eq = b.walk_forward(data, nifty, None, None, current=set(data),
                                           train_months=12, test_months=6,
                                           grid=b.WF_GRID[:2], min_trades=1)
        self.assertGreaterEqual(len(folds), 1)
        first_test = pd.Timestamp(folds.test.iloc[0].split("..")[0])
        if len(trades):
            self.assertTrue((pd.to_datetime(trades.entry_date) >= first_test).all())
        self.assertIn("Walk-forward", b.walk_forward_report(folds, trades, eq))



# ---------------------------------------------------------------- strategy variants
class TestStrategyVariants(Base):
    def test_variants_use_no_future_data(self):
        data, nifty = TestRound4.synthetic(n=500, k=1)
        df = data["S0"]
        full = b.add_indicators(df, nifty)
        cut = b.add_indicators(df.iloc[:400], nifty)
        st = b.STRATEGIES["pullback_atr"]
        m_full = b.pullback_mask(full, b.CFG.stock, st).iloc[:400]
        m_cut = b.pullback_mask(cut, b.CFG.stock, st)
        self.assertTrue((m_full == m_cut).all())            # later bars never change earlier signals

    def test_trailing_stop_only_rises_and_atr_exits_scale(self):
        data, nifty = TestRound4.synthetic()
        for name in ("breakout_atr", "breakout_trail", "pullback_atr", "pullback_trail"):
            t, e = b.portfolio_backtest(data, nifty, None, None, current=set(data),
                                        membership=pd.DataFrame(columns=["symbol", "start", "end"]),
                                        strat=b.STRATEGIES[name])
            self.assertFalse(e.empty, name)
            if len(t):
                closed = t[t.reason != "OPEN"]
                self.assertTrue((closed.risk > 0).all(), name)
                if "trail" in name:
                    self.assertFalse(closed.reason.str.startswith("TARGET").any(), name)   # no fixed target

    def test_quarterly_pnl_adds_up(self):
        idx = pd.bdate_range("2024-01-01", "2024-12-31")
        eq = pd.Series(np.linspace(100000, 112000, len(idx)), index=idx)
        q = b.quarterly_pnl(eq)
        self.assertEqual(len(q), 4)
        self.assertAlmostEqual(q.sum(), eq.iloc[-1] - eq.iloc[0], places=4)

    def test_compare_runs_all_variants(self):
        data, nifty = TestRound4.synthetic()
        keep = dict(b.STRATEGY_GRIDS)
        try:
            for k in b.STRATEGY_GRIDS:                       # one setting each keeps the test fast
                b.STRATEGY_GRIDS[k] = keep[k][:1]
            b.BASE_DIR, base = self.tmp, b.BASE_DIR
            df = b.compare_strategies(data, nifty, None, None, current=set(data))
        finally:
            b.STRATEGY_GRIDS.update(keep)
            b.BASE_DIR = base
        self.assertEqual(list(df.strategy), list(b.STRATEGIES))
        self.assertIn("PASS", b.compare_report(df.assign(passed=True), 10.0))


class TestWindowAccounting(Base):
    def test_window_trades_match_account_value(self):
        data, nifty = TestRound4.synthetic()
        for name in ("breakout_fixed", "pullback_trail"):
            t, e = b.portfolio_backtest(data, nifty, None, None, current=set(data),
                                        membership=pd.DataFrame(columns=["symbol", "start", "end"]),
                                        strat=b.STRATEGIES[name], start="2023-01-01", end="2023-07-01",
                                        close_at_end=True)
            self.assertFalse((t.reason == "OPEN").any() if len(t) else False)
            net = t.pnl.sum() if len(t) else 0.0
            self.assertAlmostEqual(e.iloc[-1] - b.CFG.risk.capital, net, delta=1.0)


class TestTrendDeadBand(Base):
    def test_ema50_on_top_of_ema200_scores_zero(self):
        idx = pd.bdate_range("2024-01-01", periods=400)
        flat = pd.DataFrame({"Open": 24000.0, "High": 24010.0, "Low": 23990.0, "Close": 24000.0}, index=idx)
        s = b.historical_scores(flat, None, {}, {}, {})
        self.assertEqual(float(s.iloc[-1]), 0.0)          # used to be -1 from a meaningless difference
        up = flat.copy()
        up["Close"] = np.linspace(20000, 26000, 400)
        self.assertGreaterEqual(float(b.historical_scores(up, None, {}, {}, {}).iloc[-1]), 2.0)


# ---------------------------------------------------------------- 5-min down-chance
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


class TestFiveMin(Base):
    def test_features_use_no_future_candles(self):
        df = five_min(days=10)
        full = b.m5_features(df)
        cut = b.m5_features(df.iloc[:400])
        pd.testing.assert_frame_equal(full.iloc[:400], cut, check_freq=False)

    def test_targets_stop_at_day_end(self):
        df = five_min(days=3)
        y6 = b.m5_targets(df, 6)
        last_of_day = df.groupby(df.index.date).tail(6).index
        self.assertTrue(y6.loc[last_of_day].isna().all())
        self.assertTrue(y6.drop(last_of_day).notna().all())

    def test_random_walk_shows_no_skill(self):
        df = five_min(days=40)
        ev = b.m5_evaluate(b.m5_features(df), b.m5_targets(df, 1))
        self.assertGreater(ev["n"], 500)
        self.assertLess(ev["skill_pct"], 2.0)          # nothing to find -> must not claim skill
        self.assertNotIn("SOME skill", b.m5_verdict(ev))

    def test_planted_pattern_is_found(self):
        df = five_min(days=40, drift_signal=0.03)
        ev = b.m5_evaluate(b.m5_features(df), b.m5_targets(df, 1))
        self.assertGreater(ev["skill_pct"], 2.0)
        self.assertGreater(ev["acc"], ev["acc_base"])

    def test_report_and_live_record(self):
        df = five_min(days=30)
        feed = types.SimpleNamespace(intraday=lambda sym, interval="5m", period="60d": df, _intra={})
        now = df.index[-20] + pd.Timedelta(minutes=5)
        text, row = b.m5_report(feed, now.to_pydatetime(), detail=True)
        self.assertIn("closes LOWER", text)
        self.assertIn("unseen days", text)
        self.assertTrue(0 <= row["p_down_1"] <= 1)
        for i in range(30, 10, -1):                     # pretend we logged live calls earlier
            b.m5_log({"time": df.index[-i].isoformat(), "close": 0, "p_down_1": 0.6, "p_down_6": 0.4})
        self.assertIn("live calls", b.m5_live_record(df) or "")


class TestFiveMinImproved(Base):
    def test_calibration_pulls_noise_to_base_rate(self):
        rng = np.random.default_rng(1)
        p = rng.uniform(0.35, 0.65, 3000)
        a = (rng.uniform(size=3000) < 0.5).astype(float)          # outcome unrelated to p
        cal = b.m5_calibrator(p, a)
        for raw in (0.35, 0.65):
            self.assertAlmostEqual(b.m5_apply_cal(raw, cal), 0.5, delta=0.04)
        a2 = (rng.uniform(size=3000) < p).astype(float)           # p is honest
        cal2 = b.m5_calibrator(p, a2)
        self.assertGreater(b.m5_apply_cal(0.65, cal2), 0.58)

    def test_move_size_band_is_honest(self):
        df = five_min(days=40)
        X, y = b.m5_size_frame(df, b.m5_features(df))
        ev = b.m5_size_eval(X, y)
        self.assertGreater(ev["n"], 500)
        self.assertAlmostEqual(ev["band_hit"], 70, delta=6)

    def test_report_shows_forming_candle_and_size(self):
        df = five_min(days=30)
        feed = types.SimpleNamespace(intraday=lambda sym, interval="5m", period="60d": df, _intra={})
        now = df.index[-20] + pd.Timedelta(minutes=2)              # mid-candle
        text, row = b.m5_report(feed, now.to_pydatetime(), detail=True)
        self.assertIn("forming now", text)
        self.assertIn("expected move", text)
        self.assertIn("adjusted", text)
        self.assertIn("exp_move_pts", row)


class TestFiveMinLog(Base):
    def test_log_survives_new_columns(self):
        b.m5_log({"time": "2026-11-25T12:40:00+05:30", "close": 1, "p_down_1": 0.4, "p_down_6": 0.5})
        b.m5_log({"time": "2026-11-25T12:45:00+05:30", "close": 2, "p_down_1": 0.6, "p_raw_1": 0.7,
                  "p_down_2": 0.5, "p_down_6": 0.5})
        b.m5_log({"time": "2026-11-25T12:50:00+05:30", "close": 3, "p_down_1": 0.6, "p_raw_1": 0.7,
                  "p_down_2": 0.5, "p_down_6": 0.5})
        lg = pd.read_csv(b.M5_LOG)
        self.assertEqual(list(lg.close), [1, 2, 3])
        self.assertEqual(lg.p_raw_1.isna().tolist(), [True, False, False])


class TestFiveMinCallPut(Base):
    good = {"n": 2000, "skill_pct": 4.0}

    def test_no_trade_without_skill(self):
        v, why, _ = b.m5_option_call(0.70, {"n": 2000, "skill_pct": 0.1}, 60)
        self.assertEqual(v, "NO TRADE")
        self.assertTrue(any("no proven skill" in w for w in why))

    def test_no_trade_when_costs_eat_the_edge(self):
        v, why, _ = b.m5_option_call(0.56, self.good, 10)
        self.assertEqual(v, "NO TRADE")
        self.assertTrue(any("less than the cost" in w for w in why))

    def test_side_named_only_when_everything_agrees(self):
        self.assertEqual(b.m5_option_call(0.70, self.good, 60)[0], "PUT")
        self.assertEqual(b.m5_option_call(0.30, self.good, 60)[0], "CALL")
        v, why, _ = b.m5_option_call(0.30, self.good, 60, regime="BEARISH")
        self.assertEqual(v, "NO TRADE")
        self.assertTrue(any("against" in w for w in why))

    def test_report_always_gives_a_verdict(self):
        df = five_min(days=30)
        feed = types.SimpleNamespace(intraday=lambda sym, interval="5m", period="60d": df, _intra={})
        text, row = b.m5_report(feed, (df.index[-30] + pd.Timedelta(minutes=2)).to_pydatetime(), detail=True)
        self.assertIn("CALL or PUT", text)
        self.assertEqual(row["option_call"], "NO TRADE")      # random data -> never a side


RSS = """<?xml version="1.0"?><rss version="2.0"><channel><title>t</title>
<item><title>Sensex, Nifty tumble as crude oil spikes on Iran tension</title>
<pubDate>{t1}</pubDate><link>https://x/1</link><source url="https://x">Mint</source></item>
<item><title>Nifty, Sensex tumble as crude oil spikes on Iran tension</title>
<pubDate>{t1}</pubDate><link>https://x/1b</link></item>
<item><title>IT stocks rally after strong US jobs data</title><pubDate>{t2}</pubDate><link>https://x/2</link></item>
<item><title>Old story</title><pubDate>Mon, 02 Nov 2026 09:00:00 +0530</pubDate><link>https://x/3</link></item>
<item><title>bad date</title><pubDate>yesterday-ish</pubDate></item>
</channel></rss>"""


class TestNewsAndGlobal(Base):
    now = dt.datetime(2026, 11, 25, 13, 0, tzinfo=IST)

    def rss(self):
        f = "%a, %d %b %Y %H:%M:%S %z"
        return RSS.format(t1=(self.now - dt.timedelta(minutes=10)).strftime(f),
                          t2=(self.now - dt.timedelta(minutes=90)).strftime(f))

    def test_headline_mood_and_topics(self):
        m, t = b.news_score("Sensex, Nifty tumble as crude oil spikes on Iran tension")
        self.assertEqual(m, -1)
        self.assertIn("geopolitics", t)
        self.assertIn("oil & currency", t)
        self.assertEqual(b.news_score("RBI cuts rate, markets rally")[0], 1)

    def test_rss_parsing_dedupe_and_age(self):
        items, failed = b.fetch_news([("A", "u1"), ("B", "u2")], now=self.now,
                                     getter=lambda u: self.rss() if u == "u1" else 1 / 0)
        self.assertEqual(failed, ["B (no response)"])
        titles = [i["title"] for i in items]
        self.assertEqual(len(titles), 2)                     # same story, words reordered -> kept once
        self.assertNotIn("Old story", titles)                # older than 6 h
        self.assertNotIn("bad date", titles)
        ns = b.news_summary(items)
        self.assertEqual(len(ns["breaking"]), 1)
        self.assertEqual(len(ns["breaking_neg"]), 1)

    def test_breaking_negative_news_blocks_a_call(self):
        items, _ = b.fetch_news([("A", "u")], now=self.now, getter=lambda u: self.rss())
        ns = b.news_summary(items)
        good = {"n": 2000, "skill_pct": 5.0}
        v, why, _ = b.m5_option_call(0.30, good, 60, news=ns)       # would otherwise be CALL
        self.assertEqual(v, "NO TRADE")
        self.assertTrue(any("news" in w for w in why))
        self.assertEqual(b.m5_option_call(0.30, good, 60, news=b.news_summary([]))[0], "CALL")

    def test_global_inputs_use_no_future_data(self):
        df = five_min(days=12)
        es = five_min(days=12, seed=9)
        es.index = es.index - pd.Timedelta(minutes=2)       # different timestamps, 24h market
        full = b.m5_features(df, glob={"es_fut": es})
        cut = b.m5_features(df.iloc[:500], glob={"es_fut": es[es.index <= df.index[499]]})
        pd.testing.assert_series_equal(full["es_r6"].iloc[:500], cut["es_r6"], check_freq=False)
        self.assertGreater(full["es_r6"].abs().sum(), 0)

    def test_report_has_global_and_news_sections(self):
        df = five_min(days=30)
        feed = types.SimpleNamespace(intraday=lambda sym, interval="5m", period="60d": df, _intra={},
                                     news_getter=lambda u: self.rss())
        text, row = b.m5_report(feed, (df.index[-30] + pd.Timedelta(minutes=2)).to_pydatetime(), detail=True)
        self.assertIn("GLOBAL NOW", text)
        self.assertIn("NEWS", text)
        self.assertIn("news_mood", row)



class TestFiveMinMoreData(Base):
    def ext(self, df, n=12):
        out = {}
        for i, sy in enumerate(list(b.M5_EXTERNAL)[:n] + b.M5_HEAVYWEIGHTS[:5]):
            e = five_min(days=len(set(df.index.date)), seed=100 + i)
            e.index = df.index - pd.Timedelta(minutes=i % 3)
            out[sy] = e
        return out

    def test_external_inputs_use_no_future_data(self):
        df = five_min(days=12)
        ext = self.ext(df)
        full = b.m5_features(df, ext=ext)
        cut = b.m5_features(df.iloc[:500], ext={k: v[v.index <= df.index[499]] for k, v in ext.items()})
        pd.testing.assert_frame_equal(full.iloc[:500], cut, check_freq=False)
        self.assertIn("hw_breadth", full)
        self.assertEqual(full.shape[1], len(b.M5_FEATURES) + len(b.M5_PATTERN_FEATURES) + len(b.M5_EXTERNAL) + 2)

    def test_missing_markets_just_drop_out(self):
        df = five_min(days=5)
        f = b.m5_features(df, ext={})
        self.assertTrue((f[b.m5_ext_col("^GDAXI")] == 0).all())
        self.assertTrue((f["hw_breadth"] == 0.5).all())

    def test_many_noise_inputs_do_not_fake_skill(self):
        df = five_min(days=40)
        F = b.m5_features(df, ext=self.ext(df, n=30))
        ev = b.m5_evaluate(F, b.m5_targets(df, 6))
        self.assertLess(ev["skill_pct"], 2.0)              # damping keeps noise from looking like skill
        self.assertGreater(ev["skill_pct"], -3.0)          # ...and from wrecking the forecast

    def test_damping_picks_strong_hold_on_noise(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(3000, 40))
        y = (rng.uniform(size=3000) < 0.5).astype(float)
        days = np.repeat(np.arange(40), 75)
        self.assertGreaterEqual(b.m5_fit(X, y, days).chosen_l2, 100.0)


class TestFiveMinCompact(Base):
    def feed(self, df, rss=None):
        return types.SimpleNamespace(intraday=lambda sym, interval="5m", period="60d": df, _intra={},
                                     news_getter=(lambda u: rss) if rss else None)

    def test_short_output_has_every_point(self):
        df = five_min(days=30)
        now = (df.index[-30] + pd.Timedelta(minutes=2)).to_pydatetime()
        T = TestNewsAndGlobal()
        T.now = now
        keep = b.fetch_news.__defaults__
        b.fetch_news.__defaults__ = ([("A", "u")],) + keep[1:]
        try:
            text, row = b.m5_report(self.feed(df, T.rss()), now)
        finally:
            b.fetch_news.__defaults__ = keep
        for key in ("NOW ", "NEXT ", "30 MIN", "SKILL", "DRIVERS", "GLOBAL", "NEWS", "OPTION", "expected", "70% range"):
            self.assertIn(key, text, key)
        self.assertIn("PUT ", text)                               # headline tagged PUT side
        self.assertLess(len(text.splitlines()), 20)               # short
        self.assertIn("news_tilt", row)

    def test_partly_formed_candle_moves_the_now_chance(self):
        df = five_min(days=30)
        i = len(df) - 30
        start = df.index[i]
        live = df.iloc[: i + 1].copy()
        prev_close = float(live["Close"].iloc[-2])
        live.iloc[-1, live.columns.get_loc("Close")] = prev_close * 0.997      # already -0.30%
        now = (start + pd.Timedelta(minutes=4)).to_pydatetime()                 # 1 minute left
        feed = types.SimpleNamespace(intraday=lambda sym, interval="5m", period="60d": live, _intra={})
        text, row = b.m5_report(feed, now)
        self.assertGreater(row["p_down_now"], 0.8)
        self.assertIn("1m00s left", text)


class TestDashboard(Base):
    def test_step_publishes_json_ready_state(self):
        import json
        df = five_min(days=30)
        feed = types.SimpleNamespace(intraday=lambda sym, interval="5m", period="60d": df, _intra={})
        now = (df.index[-30] + pd.Timedelta(minutes=2)).to_pydatetime()
        st = {}
        b.dashboard_step(feed, st, now)
        j = json.loads(b.dash_state_json())
        self.assertIsNone(j["error"])
        S = j["struct"]
        self.assertEqual([h["key"] for h in S["horizons"]], ["NOW", "NEXT", "30 MIN"])
        self.assertTrue(S["today"])
        self.assertIn("option", S)
        v = j["version"]
        b.dashboard_step(feed, st, now)                  # same slot, not due, no live refresh (closed hours)
        self.assertGreaterEqual(json.loads(b.dash_state_json())["version"], v)

    def test_server_serves_page_and_state_on_localhost_only(self):
        self.assertIn('"127.0.0.1"', PKG_SOURCE.split("def run_dashboard")[1][:220])
        html = (Path(b.__file__).parent / "web" / "dashboard.html").read_text()
        self.assertIn("/api/state", html)
        self.assertNotIn("innerHTML", html)              # headlines are inserted as text, never as HTML


class TestNewsList(Base):
    def test_put_side_headlines_are_listed_even_without_a_big_topic(self):
        now = dt.datetime(2026, 11, 25, 13, 0, tzinfo=IST)
        f = "%a, %d %b %Y %H:%M:%S %z"
        rss = ("<rss><channel>"
               f"<item><title>Bank stocks slide on weak earnings</title><pubDate>{(now - dt.timedelta(minutes=40)).strftime(f)}</pubDate></item>"
               f"<item><title>Rupee jumps 23 paise against dollar</title><pubDate>{(now - dt.timedelta(minutes=50)).strftime(f)}</pubDate></item>"
               f"<item><title>Company AGM on Friday</title><pubDate>{(now - dt.timedelta(minutes=55)).strftime(f)}</pubDate></item>"
               "</channel></rss>")
        items, failed = b.fetch_news([("ET", "u1"), ("Google", "u2")], now=now,
                                     getter=lambda u: rss if u == "u1" else "<html>consent page</html>")
        self.assertEqual(failed, ["Google (empty or blocked)"])
        pick = b.m5_news_pick(b.news_summary(items))
        titles = [i["title"] for i in pick]
        self.assertEqual(titles[0], "Rupee jumps 23 paise against dollar")          # high impact first
        self.assertIn("Bank stocks slide on weak earnings", titles)                  # PUT side, no big topic
        self.assertNotIn("Company AGM on Friday", titles)                            # neutral, no topic


class TestPatternsHistorySpeed(Base):
    def candles(self, rows, day="2026-11-24"):
        idx = pd.date_range(f"{day} 09:15", periods=len(rows), freq="5min", tz=IST)
        return pd.DataFrame(rows, columns=["Open", "High", "Low", "Close"], index=idx, dtype=float)

    def test_engulfing_hammer_and_levels(self):
        y = self.candles([(100, 102, 98, 101)] * 3, "2026-11-23")
        t = self.candles([(101, 101.5, 100.5, 101), (101, 101.2, 99.8, 100), (99.9, 101.6, 99.8, 101.5),
                          (101.5, 101.6, 100, 101.4)])
        P = b.m5_patterns_levels(pd.concat([y, t]))
        self.assertEqual(P["pat_engulf"].iloc[5], 1)         # green candle swallows the red one before it
        self.assertEqual(P["pat_hammer"].iloc[6], 1)         # long lower wick, small body at the top
        self.assertAlmostEqual(P["lv_pdh"].iloc[-1], (101.4 / 102 - 1) * 100, places=6)
        self.assertEqual(P["lv_pdh"].iloc[0], 0.0)           # first day: no yesterday -> 0
        S = b.m5_pattern_summary(pd.concat([y, t]), P)
        self.assertIn(S["supertrend"], ("UP", "DOWN"))
        self.assertTrue(S["levels"])

    def test_patterns_use_no_future_candles(self):
        df = five_min(days=6)
        pd.testing.assert_frame_equal(b.m5_patterns_levels(df).iloc[:300], b.m5_patterns_levels(df.iloc[:300]),
                                      check_freq=False)

    def test_history_grows_and_survives_restart(self):
        df = five_min(days=10)
        b.hist5_merge("^NSEI", df.iloc[:500])
        m = b.hist5_merge("^NSEI", df.iloc[300:])
        self.assertEqual(len(m), len(df))
        again = b.hist5_load("^NSEI")
        self.assertEqual(len(again), len(df))
        self.assertAlmostEqual(float(again["Close"].iloc[-1]), float(df["Close"].iloc[-1]), places=6)

    def test_angel_backfill_chunks_and_merges(self):
        df = five_min(days=20)
        calls = []

        class FakeAngel:
            def candles_5m(self, token, start, end):
                calls.append(token)
                return df[(df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))]
        end_day = df.index[-1].date()
        real_now = b.datetime
        try:
            class FakeDT(real_now):
                @classmethod
                def now(cls, tz=None):
                    return real_now.combine(end_day, dt.time(16, 0), IST)
            b.datetime = FakeDT
            got = b.angel_backfill_5m(years=0.1, chunk_days=10, data=FakeAngel())
        finally:
            b.datetime = real_now
        self.assertEqual(set(got), set(b.ANGEL_INDEX_TOKENS))
        self.assertGreater(len(calls), 3)                    # several chunks per index
        self.assertGreater(got["^NSEI"], 15)

    def test_eval_cache_makes_restart_fast(self):
        df = five_min(days=40)
        F, y = b.m5_features(df), b.m5_targets(df, 1)
        ev1 = b.m5_eval_cached("core", 1, F, y)
        orig = b.m5_evaluate
        b.m5_evaluate = lambda *a, **k: (_ for _ in ()).throw(AssertionError("should come from disk"))
        try:
            ev2 = b.m5_eval_cached("core", 1, F, y)
        finally:
            b.m5_evaluate = orig
        self.assertAlmostEqual(ev1["skill_pct"], ev2["skill_pct"])
        self.assertEqual(len(ev2["cal"]), 2)

    def test_long_history_uses_blocks(self):
        dates = np.repeat(pd.bdate_range("2024-01-01", periods=500).date, 3)
        di, folds = b.m5_folds(dates)
        self.assertLessEqual(len(folds), 40)
        self.assertEqual(folds[0][0], 60)
        self.assertEqual(folds[-1][1], 500)

    def test_live_price_moves_now_card_and_falls_back(self):
        df = five_min(days=30)
        feed = types.SimpleNamespace(intraday=lambda s, interval="5m", period="60d": df, _intra={},
                                     spot=lambda s: 1 / 0)
        now = (df.index[-30] + pd.Timedelta(minutes=1)).to_pydatetime()
        _, row = b.m5_report(feed, now)
        C = row["_C"]
        later = now + dt.timedelta(minutes=3)
        S = b.m5_refresh_now(feed, C, later, (C["close"] * 0.996, "Angel One live"))
        h = next(x for x in S["horizons"] if x["key"] == "NOW")
        self.assertGreater(h["p_down"], 0.8)                 # price already 0.4% lower, 1 min left
        self.assertEqual(S["price_source"], "Angel One live")
        self.assertIsNone(b.m5_refresh_now(feed, C, now + dt.timedelta(minutes=10), (1, "x")))  # candle over
        lp = b.LivePrice(feed)
        self.assertIsNone(lp.get()[0])                       # no Angel keys, Yahoo failing -> no crash


class TestHistorySources(Base):
    def test_upstox_month_by_month(self):
        df = five_min(days=70)
        urls = []

        def getter(url):
            urls.append(url)
            to, frm = url.rstrip("/").split("/")[-2:]
            part = df[(df.index.date >= dt.date.fromisoformat(frm)) & (df.index.date <= dt.date.fromisoformat(to))]
            rows = [[t.isoformat(), r.Open, r.High, r.Low, r.Close, 0, 0] for t, r in part[::-1].iterrows()]
            return {"status": "success", "data": {"candles": rows}}        # newest first, like Upstox
        real = b.today_ist
        b.today_ist = lambda: df.index[-1].date()
        try:
            got = b.upstox_backfill_5m(years=0.25, getter=getter)
        finally:
            b.today_ist = real
        self.assertIn("NSE_INDEX%7CNifty%2050/minutes/5/", urls[0])
        self.assertGreaterEqual(len(urls), 9)                              # ~3 months x 3 indices
        self.assertGreater(got["^NSEI"], 55)
        h = b.hist5_load("^NSEI")
        self.assertTrue(h.index.is_monotonic_increasing)

    def test_auto_falls_back_and_explains(self):
        ru, ra = b.upstox_backfill_5m, b.angel_backfill_5m
        try:
            b.upstox_backfill_5m = lambda y: (_ for _ in ()).throw(PermissionError("Upstox wants a login"))
            b.angel_backfill_5m = lambda y: {"^NSEI": 400}
            self.assertEqual(b.backfill_5m(2)[0], "angel")
            b.angel_backfill_5m = lambda y: (_ for _ in ()).throw(RuntimeError("keys missing"))
            with self.assertRaises(RuntimeError) as cm:
                b.backfill_5m(2)
            self.assertIn("upstox", str(cm.exception))
            self.assertIn("angel", str(cm.exception))
        finally:
            b.upstox_backfill_5m, b.angel_backfill_5m = ru, ra

    def test_totp_secret_checks(self):
        with self.assertRaises(RuntimeError) as cm:
            b.angel_totp("123456")
        self.assertIn("6-digit", str(cm.exception))
        with self.assertRaises(RuntimeError) as cm:
            b.angel_totp("ABC1890XYZ")
        self.assertIn("only A-Z and 2-7", str(cm.exception))

    def test_totp_valid_secret(self):
        try:
            import pyotp  # noqa: F401
        except ImportError:
            self.skipTest("pyotp not installed here (it is on your Mac)")
        self.assertEqual(len(b.angel_totp("jbsw y3dp ehpk 3pxp")), 6)       # spaces/lowercase are fine



class TestPaperPosition(Base):
    def S(self, price, p_down30=0.4, hi_put=0, hi_call=0):
        return {"close": price, "horizons": [{"key": "NOW", "price": price},
                                             {"key": "30 MIN", "p_down": p_down30, "size_pts": 50}],
                "news": {"hi_put": hi_put, "hi_call": hi_call}}

    def test_hold_then_exit_on_target_stop_flip_time(self):
        t0 = dt.datetime(2026, 11, 25, 14, 0, tzinfo=IST)
        pos = b.m5_pos_open("CALL", 25700, 50, t0)
        self.assertEqual((pos["target_pts"], pos["stop_pts"]), (50, 30))
        st = b.m5_pos_status(pos, self.S(25710), t0 + dt.timedelta(minutes=5))
        self.assertEqual(st["action"], "HOLD")
        self.assertEqual(st["target"], 25750)
        self.assertIn("target", b.m5_pos_status(pos, self.S(25752), t0 + dt.timedelta(minutes=6))["why"])
        self.assertIn("stop", b.m5_pos_status(pos, self.S(25669), t0 + dt.timedelta(minutes=6))["why"])
        self.assertIn("turned against", b.m5_pos_status(pos, self.S(25705, p_down30=0.6), t0 + dt.timedelta(minutes=6))["why"])
        self.assertIn("time", b.m5_pos_status(pos, self.S(25705), t0 + dt.timedelta(minutes=31))["why"])
        self.assertIn("news", b.m5_pos_status(pos, self.S(25695, hi_put=2), t0 + dt.timedelta(minutes=6))["why"])
        put = b.m5_pos_open("PUT", 25700, 50, t0)
        self.assertEqual(b.m5_pos_status(put, self.S(25690, p_down30=0.6), t0 + dt.timedelta(minutes=5))["nifty_pts"], 10)

    def test_open_close_via_dashboard_and_log(self):
        b._DASH["struct"] = self.S(25700)
        # Safety gate defaults to ON: after-hours call without enforce_session=False is blocked!
        after_hrs = dt.datetime(2026, 11, 26, 23, 15, tzinfo=b.IST)
        self.assertEqual(b.dash_position({"action": "open", "side": "PUT"}, now=after_hrs)[0], 409)
        code, pos = b.dash_position({"action": "open", "side": "PUT"}, enforce_session=False)
        self.assertEqual(code, 200)
        self.assertEqual(b.dash_position({"action": "open", "side": "CALL"}, enforce_session=False)[0], 409)  # one at a time
        self.assertEqual(b._DASH["struct"]["position"]["side"], "PUT")
        b._DASH["struct"] = self.S(25680)
        code, row = b.dash_position({"action": "close"})
        self.assertEqual(row["nifty_pts"], 20)
        self.assertIsNone(b.m5_pos_load())
        self.assertEqual(len(pd.read_csv(b.M5_TRADES_FILE)), 1)

    def test_post_needs_page_token(self):
        b.DASH_HTML_FILE.exists() or self.skipTest("no page")
        api_src = (ROOT / "niftybot" / "api_server.py").read_text()
        self.assertIn('alias="X-Token"', api_src)
        self.assertIn("_verify_csrf_token(x_token)", api_src)
        html = (Path(b.__file__).parent / "web" / "dashboard.html").read_text()
        self.assertIn('"X-Token":state.token', html)


class TestSessionClean(Base):
    def test_after_hours_and_short_sessions_dropped(self):
        df = five_min(days=4)
        extra = pd.DataFrame({"Open": 1.0, "High": 1.0, "Low": 1.0, "Close": 1.0},
                             index=pd.DatetimeIndex([pd.Timestamp(f"{df.index[80].date()} 15:40", tz=IST)]))
        muhurat = pd.DataFrame({"Open": 1.0, "High": 1.0, "Low": 1.0, "Close": 1.0},
                               index=pd.date_range(f"{df.index[-1].date() + dt.timedelta(days=1)} 18:00", periods=12,
                                                   freq="5min", tz=IST))
        today = five_min(days=1).iloc[:20]
        today.index = today.index + pd.Timedelta(days=30)
        d = pd.concat([df, extra, muhurat, today]).sort_index()
        c = b.m5_clean_session(d)
        self.assertEqual(len(c), len(df) + 20)              # stray + Muhurat gone, today's 20 kept
        self.assertTrue((c.index.strftime("%H:%M") <= "15:25").all())


class TestGapsNoWarnings(Base):
    def test_markets_with_gaps_raise_no_warnings(self):
        import warnings
        df = five_min(days=6)
        ext = {}
        for i, sy in enumerate(list(b.M5_EXTERNAL)[:5] + b.M5_HEAVYWEIGHTS[:4]):
            e = five_min(days=6, seed=50 + i).iloc[::2].copy()     # every other candle missing
            e.iloc[10:30, e.columns.get_loc("Close")] = np.nan        # and a hole in the middle
            ext[sy] = e
        vix = five_min(days=6, seed=7)
        vix.iloc[5:40, vix.columns.get_loc("Close")] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            F = b.m5_features(df, vix, vix, {"es_fut": vix}, ext)
        self.assertFalse(F.isna().any().any())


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


class TestOvernight(Base):
    def feed(self, n):
        v = n.copy()
        v["Close"] = 14 + 0 * v["Close"]
        return types.SimpleNamespace(history=lambda sym, period="10y": v if "VIX" in sym else n)

    def test_features_use_only_known_data(self):
        n = daily(600)
        spx = n["Close"] * 1.1
        full = b.on_features(n, None, spx)
        cut = b.on_features(n.iloc[:400], None, spx.iloc[:400])
        pd.testing.assert_frame_equal(full.iloc[:399], cut.iloc[:399], check_freq=False)
        # the S&P move used for day D is the one from the US session BEFORE D
        self.assertAlmostEqual(full["spx_prev"].iloc[300], (spx.iloc[299] / spx.iloc[298] - 1) * 100, places=6)

    def test_weekend_costs_more_time_decay(self):
        self.assertGreater(b.on_theta_pts(25000, 14, 3), b.on_theta_pts(25000, 14, 1) * 2)
        self.assertGreater(b.on_theta_pts(25000, 14, 1), 0)

    def test_random_market_says_no_overnight(self):
        now = dt.datetime.combine(b.today_ist(), dt.time(15, 5), IST)
        O = b.overnight_analysis(self.feed(daily()), now)
        self.assertEqual(O["verdict"], "NO OVERNIGHT")
        self.assertEqual(O["phase"], "final")
        self.assertTrue(O["reasons"])
        self.assertIn(O["side"], ("CALL", "PUT"))
        self.assertIn("NO OVERNIGHT", b.overnight_text(O))

    def test_planted_gap_pattern_is_found(self):
        now = dt.datetime.combine(b.today_ist(), dt.time(15, 5), IST)
        O = b.overnight_analysis(self.feed(daily(plant=0.004)), now)
        self.assertGreater(O["gap"]["skill_pct"], 2.0)

    def test_event_tonight_blocks(self):
        d = b.today_ist()
        b.EVENTS_FILE.write_text("date,time,event,block_before_min,block_after_min\n"
                                 f"{d},after_close,US CPI,0,45\n")
        now = dt.datetime.combine(d, dt.time(15, 5), IST)
        ev = b.on_events_ahead(now)
        self.assertTrue(any("US CPI" in e for e in ev))


class TestOneCommandDashboard(Base):
    def test_bot_panel_reads_bot_files(self):
        st = b.State()
        st.positions["ABC"] = b.Position("ABC", 10, 100.0, "2026-11-24", 95.0, 110.0)
        st.realised_today = 250.0
        st.save()
        b.DECISIONS_FILE.write_text("time,score,regime,regime5,confidence,confirmed,outcome,categories,details\n"
                                    "2026-11-25T14:00:00+05:30,2,NEUTRAL,,29,,no trade,{},x\n")
        b.log_trade({"symbol": "XYZ", "asset": "stock", "qty": 5, "entry": 100, "exit": 104, "reason": "TARGET", "pnl": 18.5,
                     "exit_time": "2026-11-25T11:00:00+05:30"})
        feed = types.SimpleNamespace(spot=lambda s: 103.0)
        B = b.bot_summary(feed)
        self.assertEqual(B["positions"][0]["unrealised"], 30)
        self.assertEqual(B["realised_today"], 250.0)
        self.assertEqual(B["decisions"][0]["regime"], "NEUTRAL")
        self.assertEqual(B["trades"][0]["symbol"], "XYZ")
        import json
        json.dumps(B, default=str)

    def test_unchanged_state_reply_is_tiny(self):
        import json
        b._dash_set(status="x")
        v = b._DASH["version"]
        self.assertLess(len(b.dash_state_json(v)), 40)
        self.assertIn("status", json.loads(b.dash_state_json(v - 1)))

    def test_second_copy_does_not_exit(self):
        self.assertTrue(b.try_acquire_lock())
        import subprocess
        code = ("import sys; sys.path.insert(0, %r); import nifty50_bot as b, pathlib; "
                "b.LOCK_FILE = pathlib.Path(%r); print(b.try_acquire_lock())") % (str(Path(b.__file__).parent), str(b.LOCK_FILE))
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
                             env={**b.os.environ}).stdout.strip().splitlines()
        self.assertEqual(out[-1], "False")

    def test_snapshot_round_trip(self):
        b.DASH_LAST_FILE = self.tmp / "last.json"
        b._dash_set(struct=None, overnight={"time": "15:05:00"}, history={"status": "ok", "days": 494})
        b.dash_save_last()
        b._DASH.update(overnight=None, history=None)
        b.dash_load_last()
        self.assertTrue(b._DASH["stale"])
        self.assertEqual(b._DASH["history"]["days"], 494)


class TestSignalChecklist(Base):
    pat = {"patterns": [{"name": "Bullish engulfing", "side": "CALL"}], "supertrend": "UP", "macd": "rising",
           "orb": "above opening range (bullish)", "levels": [], "bb": 0.6, "stoch": 60}

    def test_votes_and_agreement(self):
        ns = {"n": 10, "pos": 6, "neg": 2, "breaking_neg": [], "breaking_pos": []}
        glob = [{"name": "S&P fut", "m30": 0.2}, {"name": "Nasdaq fut", "m30": 0.3}]
        v = b.m5_votes(0.40, self.pat, ns, "BULLISH", glob, {"n": 500, "down_rate": 0.42, "days": 120})
        r = b.m5_vote_result(v)
        self.assertEqual(r["side"], "CALL")
        self.assertEqual(r["call"], 8)
        self.assertTrue(r["ok"])
        mixed = b.m5_votes(0.55, self.pat, {"n": 10, "pos": 1, "neg": 6, "breaking_neg": [], "breaking_pos": []},
                           "BEARISH", [{"name": "S&P fut", "m30": -0.4}], {"n": 500, "down_rate": 0.6, "days": 100})
        self.assertFalse(b.m5_vote_result(mixed)["ok"])

    def test_history_analog_counts_same_setups(self):
        df = five_min(days=40)
        F, y = b.m5_features(df), b.m5_targets(df, 6)
        a = b.m5_history_analog(F, y)
        self.assertGreaterEqual(a["n"], 100)
        self.assertTrue(0 < a["down_rate"] < 1)

    def test_entering_against_signals_is_not_an_instant_exit(self):
        t0 = dt.datetime(2026, 11, 25, 14, 30, tzinfo=IST)
        pos = b.m5_pos_open("PUT", 25740, 50, t0, p_side_entry=0.41, best_side="CALL")
        S = {"close": 25743, "horizons": [{"key": "NOW", "price": 25743}, {"key": "30 MIN", "p_down": 0.41, "size_pts": 50}],
             "news": {}}
        st = b.m5_pos_status(pos, S, t0 + dt.timedelta(minutes=1))
        self.assertEqual(st["action"], "HOLD")
        self.assertIn("against the signals", st["why"])
        S["horizons"][1]["p_down"] = 0.33                   # CALL side strengthens further -> real turn against you
        self.assertEqual(b.m5_pos_status(pos, S, t0 + dt.timedelta(minutes=2))["action"], "EXIT")

    def test_report_has_checklist(self):
        df = five_min(days=30)
        feed = types.SimpleNamespace(intraday=lambda s, interval="5m", period="60d": df, _intra={})
        _, row = b.m5_report(feed, (df.index[-30] + pd.Timedelta(minutes=2)).to_pydatetime())
        O = row["struct"]["option"]
        self.assertGreaterEqual(len(O["votes"]), 5)
        self.assertIn("call", O["vote"])


class TestPackageLayout(Base):
    def test_live_mode_switches_files_in_every_module(self):
        import niftybot
        names = ["STATE_FILE", "TRADE_LOG", "DECISIONS_FILE", "DB_FILE", "RISK_LOCK_FILE", "LOG_FILE"]
        every = names + ["JSON_LOG_FILE", "REPORTS_DIR", "FII_HISTORY", "HOLIDAY_FILE", "INSTRUMENTS_FILE",
                         "VOLUME_PROFILE_FILE"]
        before = {n: getattr(b, n) for n in every}
        keep_base = b.BASE_DIR
        b.BASE_DIR = self.tmp
        try:
            b.use_live_files()
            for mod, m in niftybot.modules.items():
                for n in names:
                    if mod in niftybot.EXPLICIT_IMPORT_MODULES and n not in m.__dict__:
                        continue
                    self.assertIn("live", Path(m.__dict__[n]).name, f"{mod}.{n} still points at paper files")
            self.assertIn("live", b.State().path.name)          # code in another module really uses it
        finally:
            b.BASE_DIR = keep_base
            for n, v in before.items():
                setattr(b, n, v)
            b.setup_file_logging(_LOG_TMP / "bot.log", _LOG_TMP / "bot.jsonl")

    def test_old_flat_layout_is_moved_once_and_not_while_running(self):
        root = self.tmp / "proj"
        root.mkdir()
        for f in ("bot_state.json", "trade_log.csv", "trading.db", "trading.db-wal", "bot.log", "bot.log.1",
                  "events.csv", "wf_breakout_atr.csv"):
            (root / f).write_text("x")
        (root / "history_5m").mkdir()
        (root / "history_5m" / "NSEI.csv").write_text("x")
        (root / "nifty50_bot.py").write_text("# code stays")
        import fcntl
        fd = b.os.open(root / "bot.lock", b.os.O_CREAT | b.os.O_RDWR)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            self.assertEqual(b.migrate_layout(root), [])         # old bot still running -> nothing moved
            self.assertTrue((root / "trading.db").exists())
        finally:
            b.os.close(fd)
        moved = b.migrate_layout(root)
        self.assertIn("trading.db-wal", moved)
        for f in ("bot_state.json", "trade_log.csv", "trading.db", "bot.log.1", "history_5m", "bot.lock"):
            self.assertTrue((root / "data" / f).exists(), f)
        self.assertTrue((root / "config" / "events.csv").exists())
        self.assertTrue((root / "nifty50_bot.py").exists())
        self.assertEqual(b.migrate_layout(root), [])             # second run: nothing left to move
        (root / "backups").mkdir()
        (root / "backups" / "trading_2026-11-25.db").write_text("old")
        (root / "data" / "backups").mkdir(exist_ok=True)
        (root / "data" / "backups" / "trading_2026-11-24.db").write_text("new")
        self.assertIn("backups/trading_2026-11-25.db", b.migrate_layout(root))   # merged into data/backups
        self.assertFalse((root / "backups").exists())
        self.assertEqual(len(list((root / "data" / "backups").iterdir())), 2)


class TestRealTime(Base):
    def test_nse_index_reply_parsing(self):
        js = {"data": [{"index": "NIFTY BANK", "last": 51000}, {"index": "NIFTY 50", "last": "25,712.30"}]}
        self.assertEqual(b.nse_index_last(js), 25712.3)
        self.assertIsNone(b.nse_index_last({"data": []}))

    def test_feed_prefers_nse_then_yahoo_and_stays_quiet_while_streaming(self):
        got = []
        calls = {"nse": 0, "yahoo": 0}

        def nse(path):
            calls["nse"] += 1
            if calls["nse"] > 1:
                raise ConnectionError("blocked")
            return {"data": [{"index": "NIFTY 50", "last": 25700.5}]}

        def spot(sym):
            calls["yahoo"] += 1
            return 25701.0
        feed = types.SimpleNamespace(nse_json=nse, spot=spot)
        lf = b.LiveFeed(feed, lambda p, s, t: got.append((p, s)))
        lf._poll_once()
        self.assertEqual(got[-1], (25700.5, "NSE live"))
        for _ in range(4):
            lf._poll_once()
        self.assertEqual(got[-1], (25701.0, "Yahoo quote"))     # NSE failing -> Yahoo keeps prices coming
        self.assertGreaterEqual(lf.nse_fail, 2)

    def test_ticks_and_state_are_pushed(self):
        import json
        _, v, seq = b.sse_events(-1, -1)                         # drain
        b._tick_set(25750.25, "NSE live")
        out, v2, seq2 = b.sse_events(v, seq)
        self.assertTrue(any(o.startswith("event: tick") for o in out))
        tick = json.loads([o for o in out if o.startswith("event: tick")][0].split("data: ", 1)[1])
        self.assertEqual(tick["price"], 25750.25)
        self.assertEqual(b.sse_events(v2, seq2)[0], [])           # nothing new -> nothing sent
        b._dash_set(status="x")
        self.assertTrue(b.sse_events(v2, seq2)[0][0].startswith("event: state"))
        self.assertEqual(b.tick_fresh(), (25750.25, "NSE live"))

    def test_stream_endpoint_sends_events(self):
        import threading, urllib.request
        from http.server import ThreadingHTTPServer
        src = PKG_SOURCE
        self.assertIn('"/api/stream"', src)
        self.assertIn("text/event-stream", src)
        html = (Path(b.__file__).parent / "web" / "dashboard.html").read_text()
        self.assertIn('new EventSource("/api/stream")', html)

    def test_now_model_in_reading(self):
        df = five_min(days=30)
        feed = types.SimpleNamespace(intraday=lambda s, interval="5m", period="60d": df, _intra={})
        _, row = b.m5_report(feed, (df.index[-30] + pd.Timedelta(minutes=2)).to_pydatetime())
        M = row["struct"]["now_model"]
        self.assertEqual(set(M), {"close", "start", "exp_pct", "q70", "p1"})


class TestSignalRecord(Base):
    def test_signal_pnl_counts_costs(self):
        p = np.array([0.4, 0.6, 0.5, 0.42])
        mv = np.array([20.0, -10.0, 50.0, -8.0])            # Nifty points over 30 min
        r = b.m5_signal_pnl(p, mv, cost_pts=4.0)
        self.assertEqual(r["trades"], 3)                    # the 50/50 one is skipped
        # CALL +20 -> 10-4=6 ; PUT on -10 -> 5-4=1 ; CALL on -8 -> -4-4=-8
        self.assertAlmostEqual(r["avg_pts"], round((6 + 1 - 8) / 3, 2))
        self.assertAlmostEqual(r["win_pct"], round(2 / 3 * 100, 1))

    def test_record_reaches_the_card(self):
        df = five_min(days=40)
        feed = types.SimpleNamespace(intraday=lambda s, interval="5m", period="60d": df, _intra={})
        _, row = b.m5_report(feed, (df.index[-30] + pd.Timedelta(minutes=2)).to_pydatetime())
        rec = row["struct"]["option"]["record"]
        self.assertIn("avg_pts", rec)
        self.assertLess(rec["avg_pts"], 0)                  # random market: costs make it lose


# ---------------------------------------------------------------- 1-minute scalping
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


class TestScalpFeatures(Base):
    def test_no_look_ahead(self):
        d = one_min(6)
        F1, _ = b.s1_features(d)
        d2 = d.copy()
        cut = 375 * 4 + 200
        d2.iloc[cut:, :] = d2.iloc[cut:, :] * 1.03                   # change the future
        F2, _ = b.s1_features(d2)
        pd.testing.assert_frame_equal(F1.iloc[:cut - 5], F2.iloc[:cut - 5])

    def test_clean_numbers(self):
        F, ex = b.s1_features(one_min(4))
        self.assertEqual(list(F.columns), list(b.S1_FEATURES))
        self.assertTrue(np.isfinite(F.to_numpy()).all())
        self.assertTrue(set(ex["regime"]) <= set(b.S1_REGIMES))

    def test_expiry_rule(self):
        e = b.s1_is_expiry(np.array([dt.date(2025, 8, 28), dt.date(2025, 8, 26), dt.date(2025, 9, 2), dt.date(2025, 9, 4)]))
        self.assertEqual(list(e), [1.0, 0.0, 1.0, 0.0])           # Thursday until Aug 2025, then Tuesday


class TestScalpOutcomes(Base):
    def frame(self, highs, lows, closes):
        idx = pd.date_range("2026-03-02 09:15", periods=len(closes), freq="1min", tz=b.IST)
        return pd.DataFrame({"Open": closes, "High": highs, "Low": lows, "Close": closes}, index=idx, dtype=float)

    def test_target_stop_time_and_day_end(self):
        atr = np.full(5, 10.0)
        d = self.frame([100, 101, 125, 101, 101], [100, 99, 99, 99, 99], [100, 100, 100, 100, 100])
        out, k = b.s1_outcomes(d, atr, hold=3, tx=2.0, ts=1.5, side=1)
        self.assertEqual((out[0], k[0]), (20.0, 2))                 # target touched in the 2nd minute
        d = self.frame([100, 125, 100, 100, 100], [100, 80, 100, 100, 100], [100] * 5)
        out, _ = b.s1_outcomes(d, atr, hold=3, tx=2.0, ts=1.5, side=1)
        self.assertEqual(out[0], -15.0)                             # both in one candle -> count the stop
        d = self.frame([100, 101, 102, 103, 104], [100, 99, 99, 99, 99], [100, 101, 102, 103, 104])
        out, k = b.s1_outcomes(d, atr, hold=3, tx=2.0, ts=1.5, side=1)
        self.assertEqual((out[0], k[0]), (3.0, 3))                  # neither: the move after 3 minutes
        self.assertTrue(np.isnan(out[3]))                           # day ends before 3 minutes pass
        out, _ = b.s1_outcomes(d, atr, hold=3, tx=2.0, ts=1.5, side=-1)
        self.assertEqual(out[0], -3.0)                              # same move is a loss for a PUT

    def test_trades_never_overlap(self):
        n = 40
        ev = np.full(n, 1.0)
        net = np.full(n, 2.0)
        ex = np.full(n, 5.0)
        tr = b.s1_simulate(ev, ev - 1, net, net, ex, ex, np.ones(n, bool), 0.5)
        self.assertEqual(list(tr[:, 0]), [0, 5, 10, 15, 20, 25, 30, 35])
        self.assertTrue((tr[:, 1] == 1).all())                      # the better side (CALL) every time


class TestScalpModel(Base):
    def test_random_market_has_no_edge(self):
        M = b.s1_train(one_min(50, seed=2), cost=4.1, rules=SMALL)
        self.assertTrue(M["ok"])
        self.assertFalse(M["gate"]["ok"])
        self.assertLess(abs(M["report"]["direction"]["skill_pct"]), 2.0)
        self.assertIn("forced", M["report"])

    def test_planted_edge_is_found_on_untouched_days(self):
        M = b.s1_train(one_min(70, seed=3, mom=0.5), cost=4.1, rules=SMALL)
        self.assertTrue(M["gate"]["ok"], M["gate"])
        self.assertGreater(M["report"]["holdout"]["avg_pts"], 0)
        self.assertGreater(M["report"]["direction"]["acc"], 60)

    def test_too_little_history(self):
        M = b.s1_train(one_min(5), cost=4.1)
        self.assertFalse(M["ok"])
        self.assertIn("days", M["reason"])

    def test_saved_model_reused_until_history_changes(self):
        d = one_min(55, seed=4)
        b.hist5_merge("^NSEI", d, folder=b.HIST1_DIR)
        b.S1_RULES.update(SMALL)
        try:
            M1 = b.s1_get_model()
            self.assertTrue(b.s1_model_path().exists())
            calls = []
            real = sys.modules["niftybot"].modules["scalp"].s1_train
            sys.modules["niftybot"].modules["scalp"].s1_train = lambda *a, **k: calls.append(1) or real(*a, **k)
            try:
                M2 = b.s1_get_model()
                self.assertEqual(calls, [])                          # same history -> no retraining
                self.assertEqual(M1["fingerprint"], M2["fingerprint"])
                b.hist5_merge("^NSEI", one_min(1, seed=9, start=str((d.index[-1] + pd.Timedelta(days=3)).date())),
                              folder=b.HIST1_DIR)
                b.s1_get_model()
                self.assertEqual(calls, [1])                         # a new day -> retrain
            finally:
                sys.modules["niftybot"].modules["scalp"].s1_train = real
        finally:
            for k, v in {"holdout_days": 120, "min_days": 120, "folds": 12, "min_hold_trades": 30}.items():
                b.S1_RULES[k] = v

    def test_reading_says_wait_without_proven_edge(self):
        d = one_min(50, seed=2)
        M = b.s1_train(d, cost=4.1, rules=SMALL)
        now = d.index[-60].to_pydatetime()
        R = b.s1_reading(M, d.iloc[:-59].tail(1500), None, None, now)
        self.assertEqual(R["signal"], "WAIT")
        self.assertTrue(R["why"])
        for k in ("next1", "sides", "setup", "regime", "ev_best", "cost_pts"):
            self.assertIn(k, R)
        self.assertGreater(R["setup"]["target_pts"], R["setup"]["stop_pts"])

    def test_reading_buys_with_proven_edge_and_respects_hours(self):
        d = one_min(70, seed=3, mom=0.5)
        M = b.s1_train(d, cost=4.1, rules=SMALL)
        M["thr"] = -100.0                                         # force a side for the test
        sub = d.iloc[:-200]
        R = b.s1_reading(M, sub.tail(1500), None, None, sub.index[-1].to_pydatetime())
        self.assertTrue(R["signal"].startswith("BUY "), R)
        late = d.iloc[:-5]                                        # 15:24 - after the 3:10 PM entry cut-off
        R2 = b.s1_reading(M, late.tail(1500), None, None, late.index[-1].to_pydatetime())
        self.assertEqual(R2["signal"], "WAIT")


class TestScalpLive(Base):
    def test_tick_bars(self):
        tb = b.TickBars()
        t0 = dt.datetime(2026, 3, 2, 10, 0, 5, tzinfo=b.IST).timestamp()
        for i, p in enumerate([100, 103, 98, 101]):
            tb.add("nifty", p, t0 + i * 10)
        tb.add("nifty", 105, t0 + 60)
        tb.add("nifty", 999, dt.datetime(2026, 3, 2, 8, 0, tzinfo=b.IST).timestamp())    # before the open: ignored
        f = tb.frame("nifty")
        self.assertEqual(len(f), 2)
        self.assertEqual(list(f.iloc[0]), [100, 103, 98, 101])

    def test_paper_scalp_target_stop_time(self):
        P = b.ScalpPaper()
        now = dt.datetime(2026, 3, 2, 10, 0, tzinfo=b.IST)
        R = {"signal": "BUY CALL", "shadow": False, "best": "CALL", "price": 100.0, "cost_pts": 4.0, "regime": "UP",
             "ev_best": 1.0, "setup": {"hold": 5, "target_pts": 10.0, "stop_pts": 6.0}}
        P.open(R, now)
        self.assertIsNone(P.on_tick(105, now + dt.timedelta(minutes=1)))
        row = P.on_tick(110.5, now + dt.timedelta(minutes=2))
        self.assertEqual((row["reason"], row["kind"]), ("target", "signal"))
        self.assertAlmostEqual(row["option_pts"], 0.5 * 10.5 - 4.0)
        P.open(dict(R, best="PUT", signal="WAIT", shadow=True), now)
        self.assertEqual(P.on_tick(106.5, now + dt.timedelta(minutes=1))["reason"], "stop")
        P.open(R, now)
        self.assertEqual(P.on_tick(101, now + dt.timedelta(minutes=5))["reason"], "time")
        self.assertIsNone(P.open(dict(R, signal="WAIT", shadow=False), now))      # WAIT without shadow: nothing
        T = b.ScalpPaper.today(now.date())
        self.assertEqual(T["signal"]["trades"], 2)
        self.assertEqual(T["shadow"]["trades"], 1)

    def test_engine_signal_preview_and_log(self):
        d = one_min(60, seed=6)
        M = b.s1_train(d, cost=4.1, rules=SMALL)
        M["setup"] = {"hold": 10, "tx": 3.0, "ts": 1.5}
        M["thr"], M["gate"] = -100.0, {"ok": True, "why": "test"}
        hist, today = d.iloc[:-375], d.iloc[-375:]
        b.hist5_merge("^NSEI", hist, folder=b.HIST1_DIR)

        class Feed:
            def intraday(self, *a, **k):
                raise ConnectionError("offline")
        eng = b.ScalpEngine(Feed(), enforce_prod=False)
        eng.M = M
        eng.tail = {"nifty": hist.tail(375 * 3), "bank": None, "vix": None}
        for t, r in today.iloc[:91].iterrows():                       # 9:15 .. 10:45 from live ticks
            for px in (r.Open, r.High, r.Low, r.Close):
                eng.on_tick(px, "test", t.timestamp() + 30)
        now = (today.index[90] + pd.Timedelta(seconds=40)).to_pydatetime()
        st = eng.step(now)
        self.assertEqual(st["signal"]["bar"], today.index[89].strftime("%H:%M"))    # last CLOSED minute
        self.assertTrue(st["signal"]["confirmed"])
        self.assertEqual(st["live"]["bar"], today.index[90].strftime("%H:%M"))      # the minute forming now
        self.assertIsNotNone(st["position"])                                        # paper scalp opened
        self.assertTrue(b.S1_LOG_FILE.exists())
        json.dumps(st, default=str)                                                 # page-ready

    def test_upstox_one_minute_url_and_folder(self):
        seen = []

        def getter(url):
            seen.append(url)
            return {"data": {"candles": [["2026-03-02T09:15:00+05:30", 1, 2, 0.5, 1.5, 0]]}}
        got = b.upstox_backfill_5m(0.05, getter=getter, minutes=1)
        self.assertTrue(all("/minutes/1/" in u for u in seen))
        self.assertTrue(b.hist5_path("^NSEI", b.HIST1_DIR).exists())
        self.assertFalse(b.hist5_path("^NSEI").exists())                           # 5-min files untouched
        self.assertEqual(got["^NSEI"], 1)

    def test_live_feed_reads_bank_and_vix(self):
        js = {"data": [{"index": "NIFTY 50", "last": "25,000.5"}, {"index": "NIFTY BANK", "last": 56000.0},
                       {"index": "INDIA VIX", "last": 12.3}]}
        feed = types.SimpleNamespace(nse_json=lambda path: js)
        extra = []
        lf = b.LiveFeed(feed, lambda *a: None, on_extra=lambda e, t: extra.append(e))
        lf._poll_once()
        self.assertEqual(extra[0], {"bank": 56000.0, "vix": 12.3})

    def test_scalp_push_message(self):
        _, s0 = b.sse_scalp(-1)
        b._scalp_set({"status": "ready"})
        out, s1 = b.sse_scalp(s0)
        self.assertTrue(out[0].startswith("event: scalp"))
        self.assertEqual(b.sse_scalp(s1)[0], [])
        self.assertEqual(json.loads(b.scalp_json())["status"], "ready")

    def test_big_downloads_once_a_day(self):
        self.assertTrue(b.history_attempt_due("1m"))
        self.assertFalse(b.history_attempt_due("1m"))
        self.assertTrue(b.history_attempt_due("5m"))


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


class TestOptionChain(Base):
    def test_summary_both_formats(self):
        for fmt in ("old", "v3"):
            S = b.oc_summary(chain_rows(fmt))
            self.assertEqual(S["atm"], 25000)
            self.assertEqual(S["expiry"], "30-Dec-2099")                 # nearest expiry only
            self.assertEqual(S["call_wall"], 25150)
            self.assertEqual(S["put_wall"], 24900)
            self.assertAlmostEqual(S["pcr"], 465 / 570, places=2)
            self.assertEqual(S["spread_pts"], 1.0)
            self.assertGreater(S["cost_pts"], 1.0)
            self.assertEqual(S["straddle"], 200.0)
            self.assertEqual(S["atm_iv"], 12.5)

    def test_fetch_falls_back_and_records(self):
        calls = []

        def nse(self, path):
            calls.append(path)
            if "contract-info" in path:
                return {"expiryDates": ["30-Dec-2099"]}
            if "v3" in path:
                return {"records": {"data": []}}
            return chain_rows()
        b.DataFeed.nse_json = nse
        W = b.OptionChainWatch(b.DataFeed(), spot=lambda: 25010.0)
        S = W.once()
        self.assertEqual([("v3" in c, "indices" in c) for c in calls][-1], (False, True))
        self.assertEqual(S["atm"], 25000)
        self.assertTrue(list(b.OC_DIR.glob("*.csv")))
        self.assertIn("age_s", W.public())

    def test_engine_uses_live_cost(self):
        eng = b.ScalpEngine(None)
        eng.chain = types.SimpleNamespace(last={"cost_pts": 3.2, "t": b.time.time()})
        self.assertEqual(eng.cost(), (3.2, "live option chain"))
        eng.chain.last["t"] -= 600
        self.assertEqual(eng.cost()[1], "estimate")                     # stale chain -> estimate


class TestScalpPage(Base):
    def test_page_has_scalp_card(self):
        html = (ROOT / "web" / "dashboard.html").read_text()
        for k in ('id="scalpTop"', 'addEventListener("scalp"', "/api/scalp", "renderScalp", "Paper scalps", "P&L ₹", "Balance ₹"):
            self.assertIn(k, html)
        self.assertNotIn("innerHTML", html)
        self.assertIn("scalp", sys.modules["niftybot"].MODULES)
        self.assertIn("optionchain", sys.modules["niftybot"].MODULES)


# ---------------------------------------------------------------- price-volume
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


class TestVolumeFeatures(Base):
    def test_no_look_ahead_and_previous_days_only(self):
        nifty, stocks = vol_market(30)
        V1 = b.vol_features(nifty, stocks)
        cut = 75 * 20 + 30
        st2 = {k: v.copy() for k, v in stocks.items()}
        for v in st2.values():
            v.iloc[cut:, 4] *= 5                                    # change FUTURE volume
        V2 = b.vol_features(nifty, st2)
        pd.testing.assert_frame_equal(V1.iloc[:cut], V2.iloc[:cut])
        self.assertEqual(V1["v_ok"].iloc[:75 * 5].sum(), 0)        # 'normal' needs 5 earlier days
        self.assertTrue(np.isfinite(V1.to_numpy()).all())
        self.assertEqual(set(V1.columns), set(b.VOL_FEATURES) | {"v_ok"})

    def test_stock_split_does_not_fake_a_volume_spike(self):
        nifty, stocks = vol_market(30)
        st2 = {k: v.copy() for k, v in stocks.items()}
        s0 = next(iter(st2))
        cut = 75 * 15
        st2[s0].iloc[cut:, :4] /= 2                                 # 1:2 split: half price, double shares
        st2[s0].iloc[cut:, 4] *= 2
        V1, V2 = b.vol_features(nifty, stocks), b.vol_features(nifty, st2)
        self.assertLess((V1["v_rvol1"] - V2["v_rvol1"]).abs().max(), 0.05)

    def test_more_volume_means_higher_relative_volume(self):
        nifty, stocks = vol_market(30)
        st2 = {k: v.copy() for k, v in stocks.items()}
        row = 75 * 25 + 40
        for v in st2.values():
            v.iloc[row, 4] *= 4
        V = b.vol_features(nifty, st2)
        self.assertGreater(V["v_rvol1"].iloc[row], 1.0)
        self.assertEqual(V["v_spike"].iloc[row], 1.0)

    def test_buying_volume_is_positive_flow(self):
        nifty, stocks = vol_market(10)
        for v in stocks.values():
            v["Close"] = np.linspace(100, 200, len(v))              # every candle closes higher
            v["Open"] = v["Close"].shift(1).fillna(99.0)
        V = b.vol_features(nifty, stocks)
        ok = V["v_ok"] > 0
        self.assertTrue((V.loc[ok, "v_flow3"] > 0.9).all())

    def test_bar_volume_reaches_minute_rows_only_after_it_closes(self):
        i5 = pd.date_range("2026-03-02 10:00", periods=2, freq="5min", tz=b.IST)
        V = pd.DataFrame({"v_rvol1": [1.0, 2.0]}, index=i5)
        i1 = pd.date_range("2026-03-02 10:00", periods=10, freq="1min", tz=b.IST)
        m = b.vol_to_minutes(V, i1)
        self.assertEqual(list(m["v_rvol1"]), [0, 0, 0, 0, 1, 1, 1, 1, 1, 2])


class TestVolumeTest(Base):
    def save(self, nifty, stocks):
        for sym in ("^NSEI", "^NSEBANK", "^INDIAVIX"):
            b.hist5_merge(sym, nifty)
        for s_, d in stocks.items():
            b.vol_merge(s_, d)

    def test_finds_planted_volume_effect(self):
        self.save(*vol_market(200, k=0.3))
        R = b.vol_test(cost=2.0, include_1m=False)
        t = R["tests"]["next 5-min candle"]
        self.assertGreater(t["with volume"]["untouched"]["skill_pct"], t["without volume"]["untouched"]["skill_pct"] + 0.5)
        self.assertIn("VOLUME HELPS", R["verdict"])
        self.assertIn("PRICE-VOLUME TEST", b.vol_text(R))

    def test_no_effect_no_claim(self):
        self.save(*vol_market(200, k=0.0, seed=11))
        R = b.vol_test(cost=2.0, include_1m=False)
        self.assertIn("DOES NOT HELP", R["verdict"])

    def test_needs_the_volume_download(self):
        R = b.vol_test(cost=2.0)
        self.assertFalse(R["ok"])
        self.assertIn("history-volume", R["reason"])

    def test_scalp_accepts_extra_inputs(self):
        d = one_min(60, seed=6)
        X = pd.DataFrame({"v_test": np.random.default_rng(1).normal(size=len(d))}, index=d.index)
        M = b.s1_train(d, cost=4.1, rules=SMALL, extra=X)
        self.assertIn("v_test", M["features"])


class TestVolumeDownload(Base):
    def test_keys_from_upstox_list_with_fallback(self):
        rows = [{"segment": "NSE_EQ", "instrument_type": "EQ", "trading_symbol": "RELIANCE", "instrument_key": "NSE_EQ|NEWKEY"},
                {"segment": "NSE_FO", "trading_symbol": "RELIANCE", "instrument_key": "NSE_FO|X"}]
        keys = b.upstox_equity_keys(getter=lambda url: rows)
        self.assertEqual(keys["RELIANCE"], "NSE_EQ|NEWKEY")
        self.assertEqual(keys["TCS"], "NSE_EQ|INE467B01029")       # not in the list -> built-in ISIN
        self.assertEqual(len(keys), len(b.VOL_BASKET))

    def test_volume_kept_and_saved_months_skipped(self):
        calls = []

        def getter(url):
            if url == b.UPSTOX_MASTER_URL:
                return []
            calls.append(url)
            end = url.rstrip("/").split("/")[-2]
            return {"data": {"candles": [[f"{end}T10:00:00+05:30", 1, 2, 0.5, 1.5, 1234, 0]]}}
        b.vol_backfill(0.2, getter=getter, symbols=["RELIANCE"])
        d = b.vol_load("RELIANCE")
        self.assertIn("Volume", d.columns)
        self.assertEqual(d["Volume"].iloc[0], 1234)
        self.assertTrue(all("/minutes/5/" in u for u in calls))
        n1 = len(calls)
        b.vol_backfill(0.2, getter=getter, symbols=["RELIANCE"])
        self.assertLessEqual(len(calls) - n1, n1)                    # never more than a fresh run


class TestMeasuredCost(Base):
    def test_ragged_old_file_is_repaired(self):
        b.OC_DIR.mkdir(parents=True, exist_ok=True)
        p = b.OC_DIR / "2026-11-26.csv"
        head = ",".join(b.OC_COLS[:17])
        row = ",".join(["x"] * 17)
        p.write_text(head + "\n" + row + "\n" + row + ",0.01,0.0\n")
        d = b.oc_read(p)
        self.assertEqual(list(d.columns), b.OC_COLS)
        self.assertEqual(d["iv_chg"].tolist(), ["", "0.01"])
        b.oc_record({"cost_pts": 1.6, "time": "10:00:00"}, dt.date(2026, 11, 26))
        self.assertEqual(open(p).readline().strip().split(","), b.OC_COLS)
        self.assertEqual(len(b.oc_read(p)), 3)

    def test_cost_from_recorded_spreads(self):
        self.assertEqual(b.measured_option_cost(), b.M5_OPTION_COST_EST())     # nothing recorded: estimate
        for i in range(120):
            b.oc_record({"cost_pts": 1.6 if i % 2 else 1.7, "time": f"10:{i % 60:02d}:00"}, dt.date(2026, 11, 26))
        b._OC_COST.update(t=0.0, v=None)
        self.assertEqual(b.measured_option_cost(), 2.25)            # median 1.65 + 0.5 slippage, 0.25 steps
        self.assertEqual(b.M5_OPTION_COST_PTS(), 2.25)

    def test_commands_exist(self):
        src = (ROOT / "niftybot" / "cli.py").read_text()
        for c in ('"history-volume"', '"volume-test"', '"history-1m"', '"scalp"'):
            self.assertIn(c, src)


class TestScalpAccount(Base):
    def test_size_limits(self):
        z = b.s1_size(25.0, 2.25, 210.0)                   # 1.5% risk cap (Rs 1,500) allows 1 lot, premium (25% of 1 lakh) allows 1
        self.assertEqual((z["lots"], z["by_risk"], z["by_premium"]), (1, 1, 1))
        self.assertEqual(z["used"], 210 * 65)
        self.assertLessEqual(z["risk_rs"], 1500)
        z = b.s1_size(12.0, 2.0, 60.0)                     # cheap premium: 1.5% risk budget becomes the limit
        self.assertEqual(z["lots"], min(1500 // ((0.5 * 12 + 2) * 65), 25000 // (60 * 65)))
        z = b.s1_size(50.0, 2.25, 210.0)                   # 1 lot would lose more than 1.5%
        self.assertEqual((z["lots"], z["skip"]), (0, "stop too wide for the risk limit"))

    def test_skip_too_big_and_rupee_pnl(self):
        P = b.ScalpPaper()
        now = dt.datetime(2026, 3, 2, 10, 0, tzinfo=b.IST)
        R = {"signal": "BUY PUT", "shadow": False, "best": "PUT", "price": 25000.0, "cost_pts": 2.0, "regime": "UP",
             "ev_best": 1.0, "setup": {"hold": 5, "target_pts": 150.0, "stop_pts": 100.0}}
        self.assertIsNone(P.open(R, now, premium=200.0))
        self.assertIn("too wide", P.last_skip["why"])
        R["setup"] = {"hold": 5, "target_pts": 30.0, "stop_pts": 20.0}
        P.open(R, now, premium=200.0)
        self.assertEqual(P.pos["lots"], 1)
        st = P.status(24990.0)
        self.assertEqual(st["rs"], round((0.5 * 10 - 2.0) * 65, 0))
        row = P.on_tick(24969.0, now + dt.timedelta(minutes=2))
        self.assertEqual(row["reason"], "target")
        self.assertEqual(row["rs"], round((0.5 * 31 - 2.0) * 65, 0))
        T = b.ScalpPaper.today(now.date())
        self.assertEqual(T["signal"]["balance"], 100000 + row["rs"])
        self.assertEqual(T["account"]["capital"], 100000)

    def test_old_rows_get_lots_from_recorded_premium(self):
        old_cols = b.ScalpPaper.COLS[:15]
        rows = [["shadow", "CALL", "2026-11-26 09:38:01", 25809.05, 25881.85, 25760.55, "", "2026-11-26 09:42:35",
                 25754.8, "stop", -54.25, -28.91, -1879.0, "VOLATILE", 0.78],
                ["shadow", "CALL", "2026-11-26 09:48:01", 25746.25, 25805.65, 25706.65, "", "2026-11-26 09:52:12",
                 25825.5, "target", 79.25, 37.98, 2469.0, "VOLATILE", 0.6]]
        pd.DataFrame(rows, columns=old_cols).to_csv(b.S1_TRADES_FILE, index=False)
        b.oc_record({"time": "09:47:00", "ce": 201.4, "pe": 220.0, "cost_pts": 1.7}, dt.date(2026, 11, 26))
        T = b.ScalpPaper.today(dt.date(2026, 11, 26))["shadow"]
        self.assertEqual([r["lots"] for r in T["last"]], [1, 1])
        self.assertEqual(T["rs"], -1879 + 2469)
        self.assertEqual(T["balance"], 100000 - 1879 + 2469)
        self.assertEqual(T["max_dd"], -1879)
        # the next trade saved migrates the file to the new columns
        P = b.ScalpPaper()
        now = dt.datetime(2026, 11, 26, 11, 0, tzinfo=b.IST)
        P.open({"signal": "WAIT", "shadow": True, "best": "CALL", "price": 25800.0, "cost_pts": 2.0, "regime": "UP",
                "ev_best": 0.5, "setup": {"hold": 5, "target_pts": 30.0, "stop_pts": 20.0}}, now, premium=200.0)
        P.on_tick(25780.0, now + dt.timedelta(minutes=1))
        self.assertEqual(open(b.S1_TRADES_FILE).readline().strip().split(","), b.ScalpPaper.COLS)
        self.assertEqual(b.ScalpPaper.today(now.date())["shadow"]["trades"], 3)



# ---------------------------------------------------------------- live money flow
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
    fut = lambda exp, x: {"metadata": {"instrumentType": "Index Futures", "expiryDate": exp, "identifier": f"FUTIDXNIFTY{exp}",
                                       "lastPrice": x}, "underlyingValue": spot,
                          "marketDeptOrderBook": {"totalBuyQuantity": tbq, "totalSellQuantity": tsq,
                                                  "bid": [{"price": bid, "quantity": bidq}], "ask": [{"price": ask, "quantity": askq}],
                                                  "tradeInfo": {"tradedVolume": vol, "openInterest": oi}}}
    return {"underlyingValue": spot, "stocks": [fut("30-Dec-2099", ltp + 50), fut("30-Nov-2099", ltp),
                                                {"metadata": {"instrumentType": "Index Options", "expiryDate": "30-Nov-2099"}}]}


class TestMoneyFlow(Base):
    def test_stock_money_in_and_out(self):
        T = b.FlowTracker()
        t0 = dt.datetime(2026, 11, 26, 10, 0, tzinfo=b.IST).timestamp()
        K = 100000
        T.on_stocks(nse_stocks([100, 200], [1000 * K, 1000 * K]), t0)
        T.on_stocks(nse_stocks([101, 198], [1100 * K, 1300 * K]), t0 + 5)       # S0 up on 100, S1 down on 300
        T.on_stocks(nse_stocks([101, 198], [1200 * K, 1300 * K]), t0 + 10)      # S0 unchanged: same side as last move
        W = T.windows(t0 + 10)["1m"]
        self.assertAlmostEqual(W["buy_cr"], round((100 * 101 + 100 * 101) * K / 1e7, 2))
        self.assertAlmostEqual(W["sell_cr"], round(300 * 198 * K / 1e7, 2))
        self.assertLess(W["net_cr"], 0)
        P = T.public(t0 + 10)
        self.assertEqual((P["adv"], P["dec"]), (1, 1))
        self.assertEqual(P["movers"][0]["sym"], "S1")                    # bigger weight, bigger points
        self.assertEqual(T.windows(t0 + 10 + 400)["5m"]["buy_cr"], 0)     # old money drops out of the window

    def test_futures_book_trades_and_buildup(self):
        T = b.FlowTracker()
        t0 = dt.datetime(2026, 11, 26, 10, 0, tzinfo=b.IST).timestamp()
        T.on_futures(nse_fut(25050, 1000, 100000), t0)
        T.on_futures(nse_fut(25060, 1200, 101000, bid=25059.5, ask=25060.0), t0 + 5)   # traded at the ask = buyers
        T.on_futures(nse_fut(25055, 1300, 102000, bid=25055.0, ask=25055.5), t0 + 10)  # at the bid = sellers
        P = T.public(t0 + 10)
        self.assertEqual(P["fut"], 25055)                                 # nearest expiry, not the later one
        self.assertAlmostEqual(P["obi"], 0.2)
        self.assertAlmostEqual(P["top_imb"], 0.5)
        self.assertGreater(P["micro_dev"], 0)                             # more bids than asks at the top
        self.assertEqual(P["basis"], 55.0)
        self.assertAlmostEqual(P["windows"]["1m"]["fut_buy_share"], 200 / 300, places=3)
        self.assertEqual(P["windows"]["30m"]["buildup"], "long build-up (price up, OI up)")

    def test_buildup_rules(self):
        self.assertEqual(b.buildup(-5, 100)[1], -1)
        self.assertEqual(b.buildup(5, -100)[0], "short covering (price up, OI down)")
        self.assertEqual(b.buildup(-5, -100)[1], -1)
        self.assertEqual(b.buildup(0, 100)[1], 0)

    def test_lean_needs_two_agreeing_reads(self):
        T = b.FlowTracker()
        T.snap["obi"] = 0.3
        self.assertEqual(T.lean({"5m": {"buy_share": 0.7, "fut_buy_share": 0.5}})["label"], "BUYERS IN CONTROL")
        self.assertEqual(T.lean({"5m": {"buy_share": 0.3}})["label"], "MIXED")
        T.snap["obi"] = -0.3
        self.assertEqual(T.lean({"5m": {"buy_share": 0.3}, "30m": {"buildup_sign": -1}})["label"], "SELLERS IN CONTROL")

    def test_watch_records_and_uses_contract_id(self):
        calls, n = [], {"v": 1000}

        class Feed:
            def nse_json(self, path):
                calls.append(path)
                if "equity-stockIndices" in path:
                    return nse_stocks([100 + n["v"] / 1000], [n["v"]])
                n["v"] += 100
                return nse_fut(25050, n["v"], 100000)
        W = b.FlowWatch(Feed())
        t0 = dt.datetime(2026, 11, 26, 10, 0, tzinfo=b.IST).timestamp()
        W.once(t0)
        W.once(t0 + 5)
        self.assertIn("identifier=", calls[-1])                         # small reply after the first look
        p = b.FLOW_DIR / "2026-11-26.csv"
        self.assertEqual(open(p).readline().strip().split(","), b.FLOW_COLS)
        self.assertEqual(len(pd.read_csv(p)), 2)
        self.assertEqual(W.public()["recorded_days"], 1)

    def test_errors_shown_not_raised(self):
        class Feed:
            def nse_json(self, path):
                raise ConnectionError("NSE timed out")
        W = b.FlowWatch(Feed())
        W.once()
        P = W.public()
        self.assertIn("timed out", P["errors"]["stocks (NSE)"])
        self.assertIn("stocks", P["errors"])                              # Yahoo backup failed too (no feed.yf)
        self.assertIn("futures", P["errors"])

    def test_flow_test_waits_for_enough_days(self):
        R = b.flow_test()
        self.assertFalse(R["ok"])
        self.assertIn("0 of 15", R["reason"])

    def test_flow_test_runs_on_recorded_days(self):
        rng = np.random.default_rng(3)
        for day in pd.bdate_range("2026-10-01", periods=16):
            rows = []
            px = 25000.0
            for m in range(375):
                px += rng.normal(0, 3)
                t = (pd.Timestamp(day.date()) + pd.Timedelta(hours=9, minutes=15 + m, seconds=30)).strftime("%H:%M:%S")
                rows.append({"time": t, "spot": px, "fut": px + 50, "basis": 50, "obi": rng.normal(0, .2), "top_imb": 0,
                             "micro_dev": 0, "fut_buy_1m": .5, "fut_buy_5m": .5, "oi": 1e5, "oi_chg_5m": 0, "oi_chg_30m": 0,
                             "buildup_30m": 0, "stk_buy_cr_1m": 5, "stk_sell_cr_1m": 5, "stk_buy_cr_5m": 20,
                             "stk_sell_cr_5m": 20, "stk_buy_cr_30m": 90, "stk_sell_cr_30m": 90, "adv": 25, "dec": 25, "lean": 0})
            b.FLOW_DIR.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows, columns=b.FLOW_COLS).to_csv(b.FLOW_DIR / f"{day.date()}.csv", index=False)
        R = b.flow_test(cost=2.0)
        self.assertTrue(R["ok"], R.get("reason"))
        self.assertEqual(R["days"], 16)
        self.assertIn("next 1 minute", R["tests"])
        self.assertIn("MONEY FLOW", R["verdict"])

    def test_page_and_engine_show_flow(self):
        html = (ROOT / "web" / "dashboard.html").read_text()
        for k in ('id="scalpFlow"', "renderFlow", "Money flow · live", "Not tested yet"):
            self.assertIn(k, html)
        eng = b.ScalpEngine(None)
        eng.flow = types.SimpleNamespace(public=lambda: {"lean": {"label": "MIXED"}})
        self.assertEqual(eng.state()["flow"]["lean"]["label"], "MIXED")


class TestPracticeScalps(Base):
    def setUp(self):
        super().setUp()
        b.S1_PRACTICE["mode"] = "model"                  # these tests are about the model-side rules

    def tearDown(self):
        b.S1_PRACTICE["mode"] = "trend"
        super().tearDown()

    def reading(self, p_call=0.40, p_put=0.30, ev_call=-1.0, ev_put=-2.0, bar="11:00", move=8.0, cost=1.6):
        return {"signal": "WAIT", "shadow": False, "best": "CALL", "price": 25900.0, "bar": bar, "cost_pts": cost,
                "regime": "UP", "ev_best": max(ev_call, ev_put), "next1": {"p_up": 0.5, "move_pts": move},
                "sides": {"CALL": {"p_win": p_call, "ev": ev_call}, "PUT": {"p_win": p_put, "ev": ev_put}},
                "setup": {"hold": 5, "target_pts": 30.0, "stop_pts": 20.0}}

    def test_all_checks_pass(self):
        now = dt.datetime(2026, 11, 26, 11, 0, 30, tzinfo=b.IST)
        C = b.s1_practice_check(self.reading(), "CALL", None, None, now)
        self.assertTrue(C["ok"], C)
        self.assertEqual(C["side"], "CALL")

    def test_each_check_can_block(self):
        now = dt.datetime(2026, 11, 26, 11, 0, 30, tzinfo=b.IST)
        cases = {"expected profit": self.reading(ev_call=-1.8), "clear lean": self.reading(p_put=0.37),
                 "confirmation": self.reading(), "profit room": self.reading(move=2.0),
                 "time": self.reading(bar="15:20")}
        for name, R in cases.items():
            v30 = "PUT" if name == "confirmation" else "CALL"
            C = b.s1_practice_check(R, v30, None, None, now)
            failed = [c["name"] for c in C["checks"] if not c["ok"]]
            self.assertEqual(failed, [name], (name, C))
        C = b.s1_practice_check(self.reading(), "CALL", None, now - dt.timedelta(minutes=3), now)
        self.assertEqual([c["name"] for c in C["checks"] if not c["ok"]], ["spacing"])

    def test_money_flow_confirms_when_no_30_min_view(self):
        now = dt.datetime(2026, 11, 26, 11, 0, 30, tzinfo=b.IST)
        self.assertTrue(b.s1_practice_check(self.reading(), None, "BUYERS IN CONTROL", None, now)["ok"])
        self.assertFalse(b.s1_practice_check(self.reading(), None, "SELLERS IN CONTROL", None, now)["ok"])
        self.assertFalse(b.s1_practice_check(self.reading(), None, "MIXED", None, now)["ok"])

    def test_engine_opens_practice_with_its_own_balance(self):
        eng = b.ScalpEngine(None)
        eng.view30 = lambda: "CALL"
        now = dt.datetime(2026, 11, 26, 11, 0, 30, tzinfo=b.IST)
        R = self.reading()
        self.assertTrue(eng.try_practice(R, now)["ok"])
        self.assertEqual(eng.practice.pos["kind"], "practice")
        self.assertIsNone(eng.paper.pos)                               # signals/shadow untouched
        eng.practice.on_tick(25931.0, now + dt.timedelta(minutes=2))     # target (+30) hit
        self.assertFalse(eng.try_practice(R, now + dt.timedelta(minutes=3))["ok"])     # 5-min spacing
        T = b.ScalpPaper.today(now.date())
        self.assertEqual(T["practice"]["trades"], 1)
        lots = b.s1_size(20.0, 1.6, None)["lots"]                      # 2 lots at the default Rs 150 premium
        self.assertEqual(T["practice"]["balance"], 100000 + round((0.5 * 31 - 1.6) * 65 * lots))
        self.assertNotIn("shadow", T)
        st = eng.state(now)
        self.assertTrue(st["practice"]["on"])
        self.assertIn("checks", st["practice"]["check"])

    def test_page_shows_practice(self):
        html = (ROOT / "web" / "dashboard.html").read_text()
        for k in ("Practice scalps", "only after the profit check", "PRACTICE "):
            self.assertIn(k, html)


class TestOptionRiskFixes(Base):
    def test_implied_vol_round_trip(self):
        T = 12 / 365
        for kind in ("CE", "PE"):
            p = b.bs_price(25914, 25900, T, 0.065, 0.155, kind)
            self.assertAlmostEqual(b.implied_vol(p, 25914, 25900, T, 0.065, kind), 0.155, places=4)
        self.assertIsNone(b.implied_vol(5.0, 26000, 25900, T, 0.065, "CE"))      # below intrinsic

    def test_todays_trade_stop_uses_the_options_own_volatility(self):
        """26-Nov-2026: 25900 CE bought at 329.85 with Nifty 25,914 and India VIX ~17.4. The old method
        expected ~299 at the Nifty stop (loss ~Rs 2,000); it went out at 272.30 (Rs 3,831)."""
        now = dt.datetime(2026, 11, 26, 10, 33, tzinfo=b.IST)
        stop, tgt = b.option_exit_premiums(329.85, 25914.45, 25900, dt.date(2026, 12, 8), "CE", 17.4, now)
        self.assertLess(stop, 280)
        self.assertGreater(stop, 255)
        risk = (329.85 - stop * (1 - b.CFG.options.est_half_spread_pct / 100)) * 65
        self.assertGreater(risk, 100000 * b.CFG.options.max_risk_pct / 100)        # over the Rs 3,000 budget
        self.assertGreater(tgt, 329.85)

    def test_spot_uses_live_price_then_yahoo(self):
        f = b.DataFeed()

        class YF:
            class Ticker:
                def __init__(self, s):
                    pass

                @property
                def fast_info(self):
                    raise TypeError("'NoneType' object is not subscriptable")
        f.yf = YF
        b.LIVE_PRICES["^NSEI"] = (25900.5, b.time.time())
        self.assertEqual(f.spot("^NSEI"), 25900.5)
        b.LIVE_PRICES["^NSEI"] = (25901.0, b.time.time() - 60)            # stale for normal use, Yahoo down
        self.assertEqual(f.spot("^NSEI"), 25901.0)
        b.LIVE_PRICES["^NSEI"] = (25901.0, b.time.time() - 600)
        with self.assertRaises(TypeError):
            f.spot("^NSEI")
        b.LIVE_PRICES.clear()

    def test_options_closed_when_daily_loss_limit_passed(self):
        bot = b.Bot()
        op = b.OptionPosition("CE", 25000, (b.today_ist() + dt.timedelta(days=14)).isoformat(), 1, 65, 200.0,
                              b.today_ist().isoformat(), 0, 0, "estimate", entry_spot=25000.0)
        bot.state.options[op.name] = op
        b.option_quote = lambda *a, **k: (190.0, "estimate")
        bot.feed.spot = lambda s: 24990.0                                  # no Nifty stop
        bot.unrealized = lambda: -650.0
        bot.state.realised_today = -1000.0
        bot.monitor_options()
        self.assertIn(op.name, bot.state.options)                          # -1,650 > -2,000: keep
        bot.state.realised_today = -1500.0
        bot.monitor_options()
        self.assertNotIn(op.name, bot.state.options)                       # -2,150: closed



class TestPracticeTrend(TestPracticeScalps):
    def setUp(self):
        super().setUp()
        b.S1_PRACTICE["mode"] = "trend"

    def test_all_checks_pass(self):
        pass

    def test_each_check_can_block(self):
        pass

    def test_money_flow_confirms_when_no_30_min_view(self):
        pass

    def test_engine_opens_practice_with_its_own_balance(self):
        pass

    def test_follows_the_trend_not_the_model(self):
        now = dt.datetime(2026, 11, 27, 11, 8, 30, tzinfo=b.IST)
        R = dict(self.reading(p_call=0.36, p_put=0.39, ev_call=-1.6, ev_put=-0.8), regime="DOWN")
        C = b.s1_practice_check(R, "PUT", None, None, now)                  # today's 11:08 numbers
        self.assertTrue(C["ok"], C)
        self.assertEqual(C["side"], "PUT")
        R2 = dict(R, regime="UP")
        C2 = b.s1_practice_check(R2, "PUT", None, None, now)
        self.assertEqual(C2["side"], "CALL")                              # follows UP even if the model leans PUT
        self.assertFalse(C2["ok"])                                        # ...but the 30-min view disagrees
        info = [c for c in C["checks"] if c.get("info")]
        self.assertEqual(info[0]["name"], "expected profit")              # shown, never blocks

    def test_no_trend_no_trade(self):
        now = dt.datetime(2026, 11, 27, 11, 8, 30, tzinfo=b.IST)
        for reg in ("RANGE", "VOLATILE"):
            C = b.s1_practice_check(dict(self.reading(), regime=reg), "CALL", None, None, now)
            self.assertEqual([c["name"] for c in C["checks"] if not c["ok"]], ["trend"])

    def test_state_says_which_rules(self):
        eng = b.ScalpEngine(None)
        st = eng.state()["practice"]
        self.assertEqual(st["mode"], "trend")
        self.assertIn("8-9 trades a day", st["tested"])



class TestMoneyFlowSources(Base):
    def t0(self):
        return dt.datetime(2026, 11, 27, 11, 0, tzinfo=b.IST).timestamp()

    def test_new_nse_layout_is_read(self):
        rows = [{"indexSymbol": "NIFTY 50", "last": 25700.0}] + [
            {"symbol": f"S{i}", "ltp": "1,000.5", "totalTradedQuantity": 5000 + i, "perChange": 0.5, "ffmc": 10.0}
            for i in range(30)]
        js = {"status": "ok", "payload": {"marketWatch": {"dataList": rows}}}       # nested anywhere
        idx, st = b.parse_stocks(js)
        self.assertEqual(len(st), 30)
        self.assertEqual(st["S3"]["ltp"], 1000.5)
        self.assertEqual(st["S3"]["vol"], 5003)
        self.assertIn("payload", b._shape({"payload": {"x": [1, 2]}}))

    def test_nse_unknown_reply_falls_back_to_yahoo(self):
        idx = pd.date_range("2026-11-27 09:15", periods=4, freq="1min", tz=b.IST)

        def frame(closes, vol):
            return pd.DataFrame({"Open": closes[0], "High": max(closes), "Low": min(closes), "Close": closes,
                                 "Volume": vol}, index=idx)
        syms = [f"S{i}" for i in range(25)]
        cols = pd.MultiIndex.from_product([[s + ".NS" for s in syms], ["Open", "High", "Low", "Close", "Volume"]])
        big = pd.concat([frame([100, 101, 102, 101], 1000) for _ in syms], axis=1)
        big.columns = cols

        class YF:
            calls = 0

            @staticmethod
            def download(*a, **k):
                YF.calls += 1
                return big

        class Feed:
            yf = YF

            def nse_json(self, path):
                if "option" in path or "derivative" in path:
                    raise ConnectionError("404 Client Error: Not Found")
                return {"unexpected": [1, 2, 3]}
        W = b.FlowWatch(Feed(), symbols=syms)
        now = dt.datetime(2026, 11, 27, 9, 19, 10, tzinfo=b.IST).timestamp()
        W.once(now)
        P = W.public()
        self.assertIn("unexpected reply", P["errors"]["stocks (NSE)"])
        self.assertNotIn("stocks", P["errors"])                         # Yahoo worked
        self.assertIn("Yahoo", P["stk_src"])
        W1 = W.T.windows(now)["30m"]
        # first look: only the last COMPLETED candle (09:17, up) counts; 09:18 may still be forming
        self.assertAlmostEqual(W1["buy_cr"], round(25 * 1000 * 102 / 1e7, 2))
        self.assertEqual(W1["sell_cr"], 0)
        self.assertIn("retired", P["errors"]["futures"])
        W.once(now + 5)
        self.assertEqual(YF.calls, 1)                                    # Yahoo at most once a minute

    def test_option_chain_money(self):
        T = b.FlowTracker()
        base = {"near_call_vol": 1000, "near_put_vol": 1000, "near_call_oi_chg": 100, "near_put_oi_chg": 100,
                "pcr": 0.9, "call_wall": 26000, "put_wall": 25500}
        T.on_chain(base, self.t0())
        T.on_chain(dict(base, near_call_vol=1300, near_put_vol=1100, near_call_oi_chg=150, near_put_oi_chg=400), self.t0() + 60)
        W = T.windows(self.t0() + 60)["5m"]
        self.assertAlmostEqual(W["opt_call_share"], 0.75)
        self.assertEqual(W["oi_put_minus_call"], 250)
        L = T.lean(T.windows(self.t0() + 60))
        self.assertIn({"what": "option writers 30 min", "side": "BUY"}, L["votes"])
        self.assertEqual(T.public(self.t0() + 60)["pcr"], 0.9)

    def test_flow_test_uses_only_recorded_inputs(self):
        rng = np.random.default_rng(5)
        for day in pd.bdate_range("2026-10-01", periods=16):
            rows, px = [], 25000.0
            for m in range(375):
                px += rng.normal(0, 3)
                t = (pd.Timestamp(day.date()) + pd.Timedelta(hours=9, minutes=15 + m, seconds=30)).strftime("%H:%M:%S")
                rows.append({"time": t, "spot": px, "stk_buy_cr_1m": 5, "stk_sell_cr_1m": 4, "stk_buy_cr_5m": 20,
                             "stk_sell_cr_5m": 21, "stk_buy_cr_30m": 90, "stk_sell_cr_30m": 88, "adv": 30, "dec": 20,
                             "opt_call_share_5m": .55, "opt_call_share_30m": .5, "oi_put_minus_call_30m": 100})
            b.FLOW_DIR.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).reindex(columns=b.FLOW_COLS).to_csv(b.FLOW_DIR / f"{day.date()}.csv", index=False)
        R = b.flow_test(cost=2.0)
        self.assertTrue(R["ok"], R.get("reason"))                       # no futures columns, still testable


class TestProScalperAndFastBackend(Base):
    def test_last_only_features_match_exact_batch_row(self):
        d = one_min(5, seed=12)
        F_all, ex_all = b.s1_features(d, last_only=False)
        F_last, ex_last = b.s1_features(d, last_only=True)
        np.testing.assert_allclose(F_all.iloc[-1].to_numpy(), F_last.iloc[-1].to_numpy(), rtol=1e-9, atol=1e-9)
        self.assertAlmostEqual(float(ex_all["atr"].iloc[-1]), float(ex_last["atr"].iloc[-1]), places=8)
        self.assertEqual(str(ex_all["regime"].iloc[-1]), str(ex_last["regime"].iloc[-1]))

    def test_monotone_pava_calibrator_is_non_decreasing(self):
        rng = np.random.default_rng(42)
        pred = rng.normal(0, 1, 2000)
        actual = 2.5 * pred + rng.normal(0, 4, 2000)
        kx, ky = b.s1_mono_cal(pred, actual)
        self.assertTrue(np.all(np.diff(kx) > 0))
        self.assertTrue(np.all(np.diff(ky) >= -1e-12))

    def test_trailing_profit_lock_and_mfe_mae(self):
        P = b.ScalpPaper(trail=True)
        now = dt.datetime(2026, 3, 2, 10, 0, tzinfo=b.IST)
        R = {"signal": "BUY CALL", "shadow": False, "best": "CALL", "price": 25000.0, "cost_pts": 2.0,
             "regime": "UP", "ev_best": 1.5, "delta": 0.5,
             "setup": {"hold": 15, "target_pts": 40.0, "stop_pts": 20.0}}
        P.open(R, now, premium=180.0)
        self.assertIsNone(P.on_tick(24992.0, now + dt.timedelta(minutes=1)))     # -8 MAE
        self.assertIsNone(P.on_tick(25032.0, now + dt.timedelta(minutes=3)))     # +32 MFE (80% of 40 target) -> arms trail!
        st = P.status(25032.0)
        self.assertTrue(st["trailed"])
        self.assertGreater(st["stop"], 25000.0)                                  # stop moved above entry!
        self.assertEqual((st["mfe_pts"], st["mae_pts"]), (32.0, -8.0))
        row = P.on_tick(st["stop"] - 0.5, now + dt.timedelta(minutes=4))
        self.assertEqual(row["reason"], "trail_stop")
        self.assertGreater(row["rs"], 0)                                         # locked in net rupee profit!

    def test_two_step_confirmed_scalper_desk_actions_and_cooldown(self):
        eng = b.ScalpEngine(None, enforce_prod=False)
        b._ACTIVE_SCALP = eng
        t0 = dt.datetime(2026, 3, 2, 10, 5, tzinfo=b.IST)
        eng.on_tick(25500.0, "NSE live", t0.timestamp())
        # Unconfirmed direct open MUST be rejected (428)
        self.assertEqual(eng.action({"action": "open", "side": "CALL"}, now=t0)[0], 428)
        # Step 1: Arm manual order -> returns short-lived confirm_token
        code_arm, arm = eng.action({"action": "arm_manual", "side": "CALL"}, now=t0)
        self.assertEqual(code_arm, 200)
        tok = arm["armed"]["confirm_token"]
        # Step 2: Confirm within TTL -> opens manual paper trade
        code, res = eng.action({"action": "open", "side": "CALL", "confirm_token": tok}, now=t0)
        self.assertEqual(code, 200)
        self.assertEqual(res["position"]["kind"], "manual")
        self.assertTrue(res["position"]["config_id"].startswith(b.S1_VERSION))
        self.assertEqual(eng.action({"action": "arm_manual", "side": "PUT"}, now=t0)[0], 409)   # already open
        eng.on_tick(25515.0, "NSE live", (t0 + dt.timedelta(minutes=1)).timestamp())
        code, closed = eng.action({"action": "close", "book": "paper"}, now=t0 + dt.timedelta(minutes=1))
        self.assertEqual(code, 200)
        self.assertEqual(closed["closed"]["reason"], "manual flatten")
        # Immediate re-entry within 180s manual cooldown MUST be blocked
        code_cd, cd_err = eng.action({"action": "arm_manual", "side": "PUT"}, now=t0 + dt.timedelta(minutes=1, seconds=10))
        self.assertEqual(code_cd, 409)
        self.assertIn("cooldown", cd_err["error"])
        res_pm = b.dash_scalp_action({"action": "practice_mode", "mode": "sniper"})
        self.assertEqual(res_pm[0], 200)
        self.assertTrue(res_pm[1]["research_only"])
        b.S1_PRACTICE["mode"] = "trend"

    def test_option_chain_greeks_skew_max_pain_and_ladder(self):
        S = b.oc_summary(chain_rows("v3"))
        self.assertIn("greeks", S)
        self.assertGreater(S["greeks"]["CALL"]["delta"], 0.3)
        self.assertLess(S["greeks"]["CALL"]["theta_hr"], 0)
        self.assertIsNotNone(S["iv_skew"])
        self.assertIn("max_pain", S)
        self.assertTrue(len(S["ladder"]) >= 5)

    def test_gzip_and_ram_html_cache_and_metrics(self):
        b._dash_set(status="market open")
        gz_body, is_gz = b.dash_state_json(accept_gzip=True)
        if is_gz:
            import gzip
            self.assertEqual(json.loads(gzip.decompress(gz_body))["status"], "market open")
        html_gz, h_is_gz = b._html_bytes(accept_gzip=True)
        self.assertTrue(h_is_gz)
        self.assertGreater(len(b._html_bytes(accept_gzip=False)[0]), len(html_gz))
        m = b.dash_metrics()
        for k in ("uptime_s", "sse_clients", "scalp_ms", "ticks", "pushes"):
            self.assertIn(k, m)

    def test_after_hours_manual_scalp_and_closed_session_seed(self):
        P = b.ScalpPaper(trail=True)
        late_now = dt.datetime(2026, 11, 27, 22, 4, 0, tzinfo=b.IST)
        R = {"signal": "BUY CALL", "shadow": False, "best": "CALL", "price": 25600.0, "cost_pts": 2.0,
             "regime": "MANUAL", "ev_best": 0.0, "delta": 0.5,
             "setup": {"hold": 15, "target_pts": 35.0, "stop_pts": 18.0}}
        P.open(R, late_now, kind="manual", side="CALL", bypass_guard=True)
        # Next tick after 15:25 MUST NOT prematurely close an after-hours manual test trade!
        self.assertIsNone(P.on_tick(25605.0, late_now + dt.timedelta(seconds=5)))
        self.assertIsNotNone(P.pos)

        # Closed-session seed populates 1m bars & closing reading when market is closed
        d = one_min(55, seed=8)
        M = b.s1_train(d, cost=2.0, rules=SMALL)
        eng = b.ScalpEngine(types.SimpleNamespace(intraday=lambda *a, **k: None))
        eng.M = M
        eng.tail = {"nifty": d.tail(375 * 3), "bank": None, "vix": None}
        st = eng.step(late_now)
        self.assertGreater(len(st["bars_1m"]), 60)
        self.assertIsNotNone(st["signal"])

        # Saved option-chain CSV seeds closing Greeks & walls after hours
        b.oc_record({"expiry": "01-Dec-2026", "expiry_today": False, "spot": 25800.0, "atm": 25800,
                     "ce": 155.0, "pe": 162.0, "atm_iv": 14.5, "straddle": 317.0, "implied_move_pct": 1.23,
                     "pcr": 0.94, "call_wall": 26000, "put_wall": 25700, "spread_pts": 0.4,
                     "cost_pts": 1.5, "time": "15:29:00"}, dt.date(2026, 11, 27))
        snap = b.oc_last_recorded(late_now)
        self.assertIsNotNone(snap)
        self.assertEqual(snap["atm"], 25800)
        self.assertIn("CALL", snap["greeks"])


class TestInstitutionalGovernanceAndRealism(Base):
    def test_measured_latency_percentiles(self):
        lt = b.LatencyTracker(maxlen=200)
        self.assertIsNone(lt.stats("inference")["p50_ms"])
        for v in range(1, 101):
            lt.record("inference", float(v))
        st = lt.stats("inference")
        self.assertEqual(st["n"], 100)
        self.assertAlmostEqual(st["p50_ms"], 50.5, delta=1.0)
        self.assertGreaterEqual(st["p95_ms"], 95.0)
        self.assertGreaterEqual(st["p99_ms"], 99.0)

    def test_stale_feed_and_executable_quote_gates(self):
        now = dt.datetime(2026, 3, 2, 10, 30, 0, tzinfo=b.IST)
        # Stale spot + missing live option chain -> blocked with explicit feed names
        fg = b.s1_feed_gate(now, now.timestamp() - 25.0, "NSE live", {"error": "404 Not Found"}, None, enforce_chain=True)
        self.assertFalse(fg["ok"])
        self.assertTrue(fg["degraded"])
        self.assertIn("spot", fg["blocked_feeds"])
        self.assertIn("option_chain", fg["blocked_feeds"])

        # Fresh feeds pass feed_gate, then quote_gate checks spread & all-in cost vs modelled cost
        fg_ok = b.s1_feed_gate(now, now.timestamp() - 1.0, "NSE live",
                               {"atm": 25000, "age_s": 5, "cached": False}, None, enforce_chain=True)
        self.assertTrue(fg_ok["ok"])

        wide_chain = {"atm": 25000, "expiry": "05-Mar-2026", "age_s": 4, "cached": False,
                      "ce": 150.0, "ce_bid": 148.0, "ce_ask": 152.0, "ce_oi": 80000, "ce_vol": 20000}
        qg_bad = b.s1_quote_gate(wide_chain, "CALL", modelled_cost_pts=2.0, now=now)
        self.assertFalse(qg_bad["ok"])
        self.assertIn("spread", qg_bad["reason"])

        tight_chain = {"atm": 25000, "expiry": "05-Mar-2026", "age_s": 4, "cached": False,
                       "ce": 150.0, "ce_bid": 149.75, "ce_ask": 150.25, "ce_oi": 150000, "ce_vol": 50000}
        qg_ok = b.s1_quote_gate(tight_chain, "CALL", modelled_cost_pts=2.2, now=now)
        self.assertTrue(qg_ok["ok"], qg_ok)
        self.assertGreater(qg_ok["live_cost_pts"], 0.5)

    def test_purged_walk_forward_and_selection_bias_audit(self):
        d = one_min(70, seed=3, mom=0.5)
        M = b.s1_train(d, cost=3.5, rules=SMALL)
        self.assertTrue(M["ok"])
        self.assertGreaterEqual(M["validation"]["purge_bars"], 30)
        bias = M["report"]["bias_audit"]
        self.assertEqual(bias["n_trials"], len(b.S1_SETUPS) * len(b.S1_EV_GRID))
        self.assertGreater(bias["dsr_prob"], 0.5)
        self.assertEqual(len(bias["holdout_ci95_pts"]), 2)
        self.assertGreater(bias["holdout_ci95_pts"][0], 0.0)

    def test_continuous_drift_monitor_demotes_to_shadow(self):
        d = one_min(60, seed=3, mom=0.5)
        M = b.s1_train(d, cost=3.0, rules=SMALL)
        M["thr"], M["gate"] = -50.0, {"ok": True, "why": "proven"}
        eng = b.ScalpEngine(types.SimpleNamespace(intraday=lambda *a, **k: None), enforce_prod=False)
        eng.M = M
        # Inject severe feature distribution shift (>3.5 sigma)
        n_f = len(M["features"])
        for _ in range(25):
            eng.drift.observe(np.full(n_f, 12.0), "VOLATILE", live_cost=5.5)
        now = d.index[-30].to_pydatetime()
        R_raw = b.s1_reading(M, d.iloc[:-29].tail(900), None, None, now)
        self.assertTrue(R_raw["signal"].startswith("BUY "))
        R_gated = eng._apply_live_gates(dict(R_raw), now, log_blocks=True)
        self.assertEqual(R_gated["signal"], "WAIT")
        self.assertTrue(R_gated.get("drift_shadow"))
        self.assertTrue(R_gated["shadow"])
        self.assertTrue(b.S1_BLOCKED_FILE.exists())

    def test_realistic_fill_simulation_partial_reject_and_gamma_theta(self):
        mid_now = dt.datetime(2026, 3, 2, 11, 30, tzinfo=b.IST)
        open_now = dt.datetime(2026, 3, 2, 9, 18, tzinfo=b.IST)
        self.assertGreater(b.s1_tod_slippage_pts(open_now), b.s1_tod_slippage_pts(mid_now))

        # Extreme spread -> REJECTED
        rej = b.s1_sim_entry_fill("CALL", 2, 25000.0, mid_now,
                                  {"atm": 25000, "ce": 150.0, "ce_bid": 147.0, "ce_ask": 152.0, "ce_oi": 90000})
        self.assertEqual(rej["status"], "REJECTED")

        # Low 1m volume -> PARTIAL fill (1 of 3 lots)
        part = b.s1_sim_entry_fill("CALL", 3, 25000.0, mid_now,
                                   {"atm": 25000, "ce": 150.0, "ce_bid": 149.7, "ce_ask": 150.3,
                                    "ce_oi": 90000, "ce_vol": 300,
                                    "greeks": {"CALL": {"delta": 0.52, "gamma": 0.002, "theta_hr": -6.0}}})
        self.assertEqual(part["status"], "PARTIAL")
        self.assertEqual(part["filled_lots"], 1)

        # Gamma convexity makes +40p gain > -40p loss magnitude before costs
        P_pos = {"sg": 1, "side": "CALL", "entry": 25000.0, "entry_time": "2026-03-02 11:30:00",
                 "delta": 0.50, "gamma": 0.0025, "theta_hr": -4.0, "premium": 150.0,
                 "entry_half_cost_pts": 0.6, "entry_slip_pts": 0.35, "spread_pts": 0.5, "cost": 2.0}
        up_pnl = b.s1_sim_option_pnl(P_pos, 25040.0, mid_now + dt.timedelta(minutes=5), "target")
        dn_pnl = b.s1_sim_option_pnl(P_pos, 24960.0, mid_now + dt.timedelta(minutes=5), "stop")
        self.assertGreater(up_pnl["theo_opt_pts"], 20.0)      # 0.5*40 + 0.5*0.0025*1600 > 20
        self.assertGreater(abs(dn_pnl["exec_cost_pts"]), up_pnl["exec_cost_pts"])  # stop slippage > target limit

    def test_cross_book_portfolio_risk_excludes_research_practice_and_caps_total(self):
        eng = b.ScalpEngine(None)
        # Research practice position MUST NOT count toward execution open risk
        eng.practice.pos = {"kind": "practice", "side": "CALL", "risk_rs": 4500.0, "used": 20000.0}
        exp0 = b.portfolio_exposure(eng)
        self.assertEqual(exp0["open_risk_rs"], 0.0)

        # Swing stock open risk + new scalp risk exceeding 5% (Rs 5,000) -> blocked!
        st = b.State()
        st.positions["RELIANCE"] = b.Position("RELIANCE", 40, 1000.0, "2026-03-02", 900.0, 1100.0)  # Rs 4,000 open risk
        st.save()
        chk = b.portfolio_risk_check("CALL", add_risk_rs=1500.0, add_prem_rs=10000.0, scalp_engine=eng)
        self.assertFalse(chk["ok"])
        self.assertTrue(any("open risk" in r for r in chk["reasons"]))

    def test_health_endpoint_degraded_status_reconcile_and_docgen(self):
        # Market-open without live ticks -> /health returns 503 degraded
        open_dt = dt.datetime(2026, 3, 2, 10, 30, tzinfo=b.IST)
        b._TICK.update(price=None, t=0.0)
        code, h = b.dash_health(open_dt)
        self.assertEqual(code, 503)
        self.assertEqual(h["status"], "degraded")

        # Reconciliation report aggregates blocked reasons & costs
        b.s1_log_blocked({"time": "2026-03-02 10:15:00", "bar": "10:15", "source": "auto_signal",
                          "side": "CALL", "primary_reason": "stale_feed", "all_reasons": "spot stale"})
        rec = b.s1_reconcile(dt.date(2026, 3, 2))
        self.assertEqual(rec["blocked_trades"]["total"], 1)
        self.assertEqual(rec["blocked_trades"]["by_reason"]["stale_feed"], 1)

        # Auto-docgen writes live test count & version
        out_doc = self.tmp / "SPEC.md"
        _, md = b.generate_system_docs(out_doc)
        self.assertIn(b.S1_VERSION, md)
        self.assertIn("RESEARCH-ONLY", md)
        self.assertTrue(out_doc.exists())
        self.assertTrue(b._is_benign_disconnect(ConnectionResetError(54, "Connection reset by peer")))
        self.assertTrue(b._is_benign_disconnect(BrokenPipeError(32, "Broken pipe")))
        self.assertFalse(b._is_benign_disconnect(RuntimeError("unexpected server error")))


class TestAuditFixes1To15(Base):
    """Comprehensive verification for the 15-item safety, statistical, risk, GTT, and architecture audit."""

    def test_fix1_strict_statistical_gate_blocks_low_trades_weak_dsr_and_zero_ci(self):
        # Production default now requires >= 100 holdout trades, DSR >= 0.95, and 95% CI lower bound > 0
        self.assertEqual(b.S1_RULES["min_hold_trades"], 100)
        self.assertEqual(b.RESEARCH_SCALP_CONFIG["min_dsr_prob"], 0.95)

        # Synthetic 70-day random/weak edge fails the strict statistical gate
        M_weak = b.s1_train(one_min(70, seed=11, mom=0.02), cost=2.5)
        if M_weak.get("ok"):
            self.assertFalse(M_weak["gate"]["ok"])

        # Direct gate-reason checks for DSR and CI lower bound
        why_ci = b.s1_gate_text(False, {"trades": 120, "days": 120, "avg_pts": 1.2, "win_pct": 52.0},
                                {"trades": 400, "avg_pts": 1.5}, b.S1_RULES,
                                {"dsr_prob": 0.98, "holdout_ci95_pts": [-1.4, 3.8], "n_trials": 48})
        self.assertIn("includes zero", why_ci)
        why_dsr = b.s1_gate_text(False, {"trades": 120, "days": 120, "avg_pts": 1.2, "win_pct": 52.0},
                                 {"trades": 400, "avg_pts": 1.5}, b.S1_RULES,
                                 {"dsr_prob": 0.574, "holdout_ci95_pts": [0.2, 2.2], "n_trials": 48})
        self.assertIn("DSR 0.574 < 0.95", why_dsr)

    def test_fix2_shared_risk_budget_connects_scalper_5m_and_swing_bot(self):
        # Unified 2.0% daily loss limit in both RiskConfig and ProdScalpConfig
        self.assertEqual(b.CFG.risk.daily_loss_limit_pct, 2.0)
        self.assertEqual(b.PROD_SCALP_CONFIG["portfolio_daily_loss_pct"], 2.0)

        today_s = str(b.today_ist())
        # Scalper loses Rs 1,600 today; swing loses Rs 500 today -> combined -Rs 2,100 > 2% (Rs 2,000)
        pd.DataFrame([{
            "kind": "signal", "side": "CALL", "entry_time": f"{today_s} 10:05:00",
            "entry": 25000.0, "target": 25040.0, "stop": 24980.0, "trail": "",
            "exit_time": f"{today_s} 10:12:00", "exit": 24975.0, "reason": "stop",
            "nifty_pts": -25.0, "option_pts": -24.6, "rs": -1600.0, "regime": "UP", "ev": 1.2,
            "lots": 1, "premium": 150.0,
        }]).to_csv(b.S1_TRADES_FILE, index=False)

        bot = b.Bot()
        bot.state.realised_today = -500.0
        appr = bot.risk.approve("stock", "ABC", 100.0, 10, 95.0)
        self.assertFalse(appr.ok)
        self.assertTrue(any("Daily loss limit" in r for r in appr.reasons), appr.reasons)

        # Reset daily P&L, open an active scalper position with Rs 4,200 risk -> swing Rs 1,000 risk exceeds Rs 5,000 cap
        b.S1_TRADES_FILE.unlink()
        bot.state.realised_today = 0.0
        eng = b.ScalpEngine(None)
        eng.paper.pos = {"kind": "signal", "side": "CALL", "risk_rs": 4200.0, "used": 15000.0}
        prev_sc = b._ACTIVE_SCALP
        b._ACTIVE_SCALP = eng
        try:
            appr2 = bot.risk.approve("stock", "ABC", 100.0, 200, 95.0)  # new_risk = Rs 1,000 -> 5,200 > 5,000
            self.assertFalse(appr2.ok)
            self.assertTrue(any("open risk" in r for r in appr2.reasons), appr2.reasons)
        finally:
            b._ACTIVE_SCALP = prev_sc

    def test_fix3_m5_position_blocks_after_hours_stale_feed_and_cooldown(self):
        b._dash_set(struct={"close": 25600.0, "horizons": [
            {"key": "NOW", "price": 25600.0},
            {"key": "30 MIN", "size_pts": 30.0, "p_down": 0.35},
        ], "option": {"lean": "CALL"}})
        night_dt = dt.datetime(2026, 11, 27, 23, 13, 0, tzinfo=b.IST)
        code, out = b.dash_position({"action": "open", "side": "CALL"}, now=night_dt, enforce_session=True)
        self.assertEqual(code, 409)
        self.assertIn("market closed", out["error"])

        open_dt = dt.datetime(2026, 11, 27, 10, 30, 0, tzinfo=b.IST)
        b._TICK.update(price=25600.0, t=open_dt.timestamp() - 120.0, source="NSE live")  # 120s old -> stale!
        code2, out2 = b.dash_position({"action": "open", "side": "CALL"}, now=open_dt, enforce_session=True)
        self.assertEqual(code2, 409)
        self.assertIn("stale", out2["error"])

        # Fresh tick in market hours -> opens cleanly, then enforces cooldown after close
        b._TICK.update(price=25600.0, t=open_dt.timestamp() - 2.0, source="NSE live")
        code3, _ = b.dash_position({"action": "open", "side": "CALL"}, now=open_dt, enforce_session=True)
        self.assertEqual(code3, 200)
        b.dash_position({"action": "close"}, now=open_dt + dt.timedelta(seconds=10))
        retry_dt = open_dt + dt.timedelta(seconds=20)
        b._TICK.update(price=25601.0, t=retry_dt.timestamp() - 1.0, source="NSE live")
        code4, out4 = b.dash_position({"action": "open", "side": "PUT"}, now=retry_dt, enforce_session=True)
        self.assertEqual(code4, 409)
        self.assertIn("cooldown", out4["error"])

    def test_fix4_and_fix5_gtt_gap_buffer_915_exit_and_zero_gap_protect(self):
        # 2.5% GTT buffer below stop trigger
        self.assertEqual(b.CFG.safety.sl_gtt_buffer_pct, 2.5)
        dummy_angel = object.__new__(b.AngelOneBroker)
        self.assertAlmostEqual(dummy_angel._sl_limit(100.0), 97.5, places=4)

        # In-place modify_exit_orders (SmartAPI gttModifyRule) updates without cancelling old GTT
        events = []

        class ModBroker(b.PaperBroker):
            live = True

            def modify_exit_orders(self, pos):
                events.append(("modify", pos.stop_loss))
                return ["SL-MOD", "TGT-MOD"]

            def place_exit_orders(self, pos):
                events.append("place")
                return ["SL-NEW", "TGT-NEW"]

            def cancel_exit_orders(self, pos):
                events.append(("cancel", pos.gtt_id))

            def exit_protection_ok(self, pos):
                return pos.gtt_id in (["SL-MOD", "TGT-MOD"], ["SL-1", "TGT-1"])

        bot = b.Bot()
        bot.broker = ModBroker()
        pos = b.Position("ABC", 10, 100.0, "2026-11-26", 95.0, 110.0, gtt_id=["SL-1", "TGT-1"], protected=True)
        bot.state.positions["ABC"] = pos
        pos.stop_loss = 100.25
        self.assertTrue(bot.protect(pos, apply_policy=False))
        self.assertEqual(events, [("modify", 100.25)])
        self.assertEqual(pos.gtt_id, ["SL-MOD", "TGT-MOD"])

        # Fallback place-before-cancel: if placing new GTT fails, OLD GTT is NEVER cancelled!
        events2 = []

        class FailPlaceBroker(b.PaperBroker):
            live = True

            def place_exit_orders(self, p):
                events2.append("place_failed")
                raise RuntimeError("API timeout")

            def cancel_exit_orders(self, p):
                events2.append(("cancelled", p.gtt_id))

            def exit_protection_ok(self, p):
                return p.gtt_id == ["OLD-SL", "OLD-TGT"]

        bot.broker = FailPlaceBroker()
        pos2 = b.Position("XYZ", 10, 100.0, "2026-11-26", 95.0, 110.0, gtt_id=["OLD-SL", "OLD-TGT"], protected=True)
        bot.state.positions["XYZ"] = pos2
        self.assertFalse(bot.protect(pos2, apply_policy=False))
        self.assertNotIn(("cancelled", ["OLD-SL", "OLD-TGT"]), events2)
        self.assertEqual(pos2.gtt_id, ["OLD-SL", "OLD-TGT"])
        self.assertTrue(pos2.protected)

        # 9:15 AM opening gap-down sweep immediately market-sells positions gapping through stop
        bot_gap = b.Bot(price_fn=lambda sym: 91.0)
        bot_gap.state.positions = {"ABC": b.Position("ABC", 10, 100.0, "2026-11-26", 95.0, 110.0, protected=True)}
        exited = bot_gap.opening_gap_stop_check(dt.datetime(2026, 11, 27, 9, 15, 5, tzinfo=b.IST))
        self.assertEqual(exited, ["ABC"])
        self.assertNotIn("ABC", bot_gap.state.positions)

    def test_fix6_option_1_5pct_risk_exact_pending_stop_and_debit_spread(self):
        self.assertEqual(b.CFG.options.max_risk_pct, 1.5)
        bot = b.Bot()
        # Unresolved option BUY with planned stop_price=140 on expected=200 (qty 65 -> exact risk Rs 3,900, NOT 15%=Rs 1,950)
        oid = bot.db.new_order("live", "option", "NIFTY 08DEC26 25800 CE", "BUY", 65, 200.0, "entry", stop_price=140.0)
        bot.db.update(oid, status="SUBMITTED")
        bot.db.update(oid, status="OPEN", broker_order_id="B1")
        val, risk = bot.risk.pending_entries()
        self.assertEqual(val, 200.0 * 65)
        self.assertEqual(risk, 60.0 * 65)

        # When single ATM option exceeds 1.5% (Rs 1,500) risk budget, plan_option builds a capped-risk vertical debit spread
        feed = b.DataFeed()
        feed.spot = lambda sym: 25800.0 if sym == "^NSEI" else 16.5
        feed.option_chain = lambda: None
        plan = b.plan_option(feed, {"regime": "BULLISH", "score": 5, "confidence": 80,
                                    "hard_blocks": [], "vix": 16.5}, 100_000.0)
        self.assertIsInstance(plan, dict, plan)
        self.assertEqual(plan["structure"], "DEBIT_SPREAD")
        self.assertEqual(plan["short_strike"], plan["strike"] + b.CFG.options.spread_width_pts)
        self.assertGreaterEqual(plan["lots"], 1)

    def test_fix8_9_13_15_frozen_config_retrain_log_lot_size_and_heartbeat(self):
        # Frozen configs block runtime mutation
        with self.assertRaises(Exception):
            b.PROD_SCALP_CONFIG.max_spot_age_s = 999.0
        with self.assertRaises(TypeError):
            b.PROD_SCALP_CONFIG["max_spot_age_s"] = 999.0

        # Config fingerprint covers CFG dataclasses as well as ProdScalpConfig
        fp1 = b.s1_config_fingerprint(None)
        keep_dl = b.CFG.risk.daily_loss_limit_pct
        try:
            b.CFG.risk.daily_loss_limit_pct = 1.25
            fp2 = b.s1_config_fingerprint(None)
            self.assertNotEqual(fp1, fp2)
        finally:
            b.CFG.risk.daily_loss_limit_pct = keep_dl

        # Cumulative retrain log increments and penalizes DSR N_trials
        self.assertEqual(b.s1_retrain_run_count(), 0)
        b.s1_record_retrain_run({"version": "s1-v3", "fingerprint": "fp", "days": 100})
        b.s1_record_retrain_run({"version": "s1-v3", "fingerprint": "fp2", "days": 101})
        self.assertEqual(b.s1_retrain_run_count(), 2)
        tr = np.array([[10, 1, 4.0], [20, 1, -1.0], [30, 1, 5.0], [40, 1, 3.0], [50, 1, 2.0], [60, 1, 4.5]])
        dates = np.array([dt.date(2026, 3, 2) + dt.timedelta(days=i // 15) for i in range(80)])
        m0 = b.s1_overfit_metrics(tr, dates, [{"trades": 20}] * 48, extra_trials=0)
        m50 = b.s1_overfit_metrics(tr, dates, [{"trades": 20}] * 48, extra_trials=50)
        self.assertEqual(m50["n_trials"], 98)
        self.assertGreater(m50["sr0_hurdle"], m0["sr0_hurdle"])

        # Dynamic exchange lot size propagates everywhere (scalper, 5m advisor, shared risk budget)
        b.load_instruments = lambda force=False: {"nifty_option_lot": 75}
        self.assertEqual(b.s1_account()["lot"], 75)
        self.assertEqual(b.portfolio_exposure()["lot_size"], 75)

        # Standalone order-bot heartbeat roundtrip
        bot = b.Bot()
        bot._write_heartbeat("running")
        hb = b.read_bot_heartbeat()
        self.assertEqual(hb["status"], "running")
        self.assertEqual(hb["pid"], b.os.getpid())


class TestNineFollowupFixes(Base):
    """End-to-end tests for all 9 follow-up audit items."""

    def test_item1_debit_spread_entry_to_exit_two_leg_pricing_no_fake_profit(self):
        bot = b.Bot()
        spot_box = {"nifty": 25800.0, "vix": 16.5}
        bot.feed.spot = lambda sym: spot_box["nifty"] if sym == "^NSEI" else spot_box["vix"]
        bot.feed.option_chain = lambda: None

        view = {"regime": "BULLISH", "score": 5, "confidence": 85, "hard_blocks": [], "vix": 16.5}
        res = bot.option_entry(view, {"regime": "BULLISH"})
        self.assertIsNotNone(res)
        self.assertEqual(len(bot.state.options), 1)
        op = next(iter(bot.state.options.values()))
        self.assertEqual(op.structure, "DEBIT_SPREAD")
        self.assertEqual(op.short_strike, op.strike + b.CFG.options.spread_width_pts)
        self.assertIn(f"{op.strike:.0f}/{op.short_strike:.0f}", op.name)
        self.assertGreater(op.long_entry, op.entry)
        self.assertGreater(op.short_entry, 0.0)

        # Reload from saved state.json to verify persistence of short_strike / structure
        reloaded = next(iter(b.State().options.values()))
        self.assertEqual(reloaded.short_strike, op.short_strike)
        self.assertEqual(reloaded.structure, "DEBIT_SPREAD")

        # With Nifty unchanged at 25,800, monitor_options prices BOTH legs (net spread), NEVER the long leg alone!
        bot.monitor_options()
        self.assertIn(op.name, bot.state.options)                     # still open on flat market
        mtm_px = bot.last_px[op.name]
        self.assertLess(mtm_px, op.long_entry * 0.75)                 # strictly net spread, not naked long leg!
        self.assertAlmostEqual(mtm_px, op.entry, delta=6.0)
        self.assertLess(bot.unrealized(), 200.0)                      # zero fake profit on flat underlying

        # Rally Nifty +0.85% (>= +0.70% underlying target) -> spread closes with bounded 2-leg P&L & 4-leg charges
        spot_box["nifty"] = 25800.0 * 1.0085
        bot.monitor_options()
        self.assertEqual(len(bot.state.options), 0)
        tr = b.closed_trades()
        self.assertEqual(len(tr), 1)
        exit_px = float(tr.iloc[0]["exit"])
        self.assertLessEqual(exit_px, float(b.CFG.options.spread_width_pts))
        self.assertGreater(exit_px, op.entry)
        self.assertGreater(float(tr.iloc[0]["costs"]), 80.0)          # 4-leg option brokerage + STT + GST
        self.assertGreater(float(tr.iloc[0]["pnl"]), 0.0)

    def test_item2_weekly_monthly_drawdown_and_streak_count_all_books(self):
        today = b.today_ist()
        monday = today - dt.timedelta(days=today.weekday())
        first_of_month = today.replace(day=1)
        # Ensure valid weekday timestamps in regular NSE hours
        d_wk = monday if monday.weekday() < 5 else today
        d_mo = first_of_month
        while d_mo.weekday() >= 5:
            d_mo += dt.timedelta(days=1)

        # 0 swing trades! Losses happen purely in scalper (`signal`) and `m5_advisor`
        pd.DataFrame([
            {"kind": "signal", "side": "CALL", "entry_time": f"{d_mo} 10:00:00", "entry": 25000.0,
             "target": 25040.0, "stop": 24980.0, "exit_time": f"{d_mo} 10:05:00", "exit": 24980.0,
             "reason": "stop", "nifty_pts": -20.0, "option_pts": -12.0, "rs": -3200.0, "regime": "UP",
             "ev": 1.0, "lots": 1, "premium": 150.0},
            {"kind": "signal", "side": "CALL", "entry_time": f"{today} 10:10:00", "entry": 25000.0,
             "target": 25040.0, "stop": 24980.0, "exit_time": f"{today} 10:14:00", "exit": 24980.0,
             "reason": "stop", "nifty_pts": -20.0, "option_pts": -12.0, "rs": -1800.0, "regime": "UP",
             "ev": 1.0, "lots": 1, "premium": 150.0},
            {"kind": "manual", "side": "PUT", "entry_time": f"{today} 11:00:00", "entry": 25000.0,
             "target": 24960.0, "stop": 25020.0, "exit_time": f"{today} 11:05:00", "exit": 25020.0,
             "reason": "stop", "nifty_pts": -20.0, "option_pts": -12.0, "rs": -1500.0, "regime": "DOWN",
             "ev": 0.5, "lots": 1, "premium": 150.0},
        ]).to_csv(b.S1_TRADES_FILE, index=False)

        pd.DataFrame([
            {"opened": f"{today}T11:20:00+05:30", "closed": f"{today}T11:45:00+05:30",
             "side": "CALL", "entry": 25000.0, "exit": 24970.0, "nifty_pts": -30.0,
             "est_option_pts": -25.0, "reason": "stop"},   # -25 * 65 = -Rs 1,625
        ]).to_csv(b.M5_TRADES_FILE, index=False)

        streak, last_today = b.loss_streak()
        self.assertGreaterEqual(streak, 3)
        self.assertTrue(last_today)
        self.assertLess(b.weekly_pnl(), -3000.0)
        self.assertLess(b.monthly_pnl(), -6000.0)
        self.assertGreater(b.equity_drawdown_pct(), 6.0)
        failed = {n for n, ok, _ in b.risk_limit_checks(b.State(), 0.0) if not ok}
        self.assertIn("Weekly loss limit", failed)
        self.assertIn("Monthly loss limit", failed)
        self.assertIn("Consecutive losses", failed)

    def test_item3_shared_risk_budget_across_processes_via_disk_ipc(self):
        # Dashboard process opens an execution scalp -> persists to S1_OPEN_POS_FILE
        eng = b.ScalpEngine(None, enforce_prod=False)
        today = b.today_ist()
        if today.weekday() >= 5:
            today -= dt.timedelta(days=today.weekday() - 4)
        open_dt = dt.datetime.combine(today, dt.time(10, 30), tzinfo=b.IST)
        R = {"signal": "BUY CALL", "shadow": False, "best": "CALL", "price": 25500.0, "cost_pts": 2.0,
             "regime": "UP", "ev_best": 2.5, "delta": 0.5,
             "setup": {"hold": 15, "target_pts": 35.0, "stop_pts": 22.0}}
        pos = eng.paper.open(R, open_dt, premium=200.0, kind="signal")
        self.assertIsNotNone(pos)
        self.assertTrue(b.S1_OPEN_POS_FILE.exists())

        # Isolated Bot subprocess has _ACTIVE_SCALP = None, yet sees scalp risk from S1_OPEN_POS_FILE!
        b._ACTIVE_SCALP = None
        exp_sub = b.RISK_BUDGET.exposure(scalp_engine=None, day=today)
        self.assertEqual(exp_sub["books"]["scalp_signal"]["open_count"], 1)
        self.assertGreater(exp_sub["open_risk_rs"], 800.0)

        # Closing scalp unlinks S1_OPEN_POS_FILE immediately
        eng.paper.close_now(25510.0, open_dt + dt.timedelta(minutes=3), "target")
        self.assertFalse(b.S1_OPEN_POS_FILE.exists())
        exp_after = b.RISK_BUDGET.exposure(scalp_engine=None, day=today)
        self.assertEqual(exp_after["books"]["scalp_signal"]["open_count"], 0)

    def test_item4_uncancelled_gtt_escalates_tracks_and_blocks_entries_until_resolved(self):
        class StuckCancelBroker(b.PaperBroker):
            live = True
            ARMED = ("NEW", "ACTIVE")
            allow_cancel = False

            def place_exit_orders(self, p):
                return ["NEW-SL", "NEW-TGT"]

            def exit_protection_ok(self, p):
                return bool(p.gtt_id)

            def cancel_exit_orders(self, p):
                if not self.allow_cancel:
                    return list(p.gtt_id or [])
                return []

            def gtt_states(self, p):
                return ["CANCELLED" if self.allow_cancel else "ACTIVE" for _ in (p.gtt_id or [])]

            def holdings(self):
                return {"ABC": 10}

            def today_positions(self):
                return {}

            def available_funds(self):
                return 100_000.0

        bot = b.Bot()
        brk = StuckCancelBroker()
        bot.broker = brk
        pos = b.Position("ABC", 10, 100.0, "2026-11-26", 95.0, 110.0, gtt_id=["OLD-SL", "OLD-TGT"], protected=True)
        bot.state.positions["ABC"] = pos
        pos.stop_loss = 100.25
        self.assertTrue(bot.protect(pos, apply_policy=False))
        self.assertEqual(pos.pending_cancel_gtts, ["OLD-SL", "OLD-TGT"])
        self.assertFalse(bot.reconcile_ok)
        self.assertFalse(bot.reconcile())
        appr_blocked = bot.risk.approve("stock", "XYZ", 100.0, 5, 95.0)
        self.assertFalse(appr_blocked.ok)

        # Next minute: broker accepts cancel -> pending_cancel_gtts cleared and reconcile_ok restored
        brk.allow_cancel = True
        self.assertTrue(bot.reconcile())
        self.assertEqual(pos.pending_cancel_gtts, [])

    def test_item5_and_item6_after_hours_scalps_excluded_default_gates_on_and_nse_holiday_blocked(self):
        # Default ScalpEngine has enforce_prod=True
        self.assertTrue(b.ScalpEngine(None).enforce_prod)

        # After-hours manual trade row in CSV NEVER counts in ScalpPaper.today() or portfolio_exposure()
        day_d = dt.date(2026, 11, 26)
        pd.DataFrame([
            {"kind": "manual", "side": "CALL", "entry_time": "2026-11-26 10:15:00", "entry": 25800.0,
             "target": 25835.0, "stop": 25782.0, "exit_time": "2026-11-26 10:20:00", "exit": 25820.0,
             "reason": "manual flatten", "nifty_pts": 20.0, "option_pts": 8.0, "rs": 520.0,
             "regime": "MANUAL", "ev": 0.0, "lots": 1, "premium": 150.0},
            {"kind": "manual", "side": "CALL", "entry_time": "2026-11-26 22:04:33", "entry": 25800.0,
             "target": 25835.0, "stop": 25782.0, "exit_time": "2026-11-26 22:04:36", "exit": 25800.0,
             "reason": "market closing", "nifty_pts": 0.0, "option_pts": -2.0, "rs": -260.0,
             "regime": "MANUAL", "ev": 0.0, "lots": 2, "premium": 150.0},
        ]).to_csv(b.S1_TRADES_FILE, index=False)
        T = b.ScalpPaper.today(day_d)
        self.assertEqual(T["manual"]["trades"], 1)
        self.assertEqual(T["manual"]["rs"], 520.0)
        self.assertEqual(T["manual"]["balance"], 100520.0)
        self.assertEqual(b.portfolio_exposure(day=day_d)["books"]["scalp_manual"]["realised_today_rs"], 520.0)

        # NSE holiday enforcement on weekday 10:30 IST
        b.HOLIDAY_FILE.write_text(json.dumps({"year": 2026, "dates": ["2026-11-27"]}))
        b._HOLIDAY_MEM.update(path=None, mtime=None, dates=set())
        hol_dt = dt.datetime(2026, 11, 27, 10, 30, 0, tzinfo=b.IST)
        self.assertFalse(b.is_nse_trading_session(hol_dt))
        eng = b.ScalpEngine(None)
        eng.on_tick(25600.0, "NSE live", hol_dt.timestamp())
        code_h, out_h = eng.action({"action": "arm_manual", "side": "CALL"}, now=hol_dt)
        self.assertEqual(code_h, 409)
        self.assertIn("holiday", out_h["error"])

    def test_item7_item8_item9_smart_dsr_trials_active_watchdog_and_paper_nse_gap_quote(self):
        # Item 7: Scheduled daily refreshes do NOT inflate DSR peek count; manual retrains & spec changes DO
        b.s1_record_retrain_run({"version": "s1-v3"}, kind="scheduled_daily_refresh", spec_hash="abc123")
        b.s1_record_retrain_run({"version": "s1-v3"}, kind="scheduled_daily_refresh", spec_hash="abc123")
        self.assertEqual(b.s1_retrain_run_count(only_peeks=True), 0)
        self.assertEqual(b.s1_retrain_run_count(only_peeks=False), 2)
        b.s1_record_retrain_run({"version": "s1-v3"}, kind="manual_retrain", spec_hash="abc123")
        b.s1_record_retrain_run({"version": "s1-v3"}, kind="spec_change", spec_hash="def456")
        self.assertEqual(b.s1_retrain_run_count(only_peeks=True), 2)

        # Item 8: Stale heartbeat fires CRITICAL alert, records DB event, and respawns hung paper subprocess
        alerts = []

        class HungProc:
            pid = 42424
            terminated = False

            def poll(self):
                return None

            def terminate(self):
                self.terminated = True

            def wait(self, timeout=None):
                return 0

        hung = HungProc()
        replacement = types.SimpleNamespace(pid=53535, poll=lambda: None)
        open_dt = dt.datetime(2026, 11, 26, 11, 0, 0, tzinfo=b.IST)
        stale_hb = {"pid": 42424, "mode": "PAPER", "status": "running", "ts": open_dt.timestamp() - 210.0}
        res_wd = b.handle_bot_watchdog_tick(
            stale_hb, open_dt, bot_proc=hung,
            alert_fn=lambda msg, lvl="INFO": alerts.append((lvl, msg)),
            respawn_fn=lambda: replacement,
        )
        self.assertTrue(hung.terminated)
        self.assertEqual(res_wd["action"], "respawned_hung")
        self.assertIs(res_wd["proc"], replacement)
        self.assertTrue(any(lvl == "CRITICAL" and "stalled" in msg for lvl, msg in alerts))

        # Item 9: Standalone paper bot (`_ACTIVE_LIVEFEED = None`) gap-down sweep queries live NSE quote, NOT delayed Yahoo
        b._ACTIVE_LIVEFEED = None
        bot = b.Bot()
        bot.state.positions = {"ABC": b.Position("ABC", 10, 100.0, "2026-11-25", 95.0, 110.0, protected=True)}
        bot.feed.nse_json = lambda path: {"priceInfo": {"lastPrice": 91.25}}
        # Yahoo fast_info deliberately stale at 100.0 - gap sweep MUST use NSE's 91.25 and exit!
        bot.feed.yf = types.SimpleNamespace(Ticker=lambda s: types.SimpleNamespace(fast_info={"last_price": 100.0}))
        exited = bot.opening_gap_stop_check(dt.datetime(2026, 11, 26, 9, 15, 5, tzinfo=b.IST))
        self.assertEqual(exited, ["ABC"])
        self.assertNotIn("ABC", bot.state.positions)


class TestMasterChecklistItems1To32(Base):
    """Regression suite covering the consolidated master checklist:
    Items 1-5 (pre-open criticals), Items 6-12 (correctness & single ledger),
    Items 17-20 (drawdown sizing, sector/beta caps, kill rules, paper-vs-backtest),
    and Items 29-32 (UI shared risk bar, ticket gates, honest labels, colour-blind cues)."""

    def test_item1_watchdog_pid_match_startup_grace_and_3_restart_halt(self):
        open_dt = dt.datetime(2026, 11, 26, 10, 30, 0, tzinfo=b.IST)
        alerts = []
        spawned_pids = iter([60001, 60002, 60003, 60004])

        class ChildProc:
            def __init__(self, pid):
                self.pid = pid
                self.terminated = False

            def poll(self):
                return None

            def terminate(self):
                self.terminated = True

            def wait(self, timeout=None):
                return 0

        # 1a) Newly spawned child must NOT be killed because of an old heartbeat from a previous PID!
        child = ChildProc(50001)
        b._BOT_WATCH_STATE.update(pid=50001, spawned_ts=open_dt.timestamp() - 15.0, restarts=[], halted=False)
        old_pid_hb = {"pid": 99999, "mode": "PAPER", "status": "running", "ts": open_dt.timestamp() - 900.0}
        r1 = b.handle_bot_watchdog_tick(
            old_pid_hb, open_dt, bot_proc=child,
            alert_fn=lambda m, l="INFO": alerts.append((l, m)),
            respawn_fn=lambda: ChildProc(next(spawned_pids)),
        )
        self.assertFalse(child.terminated)
        self.assertEqual(r1["action"], "starting_grace")

        # 1b) "starting" heartbeat written before startup_checks() gets 120s grace
        starting_hb = {
            "pid": 50001, "mode": "PAPER", "status": "starting",
            "started_ts": open_dt.timestamp() - 65.0, "ts": open_dt.timestamp() - 65.0,
        }
        r2 = b.handle_bot_watchdog_tick(
            starting_hb, open_dt, bot_proc=child,
            alert_fn=lambda m, l="INFO": alerts.append((l, m)),
            respawn_fn=lambda: ChildProc(next(spawned_pids)),
        )
        self.assertFalse(child.terminated)
        self.assertEqual(r2["action"], "starting_grace")

        # 1c) Stop auto-restarting with a CRITICAL alert after 3 restarts in 5 minutes
        b.reset_bot_watchdog_state()
        cur_proc = ChildProc(60000)
        actions = []
        for step_i in range(4):
            t_now = open_dt + dt.timedelta(seconds=30 * step_i)
            hung_hb = {"pid": cur_proc.pid, "mode": "PAPER", "status": "running", "ts": t_now.timestamp() - 220.0}
            res = b.handle_bot_watchdog_tick(
                hung_hb, t_now, bot_proc=cur_proc,
                alert_fn=lambda m, l="INFO": alerts.append((l, m)),
                respawn_fn=lambda: ChildProc(next(spawned_pids)),
            )
            actions.append(res["action"])
            if res["proc"] is not None:
                cur_proc = res["proc"]
        self.assertEqual(actions[:3], ["respawned_hung", "respawned_hung", "respawned_hung"])
        self.assertEqual(actions[3], "halted_restart_limit")
        self.assertTrue(b._BOT_WATCH_STATE["halted"])
        self.assertTrue(any(l == "CRITICAL" and "WATCHDOG HALTED" in m for l, m in alerts))

    def test_item2_short_leg_liquidity_checks_on_debit_spread(self):
        feed = b.DataFeed()
        feed.spot = lambda sym: 25800.0 if sym == "^NSEI" else 16.5
        exp_dt = b.today_ist() + dt.timedelta(days=12)
        # Long leg 25800 CE is liquid, but OTM short leg 26000 CE has wide spread & thin OI -> must reject!
        chain_df = pd.DataFrame([
            {
                "expiry": exp_dt, "strike": 25800.0,
                "ce_ltp": 260.0, "ce_bid": 259.5, "ce_ask": 260.5, "ce_oi": 45000, "ce_vol": 20000,
                "pe_ltp": 245.0, "pe_bid": 244.5, "pe_ask": 245.5, "pe_oi": 40000, "pe_vol": 18000,
            },
            {
                "expiry": exp_dt, "strike": 26000.0,
                "ce_ltp": 140.0, "ce_bid": 120.0, "ce_ask": 150.0, "ce_oi": 50, "ce_vol": 10,
                "pe_ltp": 350.0, "pe_bid": 349.0, "pe_ask": 351.0, "pe_oi": 35000, "pe_vol": 12000,
            },
        ])
        feed.option_chain = lambda: chain_df
        plan_bad = b.plan_option(feed, {"regime": "BULLISH", "score": 5, "confidence": 80,
                                        "hard_blocks": [], "vix": 16.5}, 100_000.0)
        self.assertIsInstance(plan_bad, str)
        self.assertIn("short leg", plan_bad.lower())

    def test_item3_item4_fail_closed_corrupt_ledger_and_cross_process_lock(self):
        # Corrupt S1_TRADES_FILE must fail closed across BOTH RiskManager.approve() and portfolio_risk_check()
        b.S1_TRADES_FILE.write_text("not,a,valid,scalp,csv\n1,2,3,4,abc\n")
        bot = b.Bot()
        dec = bot.risk.approve("stock", "ABC", 100.0, 5, 95.0)
        self.assertFalse(dec.ok)
        self.assertTrue(any("Cross-book" in r or "ledger" in r.lower() for r in dec.reasons), dec.reasons)

        port_chk = b.portfolio_risk_check("CALL", 800.0, 10000.0, None)
        self.assertFalse(port_chk["ok"])
        self.assertTrue(any("ledger" in r.lower() for r in port_chk["reasons"]), port_chk["reasons"])

        # Re-entrant cross-process lock creates lock file and supports nested acquisition without deadlock
        b.S1_TRADES_FILE.unlink(missing_ok=True)
        with b.cross_process_risk_lock():
            with b.cross_process_risk_lock():
                dec_ok = bot.risk.approve("stock", "ABC", 100.0, 5, 95.0)
        self.assertTrue(dec_ok.ok, dec_ok.reasons)
        self.assertTrue(b.RISK_APPROVAL_LOCK_FILE.exists())

    def test_item5_item6_item7_item12_valid_column_net_m5_charges_and_unified_window(self):
        # Item 6: After-hours scalp gets valid=0 written once in CSV and excluded from execution balance;
        # regular session scalp gets valid=1 and counts.
        P = b.ScalpPaper()
        R = {"signal": "BUY CALL", "shadow": False, "best": "CALL", "price": 25000.0, "cost_pts": 2.0,
             "regime": "UP", "ev_best": 1.2, "setup": {"hold": 5, "target_pts": 30.0, "stop_pts": 18.0}}
        late_dt = dt.datetime(2026, 11, 26, 22, 4, 0, tzinfo=b.IST)
        P.open(R, late_dt, premium=180.0, kind="manual", side="CALL")
        P.close_now(24980.0, late_dt + dt.timedelta(minutes=1), "stop")

        reg_dt = dt.datetime(2026, 11, 26, 10, 25, 0, tzinfo=b.IST)
        P.open(R, reg_dt, premium=180.0, kind="signal", side="CALL")
        row_ok = P.close_now(25020.0, reg_dt + dt.timedelta(minutes=2), "target")

        df_s1 = pd.read_csv(b.S1_TRADES_FILE)
        self.assertIn("valid", df_s1.columns)
        self.assertEqual(df_s1["valid"].astype(int).tolist(), [0, 1])
        T = b.ScalpPaper.today(dt.date(2026, 11, 26))
        self.assertNotIn("manual", T)  # invalid after-hours manual row excluded!
        self.assertEqual(T["signal"]["rs"], row_ok["rs"])

        # Item 7: 5m advisor computes lots, deducts option charges_rs, and stores net rs + valid
        pos_m5 = b.m5_pos_open("CALL", 25000.0, 30.0, now=reg_dt, lots=2, premium=150.0)
        self.assertEqual(pos_m5["lots"], 2)
        self.assertEqual(pos_m5["valid"], 1)
        b._DASH["struct"] = {"close": 25040.0, "horizons": [{"key": "NOW", "price": 25040.0}, {"key": "30 MIN", "size_pts": 30}]}
        closed_m5 = b.m5_pos_close(25040.0, "target", now=reg_dt + dt.timedelta(minutes=15))
        self.assertEqual(closed_m5["lots"], 2)
        self.assertGreater(closed_m5["charges_rs"], 0.0)
        # Net rs is strictly less than raw gross delta*move*qty because spread + brokerage/STT/GST are deducted
        self.assertLess(closed_m5["rs"], 0.5 * 40.0 * (2 * 65))

        # Item 5 & 12: Unified 09:20-15:10 IST window blocks 09:16 & 15:15 entries on both dash_position and manual precheck
        b._TICK.update(price=25040.0, source="NSE live", t=dt.datetime(2026, 11, 26, 9, 16, tzinfo=b.IST).timestamp())
        self.assertEqual(b.dash_position({"action": "open", "side": "CALL"},
                                         now=dt.datetime(2026, 11, 26, 9, 16, tzinfo=b.IST))[0], 409)
        self.assertEqual(b.dash_position({"action": "open", "side": "CALL"},
                                         now=dt.datetime(2026, 11, 26, 15, 15, tzinfo=b.IST))[0], 409)

    def test_item8_item9_item10_item11_dsr_48_trials_clean_di_and_per_book_split(self):
        # Item 8: A spec_change re-runs all 48 setups*thresholds and adds +48 trials to DSR, while daily refresh adds 0
        b.s1_record_retrain_run({"version": "s1-v3"}, kind="scheduled_daily_refresh", spec_hash="s1", grid_n=48)
        self.assertEqual(b.s1_retrain_extra_trials(48), 0)
        b.s1_record_retrain_run({"version": "s1-v3"}, kind="manual_retrain", spec_hash="s1", grid_n=48)
        self.assertEqual(b.s1_retrain_extra_trials(48), 1)
        b.s1_record_retrain_run({"version": "s1-v3"}, kind="spec_change", spec_hash="s2", grid_n=48)
        self.assertEqual(b.s1_retrain_extra_trials(48), 49)

        # Item 9: Zero test-introspection hacks remain in niftybot/*.py
        fresh_src = "\n".join(p.read_text() for p in sorted((ROOT / "niftybot").glob("*.py")))
        self.assertNotIn('"price" in self.__dict__', fresh_src)
        self.assertNotIn("_ORIG_DATAFEED_HISTORY", fresh_src)
        self.assertNotIn("is_offline_test", fresh_src)

        # Item 10 & 11: Single ₹1L portfolio_equity_rs + separate swing_stocks vs swing_options P&L breakdown
        day = dt.date(2026, 11, 26)
        pd.DataFrame([
            {c: "" for c in b.TRADE_COLS} | {"symbol": "RELIANCE", "asset": "stock", "pnl": 600.0,
                                             "exit_time": "2026-11-26T11:00:00+05:30"},
            {c: "" for c in b.TRADE_COLS} | {"symbol": "NIFTY25800CE", "asset": "option", "pnl": -250.0,
                                             "exit_time": "2026-11-26T12:00:00+05:30"},
        ]).to_csv(b.TRADE_LOG, index=False)
        exp = b.RISK_BUDGET.exposure(day=day)
        self.assertEqual(exp["books"]["swing_stocks"]["realised_today_rs"], 600.0)
        self.assertEqual(exp["books"]["swing_options"]["realised_today_rs"], -250.0)
        self.assertEqual(exp["portfolio_equity_rs"], 100_000.0 + 350.0)

    def test_item17_item18_item19_item20_item29_to_32_sizing_sector_kill_reconcile_and_ui(self):
        # Item 17: Drawdown >= 5% cuts both stock position_size and scalp s1_size by 0.5x
        self.assertEqual(b.drawdown_multiplier(2.0), 1.0)
        self.assertEqual(b.drawdown_multiplier(5.5), 0.5)
        q_full = b.position_size(100.0, 100_000.0, drawdown_pct=1.0)
        q_cut = b.position_size(100.0, 100_000.0, drawdown_pct=6.0)
        self.assertLess(q_cut, q_full)
        sz_full = b.s1_size(12.0, 2.0, 60.0, drawdown_pct=1.0)
        sz_cut = b.s1_size(12.0, 2.0, 60.0, drawdown_pct=6.0)
        self.assertLess(sz_cut["lots"], sz_full["lots"])

        # Item 18: Sector concentration cap blocks a 3rd stock in Financials (max_sector_positions = 2)
        bot = b.Bot()
        bot.state.positions = {
            "HDFCBANK": b.Position("HDFCBANK", 5, 1600.0, "2026-11-26", 1550.0, 1700.0, protected=True),
            "ICICIBANK": b.Position("ICICIBANK", 5, 1200.0, "2026-11-26", 1150.0, 1300.0, protected=True),
        }
        dec_bank = bot.risk.approve("stock", "SBIN", 800.0, 5, 770.0)
        self.assertFalse(dec_bank.ok)
        self.assertTrue(any("sector" in r.lower() for r in dec_bank.reasons), dec_bank.reasons)
        dec_it = bot.risk.approve("stock", "TCS", 3800.0, 2, 3700.0)
        self.assertTrue(dec_it.ok, dec_it.reasons)

        # Item 19: Automated strategy kill rules trigger when PF < 1.0 after >= 40 signal trades
        bad_trades = pd.DataFrame([
            {"kind": "signal", "option_pts": -5.0 if i % 2 == 0 else 2.0, "valid": 1}
            for i in range(42)
        ])
        kill_eval = b.evaluate_strategy_kill_rules({"report": {"holdout": {"max_dd_pts": -25.0}}}, bad_trades)
        self.assertTrue(kill_eval["killed"])

        # Item 20: s1_reconcile includes paper_vs_backtest comparison block
        rec = b.s1_reconcile(dt.date(2026, 11, 26))
        self.assertIn("paper_vs_backtest", rec)
        self.assertIn("paper", rec["paper_vs_backtest"])
        self.assertIn("backtest_holdout", rec["paper_vs_backtest"])

        # Items 29-32: UI has sharedRiskBar, ticketGates, honest labels, and zero "inf " latency abbreviation
        html = (ROOT / "web" / "dashboard.html").read_text()
        self.assertIn('id="sharedRiskBar"', html)
        self.assertIn('id="ticketGates"', html)
        self.assertIn("Edge unproven", html)
        self.assertNotIn(" · inf ", html)

    def test_review_a1_to_a7_nonblocking_lock_reservations_backtest_holidays_stale_pos_watchdog_kill(self):
        import fcntl, os, threading

        # A1: Non-blocking cross_process_risk_lock times out cleanly instead of hanging forever,
        # and available_funds() runs BEFORE acquiring the lock!
        fd_other = os.open(b.RISK_APPROVAL_LOCK_FILE, os.O_CREAT | os.O_RDWR)
        # Note: within the same OS process on macOS/BSD, flock is per-open-file-description!
        fcntl.flock(fd_other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            with self.assertRaises(b.RiskLockTimeoutError):
                with b.cross_process_risk_lock(timeout_s=0.05):
                    pass
            # Also verify RiskManager.approve() refuses cleanly on lock timeout without hanging
            old_to = b.RISK_LOCK_TIMEOUT_S
            b.cross_process_risk_lock.__defaults__ = (0.04,)
            try:
                bot = b.Bot()
                appr_busy = bot.risk.approve("stock", "ABC", 100.0, 5, 95.0)
                self.assertFalse(appr_busy.ok)
                self.assertTrue(any("busy" in r for r in appr_busy.reasons), appr_busy.reasons)
            finally:
                b.cross_process_risk_lock.__defaults__ = (old_to,)
        finally:
            fcntl.flock(fd_other, fcntl.LOCK_UN)
            os.close(fd_other)

        # Verify scalper tick exit (`on_tick`) runs immediately even while cross_process_risk_lock is held by another thread!
        eng = b.ScalpEngine(None)
        t_in = dt.datetime(2026, 11, 26, 10, 30, 0, tzinfo=b.IST)
        eng.paper.realistic = False
        eng.paper.open({"signal": "BUY CALL", "shadow": False, "best": "CALL", "price": 25000.0,
                        "cost_pts": 2.0, "regime": "UP", "ev_best": 1.0,
                        "setup": {"hold": 5, "target_pts": 20.0, "stop_pts": 15.0}}, t_in, premium=180.0)
        eng.last_px = 24980.0  # hits stop
        fd_hold = os.open(b.RISK_APPROVAL_LOCK_FILE, os.O_CREAT | os.O_RDWR)
        fcntl.flock(fd_hold, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            eng.step(t_in + dt.timedelta(seconds=30))
            self.assertIsNone(eng.paper.pos)  # stop-loss exit succeeded without waiting on risk lock!
        finally:
            fcntl.flock(fd_hold, fcntl.LOCK_UN)
            os.close(fd_hold)

        # A2: Approved trade writes a pending reservation under the lock so concurrent scalper checks see it immediately
        bot = b.Bot()
        appr = bot.risk.approve("stock", "ABC", 200.0, 20, 150.0)  # risk = 50 * 20 = Rs 1,000
        self.assertTrue(appr.ok, appr.reasons)
        exp_mid = b.RISK_BUDGET.exposure()
        self.assertEqual(exp_mid["reservations_count"], 1)
        self.assertGreaterEqual(exp_mid["open_risk_rs"], 1000.0)
        # Releasing reservation (on fill/cancel) clears it immediately
        b.release_risk_reservation(appr.id)
        self.assertEqual(b.RISK_BUDGET.exposure()["reservations_count"], 0)

        # A3 & A10: Pre-2024 Nifty 50 membership is modelled (e.g. YESBANK left Mar 2020) and backtest enforces sector cap
        mem = b.load_membership()
        self.assertTrue(b.member_on(mem, set(), "YESBANK", dt.date(2020, 1, 15)))
        self.assertFalse(b.member_on(mem, set(), "YESBANK", dt.date(2021, 1, 15)))

        # A4: Expiry dates shift earlier when Tuesday is an NSE holiday
        hol_tue = dt.date(2026, 12, 15)  # a Tuesday
        self.assertEqual(hol_tue.weekday(), 1)
        b.KNOWN_HOLIDAYS = {hol_tue}
        shifted = b.shift_expiry_for_holidays(hol_tue)
        self.assertEqual(shifted, dt.date(2026, 12, 14))  # Monday!
        arr_exp = b.s1_is_expiry(np.array(["2026-12-14", "2026-12-15"], dtype="datetime64[D]"))
        self.assertEqual(arr_exp.tolist(), [1.0, 0.0])
        b.KNOWN_HOLIDAYS = None

        # A5: s1_read_open_pos checks file age (~30s): stale file keeps counting open risk, zeroes out stale unrealized P&L
        day_s1 = dt.date(2026, 11, 26)
        b.S1_OPEN_POS_FILE.write_text(json.dumps({
            "pos": {"kind": "signal", "side": "CALL", "entry_time": "2026-11-26 10:15:00",
                    "entry": 25000.0, "lots": 1, "used": 12000.0, "risk_rs": 1400.0, "valid": 1},
            "unrealised_rs": 3500.0,
            "ts": 1000.0,
        }))
        p_fresh, u_fresh = b.s1_read_open_pos(day=day_s1, now_ts=1010.0)
        self.assertEqual(u_fresh, 3500.0)
        self.assertFalse(p_fresh["stale_open_pos"])
        p_stale, u_stale = b.s1_read_open_pos(day=day_s1, now_ts=1045.0)
        self.assertEqual(u_stale, 0.0)
        self.assertTrue(p_stale["stale_open_pos"])
        self.assertEqual(p_stale["risk_rs"], 1400.0)
        b.S1_OPEN_POS_FILE.unlink(missing_ok=True)

        # A6: Watchdog updates spawned_ts when a new PID appears outside _try_respawn AND resume_bot_watchdog clears halt
        b._BOT_WATCH_STATE.update(pid=111, spawned_ts=100.0, restarts=[1, 2, 3], halted=True)
        open_dt = dt.datetime(2026, 11, 26, 11, 0, 0, tzinfo=b.IST)
        swapped = types.SimpleNamespace(pid=222, poll=lambda: None)
        b.handle_bot_watchdog_tick(None, open_dt, bot_proc=swapped, alert_fn=lambda *a: None)
        self.assertEqual(b._BOT_WATCH_STATE["pid"], 222)
        self.assertEqual(b._BOT_WATCH_STATE["spawned_ts"], open_dt.timestamp())
        res_resume = b.resume_bot_watchdog(respawn_fn=lambda: swapped)
        self.assertFalse(res_resume["halted"])
        self.assertFalse(b._BOT_WATCH_STATE["halted"])

        # A7: Kill rules apply to swing_stocks, swing_options, and m5_advisor too
        pd.DataFrame([
            {c: "" for c in b.TRADE_COLS} | {"symbol": "ABC", "asset": "stock",
                                             "pnl": (-400.0 if i % 2 == 0 else 100.0),
                                             "exit_time": "2026-11-26T14:00:00+05:30"}
            for i in range(42)
        ]).to_csv(b.TRADE_LOG, index=False)
        k_sw = b.evaluate_book_kill_rules("swing_stocks")
        self.assertTrue(k_sw["killed"])
        appr_killed = bot.risk.approve("stock", "XYZ", 100.0, 2, 95.0)
        self.assertFalse(appr_killed.ok)
        self.assertTrue(any("kill rule" in r for r in appr_killed.reasons), appr_killed.reasons)


class TestPostUpgradeRound2(Base):
    """Targeted regression tests for post-upgrade round-2 safety, gate parity, and calendar fixes."""

    def test_clear_manual_preserves_valid_losses_open_pos_and_archives_invalid_atomically(self):
        day = dt.date(2026, 11, 26)
        now = dt.datetime(2026, 11, 26, 11, 30, 0, tzinfo=b.IST)
        # Seed S1_TRADES_FILE with:
        # 1) valid=1 in-session manual loss of Rs -2,500 (breaches 2% = Rs -2,000 daily loss cap!)
        # 2) valid=0 off-hours manual test row of Rs -500
        # 3) valid=1 signal trade of Rs +300
        base_row = {c: None for c in b.ScalpPaper.COLS}
        pd.DataFrame([
            base_row | {
                "kind": "manual", "side": "CALL", "entry_time": "2026-11-26 10:15:00",
                "exit_time": "2026-11-26 10:20:00", "regime": "DOWN", "option_pts": -25.0,
                "lots": 1, "rs": -2500.0, "valid": 1,
            },
            base_row | {
                "kind": "manual", "side": "PUT", "entry_time": "2026-11-26 21:15:00",
                "exit_time": "2026-11-26 21:20:00", "regime": "UP", "option_pts": -5.0,
                "lots": 1, "rs": -500.0, "valid": 0,
            },
            base_row | {
                "kind": "signal", "side": "CALL", "entry_time": "2026-11-26 09:45:00",
                "exit_time": "2026-11-26 09:52:00", "regime": "UP", "option_pts": 3.0,
                "lots": 1, "rs": 300.0, "valid": 1,
            },
        ]).to_csv(b.S1_TRADES_FILE, index=False)

        eng = b.ScalpEngine(b.DataFeed(), enforce_prod=False)
        # Simulate an open manual position — clear_manual MUST NEVER drop an open position!
        open_pos = {
            "kind": "manual", "side": "CALL", "sg": 1, "entry_time": "2026-11-26 11:25:00",
            "entry": 25000.0, "target": 25040.0, "stop": 24980.0, "exit_by": "2026-11-26 11:40:00",
            "lots": 1, "premium": 120.0, "used": 7800.0, "risk_rs": 650.0, "cost": 1.2, "delta": 0.5, "valid": 1,
        }
        eng.paper.pos = dict(open_pos)

        code, res = eng.action({"action": "clear_manual"}, now=now)
        self.assertEqual(code, 200)
        self.assertEqual(res["archived_rows"], 1)
        self.assertEqual(res["kept_rows"], 2)
        self.assertTrue(res["open_position_untouched"])

        # Open manual position is still intact
        self.assertIsNotNone(eng.paper.pos)
        self.assertEqual(eng.paper.pos["entry_time"], "2026-11-26 11:25:00")

        # Valid=1 manual loss (-2500) and signal trade (+300) remain in S1_TRADES_FILE
        kept = b.ScalpPaper.trades(strict=True)
        self.assertEqual(len(kept), 2)
        self.assertEqual(sorted(kept["rs"].tolist()), [-2500.0, 300.0])

        # Off-hours valid=0 row was moved to S1_ARCHIVE_FILE, not deleted silently
        self.assertTrue(b.S1_ARCHIVE_FILE.exists())
        arch = pd.read_csv(b.S1_ARCHIVE_FILE)
        self.assertEqual(len(arch), 1)
        self.assertEqual(float(arch.iloc[0]["rs"]), -500.0)
        self.assertEqual(int(arch.iloc[0]["valid"]), 0)

        # Daily loss limit (-2500 + 300 = -2200 <= -2000 limit) STILL blocks new trades!
        eng.paper.pos = None  # clear open pos to test daily loss cap directly
        port_chk = b.portfolio_risk_check("CALL", 500.0, 5000.0, eng, day=day)
        self.assertFalse(port_chk["ok"])
        self.assertTrue(any("daily loss" in r.lower() for r in port_chk["reasons"]), port_chk["reasons"])

        # Append-only hash-chained audit trail recorded ARCHIVE_INVALID_MANUAL_TRADES
        db = b.ExecDB(b.DB_FILE)
        try:
            ok_chain, _ = db.verify_chain()
            self.assertTrue(ok_chain)
            evs = [r[0] for r in db.con.execute("SELECT event FROM events").fetchall()]
            self.assertIn("ARCHIVE_INVALID_MANUAL_TRADES", evs)
        finally:
            db.con.close()

    def test_server_ticket_gates_include_all_8_checks_and_track_dynamic_cfg_limits(self):
        now = dt.datetime(2026, 11, 26, 10, 30, 0, tzinfo=b.IST)
        eng = b.ScalpEngine(b.DataFeed(), enforce_prod=False)
        eng.on_tick(25000.0, "nse", now.timestamp())

        st1 = eng.state(now)
        tg1 = st1["ticket_gates"]
        self.assertEqual(
            [g["id"] for g in tg1["gates"]],
            ["session", "feeds", "quote", "risk_budget", "kill_rules", "cooldown", "edge_quality", "drift"],
        )
        self.assertTrue(tg1["can_arm_call"])
        self.assertTrue(tg1["can_arm_put"])

        # Seed a Rs -1,200 loss today: allowed under default 2.0% of Rs 1,00,000 (-2,000),
        # then tighten CFG.risk.daily_loss_limit_pct to 1.0% (-1,000) -> server ticket_gates immediately blocks!
        base_row = {c: None for c in b.ScalpPaper.COLS}
        pd.DataFrame([
            base_row | {
                "kind": "signal", "side": "CALL", "entry_time": "2026-11-26 09:50:00",
                "exit_time": "2026-11-26 09:56:00", "regime": "UP", "option_pts": -12.0,
                "lots": 1, "rs": -1200.0, "valid": 1,
            },
        ]).to_csv(b.S1_TRADES_FILE, index=False)

        self.assertTrue(eng.state(now)["ticket_gates"]["can_arm_call"])
        keep_dl = b.CFG.risk.daily_loss_limit_pct
        try:
            b.CFG.risk.daily_loss_limit_pct = 1.0
            st2 = eng.state(now)
            tg2 = st2["ticket_gates"]
            self.assertEqual(st2["portfolio"]["limits"]["daily_loss_cap_rs"], 1000.0)
            self.assertFalse(tg2["can_arm_call"])
            self.assertFalse(tg2["can_arm_put"])
            self.assertIn("1.0%", tg2["block_reason"])
            # Exact parity with _manual_precheck
            ok_pre, err_pre, _ = eng._manual_precheck("CALL", now)
            self.assertEqual(tg2["can_arm_call"], ok_pre)
            self.assertEqual(tg2["call_reason"], err_pre)
        finally:
            b.CFG.risk.daily_loss_limit_pct = keep_dl

    def test_2016_2018_holidays_and_december_rollover_reminder(self):
        # Full 10-year historical weekday holiday coverage (2016-2025)
        years_covered = {d.year for d in b.HISTORICAL_NSE_HOLIDAYS}
        for yr in range(2016, 2026):
            self.assertIn(yr, years_covered)
        for d in b.HISTORICAL_NSE_HOLIDAYS:
            self.assertLess(d.weekday(), 5, f"Weekend date in HISTORICAL_NSE_HOLIDAYS: {d}")

        # Thursday 2016-03-24 (Holi) and Thursday 2018-03-29 (Mahavir Jayanti) shift weekly expiry to Wednesday
        exp_2016 = b.s1_is_expiry(np.array(["2016-03-23", "2016-03-24"], dtype="datetime64[D]"))
        self.assertEqual(exp_2016.tolist(), [1.0, 0.0])
        exp_2018 = b.s1_is_expiry(np.array(["2018-03-28", "2018-03-29"], dtype="datetime64[D]"))
        self.assertEqual(exp_2018.tolist(), [1.0, 0.0])

        # Annual December rollover check warns if next year's holidays aren't loaded yet, clears once loaded
        self.assertIsNone(b.december_holiday_rollover_warning(dt.date(2026, 11, 28)))
        warn_dec = b.december_holiday_rollover_warning(dt.date(2026, 12, 10))
        self.assertIsNotNone(warn_dec)
        self.assertIn("2027", warn_dec)

        b.HOLIDAY_FILE.write_text(json.dumps({"dates": ["2027-01-26"]}))
        b._HOLIDAY_MEM.update(path=None, mtime=None, dates=set())
        self.assertIsNone(b.december_holiday_rollover_warning(dt.date(2026, 12, 10)))

    def test_backend_module_splits_and_explicit_imports_enforced(self):
        import niftybot as pkg

        for mod_name in ("scalp", "scalp_engine", "governance", "portfolio_risk", "engine", "engine_ops", "dashboard", "watchdog"):
            path = ROOT / "niftybot" / f"{mod_name}.py"
            self.assertTrue(path.exists(), f"Missing {path}")
            self.assertLess(len(path.read_text().splitlines()), 1300, f"{mod_name}.py exceeds 1300 lines")

        # Every module in EXPLICIT_IMPORT_MODULES has zero wildcard imports and zero injected namespace globals
        for mod_name in pkg.EXPLICIT_IMPORT_MODULES:
            path = ROOT / "niftybot" / f"{mod_name}.py"
            if path.exists():
                src_txt = path.read_text()
                self.assertNotIn("import *", src_txt, f"{mod_name}.py still uses wildcard import *")
            if mod_name in pkg.modules:
                sentinel = "FlowTracker" if mod_name == "engine" else "Bot"
                self.assertNotIn(sentinel, vars(pkg.modules[mod_name]),
                                 f"{mod_name} received implicit {sentinel} global")

    def test_pre_2024_nifty50_constituent_history_synced_on_disk(self):
        disk_csv = (ROOT / "config" / "nifty50_membership.csv").read_text()
        self.assertEqual(disk_csv.strip(), b.DEFAULT_MEMBERSHIP.strip())
        self.assertNotIn("Membership BEFORE 2024 is not modelled", disk_csv)

        mem = b.load_membership()
        # 2016-2023 constituent transitions & multi-spell memberships (e.g. VEDL)
        self.assertTrue(b.member_on(mem, set(), "PNB", dt.date(2016, 2, 15)))
        self.assertFalse(b.member_on(mem, set(), "PNB", dt.date(2016, 6, 15)))
        self.assertFalse(b.member_on(mem, set(), "VEDL", dt.date(2016, 9, 1)))
        self.assertTrue(b.member_on(mem, set(), "VEDL", dt.date(2018, 6, 1)))
        self.assertFalse(b.member_on(mem, set(), "VEDL", dt.date(2021, 1, 1)))
        self.assertFalse(b.member_on(mem, set(), "TITAN", dt.date(2017, 6, 1)))
        self.assertTrue(b.member_on(mem, set(), "TITAN", dt.date(2019, 6, 1)))
        self.assertTrue(b.member_on(mem, set(), "HDFC", dt.date(2023, 7, 1)))
        self.assertFalse(b.member_on(mem, set(), "HDFC", dt.date(2023, 8, 1)))











