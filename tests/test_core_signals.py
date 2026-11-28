"""Unit tests for indicators, sizing, costs, risk limits, state persistence, data validation, locks, calendar, and layout."""
from __future__ import annotations

import datetime as dt
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from tests.helpers import _LOG_TMP, IST, Base, b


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
        with self.assertRaises(sqlite3.DatabaseError):
            db.con.execute("DELETE FROM events")
        with self.assertRaises(sqlite3.DatabaseError):
            db.con.execute("UPDATE events SET detail='x'")
        self.assertEqual(db.get(oid)["status"], "CREATED")

    def test_old_trade_log_is_kept_aside(self):
        b.TRADE_LOG.write_text("symbol,qty,pnl\nOLD,1,5\n")
        b.log_trade({"symbol": "NEW", "pnl": 1})
        self.assertEqual(len(list(self.tmp.glob("trade_log_old_*.csv"))), 1)
        self.assertEqual(pd.read_csv(b.TRADE_LOG)["symbol"].tolist(), ["NEW"])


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
