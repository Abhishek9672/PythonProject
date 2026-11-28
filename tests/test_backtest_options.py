"""Unit tests for historical Nifty 50 membership, portfolio backtest, walk-forward folds, strategy variants, and swing options."""
from __future__ import annotations

import datetime as dt
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
from tests.helpers import _LOG_TMP, IST, ROOT, Base, FakeLiveBroker, b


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
