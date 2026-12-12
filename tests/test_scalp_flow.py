"""Unit tests for 1-minute scalper features, outcomes, model selection, option-chain quotes, volume profile, and money flow."""
from __future__ import annotations

import datetime as dt
import json
import sys
import types
from unittest import mock

import numpy as np
import pandas as pd
from tests.helpers import ROOT, SMALL, Base, b, chain_rows, nse_fut, nse_stocks, one_min, profit_reading, vol_market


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
        orig_rules = dict(b.S1_RULES)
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
            b.S1_RULES.clear()
            b.S1_RULES.update(orig_rules)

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
        fe_src = "\n".join(
            p.read_text() for p in sorted((ROOT / "frontend" / "src").rglob("*")) if p.suffix in (".ts", ".tsx")
        )
        for k in ('addEventListener("scalp"', "/api/scalp", "Scalp Execution Ticket", "Recent trades", "P&amp;L ₹", "Equity"):
            self.assertIn(k, fe_src)
        self.assertNotIn("dangerouslySetInnerHTML", fe_src)
        self.assertIn("scalp", sys.modules["niftybot"].MODULES)
        self.assertIn("optionchain", sys.modules["niftybot"].MODULES)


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
        self.assertEqual(p.read_text().splitlines()[0].strip().split(","), b.OC_COLS)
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
        z = b.s1_size(50.0, 2.25, 210.0)                   # 1 lot would lose more than 1.5% on 1m
        self.assertEqual((z["lots"], z["skip"]), (0, "stop too wide for the risk limit"))
        z5 = b.s1_size(57.4, 1.30, 200.0, tf_min=5)        # 5m scalp (2.0x ATR ~57.4p) fits 2.5% / Rs 2,500 5m cap
        self.assertEqual((z5["lots"], z5["by_risk"], z5["by_premium"]), (1, 1, 1))
        self.assertLessEqual(z5["risk_rs"], 2500)
        z5_wide = b.s1_size(100.0, 2.0, 200.0, tf_min=5)   # extreme 100p stop still rejected on 5m
        self.assertEqual((z5_wide["lots"], z5_wide["skip"]), (0, "stop too wide for the risk limit"))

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
        b.ScalpPaper.seed_trades(pd.DataFrame(rows, columns=old_cols))
        b.oc_record({"time": "09:47:00", "ce": 201.4, "pe": 220.0, "cost_pts": 1.7}, dt.date(2026, 11, 26))
        T = b.ScalpPaper.today(dt.date(2026, 11, 26))["shadow"]
        self.assertEqual([r["lots"] for r in T["last"]], [1, 1])
        self.assertEqual(T["rs"], -1879 + 2469)
        self.assertEqual(T["balance"], 100000 - 1879 + 2469)
        self.assertEqual(T["max_dd"], -1879)
        # the next trade saved persists cleanly in SQLite with full schema
        P = b.ScalpPaper()
        now = dt.datetime(2026, 11, 26, 11, 0, tzinfo=b.IST)
        P.open({"signal": "WAIT", "shadow": True, "best": "CALL", "price": 25800.0, "cost_pts": 2.0, "regime": "UP",
                "ev_best": 0.5, "setup": {"hold": 5, "target_pts": 30.0, "stop_pts": 20.0}}, now, premium=200.0)
        P.on_tick(25780.0, now + dt.timedelta(minutes=1))
        self.assertEqual(list(b.ScalpPaper.trades(strict=True).columns), b.ScalpPaper.COLS)
        self.assertEqual(b.ScalpPaper.today(now.date())["shadow"]["trades"], 3)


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
        self.assertEqual(p.read_text().splitlines()[0].strip().split(","), b.FLOW_COLS)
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
        fe_src = "\n".join(p.read_text() for p in sorted((ROOT / "frontend" / "src").rglob("*.tsx")))
        for k in ("50-Stock Cash", "Futures Flow", "Nifty 50 breadth", "OBI"):  # 10-Dec desk redesign labels
            self.assertIn(k, fe_src)
        eng = b.ScalpEngine(None)
        eng.flow = types.SimpleNamespace(public=lambda: {"lean": {"label": "MIXED"}})
        self.assertEqual(eng.state()["flow"]["lean"]["label"], "MIXED")


class TestPracticeScalps(Base):
    def setUp(self):
        super().setUp()
        b.S1_PRACTICE["mode"] = "model"                  # these tests are about the model-side rules

    def tearDown(self):
        b.S1_PRACTICE["mode"] = "sniper"
        super().tearDown()

    def reading(self, p_call=0.40, p_put=0.30, ev_call=-1.0, ev_put=-2.0, bar="11:00", target_opt=15.0, cost=1.6):
        return {"signal": "WAIT", "shadow": False, "best": "CALL", "price": 25900.0, "bar": bar, "cost_pts": cost,
                "regime": "UP", "atr_pts": 10.0, "ev_best": max(ev_call, ev_put), "next1": {"p_up": 0.5, "move_pts": 8.0},
                "sides": {"CALL": {"p_win": p_call, "ev": ev_call}, "PUT": {"p_win": p_put, "ev": ev_put}},
                "setup": {"hold": 5, "target_pts": 30.0, "stop_pts": 20.0, "target_opt": target_opt}}

    def test_all_checks_pass(self):
        now = dt.datetime(2026, 11, 26, 11, 0, 30, tzinfo=b.IST)
        C = b.s1_practice_check(self.reading(), "CALL", None, None, now)
        self.assertTrue(C["ok"], C)
        self.assertEqual(C["side"], "CALL")

    def test_each_check_can_block(self):
        now = dt.datetime(2026, 11, 26, 11, 0, 30, tzinfo=b.IST)
        cases = {"expected profit": self.reading(ev_call=-1.8), "clear lean": self.reading(p_put=0.37),
                 "confirmation": self.reading(), "profit room": self.reading(target_opt=1.0),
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

    def test_paper_playbook_trades_use_the_simple_exit_when_switched_on(self):
        from niftybot import simple_exit

        eng = b.ScalpEngine(None)
        eng.view30 = lambda: "CALL"
        now = dt.datetime(2026, 11, 26, 11, 0, 30, tzinfo=b.IST)
        with mock.patch.object(simple_exit, "PAPER_PRACTICE", True):
            self.assertTrue(eng.try_practice(self.reading(), now)["ok"])
        pos = eng.practice.pos
        self.assertTrue(pos["simple_exit"])
        self.assertEqual(pos["stop"], round(float(pos["entry"]) - 30.0, 2))
        self.assertEqual(pos["simple_exit_by"], "2026-11-26 11:30:30")
        eng.practice.on_tick(float(pos["entry"]) - 31.0, now + dt.timedelta(minutes=2))
        self.assertIsNone(eng.practice.pos)                              # closed on the 30-pt stop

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
        self.assertGreater(T["practice"]["balance"], 100000)
        self.assertEqual(T["practice"]["balance"], 100000 + T["practice"]["rs"])
        self.assertNotIn("shadow", T)
        st = eng.state(now)
        self.assertTrue(st["practice"]["on"])
        self.assertIn("checks", st["practice"]["check"])

    def test_page_shows_practice(self):
        fe_src = "\n".join(p.read_text() for p in sorted((ROOT / "frontend" / "src").rglob("*.tsx")))
        for k in ("Practice stream", "Paper-only strategy lab", "practice_mode"):  # 10-Dec desk redesign labels
            self.assertIn(k, fe_src)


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
        # PROFIT-SIDE-FIRST: without a live profitable reading, arming is refused
        code_np, err_np = eng.action({"action": "arm_manual", "side": "CALL"}, now=t0)
        self.assertEqual(code_np, 409)
        self.assertIn("profit-side", err_np["error"])
        eng.live_R = profit_reading("CALL", 25500.0)
        # The losing side (PUT) can never be armed while CALL is the profitable side
        code_ws, err_ws = eng.action({"action": "arm_manual", "side": "PUT"}, now=t0)
        self.assertEqual(code_ws, 409)
        self.assertIn("not the profitable side", err_ws["error"])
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
