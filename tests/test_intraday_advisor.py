"""Unit tests for 5-minute intraday model, calibration, news/global sentiment, overnight gap analysis, and dashboard endpoints."""
from __future__ import annotations

import datetime as dt
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
from tests.helpers import IST, PKG_SOURCE, ROOT, Base, b, daily, five_min

RSS = """<?xml version="1.0"?><rss version="2.0"><channel><title>t</title>
<item><title>Sensex, Nifty tumble as crude oil spikes on Iran tension</title>
<pubDate>{t1}</pubDate><link>https://x/1</link><source url="https://x">Mint</source></item>
<item><title>Nifty, Sensex tumble as crude oil spikes on Iran tension</title>
<pubDate>{t1}</pubDate><link>https://x/1b</link></item>
<item><title>IT stocks rally after strong US jobs data</title><pubDate>{t2}</pubDate><link>https://x/2</link></item>
<item><title>Old story</title><pubDate>Mon, 02 Nov 2026 09:00:00 +0530</pubDate><link>https://x/3</link></item>
<item><title>bad date</title><pubDate>yesterday-ish</pubDate></item>
</channel></rss>"""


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
        # Point 17: Unverified keyword-tagged headlines stay information_only=True and do NOT populate decision breaking lists
        ns_kw = b.news_summary(items)
        self.assertTrue(ns_kw["information_only"])
        self.assertEqual(len(ns_kw["breaking"]), 0)
        # LLM-classified India-relevant headlines populate breaking / breaking_neg for trading decisions
        llm_items = [{**i, "classification_source": "llm", "india_relevant": True, "information_only": False} for i in items]
        ns = b.news_summary(llm_items)
        self.assertFalse(ns["information_only"])
        self.assertEqual(len(ns["breaking"]), 1)
        self.assertEqual(len(ns["breaking_neg"]), 1)

    def test_breaking_negative_news_blocks_a_call(self):
        items, _ = b.fetch_news([("A", "u")], now=self.now, getter=lambda u: self.rss())
        good = {"n": 2000, "skill_pct": 5.0}
        # Unverified keyword headlines are dropped from decisions (do NOT block CALL)
        self.assertEqual(b.m5_option_call(0.30, good, 60, news=b.news_summary(items))[0], "CALL")
        # LLM-classified India-relevant negative breaking news blocks CALL -> NO TRADE
        llm_items = [{**i, "classification_source": "llm", "india_relevant": True, "information_only": False} for i in items]
        ns = b.news_summary(llm_items)
        v, why, _ = b.m5_option_call(0.30, good, 60, news=ns)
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
        fe_src = "\n".join(
            p.read_text() for p in sorted((ROOT / "frontend" / "src").rglob("*")) if p.suffix in (".ts", ".tsx")
        )
        self.assertIn("/api/state", fe_src)
        self.assertNotIn("dangerouslySetInnerHTML", fe_src)  # headlines are rendered as React text, never raw HTML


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
        api_src = (ROOT / "niftybot" / "api_server.py").read_text()
        self.assertIn('alias="X-Token"', api_src)
        self.assertIn("_verify_csrf_token(x_token)", api_src)
        fe_api = (ROOT / "frontend" / "src" / "api.ts").read_text()
        self.assertIn('"X-Token"', fe_api)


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
        ov = b.overnight_analysis(self.feed(daily()), now)
        self.assertEqual(ov["verdict"], "NO OVERNIGHT")
        self.assertEqual(ov["phase"], "final")
        self.assertTrue(ov["reasons"])
        self.assertIn(ov["side"], ("CALL", "PUT"))
        self.assertIn("NO OVERNIGHT", b.overnight_text(ov))

    def test_planted_gap_pattern_is_found(self):
        now = dt.datetime.combine(b.today_ist(), dt.time(15, 5), IST)
        ov = b.overnight_analysis(self.feed(daily(plant=0.004)), now)
        self.assertGreater(ov["gap"]["skill_pct"], 2.0)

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
        json.dumps(B, default=str)

    def test_unchanged_state_reply_is_tiny(self):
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
        opt = row["struct"]["option"]
        self.assertGreaterEqual(len(opt["votes"]), 5)
        self.assertIn("call", opt["vote"])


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
        src = PKG_SOURCE
        self.assertIn('"/api/stream"', src)
        self.assertIn("text/event-stream", src)
        fe_api = (ROOT / "frontend" / "src" / "api.ts").read_text()
        self.assertIn('new EventSource("/api/stream")', fe_api)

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
