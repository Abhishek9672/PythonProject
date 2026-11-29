"""Comprehensive verification suite for Waves 1–3 of the 65-point merged audit:
- Wave 1: Train/Live exact parity (`s1_score_batch` == `s1_reading`), sparse-factor gating (<60 days),
  theta/gamma/vega option EV (`s1_option_ev`), side_margin, both_blocked -> WAIT, live `vwap_breadth`.
- Wave 2: 6-stage pipeline (`evaluate_six_stage_pipeline`), room-to-target 1R obstacle gate,
  session/expiry DTE check, pre-open Day Context, FII/DII history backfill, event/earnings gate,
  sector breadth (IT, Financials, Top-10), backend DecisionBar triggers.
- Wave 3: 5m/15m decision-bar scalper benchmark, LLM off 1m hot path + Sonnet 4.5 API preference,
  Angel One NFO option-chain & futures adapter, SQLite canonical scalp store, legacy HTML retirement,
  push alerts (`Alerter`), and formal Spec Freeze + 200-trade forward-test tracker."""
from __future__ import annotations

import datetime as dt
import json
import os
import types
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from tests.helpers import IST, ROOT, SMALL, Base, nse_stocks, one_min
from tests.helpers import b as _raw_b

b: Any = _raw_b


class TestAuditWavesOneToThree(Base):
    def test_wave1_train_vs_live_scoring_exact_parity_and_sparse_factor_gate(self) -> None:
        d = one_min(55, seed=14, mom=0.35)
        M = b.s1_train(d, cost=2.0, rules={**SMALL, "capture_fold_parity": True})
        self.assertTrue(M["ok"])

        # Item #16: Sparse OC/flow features (<60 recorded CSV days in temp test dir) are gated out of M["features"]
        for sparse_col in ("mf_obi", "mf_fut_oi_chg", "oc_pcr_dev", "oc_oi_skew", "oc_iv_chg"):
            self.assertNotIn(sparse_col, M["features"])
            self.assertIn(sparse_col, M["validation"]["gated_sparse_features"])

        # Point 15: Direct walk-forward TRAINING FOLD LOOP parity against live `s1_reading`!
        fp = M["_fold_parity"]
        fold_model = fp["fold_model"]
        te_rows = fp["test_rows"]
        self.assertGreaterEqual(len(te_rows), 10)
        for sample_pos in (0, len(te_rows) // 2, len(te_rows) - 1):
            bar_idx = te_rows[sample_pos]
            sub_fold_df = d.iloc[: bar_idx + 1]
            now_fold = sub_fold_df.index[-1].to_pydatetime()
            R_fold = b.s1_reading(fold_model, sub_fold_df, None, None, now_fold, cost=2.0, confirmed=True)
            self.assertAlmostEqual(
                R_fold["sides"]["CALL"]["exp_nifty_pts"], round(float(fp["call_exp_nifty"][sample_pos]), 1), places=1
            )
            self.assertAlmostEqual(
                R_fold["sides"]["PUT"]["exp_nifty_pts"], round(float(fp["put_exp_nifty"][sample_pos]), 1), places=1
            )
            self.assertAlmostEqual(
                R_fold["sides"]["CALL"]["ev"], round(float(fp["call_ev"][sample_pos]), 2), places=2
            )
            self.assertAlmostEqual(
                R_fold["sides"]["PUT"]["ev"], round(float(fp["put_ev"][sample_pos]), 2), places=2
            )
            self.assertAlmostEqual(
                R_fold["sides"]["CALL"]["p_win"], round(float(fp["call_p_win"][sample_pos]), 3), places=3
            )
            self.assertAlmostEqual(
                R_fold["sides"]["PUT"]["p_win"], round(float(fp["put_p_win"][sample_pos]), 3), places=3
            )
            self.assertAlmostEqual(
                R_fold["next1"]["p_up"], round(float(fp["dir_p_up"][sample_pos]), 3), places=3
            )

        # Also keep batch `s1_score_batch` vs `s1_reading` check on fitted live model
        tail_df = d.iloc[-400:]
        F_all, ex_all = b.s1_features(tail_df)
        X_sub = F_all[M["features"]].to_numpy(float)
        reg_sub = ex_all["regime"].to_numpy()
        batch_out = b.s1_score_batch(M, X_sub, reg_sub)

        for offset in (-25, -12, -1):
            idx_pos = len(tail_df) + offset
            sub_df = tail_df.iloc[: idx_pos + 1]
            now_bar = sub_df.index[-1].to_pydatetime()
            R = b.s1_reading(M, sub_df, None, None, now_bar, cost=2.0, confirmed=True)
            self.assertAlmostEqual(R["next1"]["p_up"], round(float(batch_out["p_up"][idx_pos]), 3), places=3)
            self.assertAlmostEqual(
                R["sides"]["CALL"]["exp_nifty_pts"], round(float(batch_out["CALL_exp_nifty"][idx_pos]), 1), places=1
            )
            self.assertAlmostEqual(
                R["sides"]["PUT"]["exp_nifty_pts"], round(float(batch_out["PUT_exp_nifty"][idx_pos]), 1), places=1
            )
            self.assertAlmostEqual(
                R["sides"]["CALL"]["p_win"], round(float(batch_out["CALL_p_win"][idx_pos]), 3), places=3
            )
            self.assertAlmostEqual(
                R["sides"]["PUT"]["p_win"], round(float(batch_out["PUT_p_win"][idx_pos]), 3), places=3
            )

    def test_wave1_theta_gamma_ev_side_margin_both_blocked_and_vwap_breadth(self) -> None:
        # Item #10: Theta decays longer holds & 0-DTE faster, while Gamma convexity rewards high-ATR setups
        ev_short_normal = float(b.s1_option_ev(6.0, 12.0, 5, 2.0, delta=0.5, is_expiry=0.0, iv_chg=0.0))
        ev_long_expiry = float(b.s1_option_ev(6.0, 12.0, 30, 2.0, delta=0.5, is_expiry=1.0, iv_chg=-0.8))
        self.assertGreater(ev_short_normal, ev_long_expiry + 1.0)

        # Item #9: Side margin blocks near-tie EV bars in s1_simulate
        ev_c = np.array([1.20, 1.20])
        ev_p = np.array([1.05, 0.50])  # bar 0 margin = 0.15 (< 0.25); bar 1 margin = 0.70 (>= 0.25)
        net = np.array([2.0, 2.0])
        ex = np.array([5.0, 5.0])
        tr = b.s1_simulate(ev_c, ev_p, net, net, ex, ex, np.ones(2, dtype=bool), 0.5, side_margin=0.25)
        self.assertEqual(list(tr[:, 0]), [1.0])

        # Item #8: When both sides are wrong-way blocked (e.g. UP regime while price < VWAP & EMA20 < EMA50), signal=WAIT & shadow=False
        self.assertIsNotNone(b.wrong_way_reason("CALL", "UP", 24900.0, 25000.0, 24920.0, 24980.0))
        self.assertIsNotNone(b.wrong_way_reason("PUT", "UP", 24900.0, 25000.0, 24920.0, 24980.0))

        # Item #29 & #36: FlowTracker computes session turnover-weighted `vwap_breadth` in [-0.5, +0.5] + sector breadth
        ft = b.FlowTracker()
        t0 = dt.datetime(2026, 11, 26, 10, 0, 0, tzinfo=IST).timestamp()
        px0 = [101.0 * (i + 1) for i in range(10)]
        px1 = [103.0 * (i + 1) for i in range(10)]
        vl0 = [10000.0 * (i + 1) for i in range(10)]
        vl1 = [15000.0 * (i + 1) for i in range(10)]
        ft.on_stocks(nse_stocks(px0, vl0, idx=25000.0), t0)
        ft.on_stocks(nse_stocks(px1, vl1, idx=25040.0), t0 + 5.0)
        pub = ft.public(t0 + 5.0)
        assert pub is not None
        self.assertIn("vwap_breadth", pub)
        self.assertIsNotNone(pub["vwap_breadth"])
        self.assertGreaterEqual(float(pub["vwap_breadth"]), -0.5)
        self.assertLessEqual(float(pub["vwap_breadth"]), 0.5)
        self.assertIn("sectors", pub)
        for sec in ("financials", "it", "top10"):
            self.assertIn(sec, pub["sectors"])

    def test_wave2_room_to_target_day_context_fii_events_and_six_stage_pipeline(self) -> None:
        # Point 6: Loosened room gate blocks ONLY when a level sits strictly before `trail_arm_pts`,
        # and emits a non-blocking warning (`warnings`) when a level sits between `trail_arm_pts` and `target_pts`!
        rm_blocked = b.check_room_to_target(
            "CALL",
            price=25070.0,
            stop_pts=18.0,
            target_pts=40.0,
            reading={"vwap": 25040.0, "orh": 25060.0, "atr_pts": 10.0},
            chain_pub={"call_wall": 25082.0, "cached": False},  # 12p ahead < 18p trail-arm -> MUST block!
            prev_day_hl=(25200.0, 24900.0),
        )
        self.assertFalse(rm_blocked["ok"])
        self.assertEqual(rm_blocked["obstacles"][0]["name"], "Max Call-OI Wall")

        rm_warn_only = b.check_room_to_target(
            "CALL",
            price=25070.0,
            stop_pts=18.0,
            target_pts=40.0,
            reading={"vwap": 25040.0, "orh": 25060.0, "atr_pts": 10.0},
            chain_pub={"call_wall": 25100.0, "cached": False},  # 30p ahead: between 18p trail-arm & 40p target -> WARN ONLY!
            prev_day_hl=(25200.0, 24900.0),
        )
        self.assertTrue(rm_warn_only["ok"])
        self.assertEqual(len(rm_warn_only["obstacles"]), 0)
        self.assertEqual(rm_warn_only["warnings"][0]["name"], "Max Call-OI Wall")

        rm_clear = b.check_room_to_target(
            "CALL",
            price=25050.0,
            stop_pts=18.0,
            target_pts=35.0,
            reading={"vwap": 25020.0, "orh": 25040.0, "atr_pts": 10.0},
            chain_pub={"call_wall": 25200.0, "cached": False},
            prev_day_hl=(25250.0, 24900.0),
        )
        self.assertTrue(rm_clear["ok"])
        self.assertEqual(len(rm_clear["warnings"]), 0)

        # Point 7: Unified 14:00 IST 0-DTE cutoff across BOTH event gate AND session/expiry gate
        cutoff_0dte = dt.datetime(2026, 11, 26, 14, 5, 0, tzinfo=IST)
        oc_0dte = {"expiry": "26-Nov-2026", "expiry_today": True, "expiry_rolled_0dte": False}
        tm_blk = b.check_session_and_expiry_window(cutoff_0dte, 15, chain_pub=oc_0dte)
        ev_0dte = b.check_scalp_event_gate(cutoff_0dte, chain_pub=oc_0dte)
        self.assertFalse(tm_blk["ok"])
        self.assertFalse(ev_0dte["ok"])
        self.assertIn("14:00 IST", ev_0dte["reasons"][0])

        # Point 1: `ensure_fii_dii_history` deletes invented `dii == round(900 - 0.45 * fii, 2)` rows,
        # never fabricates rows from Nifty returns, and preserves real `nse` / `nsdl` rows with `source`!
        d_hist = one_min(45, seed=9)
        b.hist5_merge("^NSEI", d_hist, folder=b.HIST1_DIR)
        b.FII_HISTORY.write_text(
            "date,fii,dii\n"
            "2026-11-18,1000.0,450.0\n"       # invented: 900 - 0.45*1000 = 450.0 -> MUST BE DELETED!
            "20-Nov-2026,-1842.5,2410.8\n",   # real NSE row -> preserved with source='nse'
            encoding="utf-8",
        )
        fii_path = b.ensure_fii_dii_history()
        self.assertTrue(fii_path.exists())
        fii_ctx = b.read_fii_dii_context(fii_path)
        self.assertEqual(fii_ctx["rows"], 1)  # invented row purged, zero synthetic backfill!
        self.assertTrue(fii_ctx["information_only"])

        # Point 12 & 13: Day Context uses GIFT Nifty (ignoring cash open) and stays information-only (`bias='NEUTRAL'`, `size_mult=1.0`) until validated
        day_ctx = b.compute_day_context(
            reading={"price": 25150.0},
            bars_1m=[{"day_open": 24800.0, "prev_close": 25000.0}],  # huge cash gap-down ignored!
            dash_struct={
                "gift_nifty": {"last": 25140.0, "gap_pct": 0.56},
                "global": [{"name": "S&P fut", "m24": 0.65}, {"name": "Nikkei", "m24": 0.80}],
            },
            vix_level=13.5,
            fii_ctx={"bias": "CALL", "net_5d_cr": 4200, "fii_5d_cr": 3500, "dii_5d_cr": 700, "size_mult": 1.0, "rows": 4},
        )
        self.assertFalse(day_ctx["validated"])
        self.assertTrue(day_ctx["information_only"])
        self.assertEqual(day_ctx["bias"], "NEUTRAL")
        self.assertEqual(day_ctx["raw_bias"], "CALL")
        self.assertEqual(day_ctx["size_mult"], 1.0)
        self.assertAlmostEqual(float(day_ctx["gift_gap_pct"]), 0.56, places=2)

        # Item #35: RBI MPC macro event window blocks scalp entry
        b.EVENTS_FILE.write_text(b.DEFAULT_EVENTS)
        rbi_dt = dt.datetime(2026, 12, 4, 10, 15, 0, tzinfo=IST)
        ev_g = b.check_scalp_event_gate(rbi_dt)
        self.assertFalse(ev_g["ok"])
        self.assertIn("RBI", ev_g["reasons"][0])

        # Item #12 & #48: 6-stage pipeline & backend DecisionBar summary
        pipe = b.evaluate_six_stage_pipeline(
            reading={"best": "CALL", "ev_live": 1.8, "thr": 1.0, "ev_margin": 0.9, "sides": {"CALL": {"ev": 1.8}}},
            day_ctx=day_ctx,
            event_g=ev_g,
            room_g=rm_clear,
            time_g={"ok": True, "mins_to_squareoff": 180},
            ticket_gates={"session_ok": True, "gates": []},
            position=None,
        )
        self.assertEqual(len(pipe["stages"]), 6)
        self.assertEqual(pipe["blocked_stage"], "day_context")
        dec = b.build_backend_decision_summary(True, True, False, False, {"signal": "WAIT", "best": "CALL", "regime": "UP", "price": 25100, "vwap": 25080, "ev_live": 0.4, "thr": 1.2}, None, rm_clear, ev_g)
        self.assertEqual(dec["state"], "WAIT")
        self.assertIn("RBI", dec["reason"])

    def test_wave3_5m_15m_benchmark_sqlite_store_angel_nfo_off_hot_path_llm_and_spec_freeze(self) -> None:
        # Items #3 & #4: 5m and 15m decision-bar scalper benchmark
        d = one_min(55, seed=19, mom=0.4)
        rep = b.s1_benchmark_timeframes(d, cost=2.0, rules=SMALL, timeframes=(1, 5, 15))
        tfs = {r["tf"]: r for r in rep["rows"]}
        self.assertTrue(tfs["1m"]["ok"])
        self.assertTrue(tfs["5m"]["ok"])
        self.assertTrue(tfs["15m"]["ok"])
        # Higher timeframe bars have strictly larger median range & need fewer bars to cover fixed option cost
        self.assertGreater(tfs["5m"]["median_bar_range_pts"], tfs["1m"]["median_bar_range_pts"])
        self.assertGreater(tfs["15m"]["median_bar_range_pts"], tfs["5m"]["median_bar_range_pts"])
        self.assertLess(tfs["15m"]["bars_needed_to_cover_cost"], tfs["1m"]["bars_needed_to_cover_cost"])

        # Point 18 & 19: Default Anthropic model is `claude-sonnet-5-5` & automated runs never invoke consumer CLI
        scalp_eng_src = (ROOT / "niftybot" / "scalp_engine.py").read_text()
        self.assertNotIn("maybe_refresh_async", scalp_eng_src)
        backend, key = b.resolve_llm_backend(
            env={"ANTHROPIC_API_KEY": "sk-ant-auto"},
            claude_bin_fn=lambda _e: "/usr/local/bin/claude",
        )
        self.assertEqual((backend, key), ("anthropic_api", "sk-ant-auto"))
        # Without ANTHROPIC_API_KEY, automated mode falls back to deterministic (NEVER consumer `claude` CLI!)
        backend_no_key, _ = b.resolve_llm_backend(
            env={"NIFTYBOT_LLM_BACKEND": "claude_code"},
            claude_bin_fn=lambda _e: "/usr/local/bin/claude",
        )
        self.assertEqual(backend_no_key, "deterministic")

        captured_models: List[str] = []

        def fake_http(url: str, headers: Any = None, json: Any = None, timeout: float = 4.5) -> Any:
            captured_models.append(json["model"])
            return types.SimpleNamespace(
                raise_for_status=lambda: None,
                json=lambda: {"content": [{"type": "text", "text": '{"decision":"NO_TRADE","confidence":40}'}]},
            )

        old_m = os.environ.pop("ANTHROPIC_MODEL", None)
        try:
            b.call_anthropic_analyst({"spot": 25000}, api_key="sk-test", http_post=fake_http)
            self.assertEqual(captured_models, ["claude-sonnet-5-5"])
        finally:
            if old_m is not None:
                os.environ["ANTHROPIC_MODEL"] = old_m

        # Point 11, 14 & 17: Live Greeks in `s1_option_ev`, cross-strike live option-bid exit pricing, and LLM news filter
        ev_low_theta = float(b.s1_option_ev(15.0, 12.0, 30.0, 1.5, delta=0.52, gamma=0.004, theta_hr=-2.0, vega=8.0, iv_chg=0.2))
        ev_high_theta = float(b.s1_option_ev(15.0, 12.0, 30.0, 1.5, delta=0.52, gamma=0.004, theta_hr=-18.0, vega=8.0, iv_chg=0.2))
        self.assertGreater(ev_low_theta, ev_high_theta + 3.0)

        # Cross-strike exit pricing: entered 25000 CE @ 140, spot rallies to 25065 so ATM shifts to 25050,
        # yet `s1_sim_option_pnl` prices exit on 25000 CE's live bid (178.5) from `chain_pub["ladder"]`!
        sim_bid = b.s1_sim_option_pnl(
            {"side": "CALL", "sg": 1, "entry": 25000.0, "entry_strike": 25000, "premium": 140.0,
             "entry_time": "2026-11-26 10:00:00", "cost": 1.4, "delta": 0.5, "spread_pts": 0.8},
            spot_px=25065.0,
            now=dt.datetime(2026, 11, 26, 10, 12, 0, tzinfo=IST),
            exit_reason="target",
            chain_pub={
                "atm": 25050,
                "ce_bid": 148.0,
                "cached": False,
                "age_s": 2.0,
                "ladder": [
                    {"strike": 25000, "ce_bid": 178.5, "ce_ask": 179.3, "ce_ltp": 179.0},
                    {"strike": 25050, "ce_bid": 148.0, "ce_ask": 148.8, "ce_ltp": 148.4},
                ],
            },
        )
        self.assertEqual(sim_bid["mtm_source"], "live_option_bid")
        self.assertGreater(sim_bid["option_pts"], 35.0)

        # Keyword-only news is marked `information_only=True` and dropped from `breaking_neg` / decisions
        kw_news = b.classify_headlines_with_llm(
            [{"title": "Nifty crashes in massive selloff on RBI rate hike", "mood": -1, "topics": ["central bank"], "age_min": 5}],
            api_key="",
        )
        ns_kw = b.news_summary(kw_news)
        self.assertTrue(ns_kw["information_only"])
        self.assertEqual(len(ns_kw["breaking_neg"]), 0)

        # Item #42: Angel One NFO option-chain & futures quote/depth adapter
        mock_inst = [
            {"exch_seg": "NFO", "name": "NIFTY", "instrumenttype": "OPTIDX", "expiry": "30DEC2099", "strike": "2500000", "symbol": "NIFTY30DEC9925000CE", "token": "40001"},
            {"exch_seg": "NFO", "name": "NIFTY", "instrumenttype": "OPTIDX", "expiry": "30DEC2099", "strike": "2500000", "symbol": "NIFTY30DEC9925000PE", "token": "40002"},
            {"exch_seg": "NFO", "name": "NIFTY", "instrumenttype": "FUTIDX", "expiry": "30DEC2099", "strike": "-1", "symbol": "NIFTY30DEC99FUT", "token": "50001"},
        ]

        class FakeAngel:
            def getMarketData(self, mode: str, payload: Dict[str, List[str]]) -> Dict[str, Any]:
                toks = payload["NFO"]
                out_f = []
                for tk in toks:
                    out_f.append({
                        "symbolToken": tk,
                        "ltp": 145.0 if tk != "50001" else 25045.0,
                        "opnInterest": 220000,
                        "netChangeOpnInterest": 15000,
                        "tradeVolume": 85000,
                        "totBuyQuan": 120000,
                        "totSellQuan": 90000,
                        "depth": {
                            "buy": [{"price": 144.6 if tk != "50001" else 25044.0, "quantity": 650}],
                            "sell": [{"price": 145.4 if tk != "50001" else 25046.0, "quantity": 520}],
                        },
                    })
                return {"status": True, "data": {"fetched": out_f}}

        ang_oc = b.angel_nfo_option_chain(25010.0, angel=FakeAngel(), instruments=mock_inst, today=dt.date(2026, 11, 26))
        assert ang_oc is not None
        self.assertEqual(ang_oc["source"], "Angel One NFO")
        oc_sum = b.oc_summary(ang_oc, spot=25010.0)
        self.assertEqual(oc_sum["atm"], 25000.0)
        self.assertAlmostEqual(oc_sum["spread_pts"], 0.8, places=2)

        ang_fut = b.angel_nfo_futures_quote(25010.0, angel=FakeAngel(), instruments=mock_inst, today=dt.date(2026, 11, 26))
        assert ang_fut is not None
        ft2 = b.FlowTracker()
        ft2.on_futures(ang_fut, dt.datetime(2026, 11, 26, 10, 5, tzinfo=IST).timestamp())
        self.assertGreater(float(ft2.snap["obi"]), 0.1)

        # Item #43, #62, #1/#5/#45/#64: SQLite canonical scalp store, push alerts, and Spec Freeze 200-trade progress
        alerts_received: List[str] = []
        eng = b.ScalpEngine(None, enforce_prod=False, alert_fn=lambda msg, _lvl: alerts_received.append(msg))
        now_tr = dt.datetime(2026, 11, 26, 10, 15, 0, tzinfo=IST)
        fz = b.freeze_scalp_spec({"ok": True, "version": b.S1_VERSION, "setup": {"hold": 10, "tx": 2.5, "ts": 1.2}, "thr": 1.0, "cost_pts": 2.0}, now=now_tr - dt.timedelta(days=1))
        self.assertTrue(fz["frozen"])

        R_open = {
            "signal": "BUY CALL", "shadow": False, "best": "CALL", "price": 25000.0, "cost_pts": 1.5,
            "regime": "UP", "ev_best": 2.0, "delta": 0.5,
            "setup": {"hold": 10, "target_pts": 25.0, "stop_pts": 15.0},
        }
        pos = eng.paper.open(R_open, now_tr, kind="signal", side="CALL", config_id=fz["config_id"])
        self.assertIsNotNone(pos)
        with b.ExecDB(b.DB_FILE) as db:
            self.assertIsNotNone(db.fetch_scalp_open_pos())
        eng.on_tick(25030.0, "NSE live", (now_tr + dt.timedelta(minutes=2)).timestamp())
        self.assertTrue(any("SCALP EXIT CALL" in a for a in alerts_received))
        with b.ExecDB(b.DB_FILE) as db:
            self.assertIsNone(db.fetch_scalp_open_pos())
            sql_rows = db.fetch_scalp_trades(b.ScalpPaper.COLS)
            self.assertEqual(len(sql_rows), 1)
            self.assertEqual(sql_rows[0]["reason"], "target")

        st_after = eng.state(now_tr + dt.timedelta(minutes=3))
        self.assertIn("spec_freeze", st_after)
        self.assertEqual(st_after["spec_freeze"]["forward_trades"], 1)
        self.assertEqual(st_after["spec_freeze"]["target_trades"], 200)

        # Point 4: While frozen, `--retrain` (`force=True`) and spec edits raise `SpecFrozenError`,
        # and explicit `unfreeze_scalp_spec` resets the forward-test counter!
        with self.assertRaises(b.SpecFrozenError):
            b.enforce_spec_freeze_guard(force_retrain=True, current_spec_id=fz["spec_id"])
        with self.assertRaises(b.SpecFrozenError):
            b.enforce_spec_freeze_guard(force_retrain=False, current_spec_id="tampered-spec")
        uf = b.unfreeze_scalp_spec(reason="unit-test-unfreeze", now=now_tr + dt.timedelta(minutes=10))
        self.assertFalse(uf["frozen"])
        self.assertEqual(uf["unfreeze_count"], 1)
        st_unfrozen = eng.state(now_tr + dt.timedelta(minutes=11))
        self.assertEqual(st_unfrozen["spec_freeze"]["forward_trades"], 0)
        self.assertFalse((Path(ROOT) / "web" / "dashboard.html").exists())

    def test_wave4_15m_setups_minute_features_scaled_exits_no_losing_fallback_fii_fetch_and_stability(self) -> None:
        # Point 3 & 4: Separate 15m setup grid (2-8 bars, 1.5-3.5x ATR) & causal minute-scaled 15m features
        self.assertEqual(b.s1_setups_for_tf(15), b.S1_SETUPS_15M)
        self.assertTrue(all(2 <= h <= 8 and 1.5 <= tx <= 3.5 and 1.0 <= ts <= 2.0 for h, tx, ts in b.S1_SETUPS_15M))
        d1 = one_min(65, seed=11, mom=0.45)
        d15 = b.s1_resample_ohlcv(d1, 15)
        assert d15 is not None
        F15_full, ex15 = b.s1_features(d15)
        F15_cut, _ = b.s1_features(d15.iloc[:400])
        pd.testing.assert_frame_equal(F15_full.iloc[:395], F15_cut.iloc[:395])
        self.assertTrue(set(ex15["regime"]) <= set(b.S1_REGIMES))

        # Point 2 & 10: Random noise under realistic friction has zero losing-setup fallback (`no_tradable_setup=True`, 0 trades)
        d_noise_15 = b.s1_resample_ohlcv(one_min(60, seed=42, mom=0.0), 15)
        assert d_noise_15 is not None
        M_noise = b.s1_train(d_noise_15, cost=12.0, rules={**SMALL, "tf_min": 15, "first_min": 15, "last_min": 345})
        self.assertTrue(M_noise["ok"])
        self.assertTrue(M_noise["no_tradable_setup"])
        self.assertEqual(M_noise["report"]["selection"]["trades"], 0)
        self.assertEqual(M_noise["report"]["holdout"]["trades"], 0)
        R_noise = b.s1_reading(M_noise, d_noise_15.tail(200), now=d_noise_15.index[-2].to_pydatetime())
        self.assertEqual(R_noise["signal"], "WAIT")
        self.assertTrue(any("no tradable setup" in w for w in R_noise["why"]))

        # Point 8 & 16: Retrain stability test — multiple retrains on the same data produce identical side mix & trade counts
        stab = b.verify_retrain_stability(
            d15, cost=2.0, rules={**SMALL, "tf_min": 15, "first_min": 15, "last_min": 345}, runs=3
        )
        self.assertTrue(stab["ok"])
        self.assertTrue(stab["stable"])
        self.assertEqual(len(stab["runs"]), 3)
        self.assertGreater(stab["sel_trades"], 0)

        # Point 5: 15m tick exits wait 2 bars (30m = 1800s) for dead-money scratch and use 5m flow after >=15m
        t_in = dt.datetime(2026, 11, 26, 10, 0, 0, tzinfo=IST)
        pos_15m = {
            "side": "CALL", "sg": 1, "entry": 25000.0, "stop": 24950.0, "init_stop": 24950.0,
            "target": 25090.0, "target_pts": 90.0, "stop_pts": 50.0, "atr_pts": 35.0, "tf_min": 15,
            "entry_time": "2026-11-26 10:00:00", "exit_by": "2026-11-26 11:00:00", "hard_exit_by": "2026-11-26 11:30:00",
            "cost": 2.0, "delta": 0.5, "lots": 1, "premium": 150.0, "mfe_pts": 2.0, "mae_pts": -3.0,
        }
        # At +4 minutes (240s > 180s 1m dead-money!), 15m trade must NOT scratch early or trigger 1m reversal!
        fl_noisy_1m = {"obi": -0.22, "windows": {"1m": {"buy_share": 0.20}, "5m": {"buy_share": 0.55}}}
        r_early, _, _ = b.manage_scalp_tick(
            dict(pos_15m), 24998.0, t_in + dt.timedelta(minutes=4), realistic=True, flow_pub=fl_noisy_1m
        )
        self.assertIsNone(r_early)
        # At +31 minutes (> 2 bars = 30m) with flat MFE and underwater P&L, 2-bar dead-money scratch fires
        r_dead, _, _ = b.manage_scalp_tick(
            dict(pos_15m), 24998.0, t_in + dt.timedelta(minutes=31), realistic=True
        )
        self.assertEqual(r_dead, "dead_money_scratch")

        # Point 13 & 14: Daily NSE FII/DII fetch appends & deduplicates by canonical date while staying information_only
        fake_feed = types.SimpleNamespace(fii_dii=lambda: {"date": "27-Nov-2026", "fii": -1250.4, "dii": 1890.2, "source": "nse"})
        r1 = b.fetch_and_append_nse_fii_dii(feed=fake_feed, path=b.FII_HISTORY)
        r2 = b.fetch_and_append_nse_fii_dii(
            feed=types.SimpleNamespace(fii_dii=lambda: {"date": "2026-11-27", "fii": -1250.4, "dii": 1890.2, "source": "nse"}),
            path=b.FII_HISTORY,
        )
        self.assertTrue(r1["ok"])
        self.assertEqual(r1["added"], 1)
        self.assertEqual(r2["added"], 0)  # duplicate date in ISO format deduplicated cleanly!
        self.assertTrue(r1["information_only"])

    def test_wave5_put_call_extension_iv_trigger_closed_rescore_staged_exits_and_forward_plan(self) -> None:
        from niftybot.scalp_v4 import (
            build_daily_and_recent_summary,
            evaluate_live_entry_structure,
            rescore_open_position,
            simulate_single_trade_with_rescore,
        )

        # Point 11 & Wave 7: Production EV grid starts at 0.0 net of all-in spread + theta + gamma costs
        self.assertGreaterEqual(float(b.S1_EV_GRID[0]), 0.0)

        # Points 2, 3, 4 & 5: Symmetric VWAP extension cap, PUT 15-30m IV jump rule, and real trigger check
        base_f = {
            "d_avg": -2.4, "pb_in_dn": 0.0, "pb_in_up": 0.0, "r1": -0.35, "r2": -0.5,
            "body": -0.4, "upw": 0.1, "loww": 0.1, "or_hi": 0.0, "or_lo": 0.0,
            "d_pdh": -1.0, "d_pdl": 1.0, "oc_iv_chg": 0.0,
        }
        base_ex = {"close": 24800.0, "regime": "DOWN", "prior_dhi": 25000.0, "prior_dlo": 24790.0, "vix_jump_30m": 0.0}
        # Stretched PUT (> 2x ATR below VWAP without pb_in_dn) -> blocked
        st_str_p = evaluate_live_entry_structure("PUT", pd.Series(base_f), pd.Series(base_ex))
        self.assertFalse(st_str_p["ok"])
        self.assertIn("stretched", st_str_p["reason"])
        # Pullback bounce + bearish rejection (`pb_in_dn > 0`) -> allowed with `rejected_pullback_dn` trigger
        st_pb_p = evaluate_live_entry_structure("PUT", pd.Series({**base_f, "pb_in_dn": 0.6}), pd.Series(base_ex))
        self.assertTrue(st_pb_p["ok"])
        self.assertEqual(st_pb_p["trigger"], "rejected_pullback_dn")
        # Stretched CALL (> 2x ATR above VWAP without pb_in_up) -> blocked; with pb_in_up + bullish candle -> allowed
        f_call_str = {**base_f, "d_avg": 2.4, "r1": 0.35, "r2": 0.5, "body": 0.4}
        ex_up = {**base_ex, "regime": "UP"}
        self.assertFalse(evaluate_live_entry_structure("CALL", pd.Series(f_call_str), pd.Series(ex_up))["ok"])
        self.assertTrue(evaluate_live_entry_structure("CALL", pd.Series({**f_call_str, "pb_in_up": 0.6}), pd.Series(ex_up))["ok"])
        # PUT IV jump rule: moderate jump (+0.8 vol pts) adds +0.50p EV cushion; spike (+1.8 vol pts) blocks PUT
        f_put_ok = pd.Series({**base_f, "d_avg": -1.1})
        st_mod_iv = evaluate_live_entry_structure("PUT", f_put_ok, pd.Series(base_ex), iv_jump_30m=0.8)
        self.assertTrue(st_mod_iv["ok"])
        self.assertEqual(st_mod_iv["iv_cushion_pts"], 0.50)
        st_spk_iv = evaluate_live_entry_structure("PUT", f_put_ok, pd.Series(base_ex), iv_jump_30m=1.8)
        self.assertFalse(st_spk_iv["ok"])
        self.assertIn("IV jump", st_spk_iv["reason"])

        # Points 6 & 7: Re-score runs ONLY on completed 15m candles (`confirmed=True`) and matches backtest rescore
        pos_rs = {
            "side": "CALL", "sg": 1, "entry": 25000.0, "stop": 24950.0, "cost": 2.0,
            "tf_min": 15, "entry_bar": "10:00", "entry_time": "2026-11-26 10:15:00",
        }
        r_forming = {
            "confirmed": False, "bar": "10:15", "cost_pts": 2.0, "thr_sides": {"CALL": 0.5, "PUT": 0.5},
            "sides": {"CALL": {"ev": -4.0}, "PUT": {"ev": 2.5}},
        }
        now_20m = dt.datetime(2026, 11, 26, 10, 36, 0, tzinfo=IST)
        self.assertIsNone(rescore_open_position(pos_rs, r_forming, now_20m, 25010.0, net_rs=500.0))
        r_closed = {**r_forming, "confirmed": True, "bar": "10:30"}
        self.assertEqual(rescore_open_position(pos_rs, r_closed, now_20m, 25010.0, net_rs=500.0), "model_flip_exit")

        # Backtest single-trade rescore simulator triggers `model_flip_exit` on bar close
        _, dur_bt, why_bt, _ = simulate_single_trade_with_rescore(
            0, 1, 6, 3.0, 1.7,
            np.array([25000.0, 25010.0, 25015.0]), np.array([24990.0, 24995.0, 25000.0]), np.array([25000.0, 25006.0, 25010.0]),
            np.array([20261126, 20261126, 20261126]), np.array([60.0, 75.0, 90.0]), np.array([30.0, 30.0, 30.0]),
            np.zeros(3), np.zeros(3),
            np.array([1.2, -3.5, -3.5]), np.array([-2.0, 1.2, 1.2]),
            0.5, 2.0, delta=0.5, tf_min=15,
        )
        self.assertEqual(why_bt, "model_flip_exit")
        self.assertEqual(dur_bt, 1)

        # Point 8, 1 & 9: Automatic 50% staged profit booking on 2-lot position + exact peak vs realized capture % in summary
        eng = b.ScalpEngine(types.SimpleNamespace(intraday=lambda *a, **k: None), enforce_prod=False)
        now_p = dt.datetime(2026, 11, 26, 10, 15, 0, tzinfo=IST)
        R_put = {
            "bar": "10:00", "tf": "15m", "tf_min": 15, "signal": "BUY PUT", "best": "PUT",
            "price": 25000.0, "vwap": 25030.0, "vwap_dist_atr": -1.0, "vix_lvl": 14.8, "vix_jump_30m_pct": 0.2,
            "trigger": "rejected_pullback_dn", "cost_pts": 1.0, "live_cost_pts": 1.0, "regime": "DOWN",
            "ev_best": 1.1, "ev_live": 1.1, "atr_pts": 12.0, "delta": 0.5,
            "sides": {"PUT": {"ev": 1.1, "p_win": 0.62, "trigger": "rejected_pullback_dn"}, "CALL": {"ev": -2.0, "p_win": 0.3}},
            "setup": {"hold": 6, "hold_min": 90, "target_pts": 40.0, "stop_pts": 10.0},
        }
        oc_live = {"atm": 25000, "atm_iv": 14.6, "pe_iv": 15.1, "put_iv_jump_30m": 0.25, "pe": 70.0, "pe_bid": 69.5, "pe_ask": 70.5, "spread_pts": 1.0}
        opened = eng.paper.open(R_put, now_p, premium=70.0, kind="signal", side="PUT", chain_pub=oc_live, config_id="s1-v7-test")
        self.assertIsNotNone(opened)
        self.assertGreaterEqual(opened["lots"], 2)
        # Move +22 Nifty pts in PUT favor (> max(1.5*12=18, 1.15*10=11.5), < 40 target) -> auto_book_50pct fires!
        oc_win1 = {**oc_live, "pe": 81.5, "pe_bid": 81.0, "pe_ask": 82.0}
        oc_win2 = {**oc_live, "pe": 79.5, "pe_bid": 79.0, "pe_ask": 80.0}
        eng.paper.on_tick(24978.0, now_p + dt.timedelta(minutes=16), delta=0.5, chain_pub=oc_win1)
        self.assertIsNotNone(eng.paper.pos)
        self.assertTrue(eng.paper.pos["auto_partial_done"])
        # Close remaining runner at 24982.0
        eng.paper.close_now(24982.0, now_p + dt.timedelta(minutes=25), reason="profit_trail", delta=0.5, chain_pub=oc_win2)
        trades_df = b.ScalpPaper.trades()
        self.assertTrue((trades_df["reason"] == "auto_book_50pct").any())
        self.assertTrue(trades_df["vwap_dist_atr"].notna().all())
        self.assertTrue(trades_df["entry_iv"].notna().all())
        self.assertTrue(trades_df["peak_rs"].notna().all())
        sum_rep = build_daily_and_recent_summary(trades_df, now_p.date())
        self.assertGreater(sum_rep["summary_card"]["peak_measured_trades"], 0)
        self.assertGreater(sum_rep["summary_card"]["capture_pct"], 50)

        # Points 10, 12 & 13: Stability file saved next to freeze + 90d (3m) review window + strict 100tr / 0.95 DSR go-live gate
        stab_file = self.tmp / "scalp_stability_audit.json"
        stab_file.write_text(json.dumps({
            "stable": True, "runs_checked": 3, "checked_at": "2026-11-29 21:00:00",
            "spec_id": b.s1_spec_hash("15m"), "sel_trades": 64, "sel_calls": 44, "sel_puts": 20,
            "tradable_sides": {"CALL": True, "PUT": True},
        }))
        fz_v7 = b.freeze_scalp_spec(
            {"tf": "15m", "version": b.S1_VERSION, "ok": True, "last": "2026-11-27", "report": {"selection": {"days": 969, "trades": 64}}},
            now=now_p, stability_path=stab_file,
        )
        self.assertEqual(fz_v7["review_window_days"], 90)
        self.assertEqual(fz_v7["go_live_min_trades"], 100)
        self.assertEqual(fz_v7["go_live_min_dsr"], 0.95)
        self.assertTrue(fz_v7["stability_audit"]["stable"])

    def test_wave6_mac_safeguards_broker_sl_reconcile_telegram_kill_and_ev_curve(self) -> None:
        from niftybot.mac_guard import (
            TelegramCommandPoller,
            check_mac_live_readiness,
            rotate_and_prune_archives,
            run_paper_failure_drills,
        )

        # 1) Point 7, 8 & 3: Tightened UP-regime CALL trigger parity + 0..2p EV curve + PUT unproven flag
        d_15 = b.s1_resample_ohlcv(one_min(65, seed=31, mom=0.35), 15)
        M7 = b.s1_train(d_15, cost=2.0, rules={**SMALL, "tf_min": 15, "first_min": 15, "last_min": 345})
        self.assertTrue(M7["ok"])
        ev_curve = M7["report"].get("ev_threshold_curve") or []
        self.assertEqual([r["thr"] for r in ev_curve], [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0])
        self.assertFalse(M7["report"]["put_diagnostics"]["proven"])

        # Symmetric CALL/PUT rules: valid UP pullback passes with 0 extra cushion; stretched chase (+2.4x ATR) is blocked
        f_pb = pd.Series({
            "d_avg": 0.4, "pb_in_up": 1.0, "pb_in_dn": 0.0, "r1": 0.12, "r2": 0.15,
            "body": 0.25, "upw": 0.10, "loww": 0.10, "or_hi": 0.5, "or_lo": 1.2,
            "d_pdh": 0.4, "d_pdl": 2.0, "oc_iv_chg": 0.1,
        })
        ex_mid = pd.Series({"close": 25100.0, "regime": "UP", "prior_dhi": 25140.0, "prior_dlo": 24950.0, "vix_jump_30m": 0.2})
        se_up_pb = b.evaluate_live_entry_structure("CALL", f_pb, ex_mid)
        self.assertTrue(se_up_pb["ok"])
        self.assertAlmostEqual(se_up_pb["iv_cushion_pts"], 0.0)

        f_chase = f_pb.copy()
        f_chase["d_avg"] = 2.4
        f_chase["pb_in_up"] = 0.0
        se_up_chase = b.evaluate_live_entry_structure("CALL", f_chase, ex_mid)
        self.assertFalse(se_up_chase["ok"])

        # 2) Point 9 & 13: Live VIX jump + chain Put IV logged side-by-side & audited in s1_reconcile
        self.assertIn("pe_iv", b.OC_COLS)
        self.assertIn("put_iv_jump_30m", b.OC_COLS)
        R_log = {
            "bar": "10:15", "price": 25020.0, "regime": "DOWN", "next1": {"p_up": 0.45},
            "sides": {"CALL": {"p_win": 0.35, "ev": -1.2}, "PUT": {"p_win": 0.64, "ev": 1.3}},
            "signal": "WAIT", "setup": {"target_pts": 40.0, "stop_pts": 20.0, "hold": 8}, "cost_pts": 2.0,
            "vix_lvl": 15.2, "vix_jump_30m_pct": 1.4, "atm_iv": 15.0, "pe_iv": 15.8, "put_iv_jump_30m": 0.85,
        }
        b.s1_write_bar_log(R_log, "s1-v7-test", b.S1_LOG_FILE, b.rotate_csv_if_oversized)
        rec_iv = b.s1_reconcile(b.today_ist())
        self.assertEqual(rec_iv["iv_proxy_reconcile"]["bars_with_both"], 1)
        self.assertEqual(rec_iv["iv_proxy_reconcile"]["spike_agreement_pct"], 100.0)

        # 3) Point 20, 21 & 22: INTRADAY product enforcement + startup broker reconciliation (never assumes flat on error)
        class _MockSmartBroker:
            live = True

            def __init__(self) -> None:
                self.positions: List[Dict[str, Any]] = [
                    {"tradingsymbol": "NIFTY26NOV25000PE", "token": "88001", "qty": 65, "avg_price": 120.0, "ltp": 124.0, "product": "INTRADAY"}
                ]
                self.sl_orders: List[Dict[str, Any]] = []
                self.fail_api = False

            def nfo_intraday_positions(self) -> List[Dict[str, Any]]:
                if self.fail_api:
                    raise b.HoldingsUnavailable("Angel position endpoint timeout")
                return list(self.positions)

            def open_nfo_sl_orders(self) -> List[Dict[str, Any]]:
                return list(self.sl_orders)

            def place_option_sl_limit(self, **kw: Any) -> Dict[str, Any]:
                if kw.get("product", "INTRADAY") != "INTRADAY":
                    raise ValueError("must be INTRADAY")
                oid = f"SL-{len(self.sl_orders) + 1}"
                spec = b.build_option_sl_limit_order(
                    kw["entry_premium"], kw["qty"], max_loss_rs=kw.get("max_loss_rs", 2000.0), stop_premium=kw.get("stop_premium")
                )
                self.sl_orders.append({"id": oid, "tradingsymbol": kw["tradingsymbol"], "trigger_price": spec["trigger_price"]})
                return {**spec, "order_id": oid}

        mb = _MockSmartBroker()
        adp = b.LiveScalpProtectionAdapter(
            broker=mb,
            contract_resolver=lambda _p: {"tradingsymbol": "NIFTY26NOV25000PE", "token": "88001", "lot_size": 65},
            auth_check_fn=lambda: None,
        )
        eng_rec = b.ScalpEngine(types.SimpleNamespace(intraday=lambda *a, **k: None), enforce_prod=False)
        rec_ok = adp.reconcile_on_startup(eng_rec.paper, now=dt.datetime(2026, 11, 26, 9, 25, 0, tzinfo=IST))
        self.assertTrue(rec_ok["ok"])
        self.assertEqual(rec_ok["action"], "placed_missing_sl")
        self.assertIsNotNone(eng_rec.paper.pos)
        self.assertEqual(eng_rec.paper.pos["sl_order_id"], "SL-1")
        mb.fail_api = True
        with self.assertRaises(b.HoldingsUnavailable):
            adp.reconcile_on_startup(eng_rec.paper)

        # 4) Point 23, 24, 19, 26 & 29: 60s heartbeat alert, Mac 6-check readiness, archive rotation, Telegram /kill & paper drills
        b.reset_bot_watchdog_state()
        wd_alerts: List[str] = []
        t_mkt = dt.datetime(2026, 11, 26, 11, 0, 0, tzinfo=IST)
        res_60 = b.handle_bot_watchdog_tick(
            {"pid": 4444, "mode": "PAPER", "status": "running", "ts": t_mkt.timestamp() - 68.0},
            t_mkt,
            alert_fn=lambda m, _lv="INFO": wd_alerts.append(m),
        )
        self.assertEqual(res_60["action"], "alerted_stale_60s")
        self.assertEqual(len(wd_alerts), 1)

        mac_fail = check_mac_live_readiness(
            data_dir=self.tmp,
            charger_fn=lambda: (False, "Battery Power"),
            caffeinate_fn=lambda: (True, "ok"),
            internet_fn=lambda: (True, "ok"),
            clock_fn=lambda: (True, "0.2s"),
            broker_fn=lambda: (True, "ok"),
            disk_free_fn=lambda _p: 5 * 1024 ** 3,
        )
        self.assertFalse(mac_fail["ok"])
        self.assertIn("charger_connected", mac_fail["failed"])
        self.assertIn("disk_space_ok", mac_fail["failed"])

        bdir = self.tmp / "backups"
        bdir.mkdir(parents=True, exist_ok=True)
        for idx_b in range(17):
            (bdir / f"b_{idx_b:02d}.db").write_text("x")
        rot = rotate_and_prune_archives(self.tmp, max_backups=14)
        self.assertEqual(rot["pruned_files"], 3)

        poller = TelegramCommandPoller(
            bot_token="tok",
            chat_id="12345",
            kill_file=b.KILL_FILE,
            get_fn=lambda _u, **_k: {"result": [{"update_id": 10, "message": {"chat": {"id": 12345}, "text": "/kill"}}]},
            post_fn=lambda *_a, **_k: None,
            flatten_fn=lambda: (b.KILL_FILE.write_text("on\n"), "flattened")[1],
        )
        self.assertEqual(poller.poll_once(), ["kill"])
        self.assertTrue(b.KILL_FILE.exists())

        drills = run_paper_failure_drills(self.tmp / "drills")
        self.assertTrue(drills["ok"], drills)
        self.assertEqual(len(drills["drills"]), 5)
