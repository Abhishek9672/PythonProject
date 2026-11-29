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
import os
import types
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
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
        # Point 10: Room-to-target measures up to max(1R, trail_arm_pts, target_pts) — NOT just 1R!
        # Here stop_pts=18 (1R=18p), Call Wall is 30p ahead (> 1R!), but target_pts=40p -> MUST block because 30p < 40p!
        rm_blocked = b.check_room_to_target(
            "CALL",
            price=25070.0,
            stop_pts=18.0,
            target_pts=40.0,
            reading={"vwap": 25040.0, "orh": 25060.0, "atr_pts": 10.0},
            chain_pub={"call_wall": 25100.0, "cached": False},
            prev_day_hl=(25200.0, 24900.0),
        )
        self.assertFalse(rm_blocked["ok"])
        self.assertEqual(rm_blocked["obstacles"][0]["name"], "Max Call-OI Wall")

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

        # Item #14: Session & 0-DTE afternoon window check
        late_0dte = dt.datetime(2026, 11, 26, 14, 20, 0, tzinfo=IST)
        tm_blk = b.check_session_and_expiry_window(
            late_0dte, 15, chain_pub={"expiry": "26-Nov-2026", "expiry_today": True, "expiry_rolled_0dte": False}
        )
        self.assertFalse(tm_blk["ok"])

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
