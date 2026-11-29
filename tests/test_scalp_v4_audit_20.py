"""Comprehensive verification suite for the 20-point s1-v4 scalper audit:
- PUT selection in falling markets (wrong-way blocks, per-side setups/thresholds, per-regime + GBDT models, related factors)
- Profit capture (live-matching backtest exits, 1R breakeven lock, 1xATR tiered profit trail, target runner, time extension)
- Regular reversal checks (1m live_R re-scoring, profit-dependent 1-of-3 vs 2-of-3 reversal, live ATM option-bid MTM)
- Consistency & governance (practice realistic tick parity, sniper default, same-tick target priority, aligned stops,
  calibrated conviction, strict 100-trade/DSR/CI go-live gate, and 200-trade side/regime/exit breakdown)."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
from tests.helpers import IST, SMALL, Base, b, one_min


class TestScalpV4TwentyPointFixes(Base):
    def test_wrong_way_block_and_per_side_setups_trade_puts_in_falling_markets(self):
        # Build a 60-day market with alternating strong UP days and strong DOWN cascade days
        d = one_min(60, seed=21, mom=0.45)
        day_codes = pd.Series(d.index.date, index=d.index)
        uniq_days = sorted(day_codes.unique())
        d2 = d.copy()
        for idx_d, u_day in enumerate(uniq_days):
            if idx_d % 2 == 1:
                m = (day_codes == u_day).to_numpy()
                bars_n = int(m.sum())
                # Strong intraday selloff on odd days so DOWN regime & PUT opportunities exist
                drift_dn = np.linspace(0.0, -0.022, bars_n)
                for col in ("Open", "High", "Low", "Close"):
                    d2.loc[m, col] = d2.loc[m, col].to_numpy() * (1.0 + drift_dn)
                d2.loc[m, "High"] = np.maximum(d2.loc[m, ["Open", "Close"]].max(axis=1), d2.loc[m, "High"])
                d2.loc[m, "Low"] = np.minimum(d2.loc[m, ["Open", "Close"]].min(axis=1), d2.loc[m, "Low"])

        M = b.s1_train(d2, cost=1.8, rules=SMALL)
        self.assertTrue(M["ok"])
        self.assertEqual(M["version"], b.S1_VERSION)
        self.assertTrue(M["validation"]["live_exits_matched"])
        self.assertIn("CALL", M["setups_by_side"])
        self.assertIn("PUT", M["setups_by_side"])
        self.assertIn("CALL", M["thr_sides"])
        self.assertIn("PUT", M["thr_sides"])
        self.assertIn("gbdt", M)
        self.assertGreater(M["report"]["selection"].get("puts", 0) + M["report"]["holdout"].get("puts", 0), 0)

        # Item #1: On a DOWN regime bar CALL is blocked wrong-way (best == PUT), and mirror on UP regime bar!
        _, ex_all = b.s1_features(d2)
        dn_idx = int(np.where((ex_all["regime"] == "DOWN").to_numpy())[0][-1])
        dn_slice = d2.iloc[: dn_idx + 1]
        R_dn = b.s1_reading(M, dn_slice.tail(900), now=dn_slice.index[-1].to_pydatetime())
        self.assertTrue(R_dn["sides"]["CALL"]["blocked_wrong_way"])
        self.assertEqual(R_dn["best"], "PUT")
        # Item #18: Conviction is calibrated p_win % (1..99), never arbitrary linear EV
        self.assertEqual(R_dn["conviction"], int(round(np.clip(R_dn["sides"]["PUT"]["p_win"] * 100.0, 1, 99))))

        up_mask = (
            (ex_all["regime"] == "UP")
            & (ex_all["close"] > ex_all["avg"])
            & (ex_all["e20"] > ex_all["e50"])
        ).to_numpy()
        up_idx = int(np.where(up_mask)[0][-1])
        up_slice = d2.iloc[: up_idx + 1]
        R_up = b.s1_reading(M, up_slice.tail(900), now=up_slice.index[-1].to_pydatetime())
        self.assertTrue(R_up["sides"]["PUT"]["blocked_wrong_way"])
        self.assertFalse(R_up["sides"]["CALL"]["blocked_wrong_way"])
        self.assertEqual(R_up["best"], "CALL")

    def test_fast_hist_gbdt_captures_nonlinear_downside_threshold(self):
        rng = np.random.default_rng(7)
        X = rng.normal(0.0, 1.0, size=(1200, 6))
        # Pure non-linear corner interaction: big PUT payoff only when X[:,0] < -0.8 AND X[:,1] > 0.8
        y = np.where((X[:, 0] < -0.8) & (X[:, 1] > 0.8), 18.0, -1.0) + rng.normal(0.0, 0.5, size=1200)
        gb = b.FastHistGBDT(n_trees=15, lr=0.15, min_leaf=30, l2_leaf=10.0).fit(X[:900], y[:900]).to_dict()
        preds = b.FastHistGBDT.predict_from_dict(gb, X[900:])
        hit_mask = (X[900:, 0] < -0.8) & (X[900:, 1] > 0.8)
        self.assertGreater(float(preds[hit_mask].mean()), float(preds[~hit_mask].mean()) + 8.0)

    def test_related_factors_wired_into_features_and_live_row(self):
        for col in ("mf_obi", "mf_stk_buy", "mf_rvol", "mf_vwap_br", "mf_fut_oi_chg", "oc_pcr_dev", "oc_oi_skew", "oc_iv_chg"):
            self.assertIn(col, b.S1_FEATURES)

        rel_row = b.build_live_related_factor_row(
            chain_pub={"pcr": 1.28, "near_call_oi_chg": 100000, "near_put_oi_chg": 300000, "iv_chg": -0.8, "cached": False},
            flow_pub={"obi": 0.32, "adv": 38, "dec": 12, "windows": {"1m": {"buy_share": 0.68}, "5m": {"oi_chg": 45000}, "30m": {"buildup_sign": 1}}},
        )
        self.assertAlmostEqual(rel_row["mf_obi"], 0.32)
        self.assertGreater(rel_row["mf_stk_buy"], 0.3)
        self.assertAlmostEqual(rel_row["oc_pcr_dev"], 0.28)
        self.assertAlmostEqual(rel_row["oc_oi_skew"], 0.5)

        d = one_min(2)
        F, _ = b.s1_features(d, last_only=True, related=rel_row)
        self.assertAlmostEqual(float(F["mf_obi"].iloc[-1]), 0.32)
        self.assertAlmostEqual(float(F["oc_oi_skew"].iloc[-1]), 0.5)

    def test_scaled_atr_trail_1r_breakeven_target_runner_and_time_extension(self):
        t0 = dt.datetime(2026, 11, 26, 10, 0, 0, tzinfo=IST)
        pos = {
            "sg": 1,
            "side": "CALL",
            "entry_time": "2026-11-26 10:00:00",
            "entry": 25000.0,
            "target": 25030.0,
            "stop": 24988.0,
            "init_stop": 24988.0,
            "target_pts": 30.0,
            "stop_pts": 12.0,
            "atr_pts": 8.0,
            "exit_by": "2026-11-26 10:10:00",
            "hard_exit_by": "2026-11-26 10:15:00",
            "cost": 1.2,
            "delta": 0.5,
            "lots": 1,
            "risk_rs": 520.0,
            "mfe_pts": 0.0,
            "mae_pts": 0.0,
            "peak_net_rs": -78.0,
            "trailed": False,
        }

        # 1) Item #8: At +13 pts (>= 1R = 12 pts), stop moves immediately to breakeven + costs (> 25000.0)!
        r1, net1, _ = b.manage_scalp_tick(pos, 25013.0, t0 + dt.timedelta(minutes=2), trail=True)
        self.assertIsNone(r1)
        self.assertGreater(net1, 300.0)
        self.assertTrue(pos["trailed"])
        self.assertTrue(pos["scaled_trailed"])  # Armed well below +Rs 2,150 (~Rs 345)!
        self.assertGreater(pos["stop"], 25002.5)

        # 2) Item #9: Price hits 25032 (>= target 25030) while order-book flow agrees (obi +0.25) ->
        #    Does NOT exit at hard target; converts target into a tight-trail runner locking >= 75% of target!
        bull_flow = {"obi": 0.25, "windows": {"1m": {"buy_share": 0.65}}}
        r2, _, _ = b.manage_scalp_tick(pos, 25032.0, t0 + dt.timedelta(minutes=5), trail=True, flow_pub=bull_flow)
        self.assertIsNone(r2)
        self.assertTrue(pos["target_trailed"])
        self.assertGreaterEqual(pos["stop"], 25022.5)

        # 3) Item #10: At 10:10:30 (>= exit_by 10:10:00, < hard_exit_by 10:15:00), profitable runner extends!
        r3, _, _ = b.manage_scalp_tick(pos, 25040.0, t0 + dt.timedelta(minutes=10, seconds=30), trail=True, flow_pub=bull_flow)
        self.assertIsNone(r3)
        self.assertTrue(pos["time_extended"])

        # 4) Item #7: Pullback > 20% of peak option profit books the extended runner via 'profit_trail'!
        r4, net4, _ = b.manage_scalp_tick(pos, 25031.0, t0 + dt.timedelta(minutes=11), trail=True)
        self.assertEqual(r4, "profit_trail")
        self.assertGreater(net4, 900.0)

    def test_same_tick_target_priority_profit_dependent_reversal_and_live_option_bid_mtm(self):
        t0 = dt.datetime(2026, 11, 26, 10, 20, 0, tzinfo=IST)
        # 1) Item #16: If target and 2-of-3 reversal happen on the exact same tick, exit label MUST be 'target'!
        pos_t = {
            "sg": 1, "side": "CALL", "entry_time": "2026-11-26 10:20:00",
            "entry": 25000.0, "target": 25020.0, "stop": 24985.0,
            "target_pts": 20.0, "stop_pts": 15.0, "atr_pts": 8.0,
            "exit_by": "2026-11-26 10:30:00", "cost": 1.2, "delta": 0.5, "lots": 1,
            "mfe_pts": 0.0, "mae_pts": 0.0, "peak_net_rs": -78.0,
        }
        adverse_flow = {"obi": -0.30, "windows": {"1m": {"buy_share": 0.22}}}
        r_same, _, _ = b.manage_scalp_tick(
            pos_t, 25021.0, t0 + dt.timedelta(seconds=45), trail=False, flow_pub=adverse_flow
        )
        self.assertEqual(r_same, "target")

        # 2) Point 10: In good profit (+Rs 700), a single noisy OBI tick tightens giveback stop instead of cutting winner early;
        #    exits 'exit_reversal' only once the adverse reversal signal persists >= 8s!
        pos_rev = dict(pos_t, target=25060.0, target_pts=60.0)
        one_flip_flow = {"obi": -0.25, "windows": {"1m": {"buy_share": 0.52}}}
        r_first_spk, net_pr, _ = b.manage_scalp_tick(
            pos_rev, 25025.0, t0 + dt.timedelta(seconds=45), trail=True, flow_pub=one_flip_flow
        )
        self.assertGreater(net_pr, 600.0)
        self.assertIsNone(r_first_spk)
        self.assertTrue(pos_rev.get("rev_tightened"))
        self.assertGreater(pos_rev["stop"], 25015.0)
        r_prof_rev, _, _ = b.manage_scalp_tick(
            pos_rev, 25025.0, t0 + dt.timedelta(seconds=55), trail=True, flow_pub=one_flip_flow
        )
        self.assertEqual(r_prof_rev, "exit_reversal")

        # 3) Item #13: Live ATM option bid reflects IV crush even when spot barely moved
        pos_opt = {
            "sg": 1, "side": "CALL", "entry_time": "2026-11-26 10:20:00",
            "entry": 25000.0, "premium": 150.0, "entry_strike": 25000,
            "delta": 0.5, "gamma": 0.001, "theta_hr": -4.0,
            "entry_half_cost_pts": 0.6, "spread_pts": 0.8, "cost": 1.5, "lots": 1,
        }
        chain_iv_crush = {
            "atm": 25000, "ce": 141.0, "ce_bid": 140.6, "ce_ask": 141.4,
            "spread_pts": 0.8, "age_s": 5.0, "cached": False,
        }
        sim = b.s1_sim_option_pnl(pos_opt, 25002.0, t0 + dt.timedelta(minutes=2), None, chain_iv_crush)
        self.assertEqual(sim["mtm_source"], "live_option_bid")
        self.assertLess(sim["option_pts"], -8.0)  # Captures the real Rs 150 -> Rs 140.6 IV drop!

    def test_minute_rescoring_practice_parity_sniper_default_and_200_trade_breakdown(self):
        # Item #15 & #19: Practice defaults to 'sniper'; strict go-live gate remains intact
        self.assertEqual(b.S1_PRACTICE["mode"], "sniper")
        self.assertEqual(b.S1_RULES["min_hold_trades"], 100)
        self.assertEqual(b.S1_RULES["min_dsr_prob"], 0.95)
        self.assertTrue(b.S1_RULES["require_ci_positive"])

        # Item #14: Practice book uses realistic=True and runs tick-by-tick inside ScalpEngine.on_tick()
        t0 = dt.datetime(2026, 11, 26, 10, 30, 0, tzinfo=IST)
        eng = b.ScalpEngine(b.DataFeed(), enforce_prod=False, clock_fn=lambda: t0)
        self.assertTrue(eng.practice.realistic)
        R_pr = {
            "signal": "WAIT", "best": "PUT", "price": 25000.0, "bar": "10:30",
            "cost_pts": 1.4, "regime": "DOWN", "ev_best": 1.1, "delta": 0.5, "atr_pts": 10.0,
            "next1": {"p_up": 0.38, "move_pts": 8.0},
            "sides": {"CALL": {"p_win": 0.32, "ev": -1.4}, "PUT": {"p_win": 0.58, "ev": 1.1}},
            "setup": {"hold": 10, "target_pts": 20.0, "stop_pts": 12.0},
        }
        eng.view30 = lambda: "PUT"
        self.assertTrue(eng.try_practice(R_pr, t0)["ok"])
        self.assertIsNotNone(eng.practice.pos)
        eng.on_tick(24978.0, "nse", (t0 + dt.timedelta(seconds=25)).timestamp())
        self.assertIsNone(eng.practice.pos)  # Closed directly on tick, not waiting for 1-minute step()!

        # Item #11: Minute-by-minute re-scoring triggers 'model_flip_exit' when opposite side clears threshold
        pos_open = {
            "side": "CALL", "sg": 1, "entry_time": "2026-11-26 10:30:00",
            "entry": 25000.0, "stop": 24980.0, "trailed": False,
        }
        flipped_live_R = {
            "thr": 0.5,
            "thr_sides": {"CALL": 0.5, "PUT": 0.5},
            "sides": {"CALL": {"ev": -0.6}, "PUT": {"ev": 1.2}},
        }
        why_flip = b.rescore_open_position(pos_open, flipped_live_R, t0 + dt.timedelta(seconds=75), 24995.0, net_rs=-200.0)
        self.assertEqual(why_flip, "model_flip_exit")

        # Item #20: Breakdown splits closed trades by side (CALL/PUT), regime, and exit_reason
        sample_df = pd.DataFrame([
            {"side": "CALL", "regime": "UP", "reason": "profit_trail", "option_pts": 6.5, "rs": 845.0},
            {"side": "PUT", "regime": "DOWN", "reason": "target", "option_pts": 8.0, "rs": 1040.0},
            {"side": "PUT", "regime": "RANGE", "reason": "stop", "option_pts": -4.0, "rs": -520.0},
        ])
        brk = b.scalp_trade_breakdown(sample_df, target_review_trades=200)
        self.assertEqual(brk["total_trades"], 3)
        self.assertFalse(brk["review_ready"])
        self.assertEqual(brk["by_side"]["PUT"]["trades"], 2)
        self.assertEqual(brk["by_regime"]["DOWN"]["net_rs"], 1040.0)
        self.assertEqual(brk["by_exit_reason"]["profit_trail"]["trades"], 1)

    def test_ui_upgrade_news_filter_after_hours_ladder_book_half_and_tighten_trail(self):
        # 1) News relevance filter rejects non-market human-interest / FDA peptide noise and stays Neutral unless confident
        self.assertFalse(b.is_market_relevant_headline(
            "Odisha worker allegedly forced into Russia-Ukraine war, family seeks rescue - The Hindu"
        ))
        self.assertEqual(b.news_score(
            "Odisha worker allegedly forced into Russia-Ukraine war, family seeks rescue - The Hindu"
        )[0], 0)
        self.assertFalse(b.is_market_relevant_headline("FDA reviews peptide compounding rules in New York"))
        self.assertEqual(b.news_score("Sebi weighs separate trading platform for shares of companies eyeing IPOs")[0], 0)
        self.assertEqual(b.news_score("Sensex, Nifty tumble as crude oil spikes on Iran tension")[0], -1)

        # 2) After-hours recorded option chain builds a 7-strike closing ladder & walls
        b.oc_record({
            "expiry": "02-Dec-2026", "expiry_today": False, "spot": 25607.2, "atm": 25600,
            "ce": 148.5, "pe": 139.0, "atm_iv": 13.4, "straddle": 287.5, "implied_move_pct": 1.12,
            "pcr": 1.18, "near_call_oi_chg": 95000, "near_put_oi_chg": 210000,
            "call_wall": 25800, "put_wall": 25400, "spread_pts": 0.6, "time": "15:29:00", "cost_pts": 1.4,
        })
        snap = b.oc_last_recorded()
        self.assertIsNotNone(snap)
        self.assertEqual(len(snap["ladder"]), 7)
        self.assertEqual(snap["call_wall"], 25800)
        self.assertEqual(snap["put_wall"], 25400)

        # 3) Live position enrichment (3-signal reversal meter) + book_half + tighten_trail actions
        t0 = dt.datetime(2026, 11, 26, 10, 30, 0, tzinfo=IST)
        eng = b.ScalpEngine(b.DataFeed(), enforce_prod=False, clock_fn=lambda: t0)
        eng.on_tick(25000.0, "nse", t0.timestamp())
        eng.paper.pos = {
            "kind": "manual", "side": "CALL", "sg": 1, "entry_time": "2026-11-26 10:25:00",
            "entry": 25000.0, "target": 25040.0, "stop": 24980.0, "init_stop": 24980.0,
            "target_pts": 40.0, "stop_pts": 20.0, "atr_pts": 10.0, "exit_by": "2026-11-26 10:40:00",
            "hard_exit_by": "2026-11-26 10:48:00", "cost": 1.5, "regime": "UP", "delta": 0.5, "ev": 1.2,
            "lots": 2, "premium": 120.0, "used": 15600.0, "risk_rs": 1500.0, "valid": 1,
            "mfe_pts": 18.0, "mae_pts": 0.0, "peak_net_rs": 975.0, "trailed": False, "rupee_trailed": False,
            "gamma": 0.001, "theta_hr": -4.0, "entry_half_cost_pts": 0.75, "spread_pts": 0.6, "fill_ratio": 1.0,
        }
        eng.last_px = 25018.0
        st_open = eng.state(t0)["position"]
        self.assertEqual(len(st_open["reversal"]["signals"]), 3)
        self.assertGreater(st_open["live_bid"], 120.0)

        code_bh, res_bh = eng.action({"action": "book_half"}, now=t0)
        self.assertEqual(code_bh, 200)
        self.assertEqual(res_bh["booked_lots"], 1)
        self.assertEqual(eng.paper.pos["lots"], 1)

        code_tt, res_tt = eng.action({"action": "tighten_trail"}, now=t0)
        self.assertEqual(code_tt, 200)
        self.assertGreater(res_tt["stop"], 25000.0)
        self.assertTrue(eng.paper.pos["scaled_trailed"])

        today_rep = b.ScalpPaper.today(day=t0.date())
        self.assertEqual(len(today_rep["recent_all"]), 1)
        self.assertEqual(today_rep["summary_card"]["total_trades"], 1)
