"""Unit tests for institutional execution governance, DSR/bootstrap gates, debit spreads, and cross-book SharedRiskBudget."""
from __future__ import annotations

import datetime as dt
import json
import types

import numpy as np
import pandas as pd
from tests.helpers import SMALL, Base, b, one_min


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
        self.assertEqual(bias["n_trials"], 2 * len(b.S1_SETUPS) * len(b.S1_EV_GRID))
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
        b.ScalpPaper.seed_trades([{
            "kind": "signal", "side": "CALL", "entry_time": f"{today_s} 10:05:00",
            "entry": 25000.0, "target": 25040.0, "stop": 24980.0,
            "exit_time": f"{today_s} 10:12:00", "exit": 24975.0, "reason": "stop",
            "nifty_pts": -25.0, "option_pts": -24.6, "rs": -1600.0, "regime": "UP", "ev": 1.2,
            "lots": 1, "premium": 150.0,
        }])

        bot = b.Bot()
        bot.state.realised_today = -500.0
        appr = bot.risk.approve("stock", "ABC", 100.0, 10, 95.0)
        self.assertFalse(appr.ok)
        self.assertTrue(any("Daily loss limit" in r for r in appr.reasons), appr.reasons)

        # Reset daily P&L, open an active scalper position with Rs 4,200 risk -> swing Rs 1,000 risk exceeds Rs 5,000 cap
        b.ScalpPaper.seed_trades([])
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
        ], "option": {"lean": "CALL", "verdict": "CALL"}})
        night_dt = dt.datetime(2026, 11, 27, 23, 13, 0, tzinfo=b.IST)
        code, out = b.dash_position({"action": "open", "side": "CALL"}, now=night_dt, enforce_session=True)
        self.assertEqual(code, 409)
        self.assertIn("market closed", out["error"])

        open_dt = dt.datetime(2026, 11, 27, 10, 30, 0, tzinfo=b.IST)
        b._TICK.update(price=25600.0, t=open_dt.timestamp() - 120.0, source="NSE live")  # 120s old -> stale!
        code2, out2 = b.dash_position({"action": "open", "side": "CALL"}, now=open_dt, enforce_session=True)
        self.assertEqual(code2, 409)
        self.assertIn("stale", out2["error"])

        # Fresh tick in market hours: PUT is the losing side (advisor picks CALL) -> refused
        b._TICK.update(price=25600.0, t=open_dt.timestamp() - 2.0, source="NSE live")
        code_ws, out_ws = b.dash_position({"action": "open", "side": "PUT"}, now=open_dt, enforce_session=True)
        self.assertEqual(code_ws, 409)
        self.assertIn("not the profitable side", out_ws["error"])
        # ...CALL opens cleanly, then enforces cooldown after close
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
        view_b = {"regime": "BULLISH", "score": 5, "confidence": 80, "hard_blocks": [], "vix": 16.5}
        # PROFIT CHECK (default 1.5:1 after costs) refuses this thin spread...
        rej = b.plan_option(feed, view_b, 100_000.0)
        self.assertIsInstance(rej, str)
        self.assertIn("not profitable after costs", rej)
        # ...mechanics below are checked with the profit filter disabled
        keep_rr = b.CFG.options.min_net_reward_risk
        b.CFG.options.min_net_reward_risk = -99.0
        try:
            plan = b.plan_option(feed, view_b, 100_000.0)
        finally:
            b.CFG.options.min_net_reward_risk = keep_rr
        self.assertIsInstance(plan, dict, plan)
        self.assertEqual(plan["structure"], "DEBIT_SPREAD")
        self.assertEqual(plan["short_strike"], plan["strike"] + b.CFG.options.spread_width_pts)
        self.assertGreaterEqual(plan["lots"], 1)

    def test_fix8_9_13_15_frozen_config_retrain_log_lot_size_and_heartbeat(self):
        import dataclasses
        # Frozen configs block runtime mutation
        with self.assertRaises(dataclasses.FrozenInstanceError):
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
        keep_rr = b.CFG.options.min_net_reward_risk
        b.CFG.options.min_net_reward_risk = -99.0      # test 2-leg pricing mechanics, not the profit filter
        self.addCleanup(setattr, b.CFG.options, "min_net_reward_risk", keep_rr)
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
        entry_spread_pad = 0.012 * (op.long_entry + op.short_entry)
        self.assertAlmostEqual(mtm_px, op.entry, delta=max(6.0, entry_spread_pad))
        self.assertLess(bot.unrealized(), 200.0)                      # zero fake profit on flat underlying

        # Rally Nifty +1.10% (>= +0.70% underlying target) -> spread closes with bounded 2-leg P&L & 4-leg charges
        spot_box["nifty"] = 25800.0 * 1.011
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
        first_of_month = today.replace(day=1)
        # Ensure valid weekday timestamps in regular NSE hours
        d_mo = first_of_month
        while d_mo.weekday() >= 5:
            d_mo += dt.timedelta(days=1)

        # 0 swing trades! Losses happen purely in scalper (`signal`) and `m5_advisor`
        b.ScalpPaper.seed_trades([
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
        ])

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
        # Dashboard process opens an execution scalp -> persists to SQLite scalp_open_pos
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
        with b.ExecDB(b.DB_FILE) as db:
            self.assertIsNotNone(db.fetch_scalp_open_pos())

        # Isolated Bot subprocess has _ACTIVE_SCALP = None, yet sees scalp risk from SQLite scalp_open_pos!
        b._ACTIVE_SCALP = None
        exp_sub = b.RISK_BUDGET.exposure(scalp_engine=None, day=today)
        self.assertEqual(exp_sub["books"]["scalp_signal"]["open_count"], 1)
        self.assertGreater(exp_sub["open_risk_rs"], 800.0)

        # Closing scalp clears SQLite scalp_open_pos immediately
        eng.paper.close_now(25510.0, open_dt + dt.timedelta(minutes=3), "target")
        with b.ExecDB(b.DB_FILE) as db:
            self.assertIsNone(db.fetch_scalp_open_pos())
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

        # After-hours manual trade row in SQLite NEVER counts in ScalpPaper.today() or portfolio_exposure()
        day_d = dt.date(2026, 11, 26)
        b.ScalpPaper.seed_trades([
            {"kind": "manual", "side": "CALL", "entry_time": "2026-11-26 10:15:00", "entry": 25800.0,
             "target": 25835.0, "stop": 25782.0, "exit_time": "2026-11-26 10:20:00", "exit": 25820.0,
             "reason": "manual flatten", "nifty_pts": 20.0, "option_pts": 8.0, "rs": 520.0,
             "regime": "MANUAL", "ev": 0.0, "lots": 1, "premium": 150.0},
            {"kind": "manual", "side": "CALL", "entry_time": "2026-11-26 22:04:33", "entry": 25800.0,
             "target": 25835.0, "stop": 25782.0, "exit_time": "2026-11-26 22:04:36", "exit": 25800.0,
             "reason": "market closing", "nifty_pts": 0.0, "option_pts": -2.0, "rs": -260.0,
             "regime": "MANUAL", "ev": 0.0, "lots": 2, "premium": 150.0},
        ])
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
