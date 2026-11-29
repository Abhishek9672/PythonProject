"""Unit tests for the deterministic ₹2,000 net stop/trail & reversal/dead-money tick engine,
0DTE expiry-afternoon roll, live option SL-L order builder, Anthropic Claude async context filter,
and A/B counterfactual lift audit."""
from __future__ import annotations

import datetime as dt
import json
import os
import types

from niftybot.context_filter import (
    AsyncContextFilter,
    ContextVerdictModel,
    build_context_inputs,
    context_ab_summary,
    enforce_context_hard_rules,
    evaluate_microstructure_gates,
    manage_scalp_tick,
    record_context_audit,
    resolve_context_filter_mode,
)
from tests.helpers import IST, Base, b


class TestTickRulesAndClaudeContextFilter(Base):
    def test_rupee_stop_and_profit_only_trail_never_turns_sub_2000_gain_into_loss(self):
        t0 = dt.datetime(2026, 11, 26, 10, 0, 0, tzinfo=IST)
        pos = {
            "sg": 1,
            "side": "CALL",
            "entry_time": "2026-11-26 10:00:00",
            "entry": 25000.0,
            "target": 25200.0,
            "stop": 24850.0,
            "target_pts": 200.0,
            "stop_pts": 150.0,
            "exit_by": "2026-11-26 10:15:00",
            "cost": 1.0,
            "delta": 0.5,
            "lots": 2,  # 2 lots * 65 = 130 qty -> 1 opt pt = Rs 130
            "mfe_pts": 0.0,
            "mae_pts": 0.0,
            "peak_net_rs": -130.0,
            "trailed": False,
            "rupee_trailed": False,
        }

        # 1) Peak profit reaches +Rs 1,560 (< Rs 2,150 arm threshold), then pulls back to -Rs 390:
        #    Must NOT trigger rupee_trail (prevents turning +Rs 1,500 into a loss!)
        r1, net1, _ = manage_scalp_tick(pos, 25026.0, t0 + dt.timedelta(seconds=10), trail=True)
        self.assertIsNone(r1)
        self.assertEqual(net1, 1560.0)
        self.assertFalse(pos["rupee_trailed"])

        r2, net2, _ = manage_scalp_tick(pos, 24996.0, t0 + dt.timedelta(seconds=20), trail=True)
        self.assertIsNone(r2)
        self.assertEqual(net2, -390.0)

        # 2) Rally to +Rs 2,730 (>= +Rs 2,150) -> arms rupee_trailed!
        r3, net3, _ = manage_scalp_tick(pos, 25044.0, t0 + dt.timedelta(seconds=30), trail=True)
        self.assertIsNone(r3)
        self.assertEqual(net3, 2730.0)
        self.assertTrue(pos["rupee_trailed"])

        # Pull back Rs 2,000 from peak (+Rs 2,730 -> +Rs 650 <= +Rs 730) -> exits with POSITIVE net profit (+Rs 650)!
        r4, net4, _ = manage_scalp_tick(pos, 25012.0, t0 + dt.timedelta(seconds=40), trail=True)
        self.assertEqual(r4, "rupee_trail")
        self.assertGreater(net4, 0.0)
        self.assertEqual(net4, 650.0)

        # 3) Fresh position dropping to -Rs 2,080 (<= -Rs 2,000) -> exits immediately on rupee_stop before spot stop!
        pos2 = dict(pos, mfe_pts=0.0, mae_pts=0.0, peak_net_rs=-130.0, trailed=False, rupee_trailed=False)
        r5, net5, _ = manage_scalp_tick(pos2, 24970.0, t0 + dt.timedelta(seconds=15), trail=True)
        self.assertEqual(r5, "rupee_stop")
        self.assertLessEqual(net5, -2000.0)

    def test_2_of_3_microstructure_reversal_and_3min_dead_money_scratch(self):
        t0 = dt.datetime(2026, 11, 26, 10, 5, 0, tzinfo=IST)
        pos = {
            "sg": 1,
            "side": "CALL",
            "entry_time": "2026-11-26 10:05:00",
            "entry": 25010.0,
            "entry_vwap": 25000.0,
            "entry_on_vwap_side": True,
            "target": 25080.0,
            "stop": 24960.0,
            "target_pts": 70.0,
            "stop_pts": 50.0,
            "atr_pts": 12.0,
            "exit_by": "2026-11-26 10:20:00",
            "cost": 1.2,
            "delta": 0.5,
            "gamma": 0.001,
            "theta_hr": -8.0,
            "entry_half_cost_pts": 0.6,
            "spread_pts": 0.8,
            "lots": 1,
            "mfe_pts": 0.0,
            "mae_pts": 0.0,
            "peak_net_rs": -78.0,
        }

        # Only 1 adverse signal (depth flip alone, cash flow neutral, still above VWAP) -> HOLD
        flow_1 = {"obi": -0.25, "windows": {"1m": {"buy_share": 0.52}}}
        r_hold, _, _ = manage_scalp_tick(pos, 25012.0, t0 + dt.timedelta(seconds=35), flow_pub=flow_1, vwap=25002.0)
        self.assertIsNone(r_hold)

        # 2-of-3 adverse flips (futures OBI <= -0.18 AND 1m cash buy_share <= 0.35) -> immediate EXIT_REVERSAL
        flow_2 = {"obi": -0.25, "windows": {"1m": {"buy_share": 0.28}}}
        r_rev, _, _ = manage_scalp_tick(pos, 25008.0, t0 + dt.timedelta(seconds=40), flow_pub=flow_2, vwap=25002.0)
        self.assertEqual(r_rev, "exit_reversal")

        # Dead-money scratch after 185s (>= 180s) when MFE < 0.35 * ATR (4.2p) and net_rs < 0 in realistic mode
        pos_dead = dict(pos, mfe_pts=1.5, peak_net_rs=-50.0)
        r_dead, net_dead, _ = manage_scalp_tick(
            pos_dead, 25010.5, t0 + dt.timedelta(seconds=185), realistic=True
        )
        self.assertEqual(r_dead, "dead_money_scratch")
        self.assertLess(net_dead, 0.0)

    def test_0dte_expiry_afternoon_rolls_to_next_weekly_expiry(self):
        exp_today = "26-Nov-2026"
        exp_next = "03-Dec-2026"
        raw_js = {
            "records": {
                "underlyingValue": 25000.0,
                "data": [
                    {
                        "strikePrice": 25000,
                        "expiryDate": exp_today,
                        "CE": {"openInterest": 50000, "lastPrice": 40.0, "bidprice": 39.5, "askPrice": 40.5, "impliedVolatility": 14.0},
                        "PE": {"openInterest": 50000, "lastPrice": 38.0, "bidprice": 37.5, "askPrice": 38.5, "impliedVolatility": 14.0},
                    },
                    {
                        "strikePrice": 25000,
                        "expiryDate": exp_next,
                        "CE": {"openInterest": 45000, "lastPrice": 145.0, "bidprice": 144.5, "askPrice": 145.5, "impliedVolatility": 13.0},
                        "PE": {"openInterest": 45000, "lastPrice": 140.0, "bidprice": 139.5, "askPrice": 140.5, "impliedVolatility": 13.0},
                    },
                ],
            }
        }
        morning = dt.datetime(2026, 11, 26, 10, 30, tzinfo=IST)
        afternoon = dt.datetime(2026, 11, 26, 13, 45, tzinfo=IST)

        s_am = b.oc_summary(raw_js, 25000.0, now=morning)
        self.assertEqual(s_am["expiry"], exp_today)
        self.assertFalse(s_am["expiry_rolled_0dte"])

        s_pm = b.oc_summary(raw_js, 25000.0, now=afternoon)
        self.assertEqual(s_pm["expiry"], exp_next)
        self.assertTrue(s_pm["expiry_rolled_0dte"])
        self.assertEqual(s_pm["ce"], 145.0)

    def test_heavyweight_divergence_midday_chop_and_iv_crush_gates(self):
        # 1) Nifty up +0.08%, BankNifty down -0.15%, 3 heavyweights negative -> blocks CALL
        div_in = {
            "nifty_3m_ret_pct": 0.08,
            "banknifty_3m_ret_pct": -0.15,
            "index_breadth_and_heavyweights": {"heavyweight_up_count": 0, "heavyweight_down_count": 3, "advancing": 12, "declining": 38},
            "midday_chop_window": False,
            "model_regime": "UP",
            "model_ev_live_pts": 1.2,
            "vix_chg_pct": 0.5,
        }
        g_div = evaluate_microstructure_gates("CALL", div_in)
        self.assertFalse(g_div["ok"])
        self.assertIn("diverging", g_div["reasons"][0])

        # 2) Midday 12:15 IST FLAT regime with weak EV -> blocked
        mid_in = dict(div_in, banknifty_3m_ret_pct=0.05, midday_chop_window=True, model_regime="FLAT", model_ev_live_pts=0.4)
        g_mid = evaluate_microstructure_gates("CALL", mid_in)
        self.assertFalse(g_mid["ok"])
        self.assertIn("midday chop", g_mid["reasons"][0])

        # 3) Sharp VIX drop (-4.2%) -> blocks PUT due to IV-crush headwind
        iv_in = dict(div_in, banknifty_3m_ret_pct=-0.12, midday_chop_window=False, vix_chg_pct=-4.2)
        g_iv = evaluate_microstructure_gates("PUT", iv_in)
        self.assertFalse(g_iv["ok"])
        self.assertIn("IV-crush", g_iv["reasons"][0])

    def test_anthropic_claude_context_filter_hard_rules_ttl_and_offline_fallback(self):
        now = dt.datetime(2026, 11, 26, 10, 15, tzinfo=IST)
        reading = {
            "price": 25100.0,
            "vwap": 25060.0,
            "regime": "UP",
            "best": "CALL",
            "ev_live": 1.8,
            "live_cost_pts": 1.4,
            "next1": {"p_up": 0.62, "move_pts": 9.0},
        }
        inputs = build_context_inputs(
            now=now,
            reading=reading,
            chain_pub={"atm": 25100, "pcr": 1.22, "spread_pts": 0.9},
            flow_pub={"obi": 0.24, "windows": {"5m": {"buy_share": 0.62}}},
            bank_ret_3m_pct=0.12,
            spot_age_s=2.0,
        )

        # Mock Anthropic /v1/messages response
        claude_json = {
            "decision": "BUY_CE",
            "confidence": 78,
            "regime": "TRENDING_UP",
            "confirming_signals": ["Above VWAP", "Positive OBI", "BankNifty confirming", "PCR 1.22"],
            "contradicting_signals": [],
            "reversal_risk": "LOW",
            "news_impact": "supportive",
            "invalidation": "Break below 25060 VWAP",
            "valid_for_seconds": 60,
        }

        def fake_post(url, headers=None, json=None, timeout=4.5):
            self.assertIn("api.anthropic.com/v1/messages", url)
            self.assertEqual(headers["x-api-key"], "sk-ant-test-key")
            return types.SimpleNamespace(
                raise_for_status=lambda: None,
                json=lambda: {"content": [{"type": "text", "text": json_lib.dumps(claude_json)}]},
            )

        json_lib = json
        flt = AsyncContextFilter(http_post=fake_post, claude_bin_fn=lambda _e: None)
        old_key = os.environ.get("ANTHROPIC_API_KEY")
        try:
            os.environ["ANTHROPIC_API_KEY"] = "sk-ant-test-key"
            snap = flt.evaluate_sync(inputs, now_ts=1000.0)
            self.assertEqual(snap["source"], "anthropic_claude")
            self.assertEqual(snap["decision"], "BUY_CE")
            self.assertEqual(snap["confidence"], 78)

            # Point 19: Automated runs (`automated=True`, default) NEVER invoke consumer-subscription `claude` CLI!
            cli_calls = []

            def fake_claude_runner(cmd, capture_output=True, text=True, timeout=12.0, env=None, check=False):
                cli_calls.append((cmd, dict(env or {})))
                envelope = {"type": "result", "is_error": False, "result": json_lib.dumps(claude_json)}
                return types.SimpleNamespace(returncode=0, stdout=json_lib.dumps(envelope), stderr="")

            flt_auto_no_cli = AsyncContextFilter(
                http_post=fake_post,
                claude_runner=fake_claude_runner,
                claude_bin_fn=lambda _e: "/usr/local/bin/claude",
            )
            auto_snap = flt_auto_no_cli.evaluate_sync(inputs, now_ts=1100.0)
            self.assertEqual(auto_snap["source"], "anthropic_claude")
            self.assertEqual(len(cli_calls), 0)  # consumer CLI never called in automated mode!

            # Explicit interactive mode (`automated=False`) may still exercise `claude_code` runner
            flt_pro = AsyncContextFilter(claude_runner=fake_claude_runner, claude_code_refresh_s=180.0, automated=False)
            pro_snap = flt_pro.evaluate_sync(inputs, now_ts=1200.0)
            self.assertEqual(pro_snap["source"], "claude_code")
            self.assertEqual(pro_snap["decision"], "BUY_CE")
            self.assertGreaterEqual(pro_snap["expires_ts"], 1410.0)
            self.assertEqual(len(cli_calls), 1)
            self.assertNotIn("ANTHROPIC_API_KEY", cli_calls[0][1])

            # After 65s (> 60s TTL), current() fails closed to NO_TRADE!
            expired_snap = flt.current(now_ts=1065.0)
            self.assertTrue(expired_snap["expired"])
            self.assertEqual(expired_snap["decision"], "NO_TRADE")

            # Hard rule override: if event is within 15m or <3 confirming signals, BUY_CE is forced to NO_TRADE
            weak_v = ContextVerdictModel(
                decision="BUY_CE", confidence=80, confirming_signals=["Only one", "Two"], reversal_risk="LOW"
            )
            overridden, reasons = enforce_context_hard_rules(weak_v, dict(inputs, event_within_15m=True, upcoming_event="RBI"))
            self.assertEqual(overridden.decision, "NO_TRADE")
            self.assertGreaterEqual(len(reasons), 2)

            # Offline fallback when ANTHROPIC_API_KEY is unset
            os.environ.pop("ANTHROPIC_API_KEY", None)
            fb_snap = flt.evaluate_sync(inputs, now_ts=2000.0)
            self.assertEqual(fb_snap["source"], "deterministic_fallback")
            self.assertEqual(fb_snap["decision"], "BUY_CE")
        finally:
            if old_key is None:
                os.environ.pop("ANTHROPIC_API_KEY", None)
            else:
                os.environ["ANTHROPIC_API_KEY"] = old_key

    def test_live_option_sl_limit_order_and_ab_counterfactual_lift_audit(self):
        # 1) Exchange-resting STOPLOSS_LIMIT (SL-L) initial stop & profit-ratchet
        sl_init = b.build_option_sl_limit_order(entry_premium=150.0, qty=65, max_loss_rs=2000.0, peak_net_rs=500.0)
        self.assertEqual(sl_init["order_type"], "STOPLOSS_LIMIT")
        self.assertEqual(sl_init["exchange"], "NFO")
        self.assertFalse(sl_init["trailed"])
        self.assertLess(sl_init["trigger_price"], 150.0)
        self.assertLess(sl_init["limit_price"], sl_init["trigger_price"])

        sl_trailed = b.build_option_sl_limit_order(entry_premium=150.0, qty=65, max_loss_rs=2000.0, peak_net_rs=2800.0)
        self.assertTrue(sl_trailed["trailed"])
        self.assertGreater(sl_trailed["trigger_price"], 150.0)  # ratcheted above entry premium!

        # 2) A/B counterfactual filter lift audit
        audit_file = self.tmp / "ab_audit.jsonl"
        record_context_audit({"filter_agreed": True, "net_rs": 950.0}, path=audit_file)
        record_context_audit({"filter_agreed": True, "net_rs": 620.0}, path=audit_file)
        record_context_audit({"filter_agreed": False, "net_rs": -840.0}, path=audit_file)
        record_context_audit({"filter_agreed": False, "net_rs": -510.0}, path=audit_file)

        ab = context_ab_summary(path=audit_file)
        self.assertEqual(ab["trades"], 4)
        self.assertEqual(ab["approved_net_rs"], 1570.0)
        self.assertEqual(ab["blocked_net_rs"], -1350.0)
        self.assertEqual(ab["net_lift_rs"], 1350.0)  # avoided Rs 1,350 of net losses!
        self.assertFalse(ab["auto_demote"])

    def test_dotenv_loader_respects_existing_env_and_strips_quotes(self):
        env_file = self.tmp / ".env"
        env_file.write_text(
            "# Local secrets\n"
            "ANTHROPIC_API_KEY='sk-ant-from-dotenv'\n"
            'export TELEGRAM_CHAT_ID="998877"\n'
            "ANGEL_CLIENT_ID=AB1234 # inline comment\n",
            encoding="utf-8",
        )
        fake_env = {"TELEGRAM_CHAT_ID": "already-set"}
        loaded = b.load_dotenv_file(env_file, override=False, environ=fake_env)
        self.assertEqual(fake_env["ANTHROPIC_API_KEY"], "sk-ant-from-dotenv")
        self.assertEqual(fake_env["TELEGRAM_CHAT_ID"], "already-set")
        self.assertEqual(fake_env["ANGEL_CLIENT_ID"], "AB1234")
        self.assertNotIn("TELEGRAM_CHAT_ID", loaded)

    def test_live_engine_context_inputs_wire_struct_news_events_and_iv_crush(self):
        b.EVENTS_FILE.write_text(
            "date,time,event,block_before_min,block_after_min\n"
            "2026-11-26,10:30,RBI liquidity announcement,5,30\n",
            encoding="utf-8",
        )
        now = dt.datetime(2026, 11, 26, 10, 15, tzinfo=IST)  # 10m before 10:25 block_start -> within 15m!
        eng = b.ScalpEngine(b.DataFeed(), enforce_prod=True, clock_fn=lambda: now)
        eng.last_tick_ts = now.timestamp() - 1.0
        eng.struct_fn = lambda: {
            "global": [{"name": "S&P 500 Futures", "chg_pct": 0.45}],
            "news": {
                "items": [
                    {"title": "RBI surprise auction headline", "side": "PUT", "age_min": 6},
                    {"title": "Old overnight wrap", "side": "CALL", "age_min": 42},
                ]
            },
        }
        reading = {"price": 25120.0, "vwap": 25090.0, "regime": "UP", "best": "CALL", "ev_live": 1.6, "live_cost_pts": 1.2}
        oc_pub = {"atm": 25100, "atm_iv": 13.4, "iv_chg": -1.55, "pcr": 1.2, "spread_pts": 0.8}
        ctx_in = b.extract_engine_context_inputs(eng, reading, now, oc_pub, {"obi": 0.2})

        self.assertEqual(len(ctx_in["global_cues"]), 1)
        self.assertEqual(len(ctx_in["fresh_news_15m"]), 1)
        self.assertEqual(ctx_in["older_priced_in_news_count"], 1)
        self.assertTrue(ctx_in["event_within_15m"])
        self.assertIn("RBI liquidity announcement", ctx_in["upcoming_event"] or "")

        # ATM IV crush (-1.55 <= -1.2) blocks microstructure gate automatically
        micro = evaluate_microstructure_gates("CALL", ctx_in)
        self.assertFalse(micro["ok"])
        self.assertTrue(any("ATM IV crushing" in r for r in micro["reasons"]))

    def test_scalp_engine_on_tick_persists_closed_trade_outside_engine_lock(self):
        t0 = dt.datetime(2026, 11, 26, 10, 20, 0, tzinfo=IST)
        eng = b.ScalpEngine(b.DataFeed(), enforce_prod=False, clock_fn=lambda: t0)
        R = {
            "signal": "BUY CALL",
            "best": "CALL",
            "price": 25000.0,
            "vwap": 24990.0,
            "cost_pts": 1.0,
            "regime": "UP",
            "ev_best": 2.0,
            "ev_live": 2.0,
            "delta": 0.5,
            "atr_pts": 12.0,
            "setup": {"hold": 15, "target_pts": 20.0, "stop_pts": 15.0},
            "context": {"decision": "BUY_CE", "confidence": 80, "source": "deterministic_fallback", "inputs_hash": "abc123"},
        }
        pos = eng.paper.open(R, t0, premium=140.0)
        self.assertIsNotNone(pos)

        lock_held_during_persist = []
        orig_persist = b.persist_closed_scalp

        def spy_persist(*args, **kwargs):
            lock_held_during_persist.append(eng.lock.locked())
            return orig_persist(*args, **kwargs)

        b.persist_closed_scalp = spy_persist
        try:
            eng.on_tick(25025.0, "nse", (t0 + dt.timedelta(seconds=12)).timestamp())
        finally:
            b.persist_closed_scalp = orig_persist

        self.assertIsNone(eng.paper.pos)
        self.assertEqual(lock_held_during_persist, [False])
        df = b.ScalpPaper.trades(strict=True)
        self.assertEqual(len(df), 1)
        self.assertEqual(df.iloc[0]["reason"], "target")

    def test_broker_nfo_option_sl_limit_place_and_monotone_ratchet(self):
        # 1) PaperBroker is a safe no-op
        pb = b.PaperBroker()
        self.assertIsNone(pb.place_option_sl_limit("NIFTY03DEC2625000CE", "45678", 65, 150.0))

        # 2) AngelOneBroker places NFO STOPLOSS_LIMIT, ratchets upward monotonically, and cancels with STOPLOSS variety
        placed_calls = []
        modified_calls = []
        cancelled_calls = []
        angel = object.__new__(b.AngelOneBroker)
        angel._last_call = 0.0
        angel.api = types.SimpleNamespace(
            placeOrder=lambda p: (placed_calls.append(p) or "ANG-SL-1"),
            modifyOrder=lambda p: (modified_calls.append(p) or "ANG-SL-1"),
            cancelOrder=lambda oid, var: (cancelled_calls.append((oid, var)) or "ANG-SL-1"),
        )

        res_ang = angel.place_option_sl_limit(
            "NIFTY03DEC2625000CE", "45678", qty=65, entry_premium=150.0, max_loss_rs=2000.0, tag="scalp-sl-1"
        )
        self.assertEqual(res_ang["order_id"], "ANG-SL-1")
        self.assertEqual(placed_calls[0]["variety"], "STOPLOSS")
        self.assertEqual(placed_calls[0]["exchange"], "NFO")
        self.assertEqual(placed_calls[0]["ordertype"], "STOPLOSS_LIMIT")
        self.assertEqual(placed_calls[0]["transactiontype"], "SELL")
        self.assertLess(float(placed_calls[0]["price"]), float(placed_calls[0]["triggerprice"]))

        # Sub-threshold peak (+Rs 900 < +Rs 2,150) does NOT modify existing trigger
        no_mod = angel.modify_option_sl_limit(
            "ANG-SL-1", "NIFTY03DEC2625000CE", "45678", qty=65, entry_premium=150.0,
            peak_net_rs=900.0, current_trigger=res_ang["trigger_price"],
        )
        self.assertIsNone(no_mod)
        self.assertEqual(len(modified_calls), 0)

        # Peak +Rs 2,900 (>= +Rs 2,150) ratchets trigger above entry premium!
        ratcheted = angel.modify_option_sl_limit(
            "ANG-SL-1", "NIFTY03DEC2625000CE", "45678", qty=65, entry_premium=150.0,
            peak_net_rs=2900.0, current_trigger=res_ang["trigger_price"],
        )
        self.assertIsNotNone(ratcheted)
        self.assertTrue(ratcheted["trailed"])
        self.assertGreater(ratcheted["trigger_price"], 150.0)
        self.assertEqual(len(modified_calls), 1)
        self.assertEqual(modified_calls[0]["orderid"], "ANG-SL-1")
        self.assertTrue(angel.cancel_option_sl_limit("ANG-SL-1"))
        self.assertEqual(cancelled_calls, [("ANG-SL-1", "STOPLOSS")])

        # 3) ZerodhaBroker places NFO order_type="SL", ratchets monotonically, and cancels cleanly
        kite_placed = []
        kite_modified = []
        kite_cancelled = []
        z = object.__new__(b.ZerodhaBroker)
        z._last_call = 0.0
        z.k = types.SimpleNamespace(
            place_order=lambda **kw: (kite_placed.append(kw) or "KITE-SL-9"),
            modify_order=lambda **kw: (kite_modified.append(kw) or "KITE-SL-9"),
            cancel_order=lambda var, oid: (kite_cancelled.append((var, oid)) or "KITE-SL-9"),
        )
        res_z = z.place_option_sl_limit("NIFTY26DEC25000CE", qty=65, entry_premium=150.0, tag="sltag12345")
        self.assertEqual(res_z["order_id"], "KITE-SL-9")
        self.assertEqual(kite_placed[0]["exchange"], "NFO")
        self.assertEqual(kite_placed[0]["order_type"], "SL")
        self.assertEqual(kite_placed[0]["tag"], "sltag123")
        z_mod = z.modify_option_sl_limit(
            "KITE-SL-9", "NIFTY26DEC25000CE", qty=65, entry_premium=150.0,
            peak_net_rs=3000.0, current_trigger=res_z["trigger_price"],
        )
        self.assertIsNotNone(z_mod)
        self.assertEqual(len(kite_modified), 1)
        self.assertGreater(kite_modified[0]["trigger_price"], 150.0)
        self.assertTrue(z.cancel_option_sl_limit("KITE-SL-9"))
        self.assertEqual(kite_cancelled, [("regular", "KITE-SL-9")])

    def test_context_filter_shadow_auto_enforce_modes_and_live_scalp_adapter(self):
        # 1) Default mode is non-blocking 'shadow' even when ANTHROPIC_API_KEY is set
        self.assertEqual(
            resolve_context_filter_mode({"trades": 5, "net_lift_rs": 400.0, "auto_demote": False}, env={"ANTHROPIC_API_KEY": "sk-test"}),
            (False, "shadow"),
        )
        # 'auto' waits for min_shadow_trades, then promotes once net_lift_rs > 0
        self.assertEqual(
            resolve_context_filter_mode({"trades": 12, "net_lift_rs": 800.0, "auto_demote": False}, env={"NIFTYBOT_CONTEXT_MODE": "auto"}),
            (False, "shadow_collecting_lift"),
        )
        self.assertEqual(
            resolve_context_filter_mode({"trades": 35, "net_lift_rs": 1250.0, "auto_demote": False}, env={"NIFTYBOT_CONTEXT_MODE": "auto"}),
            (True, "enforce_auto_promoted"),
        )
        # 'enforce' honors auto_demote safety valve if approved trades underperform
        self.assertEqual(
            resolve_context_filter_mode({"trades": 55, "net_lift_rs": -900.0, "auto_demote": True}, env={"NIFTYBOT_CONTEXT_MODE": "enforce"}),
            (False, "shadow_auto_demoted"),
        )

        # 2) LiveScalpProtectionAdapter wires open -> place_option_sl_limit, tick -> ratchet, close -> cancel
        events = []

        class MockLiveBroker:
            live = True

            def place_option_sl_limit(self, **kw):
                events.append(("place", kw))
                return {"order_id": "SL-101", "trigger_price": 71.15, "limit_price": 69.0}

            def modify_option_sl_limit(self, **kw):
                events.append(("modify", kw))
                return {"order_id": "SL-101", "trigger_price": 165.0, "limit_price": 160.05}

            def cancel_option_sl_limit(self, oid):
                events.append(("cancel_sl", oid))
                return True

        adapter = b.LiveScalpProtectionAdapter(
            MockLiveBroker(),
            contract_resolver=lambda pos: {"tradingsymbol": "NIFTY03DEC2625000CE", "token": "45678", "lot_size": 65},
            pilot_max_lots=1,
            auth_check_fn=lambda: None,
        )
        P = b.ScalpPaper(trail=True, realistic=False, live_adapter=adapter)
        t0 = dt.datetime(2026, 11, 26, 10, 0, tzinfo=IST)
        R = {
            "signal": "BUY CALL", "best": "CALL", "price": 25000.0, "cost_pts": 1.0,
            "regime": "UP", "ev_best": 2.0, "delta": 0.5,
            "setup": {"hold": 15, "target_pts": 200.0, "stop_pts": 15.0},
        }
        pos = P.open(R, t0, premium=100.0)
        self.assertEqual(pos["lots"], 1)  # capped to 1-lot pilot!
        self.assertEqual(pos["sl_order_id"], "SL-101")
        self.assertEqual(events[0][0], "place")

        # Rally past +Rs 2,150 (+70 pts Nifty * 0.5 * 65 = +Rs 2,210 net) -> ratchets SL-L!
        P.on_tick(25070.0, t0 + dt.timedelta(seconds=30))
        self.assertEqual(events[1][0], "modify")
        self.assertEqual(pos["sl_trigger"], 165.0)

        # Manual close cancels resting SL-L via cancel_option_sl_limit so no orphan NFO order remains
        P.close_now(25072.0, t0 + dt.timedelta(seconds=45), "manual flatten")
        self.assertEqual(events[2], ("cancel_sl", "SL-101"))

        # 3) ScalpEngine.on_tick() respects 5s retry backoff on SL-L failure AND ratchets outside eng.lock
        eng_events = []
        fail_first = {"v": True}
        fake_mono = {"t": 100.0}

        class FlakyLiveBroker:
            live = True

            def place_option_sl_limit(self, **kw):
                if fail_first["v"]:
                    fail_first["v"] = False
                    raise TimeoutError("transient broker timeout")
                eng_events.append(("place_recovered", eng.lock.locked()))
                return {"order_id": "SL-202", "trigger_price": 71.15, "limit_price": 69.0}

            def modify_option_sl_limit(self, **kw):
                eng_events.append(("ratchet_off_lock", eng.lock.locked(), kw["peak_net_rs"]))
                return {"order_id": "SL-202", "trigger_price": 106.15, "limit_price": 102.95}

            def cancel_option_sl_limit(self, oid):
                eng_events.append(("cancel_off_lock", oid, eng.lock.locked()))
                return True

        eng = b.ScalpEngine(b.DataFeed(), enforce_prod=False, clock_fn=lambda: t0)
        eng.paper = b.ScalpPaper(
            trail=True,
            realistic=False,
            live_adapter=b.LiveScalpProtectionAdapter(
                FlakyLiveBroker(),
                contract_resolver=lambda pos: {"tradingsymbol": "NIFTY03DEC2625000CE", "token": "45678", "lot_size": 65},
                auth_check_fn=lambda: None,
                retry_cooldown_s=5.0,
                min_ratchet_pts=0.50,
                clock_fn=lambda: fake_mono["t"],
            ),
        )
        pos_e = eng.paper.open(R, t0, premium=100.0)
        self.assertTrue(pos_e["sl_unprotected"])
        self.assertNotIn("sl_order_id", pos_e)

        # Tick at +2s (< 5s cooldown) does NOT hammer broker yet
        fake_mono["t"] = 102.0
        eng.on_tick(25005.0, "nse", (t0 + dt.timedelta(seconds=2)).timestamp())
        self.assertTrue(pos_e["sl_unprotected"])
        self.assertEqual(len(eng_events), 0)

        # Tick at +5.5s (>= 5s cooldown) recovers unprotected SL-L outside eng.lock!
        fake_mono["t"] = 105.5
        eng.on_tick(25010.0, "nse", (t0 + dt.timedelta(seconds=6)).timestamp())
        self.assertFalse(pos_e["sl_unprotected"])
        self.assertEqual(pos_e["sl_order_id"], "SL-202")
        self.assertEqual(eng_events[0], ("place_recovered", False))

        # Rally past +Rs 2,150 -> ratchets SL-L outside eng.lock!
        eng.on_tick(25072.0, "nse", (t0 + dt.timedelta(seconds=15)).timestamp())
        self.assertEqual(eng_events[1][0], "ratchet_off_lock")
        self.assertFalse(eng_events[1][1])
        self.assertEqual(pos_e["sl_trigger"], 106.15)

        # Sub-0.50pt micro-tick (+0.2 Nifty pts -> +0.10 opt pts) is suppressed by min_ratchet_pts hysteresis!
        eng.on_tick(25072.2, "nse", (t0 + dt.timedelta(seconds=16)).timestamp())
        self.assertEqual(len(eng_events), 2)

        # Manual action("close") cancels SL-L outside eng.lock!
        code_cl, _ = eng.action({"action": "close"}, now=t0 + dt.timedelta(seconds=20))
        self.assertEqual(code_cl, 200)
        self.assertEqual(eng_events[2], ("cancel_off_lock", "SL-202", False))
