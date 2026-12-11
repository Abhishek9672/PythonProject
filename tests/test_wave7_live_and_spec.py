"""Focused verification suite for Wave 7 review fixes (Points 1–9):
1. Strategy source hash (`scalp.py`, `scalp_v4.py`, `scalp_pipeline.py`) included in `s1_spec_hash()` (`spec_id`).
2. Symmetric `5m` CALL + PUT rules (`S1_DEFAULT_TF = '5m'`, `S1_EV_GRID` starting at `0.0`).
3. Honest on-screen disabled-side notice (`'CALL disabled – no proven edge'`) & anecdotal `<50`-trade EV curve flag.
4. Live scalper wiring + **SELL-first -> confirm fill -> cancel SL-L** exit ordering (zero naked short races).
5. Broker `SL-L` ratcheting directly from `pos['stop']` via `spot_stop_to_option_premium`.
6. Skipped `SL-L` 3% collar market-exit sweep (`sl_skipped_market_exit`).
7. 9-check Mac live readiness (`wifi_backup_ready`, `heartbeat_alert_ready`, `auto_updates_off`) + 60s scalper heartbeat alert.
"""
from __future__ import annotations

import datetime as dt
import types
from typing import Any, Dict, List
from unittest.mock import patch

from tests.helpers import IST, SMALL, Base, one_min
from tests.helpers import b as _raw_b

b: Any = _raw_b


class TestWave7LiveSafetyAndSpecHash(Base):
    def test_spec_source_hash_honest_side_status_and_anecdotal_ev_curve(self) -> None:
        from niftybot.scalp import s1_strategy_source_hash
        from niftybot.scalp_pipeline import build_backend_decision_summary, evaluate_six_stage_pipeline

        # 1) Point 1: Strategy source hash is part of spec_id; code/rule edits trigger SpecFrozenError when frozen
        src_h = s1_strategy_source_hash()
        self.assertEqual(len(src_h), 16)
        spec_orig = b.s1_spec_hash("5m")
        fz_p = self.tmp / "freeze_src.json"
        b.freeze_scalp_spec({"tf": "5m", "version": b.S1_VERSION, "ok": True}, path=fz_p)
        b.enforce_spec_freeze_guard(path=fz_p)  # matches -> ok
        with patch("niftybot.scalp.s1_strategy_source_hash", return_value="deadbeefcafe1234"):
            spec_edited = b.s1_spec_hash("5m")
            self.assertNotEqual(spec_orig, spec_edited)
            with self.assertRaises(b.SpecFrozenError):
                b.enforce_spec_freeze_guard(path=fz_p)

        # 2) Point 3 & 4: Honest "CALL disabled – no proven edge" + anecdotal EV curve (<50 trades)
        r_dis = {
            "tf": "5m",
            "bar": "10:20",
            "price": 25100.0,
            "vwap": 25080.0,
            "regime": "UP",
            "signal": "WAIT",
            "best": "CALL",
            "ev_best": 0.8,
            "ev_live": 0.8,
            "thr": 1e9,
            "ev_margin": 1.2,
            "tradable_sides": {"CALL": False, "PUT": True},
            "sides": {
                "CALL": {"tradable": False, "ev": 0.8, "p_win": 0.56},
                "PUT": {"tradable": True, "ev": -0.4, "p_win": 0.42},
            },
            "why": ["CALL disabled – no proven edge"],
        }
        eng_dis = b.ScalpEngine(types.SimpleNamespace(intraday=lambda *a, **k: None), enforce_prod=False)
        eng_dis.M = {"ok": True, "tf": "5m", "tradable_sides": {"CALL": False, "PUT": True}}
        eng_dis.live_R = r_dis
        eng_dis.last_px = 25100.0
        t_dis = dt.datetime(2026, 11, 26, 10, 20, 0, tzinfo=IST)
        tg_dis = eng_dis.build_ticket_gates(t_dis, feed_g={"ok": True, "reasons": []})
        self.assertFalse(tg_dis["can_arm_call"])
        self.assertIn("CALL disabled – no proven edge", tg_dis["call_reason"])
        pipe_dis = evaluate_six_stage_pipeline(
            r_dis, {"bias": "NEUTRAL", "score": 0.0}, {"ok": True}, {"ok": True}, {"ok": True}, tg_dis, None
        )
        self.assertEqual(pipe_dis["stages"][1]["summary"], "CALL disabled – no proven edge")
        dec_dis = build_backend_decision_summary(True, True, False, False, r_dis, None, {"ok": True}, {"ok": True})
        self.assertIn("CALL disabled – no proven edge", dec_dis["reason"])

        d_5 = b.s1_resample_ohlcv(one_min(65, seed=31, mom=0.35), 5)
        M8 = b.s1_train(d_5, cost=2.0, rules={**SMALL, "tf_min": 5, "first_min": 5, "last_min": 345})
        self.assertTrue(M8["ok"])
        M8_dis = {
            **M8,
            "tradable_sides": {"CALL": False, "PUT": True},
            "report": {
                **M8["report"],
                "ev_threshold_curve": [
                    {"thr": 0.0, "trades": 20, "calls": 0, "puts": 20, "win_pct": 55.0, "avg_pts": 4.9, "profit_factor": 2.01, "anecdotal": True},
                    {"thr": 0.5, "trades": 15, "calls": 0, "puts": 15, "win_pct": 60.0, "avg_pts": 5.04, "profit_factor": 1.97, "anecdotal": True},
                ],
            },
        }
        txt_dis = b.s1_text(M8_dis, None)
        self.assertIn("CALL disabled – no proven edge", txt_dis)
        self.assertIn("[anecdotal <50 tr]", txt_dis)

    def test_live_buy_atr_sl_ratchet_cancel_first_exit_and_skipped_sl_market_sweep(self) -> None:
        from niftybot.brokers import spot_stop_to_option_premium

        class _FullLiveBroker:
            live = True

            def __init__(self) -> None:
                self.events: List[str] = []
                self.sl_status = "trigger pending"
                self.sl_trigger = 0.0
                self.sl_limit = 0.0
                self.fail_entry = False
                self.fail_exit = False
                self.fail_cancel = False

            def place_option_entry(self, **kw: Any) -> Dict[str, Any]:
                otype = "LIMIT" if kw.get("limit_price") else "MARKET"
                self.events.append(f"BUY:{otype}:{kw['qty']}:{kw.get('product', 'INTRADAY')}")
                if self.fail_entry:
                    raise b.OrderVerificationError("entry rejected")
                return {"order_id": "BUY-1", "qty": kw["qty"], "product": kw.get("product", "INTRADAY")}

            def place_option_sl_limit(self, **kw: Any) -> Dict[str, Any]:
                spec = b.build_option_sl_limit_order(
                    kw["entry_premium"],
                    kw["qty"],
                    max_loss_rs=kw.get("max_loss_rs", 2000.0),
                    stop_premium=kw.get("stop_premium"),
                    current_option_ltp=kw.get("current_option_ltp"),
                )
                self.sl_trigger = spec["trigger_price"]
                self.sl_limit = spec["limit_price"]
                self.events.append(f"PLACE_SL:{self.sl_trigger:.2f}")
                return {**spec, "order_id": "SL-1"}

            def modify_option_sl_limit(self, **kw: Any) -> Dict[str, Any]:
                spec = b.build_option_sl_limit_order(
                    kw["entry_premium"],
                    kw["qty"],
                    max_loss_rs=2000.0,
                    peak_net_rs=kw.get("peak_net_rs", 0.0),
                    stop_premium=kw.get("stop_premium"),
                    current_option_ltp=kw.get("current_option_ltp"),
                )
                self.sl_trigger = spec["trigger_price"]
                self.sl_limit = spec["limit_price"]
                self.events.append(f"MOD_SL:{self.sl_trigger:.2f}")
                return {"order_id": kw["order_id"], "trigger_price": self.sl_trigger, "limit_price": self.sl_limit}

            def cancel_option_sl_limit(self, order_id: str) -> Dict[str, Any]:
                self.events.append(f"CANCEL_SL:{order_id}")
                if self.fail_cancel:
                    raise RuntimeError("already closed")
                self.sl_status = "cancelled"
                return {"order_id": order_id, "cancelled": True}

            def place_option_exit(self, **kw: Any) -> Dict[str, Any]:
                otype = "LIMIT" if kw.get("limit_price") else "MARKET"
                self.events.append(f"SELL:{otype}:{kw['qty']}:{kw.get('product', 'INTRADAY')}")
                if self.fail_exit:
                    return {"order_id": "SELL-FAIL", "qty": kw["qty"]}
                return {"order_id": "SELL-1", "qty": kw["qty"], "product": kw.get("product", "INTRADAY")}

            def nfo_order_status(self, order_id: str) -> Dict[str, Any]:
                if order_id == "BUY-1":
                    return {"order_id": order_id, "status": "complete", "filled_qty": 65, "avg_price": 120.0}
                if order_id == "SELL-1":
                    return {"order_id": order_id, "status": "complete", "filled_qty": 65, "avg_price": 134.0}
                if order_id == "SELL-FAIL":
                    return {"order_id": order_id, "status": "rejected", "filled_qty": 0, "avg_price": 0.0}
                return {
                    "order_id": order_id,
                    "status": self.sl_status,
                    "filled_qty": 65 if self.sl_status == "complete" else 0,
                    "avg_price": self.sl_trigger if self.sl_status == "complete" else 0.0,
                }

        fb = _FullLiveBroker()
        fake_clock = {"t": 100.0}
        live_adp = b.LiveScalpProtectionAdapter(
            broker=fb,
            contract_resolver=lambda _p: {"tradingsymbol": "NIFTY26NOV25000CE", "token": "77001", "lot_size": 65},
            auth_check_fn=lambda: None,
            clock_fn=lambda: fake_clock["t"],
        )
        eng_live = b.ScalpEngine(types.SimpleNamespace(intraday=lambda *a, **k: None), enforce_prod=False, live_adapter=live_adp)
        R_sig = {
            "bar": "10:05", "price": 25000.0, "atr_pts": 15.0, "delta": 0.50, "gamma": 0.002,
            "theta_day": -16.0, "signal": "BUY CALL", "best": "CALL", "ev_best": 2.4, "thr": 0.0,
            "cost_pts": 1.5, "regime": "UP", "setup": {"target_pts": 45.0, "stop_pts": 15.0, "hold": 6},
        }
        t0 = dt.datetime(2026, 11, 26, 10, 5, 0, tzinfo=IST)

        # a) Angel entry failure: the SAME trade continues in the paper book (1:1 with what live attempted),
        #    but never places an orphan SL-L, never retries the BUY and never sends a SELL at exit
        fb.fail_entry = True
        kept = eng_live.paper.open(R_sig, t0, premium=120.0, kind="signal", side="CALL")
        self.assertIsNotNone(kept)
        self.assertIs(eng_live.paper.pos, kept)
        self.assertTrue(kept["live_closed"])
        self.assertIn("paper only", kept["live_skipped_reason"])
        fb.fail_entry = False
        eng_live.paper.on_tick(25004.0, t0 + dt.timedelta(seconds=20))       # live upkeep must ignore it
        paper_row = eng_live.paper.close_now(25006.0, t0 + dt.timedelta(seconds=40))
        self.assertIsNotNone(paper_row)
        self.assertFalse(paper_row.get("live_exit_pending"))
        self.assertIsNone(eng_live.paper.pos)
        self.assertEqual([e for e in fb.events if not e.startswith("BUY:")], [])   # no SL, no SELL
        self.assertEqual(len([e for e in fb.events if e.startswith("BUY:")]), 1)    # BUY attempted once only
        eng_live.paper.last_exit_time = None
        fb.events.clear()

        # b) Normal open -> BUY confirmed -> SL-L placed -> +25p Nifty move (~₹715 < old ₹2,150 arm) ratchets broker SL above entry
        pos_open = eng_live.paper.open(R_sig, t0, premium=120.0, kind="signal", side="CALL")
        self.assertIsNotNone(pos_open)
        self.assertTrue(fb.events[0].startswith("BUY:"))
        self.assertTrue(fb.events[1].startswith("PLACE_SL:"))
        init_trig = fb.sl_trigger

        eng_live.paper.on_tick(25025.0, t0 + dt.timedelta(seconds=30))
        assert eng_live.paper.pos is not None
        self.assertGreater(eng_live.paper.pos["stop"], 25000.0)
        self.assertGreater(spot_stop_to_option_premium(eng_live.paper.pos), 120.0)
        self.assertGreater(fb.sl_trigger, 120.0)
        self.assertGreater(fb.sl_trigger, init_trig)

        # c) Exit order is CANCEL SL-L -> confirm -> SELL. A rejected SELL re-arms the broker stop and keeps the position.
        fb.fail_exit = True
        fb.events.clear()
        closed_fail = eng_live.paper.close_now(25028.0, t0 + dt.timedelta(seconds=45))
        self.assertIsNotNone(closed_fail)
        self.assertTrue(closed_fail["live_exit_pending"])
        self.assertIsNotNone(eng_live.paper.pos)
        self.assertEqual(fb.events[0], "CANCEL_SL:SL-1")
        self.assertTrue(fb.events[1].startswith("SELL:"))
        self.assertTrue(fb.events[2].startswith("PLACE_SL:"), fb.events)   # stop re-armed after the failed SELL
        fb.fail_exit = False
        fb.sl_status = "trigger pending"                                    # the re-armed stop is resting again

        # d1) If the stop cancel cannot be confirmed, NO SELL is sent (the resting stop still protects the long)
        fb.fail_cancel = True
        fb.events.clear()
        closed_unconf = eng_live.paper.close_now(25028.0, t0 + dt.timedelta(seconds=48))
        self.assertTrue(closed_unconf["live_exit_pending"])
        self.assertIsNotNone(eng_live.paper.pos)
        self.assertEqual([e for e in fb.events if e.startswith("SELL:")], [])
        fb.fail_cancel = False

        # d2) Normal exit: cancel SL-L first, then exactly one SELL
        fb.events.clear()
        closed_ok = eng_live.paper.close_now(25028.0, t0 + dt.timedelta(seconds=50))
        self.assertIsNotNone(closed_ok)
        self.assertIsNone(eng_live.paper.pos)
        sell_ev = [e for e in fb.events if e.startswith("SELL:")]
        self.assertEqual(len(sell_ev), 1)
        self.assertLess(fb.events.index("CANCEL_SL:SL-1"), fb.events.index(sell_ev[0]))

        # e) Race guard: if broker SL-L ALREADY filled before exit, on_close does NOT send any SELL (prevents naked short)
        fb.events.clear()
        fb.sl_status = "trigger pending"
        eng_live.paper.open(R_sig, t0 + dt.timedelta(minutes=2), premium=120.0, kind="signal", side="CALL")
        fb.events.clear()
        fb.sl_status = "complete"
        closed_sl = eng_live.paper.close_now(24984.0, t0 + dt.timedelta(minutes=3))
        self.assertIsNotNone(closed_sl)
        self.assertEqual([e for e in fb.events if e.startswith("SELL:")], [])

        # f) Point 8: Skipped SL-L 3% collar -> after 3s grace, cancels SL-L and sweeps with MARKET SELL
        fb.events.clear()
        fb.sl_status = "trigger pending"
        eng_live.paper.open(R_sig, t0 + dt.timedelta(minutes=5), premium=120.0, kind="signal", side="CALL")
        fb.events.clear()
        fb.sl_status = "open"
        t_breach = t0 + dt.timedelta(minutes=5, seconds=10)
        fake_clock["t"] = 200.0
        self.assertIsNone(eng_live.paper.on_tick(24986.0, t_breach))
        fake_clock["t"] = 204.0
        closed_gap = eng_live.paper.on_tick(24986.0, t_breach + dt.timedelta(seconds=4))
        self.assertIsNotNone(closed_gap)
        self.assertEqual(closed_gap["reason"], "sl_skipped_market_exit")
        self.assertIn("CANCEL_SL:SL-1", fb.events)
        self.assertIn("SELL:MARKET:65:INTRADAY", fb.events)

    def test_mac_nine_check_readiness_and_scalper_60s_heartbeat_alert(self) -> None:
        from niftybot.mac_guard import check_mac_live_readiness

        mac_9_fail = check_mac_live_readiness(
            data_dir=self.tmp,
            now=dt.datetime(2026, 11, 26, 10, 0, 5, tzinfo=IST),
            charger_fn=lambda: (True, "AC Power"),
            caffeinate_fn=lambda: (True, "ok"),
            internet_fn=lambda: (True, "ok"),
            clock_fn=lambda: (True, "0.1s"),
            broker_fn=lambda: (True, "ok"),
            disk_free_fn=lambda _p: 25 * 1024 ** 3,
            wifi_backup_fn=lambda: (False, "only 1 SSID saved"),
            heartbeat_alert_fn=lambda: (False, "no alert channel"),
            auto_updates_fn=lambda: (False, "AutomaticDownload=1 on NSE trading day"),
        )
        self.assertFalse(mac_9_fail["ok"])
        self.assertIn("wifi_backup_ready", mac_9_fail["failed"])
        self.assertIn("heartbeat_alert_ready", mac_9_fail["failed"])
        self.assertIn("auto_updates_off", mac_9_fail["failed"])

        mac_9_ok = check_mac_live_readiness(
            data_dir=self.tmp,
            now=dt.datetime(2026, 11, 26, 10, 0, 5, tzinfo=IST),
            charger_fn=lambda: (True, "AC Power"),
            caffeinate_fn=lambda: (True, "ok"),
            internet_fn=lambda: (True, "ok"),
            clock_fn=lambda: (True, "0.1s"),
            broker_fn=lambda: (True, "ok"),
            disk_free_fn=lambda _p: 25 * 1024 ** 3,
            wifi_backup_fn=lambda: (True, "HomeWiFi + iPhoneHotspot"),
            heartbeat_alert_fn=lambda: (True, "Telegram configured · heartbeat 5s old"),
            auto_updates_fn=lambda: (True, "AutomaticCheckEnabled=0"),
        )
        self.assertTrue(mac_9_ok["ok"])
        self.assertEqual(len(mac_9_ok["checks"]), 9)

        eng_hb = b.ScalpEngine(types.SimpleNamespace(intraday=lambda *a, **k: None), enforce_prod=False)
        b.reset_bot_watchdog_state()
        sc_alerts: List[str] = []
        t_sc = dt.datetime(2026, 11, 26, 11, 15, 0, tzinfo=IST)
        import niftybot.dashboard as _dash_mod

        eng_hb.heartbeat_t = (t_sc - dt.timedelta(seconds=75)).timestamp()
        with patch.object(_dash_mod, "_ACTIVE_SCALP", eng_hb, create=True):
            res_sc = b.handle_bot_watchdog_tick(
                {"pid": 5555, "mode": "PAPER", "status": "running", "ts": t_sc.timestamp() - 5.0},
                t_sc,
                alert_fn=lambda m, _lv="INFO": sc_alerts.append(m),
            )
        self.assertEqual(res_sc["action"], "alerted_scalp_stale_60s")
        self.assertEqual(len(sc_alerts), 1)

    def test_audit_18pt_priority_fixes(self) -> None:
        from niftybot.context_filter import manage_scalp_tick, settle_live_scalp_close
        from niftybot.portfolio_risk import s1_reconcile
        from niftybot.scalp_v4 import s1_practice_check

        # 1) Point 1: Mirrored + side-per-regime training qualifies BOTH CALL and PUT on a 2-sided 5m market
        d_1m = one_min(130, seed=42, mom=0.48)
        d_5m = b.s1_resample_ohlcv(d_1m, 5)
        M_sym = b.s1_train(
            d_5m,
            cost=0.8,
            rules={**SMALL, "tf_min": 5, "first_min": 5, "last_min": 345, "min_trades_side": 3},
        )
        self.assertTrue(M_sym["ok"])
        self.assertTrue(M_sym["tradable_sides"]["CALL"])
        self.assertTrue(M_sym["tradable_sides"]["PUT"])
        self.assertGreater(max(M_sym["models"]["long"]["ky"]), 4.0)
        self.assertGreater(max(M_sym["models"]["short"]["ky"]), 4.0)
        R_live = b.s1_reading(M_sym, d_5m.iloc[-400:])
        self.assertEqual(R_live["tradable_sides"], {"CALL": True, "PUT": True})

        # 2) Point 5: Stop-out cooldown (12:49:47 -> 12:50:01 blocked), exit-based gap_min, and fresh-bar check
        t_stop = dt.datetime(2026, 11, 26, 12, 49, 47, tzinfo=IST)
        t_re = dt.datetime(2026, 11, 26, 12, 50, 1, tzinfo=IST)
        r_put = {
            "bar": "12:45",
            "price": 24900.0,
            "atr_pts": 16.0,
            "best": "PUT",
            "regime": "DOWN",
            "cost_pts": 1.5,
            "delta": 0.5,
            "signal": "BUY PUT",
            "ev_best": 1.4,
            "setup": {"hold": 15, "target_pts": 32.0, "stop_pts": 16.0, "target_opt": 14.0},
            "sides": {
                "CALL": {"ev": -1.2, "p_win": 0.38},
                "PUT": {"ev": 1.4, "p_win": 0.61},
            },
        }
        pr_imm = s1_practice_check(
            r_put,
            view30="PUT",
            last_entry=t_stop - dt.timedelta(minutes=12),
            now=t_re,
            last_exit=t_stop,
            last_exit_reason="stop",
            last_exit_side="PUT",
            last_exit_bar="12:45",
        )
        self.assertFalse(pr_imm["ok"])
        # Even after cooldown minutes, same closed bar ("12:45") is blocked until fresh bar ("12:55")
        pr_same_bar = s1_practice_check(
            r_put,
            view30="PUT",
            now=t_stop + dt.timedelta(minutes=9),
            last_exit=t_stop,
            last_exit_reason="stop",
            last_exit_side="PUT",
            last_exit_bar="12:45",
        )
        self.assertFalse(pr_same_bar["ok"])
        pr_fresh = s1_practice_check(
            {**r_put, "bar": "13:00"},
            view30="PUT",
            now=t_stop + dt.timedelta(minutes=10),
            last_exit=t_stop,
            last_exit_reason="stop",
            last_exit_side="PUT",
            last_exit_bar="12:45",
        )
        self.assertTrue(pr_fresh["ok"])

        eng_cd = b.ScalpEngine(types.SimpleNamespace(intraday=lambda *a, **k: None), enforce_prod=False)
        t_open_p = t_stop - dt.timedelta(minutes=4)
        self.assertIsNotNone(eng_cd.paper.open({**r_put, "tf_min": 5}, t_open_p, premium=110.0, kind="signal", side="PUT"))
        closed_st = eng_cd.paper.on_tick(24920.0, t_stop)  # hits PUT stop (24916)
        self.assertIsNotNone(closed_st)
        self.assertEqual(closed_st["reason"], "stop")
        blk_14s = eng_cd.paper.entry_guard(t_re, side="PUT", bar="12:50", tf_min=5)
        self.assertIsNotNone(blk_14s)
        self.assertIn("post-stop cooldown", str(blk_14s))
        blk_same_b = eng_cd.paper.entry_guard(t_stop + dt.timedelta(minutes=6), side="PUT", bar="12:45", tf_min=5)
        self.assertIsNotNone(blk_same_b)
        self.assertIn("fresh closed bar", str(blk_same_b))
        self.assertIsNone(eng_cd.paper.entry_guard(t_stop + dt.timedelta(minutes=6), side="PUT", bar="12:55", tf_min=5))

        # 3) Points 8, 10, 11, 12: 5m dead-money scaling, time extension without prior 1xATR trail,
        #    EWMA/persistence reversal tightening -> exit, and live option bid trail arming
        t0 = dt.datetime(2026, 11, 26, 10, 0, 0, tzinfo=IST)
        pos_5m: Dict[str, Any] = {
            "side": "CALL",
            "sg": 1,
            "tf_min": 5,
            "entry": 25000.0,
            "stop": 24980.0,
            "init_stop": 24980.0,
            "target": 25060.0,
            "atr_pts": 20.0,
            "cost": 1.5,
            "delta": 0.5,
            "lots": 1,
            "premium": 120.0,
            "entry_time": t0.strftime("%Y-%m-%d %H:%M:%S"),
            "exit_by": (t0 + dt.timedelta(minutes=15)).strftime("%Y-%m-%d %H:%M:%S"),
            "hard_exit_by": (t0 + dt.timedelta(minutes=25)).strftime("%Y-%m-%d %H:%M:%S"),
            "entry_vwap": 24995.0,
            "entry_on_vwap_side": True,
            "live_cont_ev": 0.8,
        }
        # #11: At 240s (4m < 600s 2-bar dead-money threshold on 5m), flat trade is NOT scratched early
        r_240, _, _ = manage_scalp_tick(
            pos_5m, 25000.2, t0 + dt.timedelta(seconds=240), realistic=True
        )
        self.assertIsNone(r_240)
        # #8: At 15m (`exit_by`), trade is +12p (< 1xATR=20p, so `trailed` is still False!) with positive net P&L & cont_ev >= 0:
        #     must lock breakeven+costs and extend time instead of force-closing on "time"
        fl_good_5m = {"obi": 0.14, "windows": {"5m": {"buy_share": 0.62}}}
        r_ext, _, _ = manage_scalp_tick(
            pos_5m, 25012.0, t0 + dt.timedelta(minutes=15, seconds=1),
            flow_pub=fl_good_5m, vwap=25002.0, realistic=False,
        )
        self.assertIsNone(r_ext)
        self.assertTrue(pos_5m.get("time_extended"))
        self.assertGreater(pos_5m["stop"], 25000.0)

        # #10 & #11: In good profit (+26p), single noisy adverse 5m flow/OBI tick tightens stop first without exiting;
        #            only after >= 15s persistence on 5m does it exit `"exit_reversal"`
        fl_adv_5m = {"obi": -0.55, "windows": {"5m": {"buy_share": 0.22}}}
        r_rev1, _, _ = manage_scalp_tick(
            pos_5m, 25026.0, t0 + dt.timedelta(minutes=16),
            flow_pub=fl_adv_5m, vwap=25005.0, realistic=False,
        )
        self.assertIsNone(r_rev1)
        self.assertTrue(pos_5m.get("rev_tightened"))
        r_rev2, _, _ = manage_scalp_tick(
            pos_5m, 25025.0, t0 + dt.timedelta(minutes=16, seconds=16),
            flow_pub=fl_adv_5m, vwap=25005.0, realistic=False,
        )
        self.assertEqual(r_rev2, "exit_reversal")

        # #12: Live option bid surge (+14 opt pts => eff_mfe_spot=28p >= 20p ATR) arms trail even when spot only +10p
        pos_bid: Dict[str, Any] = {
            "side": "CALL", "sg": 1, "tf_min": 5, "entry": 25000.0, "stop": 24980.0, "init_stop": 24980.0,
            "target": 25060.0, "atr_pts": 20.0, "cost": 1.5, "delta": 0.5, "lots": 1, "premium": 120.0,
            "entry_time": t0.strftime("%Y-%m-%d %H:%M:%S"),
            "exit_by": (t0 + dt.timedelta(minutes=15)).strftime("%Y-%m-%d %H:%M:%S"),
            "hard_exit_by": (t0 + dt.timedelta(minutes=25)).strftime("%Y-%m-%d %H:%M:%S"),
        }
        chain_bid = {"cached": False, "ts": t0.timestamp() + 60.0, "ce_bid": 134.0, "ce_ask": 134.5}
        manage_scalp_tick(
            pos_bid, 25010.0, t0 + dt.timedelta(minutes=2),
            chain_pub=chain_bid, realistic=False,
        )
        self.assertTrue(pos_bid.get("trailed"))
        self.assertGreater(pos_bid.get("peak_opt_pts", 0.0), 10.0)

        # 4) Point 9: `peak_rs` & `capture_pct` persisted via status(), SQLite close, live fill settlement, and s1_reconcile
        b.DB_FILE.unlink(missing_ok=True)
        eng_cap = b.ScalpEngine(types.SimpleNamespace(intraday=lambda *a, **k: None), enforce_prod=False)
        r_cap = {
            "bar": "10:15", "tf_min": 5, "price": 25000.0, "atr_pts": 15.0, "delta": 0.5, "cost_pts": 1.5,
            "signal": "BUY CALL", "best": "CALL", "ev_best": 2.0, "regime": "UP",
            "setup": {"hold": 15, "target_pts": 45.0, "stop_pts": 15.0},
        }
        t_prac = dt.datetime(2026, 11, 27, 10, 0, 0, tzinfo=IST)
        eng_cap.paper.open(r_cap, t_prac, premium=115.0, kind="practice", side="CALL")
        eng_cap.paper.on_tick(25032.0, t_prac + dt.timedelta(minutes=2))
        st_live = eng_cap.paper.status(25032.0, now=t_prac + dt.timedelta(minutes=2))
        self.assertIsNotNone(st_live)
        self.assertGreater(float(st_live["peak_net_rs"]), 0.0)
        cl_cap = eng_cap.paper.close_now(25020.0, t_prac + dt.timedelta(minutes=3), reason="manual_exit")
        self.assertIsNotNone(cl_cap)
        self.assertGreater(float(cl_cap["peak_rs"]), float(cl_cap["rs"]))
        self.assertGreater(float(cl_cap["capture_pct"]), 0.0)
        df_tr = b.ScalpPaper.trades()
        last_db = df_tr.iloc[-1]
        self.assertGreater(float(last_db["peak_rs"]), 0.0)
        self.assertGreater(float(last_db["capture_pct"]), 0.0)
        rec = s1_reconcile(t_prac.date())
        self.assertGreaterEqual(rec["profit_capture"]["measured_trades"], 1)
        self.assertEqual(rec["profit_capture"]["scope"], "shadow_practice")

        # Live broker fill settlement updates `peak_opt_pts`, `peak_rs`, and `capture_pct`
        class _DummyCloseAdapter:
            def on_close(self, _p: Dict[str, Any], reason: str = "exit") -> Dict[str, Any]:
                return {"ok": True, "avg_price": 128.0, "reason": reason}

        row_lv = {"reason": "trail_stop", "option_pts": 5.0, "rs": 325.0, "rs_lot": 325.0}
        cpos_lv = {"kind": "signal", "live_opened": True, "lots": 1, "premium": 120.0, "peak_opt_pts": 11.0, "peak_net_rs": 715.0}
        self.assertIsNone(settle_live_scalp_close(_DummyCloseAdapter(), row_lv, cpos_lv, 65))
        self.assertGreaterEqual(float(row_lv["peak_rs"]), 715.0)
        self.assertGreater(float(row_lv["capture_pct"]), 0.0)

        # 5) Point 18 & Point 2: Open-position `step()` failure fires alert; `s1_benchmark_timeframes` writes to isolated tmp path
        step_alerts: List[str] = []

        def _boom(*_a: Any, **_k: Any) -> Any:
            raise RuntimeError("intraday feed blew up")

        eng_err = b.ScalpEngine(
            types.SimpleNamespace(intraday=lambda *a, **k: None),
            enforce_prod=False,
            alert_fn=lambda msg, lv="INFO": step_alerts.append(f"{lv}:{msg}"),
        )
        eng_err.M = M_sym
        eng_err.frames = _boom  # type: ignore[method-assign]
        eng_err.paper.open(r_cap, t0 + dt.timedelta(minutes=20), premium=115.0, kind="signal", side="CALL")
        eng_err.step(now=t0 + dt.timedelta(minutes=21))
        self.assertTrue(any("WARNING:" in a and "open CALL" in a for a in step_alerts))

        bm_res = b.s1_benchmark_timeframes(one_min(45, seed=9, mom=0.35), timeframes=(5,), cost=2.0, rules=SMALL)
        self.assertEqual(bm_res["rows"][0]["tf"], "5m")
        self.assertTrue(b.S1_TF_BENCHMARK_FILE.exists())

    def test_angel_three_way_execution_mode_and_practice_never_live(self) -> None:
        from niftybot.angel_mode import get_angel_execution_status, switch_execution_mode

        class _MockAngelLiveBroker:
            live = True

            def __init__(self) -> None:
                self.events: List[str] = []
                self.sl_status = "trigger pending"
                self.net = 0

            def available_funds(self) -> float:
                # mirrored practice sends as many of the UI lots as Angel cash can pay for (capped at the pilot size)
                return 500_000.0

            def nfo_intraday_positions(self) -> List[Dict[str, Any]]:
                return [{"tradingsymbol": "NIFTY03DEC2625000CE", "qty": self.net}] if self.net else []

            def open_nfo_sl_orders(self) -> List[Dict[str, Any]]:
                return []

            def place_option_entry(self, **kw: Any) -> Dict[str, Any]:
                otype = "LIMIT" if kw.get("limit_price") else "MARKET"
                self.events.append(f"BUY:{otype}:{kw['qty']}:{kw.get('product', 'INTRADAY')}")
                self._last_qty = int(kw["qty"])
                self.net += int(kw["qty"])
                return {"order_id": "BUY-1", "qty": kw["qty"], "product": kw.get("product", "INTRADAY")}

            def place_option_sl_limit(self, **kw: Any) -> Dict[str, Any]:
                self.sl_status = "trigger pending"
                spec = b.build_option_sl_limit_order(
                    kw["entry_premium"], kw["qty"], max_loss_rs=kw.get("max_loss_rs", 2000.0),
                    stop_premium=kw.get("stop_premium"), current_option_ltp=kw.get("current_option_ltp"),
                )
                self.events.append(f"PLACE_SL:{kw['qty']}:{spec['trigger_price']:.2f}")
                return {**spec, "order_id": "SL-1"}

            def modify_option_sl_limit(self, **kw: Any) -> Dict[str, Any]:
                return {"order_id": kw["order_id"], "trigger_price": 115.0, "limit_price": 111.55}

            def cancel_option_sl_limit(self, order_id: str) -> Dict[str, Any]:
                self.events.append(f"CANCEL_SL:{order_id}")
                self.sl_status = "cancelled"
                return {"order_id": order_id, "cancelled": True}

            def place_option_exit(self, **kw: Any) -> Dict[str, Any]:
                otype = "LIMIT" if kw.get("limit_price") else "MARKET"
                self.events.append(f"SELL:{otype}:{kw['qty']}:{kw.get('product', 'INTRADAY')}")
                self.net -= int(kw["qty"])
                return {"order_id": "SELL-1", "qty": kw["qty"], "product": kw.get("product", "INTRADAY")}

            def nfo_order_status(self, order_id: str) -> Dict[str, Any]:
                qty = getattr(self, "_last_qty", 130)
                if order_id == "BUY-1":
                    return {"order_id": order_id, "status": "complete", "filled_qty": qty, "avg_price": 120.0}
                if order_id == "SELL-1":
                    return {"order_id": order_id, "status": "complete", "filled_qty": qty, "avg_price": 134.0}
                return {"order_id": order_id, "status": self.sl_status, "filled_qty": 0, "avg_price": 0.0}

        fb = _MockAngelLiveBroker()
        eng_sw = b.ScalpEngine(types.SimpleNamespace(intraday=lambda *a, **k: None), enforce_prod=False)
        t0 = dt.datetime(2026, 11, 26, 10, 15, 0, tzinfo=IST)
        R_prac = {
            "bar": "10:15", "price": 25000.0, "atr_pts": 15.0, "best": "CALL", "regime": "UP",
            "cost_pts": 1.2, "delta": 0.5, "signal": "BUY CALL", "ev_best": 1.8, "tf_min": 5,
            "setup": {"hold": 15, "target_pts": 30.0, "stop_pts": 15.0, "target_opt": 14.0},
            "sides": {"CALL": {"ev": 1.8, "p_win": 0.62}, "PUT": {"ev": -1.5, "p_win": 0.35}},
        }

        # 1) Switch to Shadow: practice OFF, shadow_only True -> zero orders
        code_sh, res_sh = switch_execution_mode("shadow", eng_sw, b.S1_PRACTICE)
        self.assertEqual(code_sh, 200)
        self.assertEqual(res_sh["execution"]["mode"], "shadow")
        self.assertFalse(b.S1_PRACTICE["on"])
        self.assertFalse(eng_sw.try_practice(R_prac, t0)["ok"])
        self.assertIsNone(eng_sw.paper.open(R_prac, t0, premium=120.0, kind="signal", side="CALL"))

        # 2) Switch to Paper: practice ON, simulated only
        code_pp, res_pp = switch_execution_mode("paper", eng_sw, b.S1_PRACTICE)
        self.assertEqual(code_pp, 200)
        self.assertEqual(res_pp["execution"]["mode"], "paper")
        self.assertTrue(b.S1_PRACTICE["on"])
        self.assertIsNone(eng_sw.paper.live_adapter)
        self.assertIsNone(eng_sw.practice.live_adapter)

        # 3) Switch to Angel Live without confirm_live -> 428 guard; with confirm_live=True -> 200 live armed
        code_428, _ = switch_execution_mode("angel_live", eng_sw, b.S1_PRACTICE, confirm_live=False)
        self.assertEqual(code_428, 428)

        def _mk_adapter() -> Any:
            return b.LiveScalpProtectionAdapter(
                broker=fb,
                contract_resolver=lambda _p: {"tradingsymbol": "NIFTY03DEC2625000CE", "token": "77001", "lot_size": 65},
                auth_check_fn=lambda: None,
                pilot_max_lots=2,
            )

        # No frozen spec / forward record in this sandbox -> the evidence gate refuses real money
        code_ev, res_ev = switch_execution_mode(
            "angel_live", eng_sw, b.S1_PRACTICE, live_lots=2, confirm_live=True, adapter_factory=_mk_adapter,
        )
        self.assertEqual(code_ev, 409)
        self.assertIn("not proven an edge", res_ev["error"])
        self.assertIsNone(eng_sw.paper.live_adapter)

        code_lv, res_lv = switch_execution_mode(
            "angel_live", eng_sw, b.S1_PRACTICE, live_lots=2,
            mirror_practice=True, confirm_live=True, adapter_factory=_mk_adapter,
            evidence_fn=lambda _e: (True, {"ok": True, "why": "test: forward edge proven"}),
        )
        self.assertEqual(code_lv, 200)
        self.assertEqual(res_lv["execution"]["mode"], "angel_live")
        self.assertEqual(res_lv["execution"]["live_lots"], 2)
        self.assertTrue(res_lv["execution"]["mirror_practice"])
        self.assertIsNotNone(eng_sw.paper.live_adapter)
        self.assertIsNotNone(eng_sw.practice.live_adapter)
        self.assertEqual(get_angel_execution_status(eng_sw)["mode"], "angel_live")

        # Practice auto-trade mirrors real Angel One BUY + STOPLOSS_LIMIT capped at pilot_max_lots=2 (130 qty)
        fb.events.clear()
        b.S1_PRACTICE["paper_lots"] = 5
        opened_pr = eng_sw.practice.open(R_prac, t0, premium=120.0, kind="practice", side="CALL")
        self.assertIsNotNone(opened_pr)
        # The practice paper trade keeps the UI paper lots (5); only the mirrored Angel leg is capped at the 2-lot pilot
        self.assertEqual(opened_pr["lots"], 5)
        self.assertTrue(opened_pr.get("live_opened"))
        self.assertTrue(any(e.startswith("BUY:") and ":130:INTRADAY" in e for e in fb.events))
        self.assertTrue(any(e.startswith("PLACE_SL:130:") for e in fb.events))

        # Guard: block switching back to Paper while an Angel One live practice position is still open
        code_blk_pr, _ = switch_execution_mode("paper", eng_sw, b.S1_PRACTICE)
        self.assertEqual(code_blk_pr, 409)
        eng_sw.practice.close_now(25025.0, t0 + dt.timedelta(minutes=1))
        fb.events.clear()

        # A real signal trade also goes to Angel One, capped at the 2-lot pilot (130 qty)
        opened_sig = eng_sw.paper.open(R_prac, t0 + dt.timedelta(minutes=2), premium=120.0, kind="signal", side="CALL")
        self.assertIsNotNone(opened_sig)
        self.assertEqual(opened_sig["lots"], 2)
        self.assertTrue(opened_sig.get("live_opened"))
        self.assertTrue(any(e.startswith("BUY:") and ":130:INTRADAY" in e for e in fb.events))
        self.assertTrue(any(e.startswith("PLACE_SL:130:") for e in fb.events))

        # Guard: block switching back to Paper while an Angel One live position is still open
        code_blk, _ = switch_execution_mode("paper", eng_sw, b.S1_PRACTICE)
        self.assertEqual(code_blk, 409)

        # Flatten live trade -> cancel SL -> SELL -> switch back to Paper cleanly
        closed_pr = eng_sw.paper.close_now(25025.0, t0 + dt.timedelta(minutes=3))
        self.assertIsNotNone(closed_pr)
        self.assertTrue(any(e.startswith("SELL:") for e in fb.events))
        self.assertLess(fb.events.index("CANCEL_SL:SL-1"), [i for i, e in enumerate(fb.events) if e.startswith("SELL:")][0])
        code_back, res_back = switch_execution_mode("paper", eng_sw, b.S1_PRACTICE)
        self.assertEqual(code_back, 200)
        self.assertEqual(res_back["execution"]["mode"], "paper")
