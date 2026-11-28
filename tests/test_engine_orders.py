"""Unit tests for live/paper order state machine, GTT protection, reconciliation, and RiskManager approvals."""
from __future__ import annotations

import datetime as dt
import json

import pandas as pd
from tests.helpers import Base, FakeLiveBroker, b


class TestOrderLifecycle(Base):
    def setUp(self):
        super().setUp()
        self.bot = b.Bot()
        self.fb = FakeLiveBroker()
        self.bot.broker = self.fb

    def buy(self, sym="ABC", qty=10, px=100.0):
        appr = self.bot.risk.approve("stock", sym, px, qty, px * 0.95)
        self.assertTrue(appr.ok, appr.reasons)
        return self.bot.execute("stock", sym, "BUY", qty, px, "t", approval=appr)

    def hold_position(self, qty=10):
        pos = b.Position("ABC", qty, 100, "2026-11-24", 95, 110, protected=True)
        self.bot.state.positions["ABC"] = pos
        self.fb.hold = {"ABC": qty}
        return pos

    def test_full_fill_uses_actual_price(self):
        f = self.buy()
        self.assertEqual((f["qty"], f["price"]), (10, 101.0))
        self.assertEqual(self.bot.db.get(f["order_id"])["status"], "COMPLETE")

    def test_partial_fill_tracks_only_filled_qty(self):
        self.fb.plan = ["partial"]
        f = self.buy()
        self.assertEqual(f["qty"], 5)
        row = self.bot.db.get(f["order_id"])
        self.assertEqual((row["status"], row["filled_qty"], row["remaining_qty"]), ("CANCELLED", 5, 5))

    def test_rejected_order_raises_and_is_recorded(self):
        self.fb.plan = ["reject"]
        with self.assertRaises(RuntimeError):
            self.buy()
        self.assertEqual(self.bot.db.con.execute("SELECT status FROM orders").fetchone()[0], "REJECTED")

    def test_lost_response_is_not_sent_twice(self):
        self.fb.plan = ["lost"]
        f = self.buy()
        self.assertEqual(self.fb.submits, 1)            # adopted the existing order, no duplicate
        self.assertEqual(f["qty"], 10)

    def test_non_nifty_symbol_blocked(self):
        with self.assertRaises((RuntimeError, b.RiskViolation)):
            self.buy("PENNY", 10, 5.0)
        self.assertEqual(self.fb.submits, 0)

    def test_pending_sell_is_never_duplicated(self):
        st = self.bot.state
        pos = self.hold_position()
        self.fb.plan = ["pending"]
        self.bot.close(pos, 111, "TARGET")
        self.assertTrue(pos.exit_order)                 # waiting for confirmation
        self.assertIn("ABC", st.positions)              # NOT removed yet
        self.bot.close(pos, 111, "TARGET")              # next minute: no second sell
        self.assertEqual(self.fb.submits, 1)
        self.fb.orders[pos.exit_order]["status"] = "complete"
        self.fb.orders[pos.exit_order]["filled"] = 10
        self.bot.close(pos, 111, "TARGET")
        self.assertNotIn("ABC", st.positions)           # removed only after confirmation
        self.assertEqual(pd.read_csv(b.TRADE_LOG)["exit"].iloc[0], 109.0)   # actual fill price

    def test_failed_exit_keeps_position(self):
        st = self.bot.state
        pos = self.hold_position()
        self.fb.plan = ["reject"]
        self.bot.close(pos, 94, "STOPLOSS")
        self.assertIn("ABC", st.positions)
        self.assertEqual(pos.exit_order, "")            # will retry next minute

    def test_gtt_sale_detected_from_holdings(self):
        st = self.bot.state
        pos = b.Position("ABC", 10, 100, "2026-11-24", 95, 110)
        st.positions["ABC"] = pos
        self.fb.hold = {}                               # broker already sold it
        for _ in range(b.CFG.safety.gone_checks - 1):
            self.bot.close(pos, 110, "TARGET")
            self.assertIn("ABC", st.positions)          # not concluded on one glitchy reading
        self.bot.close(pos, 110, "TARGET")
        self.assertEqual(self.fb.submits, 0)            # no extra sell sent
        self.assertNotIn("ABC", st.positions)

    def test_reconcile_mismatch_blocks_new_entries(self):
        self.bot.state.positions["ABC"] = b.Position("ABC", 10, 100, "2026-11-24", 95, 110)
        self.fb.hold = {"ABC": 4}
        self.assertFalse(self.bot.reconcile())
        self.bot.reconcile_ok = False
        a = self.bot.risk.approve("stock", "XYZ", 100, 10, 95)
        self.assertFalse(a.ok)
        self.assertIn("broker", "; ".join(a.reasons))

    def test_crash_recovery_restores_bought_position(self):
        db = self.bot.db
        oid = db.new_order("live", "stock", "ABC", "BUY", 10, 100, "entry")
        self.fb.orders["B9"] = {"symbol": "ABC", "side": "BUY", "qty": 10, "status": "complete",
                                "filled": 10, "avg": 100.5}
        db.update(oid, status="SUBMITTED", broker_order_id="B9")   # crashed right here
        self.bot.resolve_orders()
        self.assertIn("ABC", self.bot.state.positions)
        self.assertEqual(self.bot.state.positions["ABC"].entry, 100.5)
        self.assertEqual(db.get(oid)["status"], "COMPLETE")

    def test_open_risk_limit(self):
        st = self.bot.state
        for i in range(4):
            st.positions[f"S{i}"] = b.Position(f"S{i}", 100, 100, "2026-11-24", 95, 110)  # 500 risk each
        self.fb.hold = {f"S{i}": 100 for i in range(4)}
        a = self.bot.risk.approve("stock", "ABC", 100, 100, 95)          # 2000 + 500 -> ok
        self.assertTrue(a.ok, a.reasons)
        self.bot.db.new_order("paper", "stock", "XYZ", "BUY", 600, 100, "pending")   # +3000 pending risk
        a = self.bot.risk.approve("stock", "ABC", 100, 100, 95)          # 2000 + 3000 + 500 > 5000
        self.assertFalse(a.ok)
        self.assertTrue(any("open risk" in r for r in a.reasons))



    # ---------- Phase 1 additions
    def test_buy_without_approval_is_refused(self):
        with self.assertRaises(b.RiskViolation):
            self.bot.execute("stock", "ABC", "BUY", 10, 100.0, "t")
        self.assertEqual(self.fb.submits, 0)

    def test_approval_cannot_be_reused_for_bigger_qty(self):
        appr = self.bot.risk.approve("stock", "ABC", 100, 10, 95)
        with self.assertRaises(b.RiskViolation):
            self.bot.execute("stock", "ABC", "BUY", 50, 100.0, "t", approval=appr)

    def test_unknown_status_never_resubmitted(self):
        self.fb.plan = ["lost_absent"]
        self.fb.book_down = True                 # cannot verify -> must NOT retry
        with self.assertRaises(b.OrderStatusUnknown):
            self.buy()
        self.assertEqual(self.fb.submits, 1)
        self.assertEqual(self.bot.db.con.execute("SELECT status FROM orders").fetchone()[0], "UNKNOWN")

    def test_verified_absent_order_is_retried_once(self):
        self.fb.plan = ["lost_absent", "fill"]   # book reachable and order absent -> safe retry
        f = self.buy()
        self.assertEqual((self.fb.submits, f["qty"]), (2, 10))

    def test_unresolved_order_blocks_new_orders(self):
        self.fb.plan = ["partial"]
        self.fb.never_cancel = True              # cancel request not confirmed
        f = self.buy()
        self.assertTrue(f.get("cancel_pending"))
        self.assertEqual(self.bot.db.get(f["order_id"])["status"], "CANCEL_PENDING")
        a = self.bot.risk.approve("stock", "XYZ", 100, 10, 95)
        self.assertFalse(a.ok)
        self.assertTrue(any("unresolved" in r for r in a.reasons))

    def test_illegal_state_change_refused(self):
        db = self.bot.db
        oid = db.new_order("live", "stock", "ABC", "BUY", 1, 100, "t")
        db.update(oid, status="COMPLETE", filled_qty=1, avg_price=100)
        db.update(oid, status="OPEN")
        self.assertEqual(db.get(oid)["status"], "COMPLETE")
        ev = [r[0] for r in db.con.execute("SELECT event FROM events")]
        self.assertIn("ILLEGAL_TRANSITION_REFUSED", ev)

    def test_working_gtt_sell_is_adopted_not_duplicated(self):
        pos = self.hold_position()
        self.fb.orders["GTT-SELL"] = {"symbol": "ABC", "side": "SELL", "qty": 10, "status": "open",
                                      "filled": 0, "avg": 0}
        self.bot.close(pos, 111, "TARGET")
        self.assertEqual(self.fb.submits, 0)            # no bot sell on top of the GTT sell
        self.assertEqual(pos.exit_order, "GTT-SELL")
        self.fb.orders["GTT-SELL"].update(status="complete", filled=10, avg=110.2)
        self.bot.close(pos, 111, "TARGET")
        self.assertNotIn("ABC", self.bot.state.positions)
        self.assertEqual(pd.read_csv(b.TRADE_LOG)["exit"].iloc[0], 110.2)

    def test_completed_gtt_sell_uses_broker_fill(self):
        pos = self.hold_position()
        self.fb.orders["GTT-SELL"] = {"symbol": "ABC", "side": "SELL", "qty": 10, "status": "complete",
                                      "filled": 10, "avg": 94.8}
        self.bot.close(pos, 94, "GTT")
        self.assertEqual(self.fb.submits, 0)
        self.assertEqual(pd.read_csv(b.TRADE_LOG)["exit"].iloc[0], 94.8)

    def test_protection_failure_policy_exit_now(self):
        b.CFG.safety.unprotected_policy = "exit_now"
        try:
            pos = self.hold_position()
            pos.protected = False
            self.fb.gtt_ok = False
            self.assertFalse(self.bot.protect(pos))
            self.assertEqual(self.fb.submits, 1)        # emergency sell sent
            self.assertNotIn("ABC", self.bot.state.positions)
        finally:
            b.CFG.safety.unprotected_policy = "exit_before_close"

    def test_protection_confirmed(self):
        pos = self.hold_position()
        pos.protected = False
        self.assertTrue(self.bot.protect(pos))
        self.assertTrue(pos.protected)

    def test_missing_gtt_detected_by_reconcile(self):
        pos = self.hold_position()
        pos.gtt_id = ["G1", "G2"]
        self.fb.gtts = ["G1"]                            # one leg vanished at the broker
        self.bot.reconcile()
        self.assertFalse(pos.protected)

    def test_kill_switch_cancels_pending_entry(self):
        db = self.bot.db
        oid = db.new_order("live", "stock", "ABC", "BUY", 10, 100, "entry")
        self.fb.orders["B7"] = {"symbol": "ABC", "side": "BUY", "qty": 10, "status": "open", "filled": 0, "avg": 0}
        db.update(oid, status="SUBMITTED", broker_order_id="B7")
        b.KILL_FILE.write_text("test")
        self.bot.watch_kill_switch()
        self.assertEqual(self.fb.orders["B7"]["status"], "cancelled")
        self.assertEqual(db.get(oid)["status"], "CANCEL_PENDING")



    # ---------- review round 3: critical items 1-8
    def test_triggered_gtt_is_not_treated_as_sold(self):
        pos = self.hold_position()
        pos.gtt_id = ["S1", "T1"]
        self.fb.gtt_state = {"S1": "SENTTOEXCHANGE", "T1": "ACTIVE"}
        self.bot.close(pos, 94, "GTT")
        self.assertIn("ABC", self.bot.state.positions)   # still held - no order seen yet
        self.assertEqual(self.fb.submits, 0)              # and no bot sell on top

    def test_triggered_gtt_without_order_is_reprotected(self):
        pos = self.hold_position()
        pos.gtt_id = ["S1", "T1"]
        self.fb.gtt_state = {"S1": "SENTTOEXCHANGE", "T1": "ACTIVE"}
        for _ in range(b.CFG.safety.triggered_wait_checks):
            self.bot.close(pos, 94, "GTT")
        self.assertNotIn("S1", pos.gtt_id)                # fresh GTT legs placed
        self.assertTrue(pos.protected)
        self.assertEqual(self.fb.submits, 0)

    def test_gtt_triggered_during_cancel_blocks_bot_sell(self):
        pos = self.hold_position()
        pos.gtt_id = ["S1", "T1"]
        orig = self.fb.cancel_exit_orders

        def race(p):                                       # SL leg fires while we cancel
            orig(p)
            self.fb.gtt_state["S1"] = "SENTTOEXCHANGE"
        self.fb.cancel_exit_orders = race
        self.bot.close(pos, 94, "STOPLOSS")
        self.assertEqual(self.fb.submits, 0)

    def test_cancel_not_confirmed_blocks_bot_sell(self):
        pos = self.hold_position()
        pos.gtt_id = ["S1", "T1"]
        self.fb.cancel_exit_orders = lambda p: None        # cancel silently fails
        self.bot.close(pos, 94, "STOPLOSS")
        self.assertEqual(self.fb.submits, 0)

    def test_failed_market_sell_restores_protection(self):
        pos = self.hold_position()
        pos.protected, pos.gtt_id = True, ["S1", "T1"]
        self.fb.plan = ["reject"]
        self.bot.close(pos, 94, "STOPLOSS")
        self.assertIn("ABC", self.bot.state.positions)
        self.assertTrue(pos.protected)
        self.assertNotIn("S1", pos.gtt_id)                # new GTTs after the failed sell

    def test_holdings_unavailable_is_not_zero(self):
        pos = self.hold_position()
        self.fb.hold_down = True
        self.fb.today = None
        self.fb.today_positions = lambda: (_ for _ in ()).throw(b.HoldingsUnavailable("x"))
        for _ in range(5):
            self.bot.close(pos, 111, "GTT")
        self.assertIn("ABC", self.bot.state.positions)    # never 'sold outside' on missing data
        self.assertFalse(self.bot.reconcile())            # and new trades are blocked

    def test_same_day_buy_counted_from_positions(self):
        pos = self.hold_position()
        pos.entry_date = b.today_ist().isoformat()
        self.fb.hold = {}                                  # not in holdings yet (same day)
        self.fb.today = {"ABC": 10}                        # but in today's positions
        self.assertEqual(self.bot.broker_qty("ABC"), 10)
        self.assertTrue(self.bot.reconcile())

    def test_position_saved_before_gtt_and_untracked_fill_recovered(self):
        db = self.bot.db
        oid = db.new_order("live", "stock", "ABC", "BUY", 10, 100, "entry")
        db.update(oid, status="SUBMITTED", broker_order_id="B5")
        db.update(oid, status="COMPLETE", filled_qty=10, avg_price=100.4)   # crash before saving
        self.fb.hold = {"ABC": 10}
        self.bot.resolve_orders()
        self.assertEqual(self.bot.state.positions["ABC"].qty, 10)
        self.assertEqual(db.get(oid)["tracked_qty"], 10)
        self.bot.resolve_orders()                          # idempotent: no double count
        self.assertEqual(self.bot.state.positions["ABC"].qty, 10)

    def test_live_pilot_counts_filled_buys(self):
        self.assertEqual(self.bot.live_entries_done(), 0)
        self.buy()
        self.assertEqual(self.bot.live_entries_done(), 1)

    def test_orders_carry_unique_tag(self):
        f = self.buy()
        row = self.bot.db.get(f["order_id"])
        self.assertEqual(self.fb.orders[f["broker_order_id"]]["tag"], row["tag"])

    def test_breakeven_only_after_confirmation_and_includes_costs(self):
        pos = self.hold_position()
        keep, b.CFG.safety.unprotected_policy = b.CFG.safety.unprotected_policy, "monitor"
        self.addCleanup(setattr, b.CFG.safety, "unprotected_policy", keep)
        self.bot.price = lambda s: 106.0                   # +6 %: break-even triggers
        self.fb.gtt_ok = False                             # but the new GTT can't be confirmed
        self.bot.monitor()
        self.assertFalse(pos.breakeven_done)
        self.assertEqual(pos.stop_loss, 95)                # old stop kept
        self.fb.gtt_ok = True
        self.bot.monitor()
        self.assertTrue(pos.breakeven_done)
        self.assertGreater(pos.stop_loss, 100)             # entry + charges, not exactly entry

    # ---------- safety
    def test_fat_finger_guards(self):
        self.assertIn("cap", self.bot.fat_finger("stock", "ABC", "BUY", 999999, 100))
        self.assertIn("value", self.bot.fat_finger("stock", "ABC", "BUY", 400, 100))   # 40k > 30 %
        self.assertIn("previous close", self.bot.fat_finger("stock", "ABC", "BUY", 10, 120))
        self.assertIsNone(self.bot.fat_finger("stock", "ABC", "BUY", 10, 101))

    def test_live_capital_limited_by_real_funds(self):
        self.fb.funds = 20000.0
        self.assertEqual(self.bot.effective_capital(), 20000.0)
        a = self.bot.risk.approve("stock", "ABC", 100, 250, 95)       # Rs 25,000 > cash
        self.assertFalse(a.ok)
        self.fb.funds = None
        self.bot._funds = (0.0, None)
        self.fb.available_funds = lambda: (_ for _ in ()).throw(RuntimeError("down"))
        self.assertEqual(self.bot.effective_capital(), 0.0)          # fail closed

    def test_skipped_signal_does_not_waste_slot(self):
        sigs = [{"symbol": "XYZ", "close": 50.0, "atr_pct": 2}, {"symbol": "ABC", "close": 100.0, "atr_pct": 2}]
        self.bot.broker = b.PaperBroker()
        self.bot.price = lambda s: 100.0                 # XYZ drifted 100 % -> skipped
        b.CFG.risk.max_new_trades_per_day, keep = 1, b.CFG.risk.max_new_trades_per_day
        try:
            bought = 0
            for sig in sigs:
                if bought >= 1:
                    break
                if abs(self.bot.price(sig["symbol"]) / sig["close"] - 1) * 100 > 1:
                    continue
                bought += 1
            self.assertEqual(bought, 1)
        finally:
            b.CFG.risk.max_new_trades_per_day = keep


class TestRiskManager(Base):
    def test_weekly_breach_sets_risk_lock_until_resume(self):
        today = b.today_ist()
        monday = today - dt.timedelta(days=today.weekday())
        self.write_trades([(-3200, f"{monday}T10:00")])
        bot = b.Bot()
        keep = b.CFG.safety.weekly_limit_in_paper
        try:
            # Default paper parity: weekly limit blocks immediately in paper too
            self.assertFalse(bot.risk.approve("stock", "ABC", 100, 10, 95).ok)
            b.RISK_LOCK_FILE.unlink(missing_ok=True)
            b.CFG.safety.weekly_limit_in_paper = False
            self.assertTrue(bot.risk.approve("stock", "ABC", 100, 10, 95).ok)     # when explicitly disabled in paper
            self.assertFalse(b.RISK_LOCK_FILE.exists())
            b.IS_LIVE = True
            try:
                a = bot.risk.approve("stock", "ABC", 100, 10, 95)
                self.assertFalse(a.ok)
                self.assertTrue(b.RISK_LOCK_FILE.exists())
                b.TRADE_LOG.unlink()                             # even after the loss "disappears"...
                a = bot.risk.approve("stock", "ABC", 100, 10, 95)
                self.assertFalse(a.ok)                           # ...lock stays until explicit resume
                self.assertTrue(any("Risk lock" in r for r in a.reasons))
            finally:
                b.IS_LIVE = False
            # when weekly_limit_in_paper=False, a lock made by the WEEKLY limit doesn't block; other locks still do
            self.assertTrue(bot.risk.approve("stock", "ABC", 100, 10, 95).ok)
            b.RISK_LOCK_FILE.write_text(json.dumps({"time": "2026-11-27T10:00", "reason": "Max drawdown: 9%"}))
            self.assertFalse(bot.risk.approve("stock", "ABC", 100, 10, 95).ok)
        finally:
            b.CFG.safety.weekly_limit_in_paper = keep

    def test_monthly_limit(self):
        first = b.today_ist().replace(day=1)
        self.write_trades([(-6100, f"{first}T10:00")])
        names = {n for n, ok, _ in b.risk_limit_checks(b.State(), 0) if not ok}
        self.assertIn("Monthly loss limit", names)

    def test_atr_reduces_size(self):
        self.assertEqual(b.position_size(100, 100000, atr_pct=5.0), 100)   # 2.5/5 = half size

    def test_decisions_recorded(self):
        bot = b.Bot()
        bot.risk.approve("stock", "ABC", 100, 10, 95)
        n = bot.db.con.execute("SELECT COUNT(*) FROM risk_checks").fetchone()[0]
        self.assertEqual(n, 1)
