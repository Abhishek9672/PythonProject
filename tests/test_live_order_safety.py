"""Regression tests for the live-order safety fixes (2026-12 review):
cancel-SL-first exits, pending-exit tracking, net-quantity caps, one-writer locking, idempotent entries,
real-spot reconciliation, practice never live, live sizing/cut-offs, fail-closed static IP, no order re-send."""
from __future__ import annotations

import datetime as dt
import json
import os
import threading
import time
import types
from typing import Any, Dict, List, Optional
from unittest import mock

from tests.helpers import IST, Base, b

TSYM = "NIFTY10DEC2625000CE"


class _DummyDB:
    def __enter__(self) -> "_DummyDB":
        return self

    def __exit__(self, *a: Any) -> None:
        pass

    def event(self, *a: Any) -> None:
        pass


class FakeNFOBroker:
    """Order-book-accurate fake: tracks every order, its status/fills, and the account's net position."""

    live = True

    def __init__(self) -> None:
        self.events: List[str] = []
        self.orders: Dict[str, Dict[str, Any]] = {}
        self.net = 0
        self.n = 0
        self.sell_mode = "fill"          # fill | working | reject | raise
        self.cancel_works = True
        self.positions_fail = False
        self.book_fail = False
        self.entry_mode = "ok"           # ok | raise_after_exchange | raise_before_exchange
        self.sell_delay_s = 0.0
        self.cash: Optional[float] = 500_000.0

    def _new(self, kind: str, qty: int, status: str, avg: float = 0.0, tag: Optional[str] = None) -> str:
        self.n += 1
        oid = f"{kind}-{self.n}"
        self.orders[oid] = {"kind": kind, "qty": qty, "status": status, "avg": avg, "tag": tag,
                            "filled": qty if status == "complete" else 0}
        return oid

    def fill(self, oid: str, avg: float = 133.0) -> None:
        o = self.orders[oid]
        o.update(status="complete", filled=o["qty"], avg=avg)
        if o["kind"] in ("SELL", "TGT"):
            self.net -= o["qty"]

    def available_funds(self) -> float:
        if self.cash is None:
            raise RuntimeError("rms down")
        return self.cash

    def place_option_entry(self, tradingsymbol: str, token: str, qty: int, limit_price: Any = None,
                           product: str = "INTRADAY", tag: Optional[str] = None) -> Dict[str, Any]:
        self.events.append(f"BUY:{qty}")
        if self.entry_mode == "raise_before_exchange":
            raise RuntimeError("connection refused")
        oid = self._new("BUY", qty, "complete", 120.0, tag)
        self.net += qty
        if self.entry_mode == "raise_after_exchange":
            raise RuntimeError("Read timed out")
        return {"order_id": oid}

    def place_option_sl_limit(self, tradingsymbol: str, token: str, qty: int, entry_premium: float,
                              max_loss_rs: float = 2000.0, peak_net_rs: float = 0.0, stop_premium: Any = None,
                              current_option_ltp: Any = None, product: str = "INTRADAY", tag: Any = None) -> Dict[str, Any]:
        spec = b.build_option_sl_limit_order(entry_premium, qty, max_loss_rs=max_loss_rs,
                                             stop_premium=stop_premium, current_option_ltp=current_option_ltp)
        oid = self._new("SL", qty, "trigger pending", tag=tag)
        self.events.append(f"PLACE_SL:{qty}")
        return {**spec, "order_id": oid}

    def modify_option_sl_limit(self, order_id: str, tradingsymbol: str, token: str, qty: int, entry_premium: float,
                               peak_net_rs: float, current_trigger: Any = None, max_loss_rs: float = 2000.0,
                               stop_premium: Any = None, current_option_ltp: Any = None,
                               product: str = "INTRADAY") -> Dict[str, Any]:
        self.events.append(f"MOD_SL:{qty}")
        self.orders[order_id]["qty"] = qty
        spec = b.build_option_sl_limit_order(entry_premium, qty, max_loss_rs=max_loss_rs,
                                             peak_net_rs=peak_net_rs, stop_premium=stop_premium)
        return {**spec, "order_id": order_id}

    def cancel_option_sl_limit(self, order_id: str) -> bool:
        self.events.append(f"CANCEL_SL:{order_id}")
        if self.cancel_works and self.orders[order_id]["status"] not in ("complete", "rejected", "cancelled"):
            self.orders[order_id]["status"] = "cancelled"
        return True

    def _cancel(self, oid: str) -> None:
        self.events.append(f"CANCEL:{oid}")
        if self.cancel_works and self.orders[oid]["status"] not in ("complete", "rejected", "cancelled"):
            self.orders[oid]["status"] = "cancelled"

    def place_option_exit(self, tradingsymbol: str, token: str, qty: int, limit_price: Any = None,
                          product: str = "INTRADAY", tag: Optional[str] = None) -> Dict[str, Any]:
        if self.sell_delay_s:
            time.sleep(self.sell_delay_s)
        self.events.append(f"SELL:{qty}")
        if self.sell_mode == "raise":
            raise RuntimeError("exchange timeout")
        if self.sell_mode == "reject":
            return {"order_id": self._new("SELL", qty, "rejected", tag=tag)}
        if self.sell_mode == "working":
            return {"order_id": self._new("SELL", qty, "open", tag=tag)}
        oid = self._new("SELL", qty, "open", tag=tag)
        self.fill(oid, 134.0)
        return {"order_id": oid}

    def nfo_order_status(self, oid: str) -> Dict[str, Any]:
        o = self.orders[oid]
        return {"order_id": oid, "status": o["status"], "filled_qty": o["filled"], "avg_price": o["avg"]}

    def nfo_intraday_positions(self) -> List[Dict[str, Any]]:
        if self.positions_fail:
            raise b.HoldingsUnavailable("positions endpoint down")
        return [{"tradingsymbol": TSYM, "token": "77", "qty": self.net, "avg_price": 120.0}] if self.net else []

    def open_nfo_sl_orders(self) -> List[Dict[str, Any]]:
        return [{"id": k, "tradingsymbol": TSYM, "qty": o["qty"], "trigger_price": 110.0, "limit_price": 106.7}
                for k, o in self.orders.items() if o["kind"] == "SL" and o["status"] == "trigger pending"]

    def find_order_by_tag(self, tag: str) -> Optional[str]:
        if self.book_fail:
            raise RuntimeError("order book down")
        for oid, o in self.orders.items():
            if o["tag"] == tag:
                return oid
        return None

    def sells(self) -> List[str]:
        return [e for e in self.events if e.startswith("SELL:")]


def _adapter(fb: FakeNFOBroker, clock: Optional[Dict[str, float]] = None, **kw: Any) -> Any:
    clk = clock if clock is not None else {"t": 1000.0}
    return b.LiveScalpProtectionAdapter(
        broker=fb,
        contract_resolver=lambda _p: {"tradingsymbol": TSYM, "token": "77", "lot_size": 65},
        auth_check_fn=lambda: None,
        db_factory=_DummyDB,
        sleep_fn=lambda _s: None,
        clock_fn=lambda: clk["t"],
        confirm_attempts=3,
        **kw,
    )


def _pos(lots: int = 1) -> Dict[str, Any]:
    return {"kind": "signal", "side": "CALL", "sg": 1, "entry": 25000.0, "stop": 24985.0, "init_stop": 24985.0,
            "lots": lots, "premium": 120.0, "delta": 0.5, "tf_min": 1}


class TestLiveExitSafety(Base):
    def test_exit_cancels_stop_first_and_never_resends_a_working_sell(self) -> None:
        fb = FakeNFOBroker()
        clk = {"t": 1000.0}
        adp = _adapter(fb, clk)
        pos = _pos()
        adp.on_open(pos)
        sl_id = pos["sl_order_id"]
        fb.events.clear()
        fb.sell_mode = "working"
        r1 = adp.on_close(pos, reason="target")
        self.assertFalse(r1["ok"])
        self.assertEqual(r1["action"], "sell_pending")
        self.assertEqual(fb.events, [f"CANCEL_SL:{sl_id}", "SELL:65"])          # stop cancelled BEFORE the SELL
        pend = pos["exit_pending_order_id"]
        for _ in range(5):                                                      # every tick re-asks: never a 2nd SELL
            clk["t"] += 2.0
            self.assertFalse(adp.on_close(pos, reason="target")["ok"])
        self.assertEqual(fb.sells(), ["SELL:65"])
        fb.fill(pend, 131.0)
        clk["t"] += 2.0
        r_done = adp.on_close(pos, reason="target")
        self.assertTrue(r_done["ok"])
        self.assertEqual(r_done["avg_price"], 131.0)
        self.assertEqual(fb.sells(), ["SELL:65"])
        self.assertEqual(fb.net, 0)

    def test_engine_keeps_position_while_sell_pending_and_does_not_double_sell(self) -> None:
        fb = FakeNFOBroker()
        clk = {"t": 1000.0}
        eng = b.ScalpEngine(types.SimpleNamespace(intraday=lambda *a, **k: None), enforce_prod=False,
                            live_adapter=_adapter(fb, clk))
        R = {"bar": "10:05", "price": 25000.0, "atr_pts": 15.0, "delta": 0.5, "signal": "BUY CALL", "best": "CALL",
             "ev_best": 2.4, "cost_pts": 1.5, "regime": "UP", "setup": {"target_pts": 45.0, "stop_pts": 15.0, "hold": 6}}
        t0 = dt.datetime(2026, 12, 7, 10, 5, tzinfo=IST)
        self.assertIsNotNone(eng.paper.open(R, t0, premium=120.0, kind="signal", side="CALL"))
        fb.sell_mode = "working"
        r = eng.paper.close_now(25010.0, t0 + dt.timedelta(minutes=1))
        self.assertTrue(r["live_exit_pending"])
        self.assertIsNotNone(eng.paper.pos)
        for k in range(4):
            clk["t"] += 2.0
            eng.paper.close_now(25010.0, t0 + dt.timedelta(minutes=1, seconds=10 * (k + 1)))
        self.assertEqual(len(fb.sells()), 1)

    def test_two_threads_closing_same_position_send_exactly_one_sell(self) -> None:
        fb = FakeNFOBroker()
        fb.sell_delay_s = 0.05
        adp = _adapter(fb)
        pos = _pos()
        adp.on_open(pos)
        out: List[Dict[str, Any]] = []
        ths = [threading.Thread(target=lambda: out.append(adp.on_close(pos, reason="stop"))) for _ in range(4)]
        ths += [threading.Thread(target=lambda: adp.sync_live_protection(pos)) for _ in range(4)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        self.assertEqual(fb.sells(), ["SELL:65"])
        self.assertTrue(all(r["ok"] for r in out))
        self.assertEqual(fb.net, 0)

    def test_sync_skips_while_another_thread_holds_the_position(self) -> None:
        fb = FakeNFOBroker()
        adp = _adapter(fb)
        pos = _pos()
        adp.on_open(pos)
        got: List[Any] = []
        with adp._lock:
            t = threading.Thread(target=lambda: got.append(adp.sync_live_protection(pos)))
            t.start()
            t.join(timeout=2)
        self.assertFalse(t.is_alive())
        self.assertEqual(got, [None])

    def test_unconfirmed_stop_cancel_means_no_sell(self) -> None:
        fb = FakeNFOBroker()
        adp = _adapter(fb)
        pos = _pos()
        adp.on_open(pos)
        fb.cancel_works = False
        r = adp.on_close(pos)
        self.assertFalse(r["ok"])
        self.assertEqual(r["action"], "sl_cancel_unconfirmed")
        self.assertEqual(fb.sells(), [])

    def test_stop_already_filled_means_no_sell(self) -> None:
        fb = FakeNFOBroker()
        adp = _adapter(fb)
        pos = _pos()
        adp.on_open(pos)
        fb.orders[pos["sl_order_id"]]["kind"] = "SELL"
        fb.fill(pos["sl_order_id"], 109.0)
        r = adp.on_close(pos)
        self.assertTrue(r["ok"])
        self.assertEqual(r["action"], "already_filled_by_sl")
        self.assertEqual(fb.sells(), [])
        self.assertEqual(fb.net, 0)

    def test_sell_is_capped_at_broker_net_quantity(self) -> None:
        fb = FakeNFOBroker()
        adp = _adapter(fb)
        pos = _pos(lots=2)
        adp.on_open(pos)
        fb.net = 65                      # half was closed outside the bot (or by the broker)
        adp.on_close(pos)
        self.assertEqual(fb.sells(), ["SELL:65"])
        self.assertEqual(fb.net, 0)

        fb2 = FakeNFOBroker()
        adp2 = _adapter(fb2)
        pos2 = _pos()
        adp2.on_open(pos2)
        fb2.net = 0                      # broker auto square-off already flattened it
        r = adp2.on_close(pos2)
        self.assertTrue(r["ok"])
        self.assertEqual(r["action"], "flat_at_broker")
        self.assertEqual(fb2.sells(), [])

    def test_unreadable_positions_means_no_sell_and_stop_rearmed(self) -> None:
        fb = FakeNFOBroker()
        adp = _adapter(fb)
        pos = _pos()
        adp.on_open(pos)
        fb.positions_fail = True
        fb.events.clear()
        r = adp.on_close(pos)
        self.assertFalse(r["ok"])
        self.assertEqual(r["action"], "positions_unavailable")
        self.assertEqual(fb.sells(), [])
        self.assertIn("PLACE_SL:65", fb.events)
        self.assertIsNotNone(pos.get("sl_order_id"))

    def test_rejected_sells_rearm_stop_and_stop_after_max_failures(self) -> None:
        fb = FakeNFOBroker()
        clk = {"t": 1000.0}
        adp = _adapter(fb, clk, max_exit_failures=2)
        pos = _pos()
        adp.on_open(pos)
        fb.sell_mode = "reject"
        r1 = adp.on_close(pos)
        self.assertEqual(r1["action"], "sell_rejected_sl_rearmed")
        self.assertIsNotNone(pos.get("sl_order_id"))
        adp.on_close(pos)
        r3 = adp.on_close(pos)
        self.assertEqual(r3["action"], "exit_blocked")
        self.assertEqual(len(fb.sells()), 2)
        self.assertIsNotNone(pos.get("sl_order_id"))        # broker stop still protects the long

    def test_sell_call_error_checks_order_book_by_tag(self) -> None:
        fb = FakeNFOBroker()
        adp = _adapter(fb)
        pos = _pos()
        adp.on_open(pos)
        fb.sell_mode = "raise"
        fb.book_fail = True
        r = adp.on_close(pos)
        self.assertEqual(r["action"], "sell_pending")           # outcome unknown -> never blindly resend
        self.assertTrue(pos.get("exit_pending_tag"))
        fb.book_fail = False
        fb.sell_mode = "fill"
        r2 = adp.on_close(pos)                                   # tag verified absent -> one fresh SELL
        self.assertTrue(r2["ok"])
        self.assertEqual(fb.sells(), ["SELL:65", "SELL:65"])
        self.assertEqual(fb.net, 0)

    def test_partial_exit_shrinks_stop_before_selling(self) -> None:
        fb = FakeNFOBroker()
        adp = _adapter(fb)
        pos = _pos(lots=2)
        adp.on_open(pos)
        fb.events.clear()
        res = adp.on_partial_close(pos, 1)
        self.assertTrue(res["ok"])
        self.assertEqual(fb.events, ["MOD_SL:65", "SELL:65"])
        self.assertEqual(pos["live_qty"], 65)
        self.assertEqual(fb.net, 65)

    def test_gap_skipped_stop_exits_through_safe_path(self) -> None:
        fb = FakeNFOBroker()
        clk = {"t": 1000.0}
        adp = _adapter(fb, clk)
        pos = _pos()
        adp.on_open(pos)
        fb.orders[pos["sl_order_id"]]["status"] = "open"      # triggered, limit skipped
        pos["live_opt_bid"] = 80.0
        res = adp.sync_live_protection(pos)
        self.assertEqual(res["action"], "sl_skipped_market_exit")
        self.assertTrue(pos["sl_skipped_market_filled"])
        self.assertEqual(fb.sells(), ["SELL:65"])
        self.assertEqual(fb.net, 0)


class TestLiveEntrySafety(Base):
    def test_entry_error_after_reaching_exchange_is_adopted_and_protected(self) -> None:
        fb = FakeNFOBroker()
        fb.entry_mode = "raise_after_exchange"
        adp = _adapter(fb)
        pos = _pos()
        adp.on_open(pos)
        self.assertTrue(pos.get("live_opened"))
        self.assertFalse(pos.get("live_entry_rejected"))
        self.assertIn("PLACE_SL:65", fb.events)

    def test_entry_error_not_on_exchange_is_rejected(self) -> None:
        fb = FakeNFOBroker()
        fb.entry_mode = "raise_before_exchange"
        adp = _adapter(fb)
        pos = _pos()
        adp.on_open(pos)
        self.assertTrue(pos.get("live_entry_rejected"))
        self.assertNotIn("PLACE_SL:65", fb.events)

    def test_entry_unknown_is_watched_then_adopted(self) -> None:
        fb = FakeNFOBroker()
        fb.entry_mode = "raise_after_exchange"
        fb.book_fail = True
        clk = {"t": 1000.0}
        adp = _adapter(fb, clk)
        pos = _pos()
        adp.on_open(pos)
        self.assertTrue(pos.get("live_entry_unknown"))
        self.assertFalse(pos.get("live_entry_rejected"))       # NOT dropped: it may exist at the broker
        fb.book_fail = False
        clk["t"] += 5.0
        adp.sync_live_protection(pos)
        self.assertTrue(pos.get("live_opened"))
        self.assertIsNotNone(pos.get("sl_order_id"))

    def test_session_error_on_order_call_is_not_resent(self) -> None:
        calls = {"place": 0, "ltp": 0, "login": 0}

        class _Smart:
            def placeOrder(self, _p: Any) -> str:
                calls["place"] += 1
                raise Exception("Invalid Token")

            def ltpData(self, *_a: Any) -> Dict[str, Any]:
                calls["ltp"] += 1
                if calls["ltp"] == 1:
                    raise Exception("Invalid Token")
                return {"status": True, "data": {"ltp": 1.0}}

        brk = b.AngelOneBroker.__new__(b.AngelOneBroker)
        brk.api = _Smart()
        brk.login = lambda: calls.__setitem__("login", calls["login"] + 1)
        with self.assertRaises(RuntimeError):
            brk._api(brk.api.placeOrder, {})
        self.assertEqual(calls["place"], 1)                    # never re-sent
        self.assertEqual(brk._api(brk.api.ltpData, "NSE", "X", "1")["data"]["ltp"], 1.0)   # reads retry once
        self.assertEqual(calls["login"], 2)

    def test_static_ip_check_fails_closed(self) -> None:
        from niftybot.worker_service import verify_live_worker_authorization, write_live_confirm_token

        with mock.patch.dict(os.environ, {"ANGEL_STATIC_IP": ""}):
            with self.assertRaises(RuntimeError):
                b.AngelOneBroker.check_static_ip(allow_raise=True)
        with mock.patch.dict(os.environ, {"ANGEL_STATIC_IP": "1.2.3.4"}), \
                mock.patch("requests.get", side_effect=OSError("offline")):
            with self.assertRaises(RuntimeError):
                b.AngelOneBroker.check_static_ip(allow_raise=True)
        with mock.patch.dict(os.environ, {"ANGEL_STATIC_IP": "any"}):
            b.AngelOneBroker.check_static_ip(allow_raise=True)
            write_live_confirm_token(data_dir=self.tmp, today=dt.date(2026, 12, 7))
            verify_live_worker_authorization(
                live=True, auto=False, env={"ANGEL_STATIC_IP": "any"}, data_dir=self.tmp,
                today=dt.date(2026, 12, 7), platform_name="linux",
            )

    def test_stop_conversion_refuses_missing_premium(self) -> None:
        with self.assertRaises(ValueError):
            b.spot_stop_to_option_premium({"entry": 25000.0, "stop": 24980.0, "side": "CALL"})


class TestLiveReconcileAndSizing(Base):
    def test_reconcile_uses_real_spot_not_a_made_up_level(self) -> None:
        fb = FakeNFOBroker()
        fb.net = 65
        adp = _adapter(fb)
        paper = types.SimpleNamespace(pos=None)
        now = dt.datetime(2026, 12, 7, 11, 0, tzinfo=IST)
        res = adp.reconcile_on_startup(paper, now=now, lot_size=65, spot_fn=lambda: 26150.0)
        self.assertTrue(res["ok"])
        self.assertEqual(paper.pos["entry"], 26150.0)
        self.assertEqual(paper.pos["stop"], 26125.0)
        self.assertEqual(paper.pos["exit_by"][11:16], "15:10")

    def test_reconcile_without_spot_anchors_on_first_tick(self) -> None:
        fb = FakeNFOBroker()
        fb.net = 65
        adp = _adapter(fb)
        paper = types.SimpleNamespace(pos=None)
        res = adp.reconcile_on_startup(paper, now=dt.datetime(2026, 12, 7, 11, 0, tzinfo=IST), lot_size=65)
        self.assertTrue(res["spot_anchor_pending"])
        b.anchor_reconciled_spot(paper.pos, 26200.0)
        self.assertEqual(paper.pos["entry"], 26200.0)
        self.assertEqual(paper.pos["stop"], 26175.0)
        self.assertNotIn("spot_anchor_pending", paper.pos)

    def test_reconcile_refuses_short_or_multiple_positions(self) -> None:
        fb = FakeNFOBroker()
        fb.net = -65
        with self.assertRaises(RuntimeError):
            _adapter(fb).reconcile_on_startup(types.SimpleNamespace(pos=None), lot_size=65)
        fb2 = FakeNFOBroker()
        fb2.nfo_intraday_positions = lambda: [{"tradingsymbol": TSYM, "qty": 65, "avg_price": 100.0},  # type: ignore
                                              {"tradingsymbol": "NIFTY10DEC2625000PE", "qty": 65, "avg_price": 90.0}]
        with self.assertRaises(RuntimeError):
            _adapter(fb2).reconcile_on_startup(types.SimpleNamespace(pos=None), lot_size=65)

    def test_practice_default_off_and_explicit_mirror_enforces_one_position_mutex(self) -> None:
        fb = FakeNFOBroker()
        adp = _adapter(fb, pilot_max_lots=1)
        self.assertFalse(adp.mirror_practice)                        # default OFF until explicitly opted in
        adp.mirror_practice = True
        self.assertTrue(adp.mirror_practice)
        eng = b.ScalpEngine(types.SimpleNamespace(intraday=lambda *a, **k: None), enforce_prod=False, live_adapter=adp)
        eng.practice.live_adapter = adp
        t0 = dt.datetime(2026, 12, 7, 10, 5, tzinfo=IST)
        p_prac = eng.practice.open(dict(self._R), t0, premium=210.0, kind="practice", side="CALL")
        self.assertIsNotNone(p_prac)
        self.assertTrue(p_prac.get("live_opened"))
        self.assertEqual(p_prac["lots"], 1)
        # While practice holds the 1 live position, paper signal is blocked by the 1-position mutex (no 2nd BUY)
        self.assertIsNone(eng.paper.open(dict(self._R), t0 + dt.timedelta(seconds=10), premium=210.0, kind="signal", side="CALL"))
        self.assertEqual(fb.events.count("BUY:65"), 1)
        eng.practice.close_now(25020.0, t0 + dt.timedelta(minutes=2))
        self.assertFalse(adp.has_active_live_position())

    def test_one_lot_pilot_sizing_on_40k_cash_and_profit_learner(self) -> None:
        import pandas as pd
        from niftybot.context_filter import manage_scalp_tick
        from niftybot.live_scalp import evaluate_live_playbook_learning

        # Thu/Fri ₹210 premium & 25p stop size cleanly to 1 lot on ₹40,526 Angel cash; 0 cash still fails closed
        z_ok = b.s1_size(25.0, 1.5, 210.0, delta=0.5, capital=40_526.0, tf_min=5)
        self.assertEqual(z_ok["lots"], 1)
        z_zero = b.s1_size(15.0, 1.5, 120.0, delta=0.5, capital=0.0, tf_min=5)
        self.assertEqual(z_zero["lots"], 0)

        # Mirrored practice, 3L selected, ₹40,526 cash: Angel gets ₹160 option -> 3L (₹31,200), ₹210 option -> steps down to 2L (₹27,300)
        fb3 = FakeNFOBroker()
        fb3.cash = 40_526.0
        adp3 = _adapter(fb3, pilot_max_lots=3)
        adp3.mirror_practice = True
        eng3 = b.ScalpEngine(types.SimpleNamespace(intraday=lambda *a, **k: None), enforce_prod=False, live_adapter=adp3)
        eng3.practice.live_adapter = adp3
        R3 = {**self._R, "setup": {"target_pts": 45.0, "stop_pts": 20.0, "hold": 30}, "tf_min": 5}
        p3 = eng3.practice.open(dict(R3), dt.datetime(2026, 12, 7, 11, 5, tzinfo=IST), premium=160.0, kind="practice", side="CALL")
        self.assertIsNotNone(p3)
        self.assertEqual(p3["live_lots"], 3)                    # Angel: UI-selected lots
        self.assertEqual(p3["lots"], b._live_paper_lots() or p3["lots"])  # paper keeps its own size
        eng3.practice.close_now(25020.0, dt.datetime(2026, 12, 7, 11, 10, tzinfo=IST))
        p2 = eng3.practice.open(dict(R3), dt.datetime(2026, 12, 7, 11, 15, tzinfo=IST), premium=210.0, kind="practice", side="CALL")
        self.assertIsNotNone(p2)
        self.assertEqual(p2["live_lots"], 2)
        eng3.practice.close_now(25020.0, dt.datetime(2026, 12, 7, 11, 20, tzinfo=IST))
        adp3.pilot_max_lots = 5
        p5 = eng3.practice.open(dict(R3), dt.datetime(2026, 12, 7, 11, 25, tzinfo=IST), premium=105.0, kind="practice", side="CALL")
        self.assertIsNotNone(p5)
        self.assertEqual(p5["live_lots"], 5)

        # Rolling learner: momentum_impulse HOT executes live; guarded vwap_reclaim_brk in RANGE stays Paper-only
        hist = pd.DataFrame([
            *[{"entry_time": f"2026-12-03 11:{10 + i:02d}:00", "exit_time": f"2026-12-03 11:{15 + i:02d}:00",
               "trigger": "momentum_impulse", "lots": 1, "rs": 650.0} for i in range(5)],
            *[{"entry_time": f"2026-12-04 12:{10 + i:02d}:00", "exit_time": f"2026-12-04 12:{15 + i:02d}:00",
               "trigger": "vwap_reclaim_brk", "lots": 5, "rs": -1800.0} for i in range(6)],
        ])
        t_chk = dt.datetime(2026, 12, 7, 11, 15, tzinfo=IST)
        ok_hot = evaluate_live_playbook_learning(
            {"trigger": "momentum_impulse", "regime": "RANGE"}, "CALL", t_chk, trades_df=hist, adj_score=0.95,
        )
        self.assertTrue(ok_hot["ok"])
        blk_cold = evaluate_live_playbook_learning(
            {"trigger": "vwap_reclaim_brk", "regime": "RANGE"}, "CALL", t_chk, trades_df=hist, adj_score=0.80,
        )
        self.assertFalse(blk_cold["ok"])

        # 1-lot live profit shield: +9.8p peak (~+₹637) locks +2.5p (~+₹162) instead of round-tripping negative
        pos_1l = {"kind": "practice", "side": "CALL", "sg": 1, "entry": 25000.0, "target": 25045.0, "stop": 24975.0,
                  "init_stop": 24975.0, "target_pts": 45.0, "stop_pts": 25.0, "atr_pts": 15.0, "tf_min": 5,
                  "exit_by": "2026-12-07 11:30:00", "hard_exit_by": "2026-12-07 11:40:00", "cost": 1.5,
                  "delta": 0.5, "lots": 1, "premium": 180.0, "risk_rs": 910.0, "entry_time": "2026-12-07 11:00:00",
                  "live_opened": True, "peak_opt_pts": 9.8, "peak_net_rs": 637.0, "mfe_pts": 18.0}
        why_sh, net_sh, opt_sh = manage_scalp_tick(
            pos_1l, 25007.5, dt.datetime(2026, 12, 7, 11, 5, tzinfo=IST), trail=True, realistic=False,
        )
        self.assertEqual(why_sh, "profit_trail")
        self.assertGreater(net_sh, 0.0)
        self.assertGreater(opt_sh, 0.0)

    def _engine(self, fb: FakeNFOBroker) -> Any:
        return b.ScalpEngine(types.SimpleNamespace(intraday=lambda *a, **k: None), enforce_prod=False,
                             live_adapter=_adapter(fb, pilot_max_lots=5))

    _R = {"bar": "10:05", "price": 25000.0, "atr_pts": 15.0, "delta": 0.5, "signal": "BUY CALL", "best": "CALL",
          "ev_best": 2.4, "cost_pts": 1.5, "regime": "UP", "setup": {"target_pts": 45.0, "stop_pts": 15.0, "hold": 30}}

    def test_live_size_comes_from_broker_cash_and_fails_closed(self) -> None:
        fb = FakeNFOBroker()
        fb.cash = None                                         # funds call fails -> no live entry
        eng = self._engine(fb)
        t0 = dt.datetime(2026, 12, 7, 10, 5, tzinfo=IST)
        self.assertIsNone(eng.paper.open(dict(self._R), t0, premium=120.0, kind="signal", side="CALL"))
        self.assertEqual(fb.events, [])
        fb2 = FakeNFOBroker()
        fb2.cash = 1_000_000.0
        eng2 = self._engine(fb2)
        p = eng2.paper.open(dict(self._R), t0, premium=120.0, kind="signal", side="CALL")
        self.assertIsNotNone(p)
        z = b.s1_size(15.0, 1.5, 120.0, delta=0.5, capital=1_000_000.0)
        self.assertEqual(p["lots"], min(5, z["lots"]))

    def test_live_entry_cutoff_and_hard_exit(self) -> None:
        fb = FakeNFOBroker()
        eng = self._engine(fb)
        late = dt.datetime(2026, 12, 7, 15, 2, tzinfo=IST)
        self.assertIsNone(eng.paper.open(dict(self._R), late, premium=120.0, kind="signal", side="CALL"))
        self.assertIn("live entries closed", eng.paper.last_skip["why"])
        p = eng.paper.open(dict(self._R), dt.datetime(2026, 12, 7, 14, 55, tzinfo=IST), premium=120.0,
                           kind="signal", side="CALL")
        self.assertIsNotNone(p)
        self.assertEqual(p["exit_by"][11:16], "15:10")

    def test_practice_trade_with_live_adapter_places_no_orders(self) -> None:
        fb = FakeNFOBroker()
        eng = self._engine(fb)
        eng.practice.live_adapter = eng.paper.live_adapter          # even if wired by mistake
        eng.practice.open(dict(self._R), dt.datetime(2026, 12, 7, 10, 5, tzinfo=IST), premium=120.0,
                          kind="practice", side="CALL")
        self.assertEqual(fb.events, [])


class TestModeCredentialsAndPaperRealism(Base):
    def test_saved_live_mode_restarts_as_paper(self) -> None:
        from niftybot import angel_mode

        f = self.tmp / "execution_mode.json"
        f.write_text(json.dumps({"mode": "angel_live", "live_lots": 5, "mirror_practice": True}))
        eng = b.ScalpEngine(types.SimpleNamespace(intraday=lambda *a, **k: None), enforce_prod=False)
        prac = {"on": False, "mode": "sniper"}
        with mock.patch.object(angel_mode, "EXEC_MODE_FILE", f):
            res = angel_mode.restore_execution_mode_state(eng, prac)
        self.assertEqual(res["restored_mode"], "paper")
        self.assertIsNone(eng.paper.live_adapter)
        self.assertFalse(prac["on"])                                 # user's practice choice preserved

    def test_restart_needs_todays_evidence_choice_to_go_live(self) -> None:
        """A restart keeps live only if a person chose today to skip the evidence gate; otherwise it comes back as paper."""
        from niftybot import angel_mode

        f = self.tmp / "execution_mode.json"
        f.write_text(json.dumps({"mode": "angel_live", "live_lots": 5, "mirror_practice": True}))
        eng = b.ScalpEngine(types.SimpleNamespace(intraday=lambda *a, **k: None), enforce_prod=False)
        prac = {"on": True, "mode": "model"}
        with mock.patch.object(angel_mode, "EXEC_MODE_FILE", f), \
             mock.patch.object(angel_mode, "angel_credentials_present", return_value=(True, [])):
            res = angel_mode.restore_execution_mode_state(eng, prac, adapter_factory=lambda: _adapter(FakeNFOBroker()))
        self.assertEqual(res["restored_mode"], "paper")
        self.assertIsNone(eng.paper.live_adapter)

    def test_saved_live_mode_auto_connects_and_surfaces_error(self) -> None:
        from niftybot import angel_mode
        from niftybot import config as _cfg

        f = self.tmp / "execution_mode.json"
        # override_day: a person chose in the dashboard to trade live today without the forward-test evidence.
        f.write_text(json.dumps({"mode": "angel_live", "live_lots": 5, "mirror_practice": True,
                                 "override_day": str(_cfg.today_ist())}))
        eng = b.ScalpEngine(types.SimpleNamespace(intraday=lambda *a, **k: None), enforce_prod=False)
        prac = {"on": True, "mode": "model"}
        fb = FakeNFOBroker()
        with mock.patch.object(angel_mode, "EXEC_MODE_FILE", f), \
             mock.patch.object(angel_mode, "angel_credentials_present", return_value=(True, [])):
            # 1) Auto-connect succeeds when broker factory succeeds & upgrades stuck 'model' to 'discovery'
            res_ok = angel_mode.restore_execution_mode_state(eng, prac, adapter_factory=lambda: _adapter(fb))
            self.assertEqual(res_ok["restored_mode"], "angel_live")
            self.assertEqual(prac["mode"], "discovery")
            self.assertIsNotNone(eng.paper.live_adapter)
            # 2) Auto-connect failure falls back to paper and populates last_error for UI popup
            def _boom() -> Any:
                raise RuntimeError("TOTP login failed")
            res_err = angel_mode.restore_execution_mode_state(eng, prac, adapter_factory=_boom)
            self.assertEqual(res_err["restored_mode"], "paper")
            self.assertIn("TOTP login failed", str(res_err.get("error") or ""))
            self.assertIn("TOTP login failed", angel_mode.get_angel_execution_status(eng)["last_error"])

    def test_autoconnect_live_disabled_by_env_stays_paper(self) -> None:
        from niftybot import angel_mode

        f = self.tmp / "execution_mode.json"
        f.write_text(json.dumps({"mode": "angel_live", "live_lots": 3, "mirror_practice": True}))
        eng = b.ScalpEngine(types.SimpleNamespace(intraday=lambda *a, **k: None), enforce_prod=False)
        prac = {"on": True, "mode": "discovery"}
        fb = FakeNFOBroker()
        with mock.patch.object(angel_mode, "EXEC_MODE_FILE", f), \
             mock.patch.object(angel_mode, "angel_credentials_present", return_value=(True, [])), \
             mock.patch.dict(os.environ, {"ANGEL_AUTOCONNECT_LIVE": "0"}):
            res = angel_mode.restore_execution_mode_state(eng, prac, adapter_factory=lambda: _adapter(fb))
        self.assertEqual(res["restored_mode"], "paper")
        self.assertIsNone(eng.paper.live_adapter)
        self.assertEqual(fb.events, [])
        self.assertIn("ANGEL_AUTOCONNECT_LIVE", angel_mode.get_angel_execution_status(eng)["last_error"])

    def test_credentials_with_injection_characters_are_refused(self) -> None:
        from niftybot.angel_mode import save_angel_credentials
        from niftybot.worker_service import _has_unexpired_live_confirm_file, write_live_confirm_token

        out = save_angel_credentials(api_key='abc"\nANGEL_PIN=0000')
        self.assertIn("error", out)
        self.assertEqual(out["saved"], [])
        # Valid Base32 TOTP secret with '=' padding succeeds
        ok_b32 = save_angel_credentials(totp_secret="JBSWY3DPEHPK3PXP====")
        self.assertNotIn("error", ok_b32)
        # UI confirm token matches worker authorization reader
        day = dt.date(2026, 12, 7)
        write_live_confirm_token(data_dir=self.tmp, today=day)
        self.assertTrue(_has_unexpired_live_confirm_file(self.tmp, day)[0])

    def test_paper_target_exit_pays_market_slippage(self) -> None:
        P = {"sg": 1, "side": "CALL", "entry": 25000.0, "delta": 0.5, "gamma": 0.0, "theta_hr": 0.0,
             "entry_time": "2026-12-07 10:00:00", "premium": 120.0, "cost": 2.0, "spread_pts": 0.8}
        now = dt.datetime(2026, 12, 7, 10, 10, tzinfo=IST)
        tgt = b.s1_sim_option_pnl(dict(P), 25040.0, now, "target", None)
        tim = b.s1_sim_option_pnl(dict(P), 25040.0, now, "time", None)
        self.assertEqual(tgt["option_pts"], tim["option_pts"])


class TestUnknownEntryExit(Base):
    def test_exit_with_unknown_entry_waits_then_sells_what_broker_holds(self) -> None:
        fb = FakeNFOBroker()
        fb.entry_mode = "raise_after_exchange"
        fb.book_fail = True
        adp = _adapter(fb)
        pos = _pos()
        adp.on_open(pos)
        self.assertTrue(pos["live_entry_unknown"])
        r1 = adp.on_close(pos)                          # book still unreadable -> defer, no blind SELL
        self.assertEqual(r1["action"], "entry_unresolved")
        self.assertEqual(fb.sells(), [])
        fb.book_fail = False
        r2 = adp.on_close(pos)                          # BUY found & adopted -> protected -> safe exit
        self.assertTrue(r2["ok"])
        self.assertEqual(fb.sells(), ["SELL:65"])
        self.assertEqual(fb.net, 0)

    def test_broker_target_order_oco_safety(self) -> None:
        fb = FakeNFOBroker()
        fb.target_reject = False

        def _place_tgt(tradingsymbol: str, token: str, qty: int, limit_price: float,
                       product: str = "INTRADAY", tag: Any = None) -> Dict[str, Any]:
            fb.events.append(f"PLACE_TGT:{qty}:{limit_price}")
            if fb.target_reject:
                raise RuntimeError("margin shortfall for second sell")
            return {"order_id": fb._new("TGT", qty, "open", tag=tag), "limit_price": limit_price}

        fb.place_option_target = _place_tgt  # type: ignore[attr-defined]
        adp = _adapter(fb, broker_target_orders=True)   # opt-in only (off by default since 10-Dec)

        # 1) Normal open places SL-L AND resting LIMIT target; manual exit cancels BOTH before MARKET SELL
        p1 = {**_pos(), "target": 25040.0}
        adp.on_open(p1)
        self.assertTrue(p1.get("sl_order_id"))
        self.assertTrue(p1.get("target_order_id"))
        tgt_id = p1["target_order_id"]
        sl_id = p1["sl_order_id"]
        r1 = adp.on_close(p1, reason="manual")
        self.assertTrue(r1["ok"])
        self.assertEqual(fb.orders[tgt_id]["status"], "cancelled")
        self.assertEqual(fb.orders[sl_id]["status"], "cancelled")
        self.assertEqual(fb.net, 0)

        # 2) If target fills at broker, SL-L is cancelled automatically (no naked short)
        p2 = {**_pos(), "target": 25040.0}
        adp.on_open(p2)
        p2_sl = p2["sl_order_id"]
        fb.fill(p2["target_order_id"], 140.0)
        res_t = adp.sync_live_protection(p2)
        self.assertIsNotNone(res_t)
        self.assertEqual(res_t["action"], "target_filled")
        self.assertEqual(fb.orders[p2_sl]["status"], "cancelled")
        self.assertEqual(fb.net, 0)

        # 3) If broker rejects target (margin shortfall), entry + SL-L stay intact
        fb.target_reject = True
        p3 = {**_pos(), "target": 25040.0}
        adp.on_open(p3)
        self.assertTrue(p3.get("live_opened"))
        self.assertTrue(p3.get("sl_order_id"))
        self.assertIsNone(p3.get("target_order_id"))

    def test_sl_ratchet_keeps_profit_breathing_cushion(self) -> None:
        # Ratcheting in profit must keep at least max(2.0, 3.5% of LTP) room below live option LTP
        spec = b.build_option_sl_limit_order(
            entry_premium=70.60,
            qty=325,
            max_loss_rs=2500.0,
            stop_premium=79.50,
            current_option_ltp=80.00,
        )
        # 3.5% of 80.00 = 2.80 -> trigger must be <= 77.20 (not 79.90!)
        self.assertLessEqual(spec["trigger_price"], 77.20)
        self.assertGreater(spec["trigger_price"], 70.60)
        # Spot-to-option stop conversion also respects the same profit breathing cushion
        prem = b.spot_stop_to_option_premium({
            "side": "CALL", "sg": 1, "entry": 25971.65, "stop": 25989.0,
            "premium": 70.60, "delta": 0.5, "live_opt_bid": 80.00,
        })
        self.assertLessEqual(prem, 77.20)
        self.assertGreater(prem, 70.60)

    def test_volatile_regime_scales_down_live_lots_and_risk(self) -> None:
        fb = FakeNFOBroker()
        adp = _adapter(fb)
        pos = {**_pos(), "lots": 5, "regime": "VOLATILE"}
        adp.on_open(pos)
        self.assertTrue(pos.get("live_opened"))
        self.assertEqual(pos["lots"], 2)
        self.assertEqual(pos["live_qty"], 130)
        self.assertLess(adp._max_loss_rs(pos), adp._max_loss_rs({**_pos(), "regime": "UP"}))
        r = adp.on_close(pos, reason="manual")
        self.assertTrue(r["ok"])
        self.assertEqual(fb.net, 0)

    def test_dec8_market_learnings_vwap_extension_and_profit_shield(self) -> None:
        import pandas as pd
        from niftybot.context_filter import manage_scalp_tick
        from niftybot.governance import PROD_SCALP_CONFIG
        from niftybot.live_scalp import evaluate_live_playbook_learning

        self.assertTrue(PROD_SCALP_CONFIG.get("enable_live_playbook_filter"))
        t_chk = dt.datetime(2026, 12, 8, 9, 35, tzinfo=IST)

        # 1) Overextended VWAP chase (+1.13 ATR past VWAP, like Dec 8 09:35) is blocked for live, kept in Paper Mode
        blk_ext = evaluate_live_playbook_learning(
            {"trigger": "orb_breakout", "regime": "UP", "vwap_dist_atr": 1.13},
            "CALL", t_chk, trades_df=pd.DataFrame(), adj_score=0.90,
        )
        self.assertFalse(blk_ext["ok"])
        self.assertIn("VWAP extension guard", blk_ext["reason"])

        # 2) Healthy VWAP distance (+0.94 ATR, like Dec 8 09:57 winner) is allowed
        ok_near = evaluate_live_playbook_learning(
            {"trigger": "orb_breakout", "regime": "UP", "vwap_dist_atr": 0.94},
            "CALL", t_chk, trades_df=pd.DataFrame(), adj_score=0.90,
        )
        self.assertTrue(ok_near["ok"])

        # 3) ema12_pullback in RANGE chop is guarded for live unless hot + flow confirmed
        blk_rng = evaluate_live_playbook_learning(
            {"trigger": "ema12_pullback", "regime": "RANGE", "vwap_dist_atr": 0.20},
            "CALL", t_chk, trades_df=pd.DataFrame(), adj_score=0.85,
        )
        self.assertFalse(blk_rng["ok"])

        # 4) Tier-1 Option Profit Shield (+6.5p peak ~ +₹2,112 on 5L) locks +1.25p so a winner never turns red
        pos_t1 = {
            "kind": "practice", "side": "CALL", "sg": 1, "entry": 25970.0, "target": 26020.0,
            "stop": 25945.0, "init_stop": 25945.0, "target_pts": 50.0, "stop_pts": 25.0,
            "atr_pts": 18.0, "tf_min": 5, "exit_by": "2026-12-08 10:15:00",
            "cost": 1.5, "delta": 0.5, "lots": 5, "premium": 71.0, "risk_rs": 2500.0,
            "entry_time": "2026-12-08 09:45:00", "live_opened": True,
            "peak_opt_pts": 6.5, "peak_net_rs": 2112.0, "mfe_pts": 16.0,
        }
        why_t1, net_t1, opt_t1 = manage_scalp_tick(
            pos_t1, 25975.0, dt.datetime(2026, 12, 8, 9, 50, tzinfo=IST), trail=True, realistic=False,
        )
        self.assertEqual(why_t1, "profit_trail")
        self.assertGreater(net_t1, 0.0)
        self.assertGreater(opt_t1, 0.0)
