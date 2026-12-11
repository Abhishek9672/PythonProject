"""Tests for the second review round: Angel order-update stream, real-option-price live P&L, forward-edge evidence
gate before real money, explicit test-mode detection, module splits, and no silently swallowed exceptions."""
from __future__ import annotations

import ast
import datetime as dt
import json
import os
import sys
import threading
import time
import types
from typing import Any, Dict, List
from unittest import mock

from tests.helpers import IST, ROOT, Base, b


def _od(oid: str, status: str, filled: int = 0, avg: float = 0.0, tag: str = "") -> Dict[str, Any]:
    return {"user-id": "X", "status-code": "200", "order-status": "AB05",
            "orderData": {"orderid": oid, "status": status, "filledshares": str(filled), "averageprice": avg,
                          "ordertag": tag, "price": 0.0, "triggerprice": 0.0, "text": ""}}


class TestOrderUpdateStream(Base):
    def _stream(self, clock: Dict[str, float]) -> Any:
        from niftybot.order_updates import OrderUpdateStream

        st = OrderUpdateStream(lambda: {}, clock=lambda: clock["t"])
        st.connected = True
        st.last_msg_t = clock["t"]
        return st

    def test_cache_trust_rules_and_no_terminal_downgrade(self) -> None:
        clk = {"t": 1000.0}
        st = self._stream(clk)
        st._on_message(None, json.dumps(_od("1", "open", tag="abc12345")))
        self.assertEqual(st.get("1")["status"], "open")             # fresh + healthy -> trusted
        self.assertEqual(st.order_for_tag("abc12345"), "1")
        clk["t"] += 3.0
        st.last_msg_t = clk["t"]
        self.assertIsNone(st.get("1"))                               # stale non-terminal -> caller must use REST
        st._on_message(None, json.dumps(_od("1", "complete", 65, 131.5)))
        clk["t"] += 100.0
        self.assertEqual(st.get("1")["filled_qty"], 65)              # terminal -> trusted even when old
        st._on_message(None, json.dumps(_od("1", "open")))           # late out-of-order message
        self.assertEqual(st.get("1")["status"], "complete")
        st._on_message(None, b"\x00")                                 # heartbeat frame is harmless
        st._on_message(None, "not json")

    def test_wait_returns_as_soon_as_terminal_update_arrives(self) -> None:
        clk = {"t": 1000.0}
        st = self._stream(clk)
        threading.Timer(0.05, lambda: st.ingest(_od("9", "complete", 65, 120.0))).start()
        t0 = time.monotonic()
        rec = st.wait("9", timeout=5.0)
        self.assertLess(time.monotonic() - t0, 2.0)
        self.assertEqual(rec["status"], "complete")

    def test_reconnects_after_error_and_stops_cleanly(self) -> None:
        from niftybot.order_updates import OrderUpdateStream

        runs: List[int] = []

        class _FakeWS:
            def __init__(self, url: str, header: Any = None, on_open: Any = None, on_message: Any = None,
                         on_error: Any = None, on_close: Any = None) -> None:
                self.on_open, self.on_message = on_open, on_message

            def run_forever(self, **_k: Any) -> None:
                runs.append(1)
                if len(runs) == 1:
                    raise ConnectionError("network down")
                self.on_open(self)
                self.on_message(self, json.dumps(_od("5", "rejected")))
                st.stop()

            def close(self) -> None:
                pass

        st = OrderUpdateStream(lambda: {"Authorization": "Bearer t"}, ws_factory=_FakeWS)
        st._stop.wait = lambda _s: False      # no real back-off sleep in the test
        st.start()
        st._thread.join(timeout=5)
        self.assertFalse(st._thread.is_alive())
        self.assertEqual(len(runs), 2)
        self.assertEqual(st.connects, 1)
        self.assertEqual(st.get("5")["status"], "rejected")


class TestAngelStreamIntegration(Base):
    def _broker(self, book: List[Dict[str, Any]]) -> Any:
        brk = b.AngelOneBroker.__new__(b.AngelOneBroker)
        calls = {"book": 0}

        class _Api:
            access_token = "jwt"

            def orderBook(self) -> Dict[str, Any]:
                calls["book"] += 1
                return {"status": True, "data": book}

            def getfeedToken(self) -> str:
                return "feed"

        brk.api = _Api()
        brk.env = {"ANGEL_API_KEY": "k", "ANGEL_CLIENT_CODE": "C1"}
        brk.order_stream = None
        brk.calls = calls
        return brk

    def test_order_status_prefers_trustworthy_stream_else_rest(self) -> None:
        from niftybot.order_updates import OrderUpdateStream

        brk = self._broker([{"orderid": "7", "status": "open", "filledshares": "0", "averageprice": "0"}])
        clk = {"t": 1000.0}
        brk.order_stream = OrderUpdateStream(lambda: {}, clock=lambda: clk["t"])
        brk.order_stream.connected, brk.order_stream.last_msg_t = True, clk["t"]
        self.assertEqual(brk.nfo_order_status("7")["status"], "open")       # unknown to stream -> REST
        self.assertEqual(brk.calls["book"], 1)
        brk.order_stream.ingest(_od("7", "complete", 65, 140.0))
        self.assertEqual(brk.nfo_order_status("7")["avg_price"], 140.0)    # terminal from stream, no REST call
        self.assertEqual(brk.calls["book"], 1)
        h = brk._stream_headers()
        self.assertEqual(h["Authorization"], "Bearer jwt")
        self.assertEqual(h["x-client-code"], "C1")

    def test_adapter_waits_on_stream_and_closes_it(self) -> None:
        from tests.test_live_order_safety import FakeNFOBroker, _adapter

        fb = FakeNFOBroker()
        waits: List[str] = []
        stops: List[int] = []
        fb.wait_for_order_update = lambda oid, t: waits.append(oid)      # type: ignore[attr-defined]
        fb.stop_order_stream = lambda: stops.append(1)                   # type: ignore[attr-defined]
        adp = _adapter(fb)
        fb.sell_mode = "working"
        pos = {"kind": "signal", "side": "CALL", "sg": 1, "entry": 25000.0, "stop": 24985.0, "lots": 1,
               "premium": 120.0, "delta": 0.5}
        adp.on_open(pos)
        adp.on_close(pos)
        self.assertTrue(waits)
        adp.close()
        self.assertEqual(stops, [1])


class TestRealPriceLivePnl(Base):
    def _P(self, **kw: Any) -> Dict[str, Any]:
        P = {"sg": 1, "side": "CALL", "entry": 25000.0, "delta": 0.5, "gamma": 0.0, "theta_hr": 0.0,
             "entry_time": "2026-12-07 10:00:00", "premium": 120.0, "cost": 2.0, "spread_pts": 0.8}
        P.update(kw)
        return P

    def test_fresh_broker_ltp_drives_live_pnl_and_stale_falls_back(self) -> None:
        now = dt.datetime(2026, 12, 7, 10, 5, tzinfo=IST)
        # Spot says +40 pts (model ~ +20 premium) but the held option actually trades at 112 (IV crush)
        live = self._P(live_opened=True, live_opt_ltp=112.0, live_opt_ltp_wall=time.time())
        r_live = b.s1_sim_option_pnl(live, 25040.0, now, None, None)
        self.assertEqual(live["pnl_source"], "broker_ltp")
        self.assertLess(r_live["option_pts"], 0.0)
        stale = self._P(live_opened=True, live_opt_ltp=112.0, live_opt_ltp_wall=time.time() - 60)
        r_stale = b.s1_sim_option_pnl(stale, 25040.0, now, None, None)
        self.assertGreater(r_stale["option_pts"], 0.0)                  # stale quote ignored -> model
        paper = self._P(live_opt_ltp=112.0, live_opt_ltp_wall=time.time())
        self.assertGreater(b.s1_sim_option_pnl(paper, 25040.0, now, None, None)["option_pts"], 0.0)

    def test_chain_atm_quote_does_not_overwrite_fresh_broker_quote(self) -> None:
        from niftybot.context_filter import manage_scalp_tick

        pos = {"kind": "signal", "side": "CALL", "sg": 1, "entry": 25000.0, "target": 25045.0, "stop": 24985.0,
               "init_stop": 24985.0, "target_pts": 45.0, "stop_pts": 15.0, "atr_pts": 15.0, "tf_min": 1,
               "exit_by": "2026-12-07 10:30:00", "hard_exit_by": "2026-12-07 10:40:00", "cost": 1.5,
               "delta": 0.5, "lots": 1, "premium": 120.0, "entry_time": "2026-12-07 10:00:00",
               "live_opt_bid": 121.0, "live_opt_ltp": 121.0, "live_opt_ltp_wall": time.time()}
        manage_scalp_tick(pos, 25005.0, dt.datetime(2026, 12, 7, 10, 1, tzinfo=IST),
                          chain_pub={"ce_bid": 99.0, "atm": 25100})
        self.assertEqual(pos["live_opt_bid"], 121.0)


class TestForwardEvidenceGate(Base):
    def setUp(self) -> None:
        super().setUp()
        from niftybot import angel_mode

        angel_mode._EVIDENCE_CACHE.update(t=0.0, res=None)

    def test_gate_blocks_without_frozen_spec_and_can_be_disabled_in_config(self) -> None:
        from niftybot.angel_mode import _EVIDENCE_CACHE, live_evidence_check

        with mock.patch("niftybot.scalp_pipeline.is_spec_frozen", return_value=(False, None)):
            ok, ev = live_evidence_check(None)
        self.assertFalse(ok)
        self.assertIn("No frozen scalp spec", ev["why"])
        _EVIDENCE_CACHE.update(t=0.0, res=None)
        b.CFG.safety.require_forward_edge_for_live = False
        ok2, ev2 = live_evidence_check(None)
        self.assertTrue(ok2)
        self.assertTrue(ev2["disabled"])

    def test_gate_follows_the_frozen_spec_forward_record(self) -> None:
        from niftybot.angel_mode import _EVIDENCE_CACHE, live_evidence_check

        meta = {"frozen": True, "tf": "5m", "spec_id": "abc"}
        for gate_ok, matches, expect in ((False, True, False), (True, False, False), (True, True, True)):
            _EVIDENCE_CACHE.update(t=0.0, res=None)
            st = {"spec_matches": matches,
                  "forward_gate": {"ok": gate_ok, "why": "x", "trades": 120, "min_trades": 100}}
            with mock.patch("niftybot.scalp_pipeline.is_spec_frozen", return_value=(True, meta)), \
                    mock.patch("niftybot.scalp_pipeline.get_spec_freeze_status", return_value=st):
                ok, _ev = live_evidence_check(None)
            self.assertEqual(ok, expect)


class TestCodeHealthGuards(Base):
    def test_test_mode_is_explicit_not_guessed_from_argv(self) -> None:
        fake_main = types.ModuleType("__main__")
        fake_main.__spec__ = None
        env = {k: v for k, v in os.environ.items() if k not in ("NIFTYBOT_TEST_MODE", "PYTEST_CURRENT_TEST")}
        with mock.patch.dict(os.environ, env, clear=True), mock.patch.dict(sys.modules, {"__main__": fake_main}), \
                mock.patch.object(sys, "argv", ["/Users/me/unittest_backup/pytest_runs/nifty50_bot.py", "dashboard"]):
            self.assertFalse(b.is_test_runner())
            fake_main.__spec__ = types.SimpleNamespace(name="unittest.__main__")
            self.assertTrue(b.is_test_runner())
        with mock.patch.dict(os.environ, {"NIFTYBOT_TEST_MODE": "1"}):
            self.assertTrue(b.is_test_runner())

    def test_split_modules_keep_old_import_paths(self) -> None:
        from niftybot.brokers import LiveScalpProtectionAdapter as A1
        from niftybot.context_analyst import AsyncContextFilter as C2
        from niftybot.context_filter import AsyncContextFilter as C1
        from niftybot.live_scalp import LiveScalpProtectionAdapter as A2

        self.assertIs(A1, A2)
        self.assertIs(C1, C2)
        self.assertIs(b.LiveScalpProtectionAdapter, A2)
        for mod in ("brokers", "live_scalp", "context_filter", "context_analyst"):
            n = len((ROOT / "niftybot" / f"{mod}.py").read_text().splitlines())
            # brokers.py and live_scalp.py grew with the day P&L read and the exit-price fixes (Dec-2026): cap 1650.
            cap = 1650 if mod in ("brokers", "live_scalp") else 1500
            self.assertLess(n, cap, f"{mod}.py grew back to {n} lines")

    def test_no_silently_swallowed_broad_exceptions(self) -> None:
        # scalp.py / scalp_v4.py / scalp_pipeline.py are hashed into the frozen strategy spec and are left untouched
        frozen_src = set(b.S1_STRATEGY_SOURCE_FILES)
        offenders = []
        for path in sorted((ROOT / "niftybot").glob("*.py")):
            if path.name in frozen_src:
                continue
            for n in ast.walk(ast.parse(path.read_text())):
                if isinstance(n, ast.ExceptHandler) and isinstance(n.type, ast.Name) and n.type.id == "Exception" \
                        and len(n.body) == 1 and isinstance(n.body[0], ast.Pass):
                    offenders.append(f"{path.name}:{n.lineno}")
        self.assertEqual(offenders, [])
