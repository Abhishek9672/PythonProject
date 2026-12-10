"""10-Dec: every practice (paper) trade is mirrored to Angel 1:1 - paper keeps its own lots (e.g. 5L),
Angel uses the lots selected in the UI (e.g. 3L), only capped by what Angel cash can pay for."""
from __future__ import annotations

import datetime as dt
import types
from typing import Any
from unittest import mock

from tests.helpers import IST, Base, b
from tests.test_live_order_safety import FakeNFOBroker, _adapter

R = {"bar": "10:05", "price": 25000.0, "atr_pts": 40.0, "delta": 0.5, "signal": "", "best": "CALL", "tf_min": 5,
     "ev_best": 2.4, "cost_pts": 2.5, "regime": "VOLATILE",
     "setup": {"target_pts": 90.0, "stop_pts": 45.0, "hold": 25}}
T0 = dt.datetime(2026, 12, 10, 10, 5, tzinfo=IST)


def _eng(cash: float, ui_lots: int = 3) -> Any:
    fb = FakeNFOBroker()
    fb.cash = cash
    adp = _adapter(fb, pilot_max_lots=ui_lots)
    adp.mirror_practice = True
    eng = b.ScalpEngine(types.SimpleNamespace(intraday=lambda *a, **k: None), enforce_prod=False, live_adapter=adp)
    eng.practice.live_adapter = adp
    return eng, fb, adp


class TestMirrorLots(Base):
    def test_paper_5l_angel_3l_same_trade_even_with_wide_stop(self) -> None:
        eng, fb, adp = _eng(32_491.0, ui_lots=3)
        with mock.patch.object(b.scalp_engine if hasattr(b, "scalp_engine") else __import__("niftybot.scalp_engine", fromlist=["x"]),
                               "_live_paper_lots", return_value=5):
            pos = eng.practice.open(dict(R), T0, premium=55.0, kind="practice", side="CALL")
        self.assertIsNotNone(pos)
        self.assertEqual(pos["lots"], 5)                 # paper size unchanged
        self.assertEqual(pos["live_lots"], 3)            # Angel: UI selection (wide 45-pt stop no longer blocks)
        self.assertFalse(pos.get("live_skipped_reason"))
        self.assertIn("BUY:195", fb.events)              # 3 x 65 at Angel, not halved for VOLATILE
        self.assertEqual(pos["lots"], 5)                 # fill adoption did not overwrite paper lots
        self.assertEqual(adp._live_qty(pos), 195)
        # exchange stop budget scales with Angel lots and is never tighter than the paper stop's per-lot risk
        per_lot = pos["risk_rs"] / 5
        self.assertGreaterEqual(adp._max_loss_rs(pos), round(per_lot * 1.15 * 3, 2) - 0.01)

    def test_angel_capped_by_cash_and_paper_only_when_cash_cannot_buy_one_lot(self) -> None:
        eng, fb, _ = _eng(32_491.0, ui_lots=3)
        pos = eng.practice.open(dict(R), T0, premium=182.0, kind="practice", side="CALL")   # Rs 11,830 / lot
        self.assertEqual(pos["live_lots"], 2)
        self.assertIn("BUY:130", fb.events)
        eng2, fb2, _ = _eng(5_000.0, ui_lots=3)
        pos2 = eng2.practice.open(dict(R), T0, premium=182.0, kind="practice", side="CALL")
        self.assertIsNotNone(pos2)                       # paper still trades
        self.assertNotIn("live_lots", pos2)
        self.assertIn("paper only", pos2["live_skipped_reason"])
        self.assertEqual(fb2.events, [])

    def test_settle_prices_paper_row_at_real_fill_and_analytics_uses_angel_qty(self) -> None:
        from niftybot.analytics import _as_angel_row

        class _Ad:
            mirror_practice = True

            @staticmethod
            def on_close(_p):
                return {"ok": True, "avg_price": 70.0}

        closed = {"kind": "practice", "live_opened": True, "lots": 5, "live_lots": 3, "premium": 60.0,
                  "peak_opt_pts": 12.0, "peak_net_rs": 3500.0}
        row = {"rs": 0.0, "reason": "target"}
        b.settle_live_scalp_close(_Ad(), row, closed, 65)
        self.assertAlmostEqual(row["rs"], round(row["option_pts"] * 325, 0))     # paper: 5 lots at real fills
        angel = _as_angel_row({**row, "entry_time": "2026-12-10 10:05:00"}, 195)
        self.assertAlmostEqual(angel["rs"], round(row["option_pts"] * 195, 0))   # Real Market: Angel's 3 lots


class TestAngelRejectionMessage(Base):
    def _brk(self, response: Any) -> Any:
        brk = b.AngelOneBroker.__new__(b.AngelOneBroker)
        brk._throttle = lambda: None
        brk.api = types.SimpleNamespace(_postRequest=lambda route, p: response)
        return brk

    def test_real_angel_reason_is_raised_instead_of_string_indices(self) -> None:
        brk = self._brk({"status": False, "message": "Invalid IP address", "errorcode": "AB1050", "data": ""})
        with self.assertRaises(RuntimeError) as cm:
            brk._place_order({"transactiontype": "BUY", "tradingsymbol": "NIFTY25900PE", "ordertype": "LIMIT"}, "BUY NIFTY25900PE")
        self.assertIn("Invalid IP address", str(cm.exception))
        self.assertIn("AB1050", str(cm.exception))

    def test_order_id_returned_on_success(self) -> None:
        brk = self._brk({"status": True, "message": "SUCCESS", "data": {"orderid": "241210000123", "uniqueorderid": "x"}})
        self.assertEqual(brk._place_order({}, "BUY"), "241210000123")


class TestSeveralSmartApiApps(Base):
    RAW = ("NiftyScalpDesk=KEYAAA111@136.226.251.15,136.226.251.5;NiftyScalpDesk1=KEYBBB222@136.226.250.249;"
           "NiftyScalpDesk2=KEYCCC333@167.103.5.67,136.226.230.95")

    def test_app_is_picked_by_current_ip(self) -> None:
        apps = b.parse_angel_apps(self.RAW)
        self.assertEqual([a["name"] for a in apps], ["NiftyScalpDesk", "NiftyScalpDesk1", "NiftyScalpDesk2"])
        self.assertEqual(b.angel_app_for_ip("136.226.230.95", apps)["api_key"], "KEYCCC333")
        self.assertEqual(b.angel_app_for_ip("136.226.250.249", apps)["name"], "NiftyScalpDesk1")
        self.assertIsNone(b.angel_app_for_ip("1.2.3.4", apps))

    def test_ip_rejection_switches_app_and_resends_once(self) -> None:
        import os
        calls = []
        brk = b.AngelOneBroker.__new__(b.AngelOneBroker)
        brk._throttle = lambda: None
        brk._allow_raise = True
        brk.env = {"ANGEL_API_KEY": "KEYAAA111"}

        def mk_api(key):
            def post(route, p):
                calls.append(key)
                if key != "KEYCCC333":
                    return {"status": False, "message": "136.226.230.95 is not a registered IP", "data": ""}
                return {"status": True, "data": {"orderid": "OID-9"}}
            return types.SimpleNamespace(_postRequest=post)

        brk.api = mk_api("KEYAAA111")
        brk.login = lambda: setattr(brk, "api", mk_api(brk.env["ANGEL_API_KEY"]))
        with mock.patch.dict(os.environ, {"ANGEL_APPS": self.RAW, "ANGEL_API_KEY": "KEYAAA111"}), \
                mock.patch("niftybot.angel_apps.current_public_ip", return_value="136.226.230.95"):
            oid = brk._place_order({"tradingsymbol": "X"}, "BUY X")
        self.assertEqual(oid, "OID-9")
        self.assertEqual(calls, ["KEYAAA111", "KEYCCC333"])          # exactly one re-send, via the right app
        self.assertEqual(brk.app_name, "NiftyScalpDesk2")

    def test_no_app_for_ip_never_resends(self) -> None:
        import os
        calls = []
        brk = b.AngelOneBroker.__new__(b.AngelOneBroker)
        brk._throttle = lambda: None
        brk._allow_raise = True
        brk.env = {"ANGEL_API_KEY": "KEYAAA111"}
        brk.api = types.SimpleNamespace(_postRequest=lambda r, p: calls.append(1) or
                                        {"status": False, "message": "9.9.9.9 is not a registered IP", "data": ""})
        with mock.patch.dict(os.environ, {"ANGEL_APPS": self.RAW}), \
                mock.patch("niftybot.angel_apps.current_public_ip", return_value="9.9.9.9"):
            with self.assertRaises(RuntimeError):
                brk._place_order({}, "BUY X")
        self.assertEqual(len(calls), 1)

    def test_app_keys_are_masked_in_logs(self) -> None:
        import os
        with mock.patch.dict(os.environ, {"ANGEL_APPS": self.RAW}):
            out = b.redact("key KEYBBB222 for 136.226.250.249")
        self.assertNotIn("KEYBBB222", out)
        self.assertIn("136.226.250.249", out)


class TestOption3StopOnlyAndRateLimit(Base):
    def test_no_resting_target_by_default_only_the_stop(self) -> None:
        fb = FakeNFOBroker()
        fb.place_option_target = lambda **k: fb.events.append("PLACE_TGT") or {"order_id": "T1"}  # type: ignore[attr-defined]
        adp = _adapter(fb)
        pos = {"kind": "signal", "side": "CALL", "sg": 1, "entry": 25000.0, "stop": 24985.0, "init_stop": 24985.0,
               "target": 25040.0, "lots": 1, "premium": 120.0, "delta": 0.5, "tf_min": 1}
        adp.on_open(pos)
        self.assertTrue(pos.get("sl_order_id"))
        self.assertNotIn("PLACE_TGT", fb.events)
        self.assertIsNone(pos.get("target_order_id"))

    def _brk(self, responses: list) -> Any:
        brk = b.AngelOneBroker.__new__(b.AngelOneBroker)
        brk._throttle = lambda: None
        calls = []

        def book():
            calls.append(1)
            r = responses.pop(0)
            if isinstance(r, Exception):
                raise r
            return r

        brk.api = types.SimpleNamespace(orderBook=book)
        brk._api = lambda fn, *a: fn(*a)
        return brk, calls

    def test_order_book_shared_within_a_second_and_rate_limit_reuses_recent_copy(self) -> None:
        import time as _t
        ok = {"status": True, "data": [{"orderid": "1", "status": "open", "ordertag": "abc"}]}
        brk, calls = self._brk([ok, RuntimeError("Access denied because of exceeding access rate")])
        self.assertEqual(brk._order_status("1")["status"], "open")
        self.assertEqual(brk._order_status("1")["status"], "open")
        self.assertEqual(len(calls), 1)                                  # second lookup served from the shared copy
        brk._book_cache = (_t.time() - 2.0, brk._book_cache[1])          # older than 1 s -> fetch again
        self.assertEqual(brk._order_status("1")["status"], "open")       # refused -> 2 s-old copy reused
        self.assertEqual(len(calls), 2)

    def test_tag_lookup_never_uses_an_old_copy(self) -> None:
        import time as _t
        brk, calls = self._brk([{"status": True, "data": [{"orderid": "9", "ordertag": "newtag"}]}])
        brk.order_stream = None
        brk._book_cache = (_t.time() - 0.5, [])                          # recent copy WITHOUT the new order
        with mock.patch("time.sleep"):
            self.assertEqual(brk.find_order_by_tag("newtag"), "9")        # fresh read finds it
        self.assertEqual(len(calls), 1)


class TestEntryRepriceNotMissed(Base):
    def test_limit_prices(self) -> None:
        first, cap = b.entry_limit_prices(160.0, 163.0)       # Angel already higher than paper
        self.assertEqual(first, 165.5)                         # 163 + max(2.5, 2.45)
        self.assertEqual(cap, 166.4)                           # 160 + max(6, 6.4)
        self.assertEqual(b.entry_limit_prices(160.0, 400.0)[0], 162.5)   # bogus quote ignored
        self.assertEqual(b.entry_limit_prices(0.0), (None, None))

    def test_unfilled_buy_is_repriced_once_then_fills(self) -> None:
        fb = FakeNFOBroker()
        mods = []

        def place(tradingsymbol, token, qty, limit_price=None, product="INTRADAY", tag=None):
            fb.events.append(f"BUY:{qty}@{limit_price}")
            return {"order_id": fb._new("BUY", qty, "open", 0.0, tag)}

        def modify(order_id, tradingsymbol, token, qty, limit_price, product="INTRADAY"):
            mods.append(limit_price)
            fb.fill(order_id, avg=limit_price)
            fb.net += qty
            return {"order_id": order_id}

        def status(oid):
            o = fb.orders[oid]
            return {"order_id": oid, "status": o["status"], "filled_qty": o["filled"], "avg_price": o["avg"]}

        fb.place_option_entry = place            # type: ignore[assignment]
        fb.modify_option_entry = modify          # type: ignore[attr-defined]
        fb.nfo_order_status = status             # type: ignore[assignment]
        fb.option_ltp = lambda ts, tok: 161.0    # type: ignore[attr-defined]
        adp = _adapter(fb)
        pos = {"kind": "practice", "side": "PUT", "sg": -1, "entry": 25000.0, "stop": 25015.0, "init_stop": 25015.0,
               "target": 24960.0, "lots": 5, "live_lots": 2, "premium": 160.0, "delta": 0.5, "tf_min": 5}
        adp.on_open(pos)
        self.assertEqual(fb.events[0], "BUY:130@163.5")        # 161 + 2.5
        self.assertEqual(mods, [166.4])                        # raised once, to the cap
        self.assertTrue(pos.get("live_opened"))
        self.assertFalse(pos.get("live_entry_rejected"))
        self.assertEqual(pos["lots"], 5)                       # paper size untouched


class TestFlatAtBrokerExitPrice(Base):
    def test_latest_unused_complete_sell_is_used_once(self) -> None:
        book = [
            {"orderid": "E1", "tradingsymbol": "X", "transactiontype": "BUY", "status": "complete", "averageprice": "187.05"},
            {"orderid": "S0", "tradingsymbol": "X", "transactiontype": "SELL", "status": "complete", "averageprice": "198.40"},
            {"orderid": "T1", "tradingsymbol": "X", "transactiontype": "SELL", "status": "rejected", "averageprice": "0"},
            {"orderid": "S1", "tradingsymbol": "X", "transactiontype": "SELL", "status": "complete", "averageprice": "189.10"},
        ]
        brk = types.SimpleNamespace(_book=lambda: book)
        used = {"S0"}                                    # claimed by an earlier trade
        self.assertEqual(b.latest_unused_sell_fill(brk, "X", used, "E1"), 189.10)
        self.assertIn("S1", used)
        self.assertIsNone(b.latest_unused_sell_fill(brk, "X", used, "E1"))   # nothing left to claim
        self.assertIsNone(b.latest_unused_sell_fill(types.SimpleNamespace(), "X", set()))
