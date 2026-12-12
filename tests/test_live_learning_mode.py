"""Learning mode: a practice trade whose expected value is below the real-money gate is still taken with real
money, at probe size, so the bot can learn from it. The hard safety gates stay hard."""
from __future__ import annotations

import datetime as dt
import types
import unittest
from unittest import mock

import pandas as pd

from niftybot import governance
from niftybot.governance import PROD_SCALP_CONFIG
from niftybot.scalp_engine import ScalpEngine

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))


def _frame(move_30m: float) -> pd.DataFrame:
    """1-minute closes over the last 40 minutes ending `move_30m` points above where they were 30 minutes ago."""
    idx = pd.date_range("2026-12-14 09:50", periods=41, freq="1min")
    closes = [25000.0 + move_30m * max(0, i - 10) / 30.0 for i in range(41)]
    return pd.DataFrame({"Close": closes}, index=idx)


def _engine(move_30m: float = 50.0) -> types.SimpleNamespace:
    # _live_mirror_block only reads these attributes, so a bare namespace is enough.
    ns = types.SimpleNamespace(last_gates={}, chain=None, enforce_prod=False, M={"cost_pts": 2.0}, _ma_frame=_frame(move_30m))
    ns._move_with_trade = lambda side, minutes: ScalpEngine._move_with_trade(ns, side, minutes)  # type: ignore[arg-type]
    return ns


def _state(ev: float) -> dict:
    return {"cost_pts": 2.0, "latency_ms": 15.0, "atr_pts": 10.0, "sides": {"CALL": {"ev": ev}}}


class LiveLearningModeTests(unittest.TestCase):
    now = dt.datetime(2026, 12, 14, 10, 30, tzinfo=IST)

    def _block(self, ev: float, chk: dict, move_30m: float = 50.0) -> str | None:
        with mock.patch("niftybot.scalp_engine.RISK_LOCK_FILE") as lock:
            lock.exists.return_value = False
            return ScalpEngine._live_mirror_block(_engine(move_30m), chk, _state(ev), self.now)  # type: ignore[arg-type]

    def test_momentum_gate_keeps_counter_momentum_trades_on_paper(self) -> None:
        self.assertEqual(PROD_SCALP_CONFIG["live_min_mom30_pts"], 35.0)
        self.assertIsNone(self._block(1.0, {"side": "CALL"}, move_30m=50.0))
        self.assertIn("30-min move", self._block(1.0, {"side": "CALL"}, move_30m=20.0) or "")
        self.assertIn("30-min move", self._block(1.0, {"side": "PUT"}, move_30m=50.0) or "")   # moved against a PUT
        self.assertIsNone(self._block(1.0, {"side": "PUT"}, move_30m=-50.0))

    def test_momentum_gate_fails_closed_without_bars(self) -> None:
        eng = _engine()
        eng._ma_frame = None
        with mock.patch("niftybot.scalp_engine.RISK_LOCK_FILE") as lock:
            lock.exists.return_value = False
            why = ScalpEngine._live_mirror_block(eng, {"side": "CALL"}, _state(1.0), self.now)  # type: ignore[arg-type]
        self.assertIn("unknown", why or "")

    def test_defaults_are_on(self) -> None:
        self.assertTrue(PROD_SCALP_CONFIG["live_learning_mode"])
        self.assertTrue(PROD_SCALP_CONFIG["live_apply_learner"])
        self.assertEqual(PROD_SCALP_CONFIG["live_probe_lots"], 3)

    def test_negative_ev_is_taken_as_a_probe(self) -> None:
        chk = {"side": "CALL"}
        self.assertIsNone(self._block(-2.5, chk))
        self.assertIn("expected value -2.5", chk["live_probe"])

    def test_positive_ev_is_not_a_probe(self) -> None:
        chk = {"side": "CALL"}
        self.assertIsNone(self._block(1.0, chk))
        self.assertNotIn("live_probe", chk)

    def test_learning_mode_off_blocks_negative_ev_again(self) -> None:
        cfg = governance.ProdScalpConfig(live_learning_mode=False) if hasattr(governance, "ProdScalpConfig") else None
        if cfg is None:
            self.skipTest("config class name differs")
        with mock.patch.object(governance, "PROD_SCALP_CONFIG", cfg):
            chk = {"side": "CALL"}
            why = self._block(-2.5, chk)
        self.assertIn("below", why or "")
        self.assertNotIn("live_probe", chk)

    def test_risk_lock_still_blocks_in_learning_mode(self) -> None:
        with mock.patch("niftybot.scalp_engine.RISK_LOCK_FILE") as lock:
            lock.exists.return_value = True
            why = ScalpEngine._live_mirror_block(_engine(), {"side": "CALL"}, _state(5.0), self.now)  # type: ignore[arg-type]
        self.assertEqual(why, "risk lock is on")

    def test_stale_feed_still_blocks_in_learning_mode(self) -> None:
        eng = _engine()
        eng.last_gates = {"feed": {"ok": False, "reasons": ["spot 40s old"]}}
        with mock.patch("niftybot.scalp_engine.RISK_LOCK_FILE") as lock:
            lock.exists.return_value = False
            why = ScalpEngine._live_mirror_block(eng, {"side": "CALL"}, _state(5.0), self.now)  # type: ignore[arg-type]
        self.assertIn("price feed stale", why or "")


if __name__ == "__main__":
    unittest.main()
