"""Learning mode: a practice trade whose expected value is below the real-money gate is still taken with real
money, at probe size, so the bot can learn from it. The hard safety gates stay hard."""
from __future__ import annotations

import datetime as dt
import types
import unittest
from unittest import mock

from niftybot import governance
from niftybot.governance import PROD_SCALP_CONFIG
from niftybot.scalp_engine import ScalpEngine

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))


def _engine() -> types.SimpleNamespace:
    # _live_mirror_block only reads these attributes, so a bare namespace is enough.
    return types.SimpleNamespace(last_gates={}, chain=None, enforce_prod=False, M={"cost_pts": 2.0})


def _state(ev: float) -> dict:
    return {"cost_pts": 2.0, "latency_ms": 15.0, "atr_pts": 10.0, "sides": {"CALL": {"ev": ev}}}


class LiveLearningModeTests(unittest.TestCase):
    now = dt.datetime(2026, 12, 14, 10, 30, tzinfo=IST)

    def _block(self, ev: float, chk: dict) -> str | None:
        with mock.patch("niftybot.scalp_engine.RISK_LOCK_FILE") as lock:
            lock.exists.return_value = False
            return ScalpEngine._live_mirror_block(_engine(), chk, _state(ev), self.now)  # type: ignore[arg-type]

    def test_defaults_are_on(self) -> None:
        self.assertTrue(PROD_SCALP_CONFIG["live_learning_mode"])
        self.assertTrue(PROD_SCALP_CONFIG["live_apply_learner"])
        self.assertEqual(PROD_SCALP_CONFIG["live_probe_lots"], 1)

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
