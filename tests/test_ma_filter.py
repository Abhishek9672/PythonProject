"""MA 4/9/20/50 trend filter: CALL needs a rising stack + price above the MA average, PUT the mirror image."""
from __future__ import annotations

import types
from typing import Any, Dict

import pandas as pd

from tests.helpers import Base, b


def _frame(closes) -> pd.DataFrame:
    idx = pd.date_range("2026-12-09 09:15", periods=len(closes), freq="5min", tz="Asia/Kolkata")
    return pd.DataFrame({"Open": closes, "High": closes, "Low": closes, "Close": closes}, index=idx)


UP = [25800.0 + 2 * i for i in range(80)]
DOWN = [26000.0 - 2 * i for i in range(80)]
CHOP = [25900.0] * 80  # flat market: MAs equal, no stack


def _chk(side: str) -> Dict[str, Any]:
    return {"ok": True, "side": side, "strategy": "orb_breakout", "checks": []}


class TestMaFilterCheck(Base):
    def test_stack_and_average(self) -> None:
        self.assertTrue(b.ma_filter_check(UP, "CALL")["ok"])
        self.assertFalse(b.ma_filter_check(UP, "PUT")["ok"])
        self.assertTrue(b.ma_filter_check(DOWN, "PUT")["ok"])
        self.assertFalse(b.ma_filter_check(DOWN, "CALL")["ok"])
        self.assertFalse(b.ma_filter_check(CHOP, "CALL")["ok"])
        self.assertFalse(b.ma_filter_check(CHOP, "PUT")["ok"])

    def test_price_must_be_on_the_right_side_of_the_ma_average(self) -> None:
        # long uptrend, then a sharp drop: MAs still stacked up but price is back under their average
        closes = UP + [UP[-1] - 60.0]
        v = b.ma_stack_values(closes)
        self.assertLess(v["price"], v["avg"])
        out = b.ma_filter_check(closes, "CALL", {"require_price_vs_avg": True})
        self.assertFalse(out["ok"])

    def test_too_few_candles_blocks(self) -> None:
        out = b.ma_filter_check(UP[:30], "CALL")
        self.assertFalse(out["ok"])
        self.assertIn("not enough candles", out["detail"])

    def test_sma_option(self) -> None:
        self.assertTrue(b.ma_filter_check(UP, "CALL", {"kind": "sma"})["ok"])


class TestEngineMaGuard(Base):
    def _eng(self, mirror: bool = False) -> Any:
        eng = b.ScalpEngine(types.SimpleNamespace(intraday=lambda *a, **k: None), enforce_prod=False)
        if mirror:
            eng.practice.live_adapter = types.SimpleNamespace(mirror_practice=True)
        return eng

    def test_paper_blocks_counter_trend_entry(self) -> None:
        eng = self._eng()
        eng._ma_frame = _frame(DOWN)
        out = eng._ma_trend_guard(_chk("CALL"))
        self.assertFalse(out["ok"])
        self.assertEqual(out["checks"][-1]["name"], "MA trend")
        eng._ma_frame = _frame(UP)
        self.assertTrue(eng._ma_trend_guard(_chk("CALL"))["ok"])

    def test_observe_only_while_angel_mirror_is_on(self) -> None:
        eng = self._eng(mirror=True)
        eng._ma_frame = _frame(DOWN)
        out = eng._ma_trend_guard(_chk("CALL"))
        self.assertTrue(out["ok"])
        self.assertIn("would block", out["checks"][-1]["detail"])
        self.assertFalse(out["ma_filter"]["ok"])

    def test_enforced_with_mirror_when_switched_on(self) -> None:
        eng = self._eng(mirror=True)
        eng._ma_frame = _frame(DOWN)
        old = b.MA_FILTER["enforce_with_live_mirror"]
        b.MA_FILTER["enforce_with_live_mirror"] = True
        try:
            self.assertFalse(eng._ma_trend_guard(_chk("CALL"))["ok"])
        finally:
            b.MA_FILTER["enforce_with_live_mirror"] = old

    def test_disabled_or_already_blocked_passes_through(self) -> None:
        eng = self._eng()
        eng._ma_frame = _frame(DOWN)
        blocked = {**_chk("CALL"), "ok": False}
        self.assertIs(eng._ma_trend_guard(blocked), blocked)
        old = b.MA_FILTER["enabled"]
        b.MA_FILTER["enabled"] = False
        try:
            self.assertTrue(eng._ma_trend_guard(_chk("CALL"))["ok"])
        finally:
            b.MA_FILTER["enabled"] = old
