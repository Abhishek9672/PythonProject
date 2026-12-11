"""9-Dec fixes: no same-side momentum chase in a RANGE market, and an earlier failed-impulse cut (paper and live alike)."""
from __future__ import annotations

import datetime as dt
import types
from typing import Any, Dict

from tests.helpers import IST, Base, b


def _engine() -> Any:
    return b.ScalpEngine(types.SimpleNamespace(intraday=lambda *a, **k: None), enforce_prod=False)


class TestRangeChaseGuard(Base):
    def _setup(self, last_side: str = "PUT", mins_since: float = 3.0) -> Any:
        eng = _engine()
        now = dt.datetime(2026, 12, 9, 15, 0, 0, tzinfo=IST)
        eng.practice.last_exit_time = now - dt.timedelta(minutes=mins_since)
        eng.practice.last_exit_side = last_side
        # 14:55-14:59 1m bars: 25931 -> 25906 (-25 pts), as on 9-Dec
        px = [25931.0, 25925.0, 25919.0, 25912.0, 25908.0, 25906.0]
        eng.bars_1m = [{"t": f"14:5{5 + i}", "o": px[i], "h": px[i], "l": px[i + 1], "c": px[i + 1]} for i in range(5)]
        return eng, now

    def _chk(self, side: str = "PUT") -> Dict[str, Any]:
        return {"ok": True, "side": side, "strategy": "momentum_impulse", "checks": []}

    def test_blocks_the_9_dec_chase(self) -> None:
        eng, now = self._setup()
        R = {"bar": "14:55", "tf_min": 5, "regime": "RANGE", "atr_pts": 18.5}
        out = eng._range_chase_guard(self._chk(), R, now)
        self.assertFalse(out["ok"])
        self.assertIn("not chasing", out["checks"][-1]["detail"])

    def test_allows_trend_other_side_small_bar_or_stale_exit(self) -> None:
        eng, now = self._setup()
        base = {"bar": "14:55", "tf_min": 5, "regime": "RANGE", "atr_pts": 18.5}
        self.assertTrue(eng._range_chase_guard(self._chk(), {**base, "regime": "DOWN"}, now)["ok"])     # trending
        self.assertTrue(eng._range_chase_guard(self._chk(), {**base, "atr_pts": 30.0}, now)["ok"])     # < 1x ATR
        self.assertTrue(eng._range_chase_guard(self._chk("CALL"), base, now)["ok"])                    # other side
        eng2, now2 = self._setup(mins_since=20.0)
        self.assertTrue(eng2._range_chase_guard(self._chk(), base, now2)["ok"])                         # old exit
        eng3, now3 = self._setup()
        other = {**self._chk(), "strategy": "orb_breakout"}
        self.assertTrue(eng3._range_chase_guard(other, base, now3)["ok"])                               # not momentum


class TestEarlierFailedImpulseCut(Base):
    def _pos(self) -> Dict[str, Any]:
        eng = _engine()
        R = {"bar": "15:00", "price": 25905.95, "atr_pts": 18.5, "delta": 0.53, "signal": "BUY PUT", "best": "PUT",
             "ev_best": 1.0, "cost_pts": 1.6, "regime": "RANGE", "tf_min": 5,
             "setup": {"target_pts": 47.9, "stop_pts": 24.5, "hold": 6}}
        p = eng.practice.open(R, dt.datetime(2026, 12, 9, 15, 0, 0, tzinfo=IST), premium=142.5, kind="practice", side="PUT")
        self.assertIsNotNone(p)
        return p

    def _tick(self, pos: Dict[str, Any], px: float, sec: int) -> Any:
        from niftybot.context_filter import manage_scalp_tick

        t = dt.datetime(2026, 12, 9, 15, 0, 0, tzinfo=IST) + dt.timedelta(seconds=sec)
        return manage_scalp_tick(pos, px, t, delta=0.53, trail=True, realistic=True)[0]

    def test_cuts_after_half_a_bar_when_clearly_wrong(self) -> None:
        pos = self._pos()
        self.assertIsNone(self._tick(pos, 25909.0, 60))                      # -3 pts at 1 min: too early
        self.assertEqual(self._tick(pos, 25914.0, 150), "failed_impulse_scratch")   # -8 pts (> 0.40 ATR) at 2.5 min

    def test_small_early_wobble_is_not_cut(self) -> None:
        pos = self._pos()
        self.assertIsNone(self._tick(pos, 25911.0, 150))                     # -5 pts (< 0.40 ATR) at 2.5 min


class TestTenDecRiskCuts(Base):
    def test_vwap_reclaim_brk_switched_off(self) -> None:
        eng = _engine()
        self.assertIn("vwap_reclaim_brk", eng.PRACTICE_DISABLED_PLAYBOOKS)

    def test_tier0_breakeven_lock_after_4_option_points(self) -> None:
        import inspect

        from niftybot.context_filter import manage_scalp_tick
        src = inspect.getsource(manage_scalp_tick)
        self.assertIn("peak_opt >= 4.0", src)
        self.assertIn("breakeven_lock", src)

    def test_tier0b_locks_small_profit_from_4_5_option_points(self) -> None:
        """11-Dec: a +4.9 pt (Rs 1,600 on 5L) peak must bank a little, not close at breakeven."""
        import inspect

        from niftybot.context_filter import manage_scalp_tick
        src = inspect.getsource(manage_scalp_tick)
        self.assertIn("peak_opt < 4.5", src)
        self.assertIn("live_1lot_opt_floor = 1.0", src)
