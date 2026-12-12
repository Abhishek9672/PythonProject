"""Simple exit for real-money scalps: fixed stop, trail after +15 pts giving back 40%, 30-minute limit."""
from __future__ import annotations

import datetime as dt
import unittest

from niftybot import simple_exit
from niftybot.context_filter import manage_scalp_tick

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
T0 = dt.datetime(2026, 12, 14, 10, 0, tzinfo=IST)
CFG = {"mode": "simple", "stop_pts": 30.0, "trail_arm_pts": 15.0, "trail_giveback": 0.40, "max_hold_min": 30.0}


def _pos(side: str = "CALL", entry: float = 26000.0) -> dict:
    sg = 1 if side == "CALL" else -1
    pos = {"side": side, "sg": sg, "entry": entry, "stop": entry - sg * 12.0, "init_stop": entry - sg * 12.0,
           "stop_pts": 12.0, "target_pts": 30.0, "cost": 1.5, "lots": 1, "delta": 0.5, "kind": "practice",
           "live_opened": True, "risk_rs": 1100.0, "exit_by": "2026-12-14 10:20:00", "premium": 120.0}
    simple_exit.arm(pos, T0, CFG)
    return pos


class SimpleExitTests(unittest.TestCase):
    def test_arm_sets_wide_stop_and_time_limit(self) -> None:
        p = _pos()
        self.assertEqual(p["stop"], 25970.0)
        self.assertEqual(p["simple_exit_by"], "2026-12-14 10:30:00")
        self.assertTrue(simple_exit.applies(p))
        put = _pos("PUT")
        self.assertEqual(put["stop"], 26030.0)

    def test_time_limit_never_passes_1510(self) -> None:
        p = {"sg": 1, "entry": 26000.0}
        simple_exit.arm(p, T0.replace(hour=14, minute=55), CFG)
        self.assertEqual(p["simple_exit_by"], "2026-12-14 15:10:00")

    def test_stop_hit(self) -> None:
        p = _pos()
        self.assertIsNone(simple_exit.tick(p, 25975.0, T0 + dt.timedelta(minutes=1), CFG))
        self.assertEqual(simple_exit.tick(p, 25969.0, T0 + dt.timedelta(minutes=2), CFG), "stop")

    def test_trail_arms_at_15_and_keeps_60_percent(self) -> None:
        p = _pos()
        self.assertIsNone(simple_exit.tick(p, 26010.0, T0, CFG))
        self.assertEqual(p["stop"], 25970.0)                # not armed below +15
        self.assertIsNone(simple_exit.tick(p, 26020.0, T0, CFG))
        self.assertEqual(p["stop"], 26012.0)                # +20 best, keep 60% = +12
        self.assertEqual(simple_exit.tick(p, 26011.0, T0, CFG), "profit_trail")

    def test_trail_for_put_and_stop_only_moves_up(self) -> None:
        p = _pos("PUT")
        simple_exit.tick(p, 25975.0, T0, CFG)              # +25 for a PUT
        self.assertEqual(p["stop"], 25985.0)                # keep +15
        simple_exit.tick(p, 25990.0, T0, CFG)               # pulls back, stop does not loosen
        self.assertEqual(p["stop"], 25985.0)

    def test_time_exit(self) -> None:
        p = _pos()
        self.assertEqual(simple_exit.tick(p, 26005.0, T0 + dt.timedelta(minutes=30), CFG), "time")

    def test_manage_scalp_tick_uses_simple_exit_and_skips_other_rules(self) -> None:
        p = _pos()
        # +8 pts would arm the strategy's profit shield; the simple exit leaves the stop alone
        why, _, _ = manage_scalp_tick(p, 26008.0, T0 + dt.timedelta(minutes=1))
        self.assertIsNone(why)
        self.assertEqual(p["stop"], 25970.0)
        # far past the strategy's own 20-minute exit_by, still inside the 30-minute limit: no exit
        why, _, _ = manage_scalp_tick(p, 26001.0, T0 + dt.timedelta(minutes=25))
        self.assertIsNone(why)
        why, _, _ = manage_scalp_tick(p, 25960.0, T0 + dt.timedelta(minutes=26))
        self.assertEqual(why, "stop")

    def test_positions_without_the_flag_keep_strategy_exits(self) -> None:
        self.assertFalse(simple_exit.applies({"side": "CALL"}))
        self.assertFalse(simple_exit.applies(None))

    def test_defaults(self) -> None:
        s = simple_exit.settings()
        self.assertEqual((s["mode"], s["stop_pts"], s["trail_arm_pts"], s["trail_giveback"], s["max_hold_min"]),
                         ("simple", 30.0, 15.0, 0.40, 30.0))


if __name__ == "__main__":
    unittest.main()
