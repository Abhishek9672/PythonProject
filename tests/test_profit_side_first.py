"""PROFIT-SIDE-FIRST: the bot decides which side (CALL/PUT) makes money after LIVE costs before any entry,
the manual ticket can only take that side, and option entries must pay for spread + charges + time decay."""
from __future__ import annotations

import unittest

from tests.helpers import Base, b, profit_reading


def _reading(call_ev: float, put_ev: float, best: str, cost: float = 2.0, call_ww: bool = False,
             put_ww: bool = False) -> dict:
    return {
        "best": best, "cost_pts": cost, "thr": 0.0, "thr_sides": {"CALL": 0.0, "PUT": 0.0},
        "atr_pts": 10.0, "delta": 0.5, "ev_best": call_ev if best == "CALL" else put_ev,
        "setup": {"hold": 10, "target_pts": 40.0, "stop_pts": 20.0},
        "sides": {"CALL": {"ev": call_ev, "p_win": 0.6, "blocked_wrong_way": call_ww},
                  "PUT": {"ev": put_ev, "p_win": 0.55, "blocked_wrong_way": put_ww}},
    }


class TestProfitSideFirst(Base):
    def test_switches_to_put_when_ce_spread_eats_the_call_edge(self):
        # Model (model cost 2.0) likes CALL +1.0 vs PUT +0.8; live CE cost 4.0 -> CALL -1.0, PUT stays +0.8
        R = _reading(1.0, 0.8, "CALL")
        M = {"setups_by_side": {"PUT": {"hold": 10, "tx": 4.0, "ts": 2.0}}, "setup": {"hold": 10, "tx": 4.0, "ts": 2.0}}
        out = b.s1_profit_side_select(R, M, {"CALL": 4.0, "PUT": 2.0}, side_margin=0.25)
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["side"], "PUT")
        self.assertEqual(R["best"], "PUT")
        self.assertEqual(R["side_switched_from"], "CALL")
        self.assertAlmostEqual(R["ev_live"], 0.8)
        self.assertAlmostEqual(out["ev_live_by_side"]["CALL"], -1.0)

    def test_no_trade_when_neither_side_profitable_after_live_costs(self):
        R = _reading(0.4, 0.1, "CALL")
        out = b.s1_profit_side_select(R, None, {"CALL": 3.0, "PUT": 3.0})
        self.assertFalse(out["ok"])
        self.assertTrue(any("no profitable side" in r for r in out["reasons"]), out["reasons"])

    def test_wrong_way_side_never_chosen_even_if_higher_ev(self):
        R = _reading(3.0, 1.0, "PUT", call_ww=True)
        out = b.s1_profit_side_select(R, None, {"CALL": 2.0, "PUT": 2.0})
        self.assertEqual(out["side"], "PUT")
        # ...and the model's stronger (but forbidden) CALL edge is a conflict -> no PUT entry either
        self.assertFalse(out["ok"])
        R2 = _reading(0.2, 1.5, "PUT", call_ww=True)
        out2 = b.s1_profit_side_select(R2, None, {"CALL": 2.0, "PUT": 2.0})
        self.assertTrue(out2["ok"])
        self.assertEqual(out2["side"], "PUT")

    def test_side_margin_required_over_the_other_side(self):
        R = _reading(1.0, 0.9, "CALL")
        out = b.s1_profit_side_select(R, None, {"CALL": 2.0, "PUT": 2.0}, side_margin=0.25)
        self.assertFalse(out["ok"])
        self.assertTrue(any("beats PUT by only" in r for r in out["reasons"]), out["reasons"])

    def test_unexecutable_quote_side_excluded(self):
        R = _reading(2.0, 1.0, "CALL")
        out = b.s1_profit_side_select(R, None, {"CALL": 2.0, "PUT": 2.0}, exclude=["CALL"])
        self.assertEqual(out["side"], "PUT")

    def test_manual_profit_check_rules(self):
        self.assertEqual(b.s1_manual_profit_check(None, "CALL")[0], "no_profit_side")
        R = profit_reading("PUT")
        self.assertIsNone(b.s1_manual_profit_check(R, "PUT"))
        code, msg = b.s1_manual_profit_check(R, "CALL")
        self.assertEqual(code, "wrong_side")
        self.assertIn("picks PUT", msg)
        bad = profit_reading("PUT", ok=False, reasons=["EVENT GATE: RBI policy in 10m"])
        code, msg = b.s1_manual_profit_check(bad, "PUT")
        self.assertEqual(code, "no_profit_side")
        self.assertIn("RBI", msg)

    def test_option_net_reward_risk_counts_spread_and_charges(self):
        rw, rk, rr = b.option_net_reward_risk(200.0, 230.0, 185.0, 65)
        self.assertLess(rw, 30.0 * 65)          # haircut by exit half-spread & charges
        self.assertGreater(rk, 15.0 * 65)       # loss grows by charges
        self.assertLess(rr, 2.0)
        rw2, _, rr2 = b.option_net_reward_risk(200.0, 201.0, 185.0, 65)
        self.assertLess(rw2, 0)                 # a tiny target is a loss after costs -> must be refused
        self.assertLess(rr2, 0)

    def test_m5_option_call_charges_time_decay(self):
        ev = {"n": 500, "skill_pct": 5.0}
        _, _, info_n = b.m5_option_call(0.40, ev, 40.0, None)
        _, _, info_e = b.m5_option_call(0.40, ev, 40.0, None, is_expiry=True)
        self.assertGreater(info_e["cost_pts"], info_n["cost_pts"] + 1.5)


if __name__ == "__main__":
    unittest.main()
