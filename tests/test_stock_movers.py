from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from niftybot.stock_movers import MIN_SCORE, analyse_symbol, rank


def _frame(day_moves: list[float], vol_today: float = 3000.0, vol_prior: float = 1000.0) -> pd.DataFrame:
    """Five sessions of 5-minute candles. day_moves = per-session % drift from open to close."""
    rows, idx = [], []
    price = 100.0
    for i, mv in enumerate(day_moves):
        day = pd.Timestamp("2026-12-07", tz="Asia/Kolkata") + pd.Timedelta(days=i)
        start = day + pd.Timedelta(hours=9, minutes=15)
        o = price
        c_end = o * (1 + mv / 100)
        for k, c in enumerate(np.linspace(o, c_end, 40)):
            hi, lo = max(c, o) * 1.0005, min(c, o) * 0.9995
            rows.append((c, hi, lo, c, vol_today if i == len(day_moves) - 1 else vol_prior))
            idx.append(start + pd.Timedelta(minutes=5 * k))
        price = c_end
    return pd.DataFrame(rows, index=pd.DatetimeIndex(idx), columns=["Open", "High", "Low", "Close", "Volume"])


class StockMoversTest(unittest.TestCase):
    def test_strong_uptrend_with_volume_is_a_buy_setup(self) -> None:
        r = analyse_symbol("AAA", _frame([0.1, -0.1, 0.2, 0.1, 1.5]))
        assert r is not None
        self.assertEqual(r["side"], "BUY")
        self.assertTrue(r["setup"])
        self.assertGreaterEqual(r["score"], MIN_SCORE)
        self.assertLess(r["stop"], r["price"])
        self.assertGreater(r["target"], r["price"])
        self.assertGreater(r["qty"], 0)

    def test_strong_downtrend_with_volume_is_a_sell_setup(self) -> None:
        r = analyse_symbol("BBB", _frame([0.1, -0.1, 0.2, 0.1, -1.5]))
        assert r is not None
        self.assertEqual(r["side"], "SELL")
        self.assertTrue(r["setup"])
        self.assertGreater(r["stop"], r["price"])
        self.assertLess(r["target"], r["price"])

    def test_flat_day_is_not_a_setup(self) -> None:
        r = analyse_symbol("CCC", _frame([0.1, -0.1, 0.2, 0.1, 0.02], vol_today=900.0))
        assert r is not None
        self.assertFalse(r["setup"])

    def test_thin_data_returns_none(self) -> None:
        self.assertIsNone(analyse_symbol("DDD", _frame([0.1, 0.1, 0.1, 0.1, 0.1]).tail(5)))
        self.assertIsNone(analyse_symbol("EEE", pd.DataFrame()))

    def test_rank_puts_setups_first_then_by_score(self) -> None:
        rows = [
            {"setup": False, "score": 5, "day_pct": 3.0},
            {"setup": True, "score": 4, "day_pct": 0.5},
            {"setup": True, "score": 6, "day_pct": 0.9},
        ]
        out = rank(rows)
        self.assertEqual([(r["setup"], r["score"]) for r in out], [(True, 6), (True, 4), (False, 5)])


if __name__ == "__main__":
    unittest.main()
