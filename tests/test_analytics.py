from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from niftybot.analytics import build_performance_analytics


class TestPerformanceAnalytics(unittest.TestCase):
    def test_build_performance_analytics_aggregates_books_and_telemetry(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "trading.db"
            con = sqlite3.connect(str(db))
            con.execute(
                """
                CREATE TABLE scalp_trades (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    kind TEXT, side TEXT, entry_time TEXT, exit_time TEXT,
                    entry REAL, exit REAL, reason TEXT, nifty_pts REAL,
                    option_pts REAL, rs_lot REAL, regime TEXT, ev REAL,
                    lots REAL, premium REAL, used REAL, rs REAL,
                    config_id TEXT, quality_score REAL, fill_ratio REAL,
                    slippage_pts REAL, spread_pts REAL, valid INTEGER,
                    vwap_dist_atr REAL, entry_iv REAL, iv_chg REAL,
                    peak_opt_pts REAL, peak_rs REAL, capture_pct REAL, trigger TEXT
                )
                """
            )
            con.execute(
                """
                CREATE TABLE events (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT, order_id TEXT, event TEXT, detail TEXT,
                    prev_hash TEXT, hash TEXT
                )
                """
            )
            rows = [
                ("practice", "CALL", "2026-12-08 09:35:00", "2026-12-08 09:38:44", 25957.9, 25945.15,
                 "broker_sl_fill", -12.75, -7.7, -503.0, "UP", 1.2, 5.0, 67.15, 21823.0, -2516.0, "orb_breakout"),
                ("practice", "CALL", "2026-12-08 09:57:09", "2026-12-08 10:00:58", 25971.65, 25986.4,
                 "broker_target_fill", 14.75, 7.2, 466.0, "VOLATILE", 1.5, 2.0, 70.60, 9178.0, 2330.0, "momentum_impulse"),
                ("signal", "CALL", "2026-12-08 10:10:00", "2026-12-08 10:15:00", 26000.0, 26030.0,
                 "profit_trail", 30.0, 15.0, 975.0, "UP", 2.1, 5.0, 80.0, 26000.0, 4875.0, "signal"),
                ("shadow", "PUT", "2026-12-08 13:20:00", "2026-12-08 13:20:21", 25987.05, 26002.25,
                 "stop", 36.6, 18.3, 1191.0, "VOLATILE", -2.1, 5.0, 75.0, 24375.0, 5957.0, "rejected_pullback_dn"),
            ]
            con.executemany(
                """
                INSERT INTO scalp_trades (
                    kind, side, entry_time, exit_time, entry, exit, reason, nifty_pts,
                    option_pts, rs_lot, regime, ev, lots, premium, used, rs, trigger
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                rows,
            )
            con.execute(
                "INSERT INTO events (ts, order_id, event, detail) VALUES (?,?,?,?)",
                ("2026-12-08 09:57:09", "O1", "LIVE_SCALP_TARGET_PLACED", "{}"),
            )
            con.execute(
                "INSERT INTO events (ts, order_id, event, detail) VALUES (?,?,?,?)",
                ("2026-12-08 10:00:58", "O1", "LIVE_SCALP_TARGET_FILLED_AT_BROKER", "{}"),
            )
            con.commit()
            con.close()

            rep = build_performance_analytics(db_path=db, days=0)
            self.assertEqual(rep["modes"]["real"]["summary"]["trades"], 2)
            self.assertEqual(rep["modes"]["real"]["summary"]["net_rs"], -186.0)
            # Unified Paper Mode merges signal + practice + shadow (all 4 trades)
            self.assertEqual(rep["modes"]["paper"]["summary"]["trades"], 4)
            self.assertEqual(rep["modes"]["paper"]["summary"]["net_rs"], 10646.0)
            self.assertGreater(rep["modes"]["paper"]["summary"]["expectancy_rs"], 0)
            self.assertEqual(rep["summary"]["practice"]["trades"], 2)
            self.assertEqual(rep["summary"]["shadow"]["trades"], 1)
            self.assertEqual(rep["protection_telemetry"]["target_placed"], 1)
            self.assertEqual(rep["protection_telemetry"]["target_filled"], 1)
            self.assertEqual(rep["protection_telemetry"]["volatile_trades"], 2)
            self.assertEqual(len(rep["modes"]["paper"]["equity_curve"]), 4)
