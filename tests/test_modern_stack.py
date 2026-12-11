"""Automated integration tests for the upgraded FastAPI + Pydantic + APScheduler + DuckDB/Parquet
+ React/TypeScript/Vite + Docker/systemd architecture."""
from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_HAS_MODERN_STACK = all(
    importlib.util.find_spec(mod) is not None
    for mod in ("fastapi", "pydantic", "apscheduler", "duckdb", "pyarrow", "httpx")
)

import os  # noqa: E402

os.environ["NIFTYBOT_TEST_MODE"] = "1"
import nifty50_bot as _b_mod  # noqa: E402

b: Any = _b_mod

if _HAS_MODERN_STACK:
    from fastapi.testclient import TestClient
    from niftybot.api_server import FRONTEND_DIST_DIR, create_app
    from niftybot.lakehouse import ParquetLakehouse
    from niftybot.scheduler import TradingScheduler
    from niftybot.worker_service import (
        check_worker_heartbeat_health,
        verify_live_worker_authorization,
        write_live_confirm_token,
    )


@unittest.skipUnless(_HAS_MODERN_STACK, "FastAPI/DuckDB/APScheduler optional stack not installed")
class TestModernStackUpgrade(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self._saved = {}
        for name in [
            "STATE_FILE", "TRADE_LOG", "KILL_FILE", "EVENTS_FILE", "DECISIONS_FILE",
            "LOCK_FILE", "DB_FILE", "HOLIDAY_FILE", "RISK_LOCK_FILE",
            "M5_POS_FILE", "M5_TRADES_FILE", "HIST5_DIR", "HIST1_DIR",
            "S1_LOG_FILE", "S1_BLOCKED_FILE",
            "S1_RETRAIN_LOG_FILE", "S1_SPEC_FREEZE_FILE", "FLOW_SNAPSHOT_FILE", "BOT_HEARTBEAT_FILE",
            "RISK_APPROVAL_LOCK_FILE", "RISK_RESERVATIONS_FILE",
        ]:
            self._saved[name] = getattr(b, name)
            b.rebind(**{name: self.tmp / name.lower()})
        b.reset_bot_watchdog_state()

    def tearDown(self) -> None:
        b.rebind(**self._saved)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_parquet_duckdb_lakehouse_sync_and_sql_rollups(self) -> None:
        # Seed scalp trades in SQLite ExecDB (one valid=1 in-session, one valid=0 after-hours), swing trades, and 1m candles
        b.ScalpPaper.seed_trades([
            {c: None for c in b.ScalpPaper.COLS}
            | {
                "kind": "signal", "side": "CALL", "entry_time": "2026-11-26 10:15:00",
                "exit_time": "2026-11-26 10:19:00", "regime": "UP", "option_pts": 8.5,
                "lots": 1, "rs": 552.0, "valid": 1,
            },
            {
                **{c: None for c in b.ScalpPaper.COLS},
                "kind": "manual", "side": "PUT", "entry_time": "2026-11-26 22:04:00",
                "exit_time": "2026-11-26 22:05:00", "regime": "DOWN", "option_pts": -2.0,
                "lots": 2, "rs": -260.0, "valid": 0,
            },
        ])

        pd.DataFrame([
            {c: "" for c in b.TRADE_COLS}
            | {"symbol": "TCS", "asset": "stock", "pnl": 820.0, "exit_time": "2026-11-26T14:30:00+05:30"},
        ]).to_csv(b.TRADE_LOG, index=False)

        b.HIST1_DIR.mkdir(parents=True, exist_ok=True)
        idx = pd.date_range("2026-11-26 09:15:00+05:30", periods=25, freq="1min")
        pd.DataFrame({
            "Open": 25000.0, "High": 25012.0, "Low": 24995.0, "Close": 25008.0, "Volume": 1000,
        }, index=idx).to_csv(b.HIST1_DIR / "NSEI.csv")

        lake = ParquetLakehouse(root=self.tmp / "parquet")
        counts = lake.sync_all(force=True)
        self.assertEqual(counts["scalp_trades"], 2)
        self.assertEqual(counts["swing_trades"], 1)
        self.assertEqual(counts["nifty_1m"], 25)

        rep = lake.summary()
        self.assertTrue(rep["ok"])
        self.assertIn("duckdb", rep["engine"])
        # Only valid=1 row should be included in SQL book rollup (manual valid=0 row excluded!)
        books = {r["book"]: r for r in rep["book_rollup"]}
        self.assertEqual(books["scalp_signal"]["total_rs"], 552.0)
        self.assertNotIn("scalp_manual", books)
        self.assertEqual(books["swing_stocks"]["total_rs"], 820.0)

        bars = lake.query_bars(tf="1m", limit=15)
        self.assertEqual(len(bars), 15)
        self.assertIn("vwap", bars[0])
        self.assertIn("ema20", bars[0])

        # Verify naive IST timestamps in NSEI.csv produce identical IST chart epochs (no +5h30m double-offset)
        idx_naive = pd.date_range("2026-11-26 09:15:00", periods=5, freq="1min")
        pd.DataFrame({
            "Open": 25000.0, "High": 25010.0, "Low": 24995.0, "Close": 25005.0, "Volume": 500,
        }, index=idx_naive).to_csv(b.HIST1_DIR / "NSEI.csv")
        lake.sync_all(force=True)
        naive_bars = lake.query_bars(tf="1m", limit=10)
        expected_t0 = int(datetime(2026, 11, 26, 9, 15, tzinfo=b.IST).timestamp()) + 19800
        self.assertEqual(naive_bars[0]["label"], "09:15")
        self.assertEqual(naive_bars[0]["time"], expected_t0)

        # Verify ExecDB context manager closes SQLite connection deterministically
        import sqlite3

        with b.ExecDB(b.DB_FILE) as db:
            db.event("-", "CTX_TEST", "ok")
        with self.assertRaises(sqlite3.ProgrammingError):
            db.con.execute("SELECT 1")

        # Verify rotate_csv_if_oversized rotates scalp_log.csv cleanly
        b.S1_LOG_FILE.write_text("time,price\n2026-11-26 09:16,25000\n" * 40)
        arch = b.rotate_csv_if_oversized(b.S1_LOG_FILE, datetime(2026, 11, 26, 10, 0, tzinfo=b.IST), max_bytes=100)
        self.assertIsNotNone(arch)
        self.assertTrue(arch.exists())
        self.assertFalse(b.S1_LOG_FILE.exists())

    def test_apscheduler_registers_and_runs_coalesced_jobs(self) -> None:
        sched = TradingScheduler()
        sched.configure_dashboard_jobs(
            step_fn=lambda: None,
            watchdog_fn=lambda: None,
            save_fn=lambda: None,
        )
        sched.start()
        try:
            st = sched.status()
            self.assertTrue(st["running"])
            self.assertEqual(st["engine"], "APScheduler")
            self.assertGreaterEqual(st["job_count"], 8)
            job_ids = {j["id"] for j in st["jobs"]}
            self.assertIn("bot_supervisor_watchdog", job_ids)
            self.assertIn("parquet_lakehouse_sync", job_ids)
            self.assertIn("december_holiday_calendar_reminder", job_ids)
            self.assertIn("daily_nse_fii_dii_sync", job_ids)
            self.assertIn("daily_archive_rotation", job_ids)
        finally:
            sched.shutdown()

    def test_fastapi_pydantic_endpoints_csrf_and_spa_serving(self) -> None:
        app = create_app(start_workers=False)
        tok = b._DASH["token"]
        with TestClient(app, base_url="http://127.0.0.1:8050") as client:
            # DNS rebinding protection: untrusted Host header is rejected with HTTP 400
            rebind_res = client.get("/api/state", headers={"Host": "evil.attacker-rebind.com"})
            self.assertEqual(rebind_res.status_code, 400)

            h = client.get("/health")
            self.assertIn(h.status_code, (200, 503))
            hj = h.json()
            self.assertEqual(hj["stack"], "fastapi+pydantic+apscheduler+duckdb+parquet")
            self.assertIn("portfolio", hj)

            s = client.get("/api/state")
            self.assertEqual(s.status_code, 200)
            self.assertEqual(s.headers.get("cache-control"), "no-store")
            self.assertEqual(json.loads(s.content)["token"], tok)

            rec = client.get("/api/reconcile")
            self.assertEqual(rec.status_code, 200)
            self.assertIn("paper_vs_backtest", rec.json())

            # Malformed ?day= query returns 422 instead of unhandled 500 ValueError
            bad_day = client.get("/api/reconcile?day=not-a-date")
            self.assertEqual(bad_day.status_code, 422)

            lk = client.get("/api/lakehouse")
            self.assertEqual(lk.status_code, 200)
            self.assertTrue(lk.json()["ok"])

            # CSRF & Same-Origin protection on POST routes
            self.assertEqual(client.post("/api/watchdog/resume", json={}).status_code, 403)
            self.assertEqual(
                client.post(
                    "/api/watchdog/resume",
                    headers={"X-Token": tok, "Origin": "http://evil.example.com"},
                    json={},
                ).status_code,
                403,
            )
            self.assertEqual(
                client.post(
                    "/api/watchdog/resume",
                    headers={"X-Token": tok, "Origin": "http://127.0.0.1:3000"},
                    json={},
                ).status_code,
                403,
            )

            # Pydantic schema validation rejects unknown actions with 422
            bad_schema = client.post(
                "/api/scalp/action",
                headers={"X-Token": tok},
                json={"action": "non_existent_action"},
            )
            self.assertEqual(bad_schema.status_code, 422)

            # Authenticated watchdog resume clears halted state
            b._BOT_WATCH_STATE["halted"] = True
            ok_res = client.post("/api/watchdog/resume", headers={"X-Token": tok}, json={})
            self.assertEqual(ok_res.status_code, 200)
            self.assertFalse(ok_res.json()["halted"])

            # Root route serves compiled React SPA (or HTML fallback)
            root_res = client.get("/")
            self.assertEqual(root_res.status_code, 200)
            self.assertIn("NIFTY 50", root_res.text)

    def test_deployment_and_frontend_bundle_artifacts_exist(self) -> None:
        for rel in (
            ".github/workflows/ci.yml",
            "pyproject.toml",
            "Dockerfile",
            "docker-compose.yml",
            "deploy/systemd/niftybot-api.service",
            "deploy/systemd/niftybot-worker.service",
            "deploy/systemd/niftybot-worker.timer",
            "frontend/package.json",
            "frontend/playwright.config.ts",
            "frontend/src/App.tsx",
            "frontend/src/gates.ts",
            "frontend/src/gates.test.ts",
            "frontend/src/components/PriceChart.tsx",
            "frontend/src/workspaces/TradeWorkspace.tsx",
            "frontend/src/workspaces/OptionsWorkspace.tsx",
            "frontend/src/workspaces/SwingWorkspace.tsx",
            "frontend/src/workspaces/QuantWorkspace.tsx",
        ):
            self.assertTrue((ROOT / rel).exists(), f"Missing {rel}")
        ci_src = (ROOT / ".github/workflows/ci.yml").read_text() + "\n" + (ROOT / "scripts/run_tests.sh").read_text()
        for required_step in (
            "ruff",
            "mypy",
            "unittest discover -s tests",
            "npm --prefix frontend test",
            "npm --prefix frontend run build",
            "npm --prefix frontend run test:e2e",
        ):
            self.assertIn(required_step, ci_src)
        pw_src = (ROOT / "frontend/playwright.config.ts").read_text()
        self.assertIn("process.env.CI", pw_src)

        import niftybot
        expected_explicit = {
            "config", "logs", "indicators", "state", "engine_ops", "engine",
            "scalp_engine", "governance", "portfolio_risk", "docgen", "watchdog",
            "schemas", "lakehouse", "scheduler", "api_server", "worker_service",
        }
        self.assertTrue(expected_explicit.issubset(niftybot.EXPLICIT_IMPORT_MODULES))
        for mod_name in expected_explicit:
            mod_src = (ROOT / "niftybot" / f"{mod_name}.py").read_text()
            self.assertNotIn("import *", mod_src, f"{mod_name}.py still has wildcard import")
        app_src = (ROOT / "frontend/src/App.tsx").read_text()
        chart_src = (ROOT / "frontend/src/components/PriceChart.tsx").read_text()
        self.assertLess(len(app_src.splitlines()), 700)  # App.tsx shell (header, sidebar, routing) after the Dec-2026 redesign
        self.assertIn("https://www.tradingview.com/", app_src)
        self.assertIn("https://www.tradingview.com/", chart_src)
        if (FRONTEND_DIST_DIR / "index.html").exists():
            dist_html = (FRONTEND_DIST_DIR / "index.html").read_text()
            self.assertIn("/assets/", dist_html)

    def test_dotenv_gitignored_and_live_worker_guard(self) -> None:
        gi = (ROOT / ".gitignore").read_text().splitlines()
        self.assertIn(".env", gi)
        self.assertIn("*.env", gi)

        # Paper mode needs no confirmation
        verify_live_worker_authorization(live=False, auto=True, env={}, data_dir=self.tmp)

        day1 = date(2026, 11, 26)
        day2 = date(2026, 11, 27)

        # Sticky NIFTYBOT_LIVE_CONFIRM=YES in .env WITHOUT dated LIVE_CONFIRMED_YYYY-MM-DD file is refused!
        with self.assertRaises(PermissionError):
            verify_live_worker_authorization(
                live=True,
                auto=False,
                env={"NIFTYBOT_LIVE_CONFIRM": "YES", "ANGEL_STATIC_IP": "203.0.113.10"},
                public_ip_fn=lambda: "203.0.113.10",
                data_dir=self.tmp,
                today=day1,
                platform_name="linux",
            )

        # Create dated confirmation file for 2026-11-26
        tok_file = write_live_confirm_token(self.tmp, today=day1)
        self.assertEqual(tok_file.name, "LIVE_CONFIRMED_2026-11-26")

        # Point 26: On macOS ('darwin'), live worker is refused if ANY pre-market Mac readiness check fails!
        with self.assertRaises(PermissionError):
            verify_live_worker_authorization(
                live=True,
                auto=False,
                env={"ANGEL_STATIC_IP": "203.0.113.10"},
                public_ip_fn=lambda: "203.0.113.10",
                data_dir=self.tmp,
                today=day1,
                platform_name="darwin",
                mac_readiness_fn=lambda **_kw: {
                    "ok": False,
                    "failed": ["charger_connected", "caffeinate_running"],
                    "checks": {
                        "charger_connected": {"ok": False, "detail": "running on Battery Power"},
                        "caffeinate_running": {"ok": False, "detail": "caffeinate is NOT running"},
                    },
                },
            )

        # Point 26: On macOS ('darwin'), live worker passes ONLY when all 6 Mac readiness checks pass + dated token + static IP!
        verify_live_worker_authorization(
            live=True,
            auto=False,
            env={"ANGEL_STATIC_IP": "203.0.113.10"},
            public_ip_fn=lambda: "203.0.113.10",
            data_dir=self.tmp,
            today=day1,
            platform_name="darwin",
            mac_readiness_fn=lambda **_kw: {"ok": True, "failed": [], "checks": {}},
        )

        # --live + --auto is unconditionally forbidden even with valid token file
        with self.assertRaises(PermissionError):
            verify_live_worker_authorization(
                live=True,
                auto=True,
                env={"ANGEL_STATIC_IP": "203.0.113.10"},
                public_ip_fn=lambda: "203.0.113.10",
                data_dir=self.tmp,
                today=day1,
                platform_name="linux",
            )

        # Mismatched or missing static IP is refused
        with self.assertRaises(PermissionError):
            verify_live_worker_authorization(
                live=True,
                auto=False,
                env={"ANGEL_STATIC_IP": "203.0.113.10"},
                public_ip_fn=lambda: "198.51.100.99",
                data_dir=self.tmp,
                today=day1,
                platform_name="linux",
            )

        # Matching static IP + Linux VPS + today's LIVE_CONFIRMED_2026-11-26 passes on day1
        verify_live_worker_authorization(
            live=True,
            auto=False,
            env={"ANGEL_STATIC_IP": "203.0.113.10"},
            public_ip_fn=lambda: "203.0.113.10",
            data_dir=self.tmp,
            today=day1,
            platform_name="linux",
        )

        # Next day (2026-11-27), yesterday's LIVE_CONFIRMED_2026-11-26 automatically expires and is refused!
        with self.assertRaises(PermissionError):
            verify_live_worker_authorization(
                live=True,
                auto=False,
                env={"ANGEL_STATIC_IP": "203.0.113.10"},
                public_ip_fn=lambda: "203.0.113.10",
                data_dir=self.tmp,
                today=day2,
                platform_name="linux",
            )

        # Worker Docker healthcheck verifies bot_heartbeat.json age during market hours
        hb_file = self.tmp / "hb.json"
        open_ep = datetime(2026, 11, 26, 11, 0, 0, tzinfo=b.IST).timestamp()
        self.assertFalse(check_worker_heartbeat_health(hb_file, now_ts=open_ep)[0])
        hb_file.write_text(json.dumps({"pid": 1234, "status": "running", "ts": open_ep - 20.0}))
        self.assertTrue(check_worker_heartbeat_health(hb_file, now_ts=open_ep)[0])
        hb_file.write_text(json.dumps({"pid": 1234, "status": "running", "ts": open_ep - 250.0}))
        self.assertFalse(check_worker_heartbeat_health(hb_file, now_ts=open_ep)[0])

        # Unhealthy probes send a deduplicated CRITICAL alert and signal hung PID on strike >= 3
        alerts: list[tuple[str, str]] = []
        signals_sent: list[tuple[int, int]] = []
        for i in range(3):
            ok_i, _ = check_worker_heartbeat_health(
                hb_file,
                now_ts=open_ep + i * 20.0,
                notify_on_unhealthy=True,
                recover_hung_pid=True,
                alert_fn=lambda m, lv: alerts.append((m, lv)),
                kill_fn=lambda pid, sig: signals_sent.append((pid, int(sig))),
            )
            self.assertFalse(ok_i)
        # Deduplicated within 10-minute cooldown -> exactly 1 alert across 3 20s probes
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0][1], "CRITICAL")
        # Strike 3 sends SIGTERM to hung PID 1234 so Docker restart: on-failure:3 respawns it
        self.assertEqual(len(signals_sent), 1)
        self.assertEqual(signals_sent[0][0], 1234)
        # Healthy heartbeat resets strike counter cleanly
        hb_file.write_text(json.dumps({"pid": 1234, "status": "running", "ts": open_ep + 55.0}))
        self.assertTrue(
            check_worker_heartbeat_health(hb_file, now_ts=open_ep + 60.0, notify_on_unhealthy=True)[0]
        )

        # Historical NSE holidays (2019-2025) shift backtest weekly expiry flags automatically
        # e.g. Thursday 2023-01-26 (Republic Day) shifts weekly expiry to Wednesday 2023-01-25
        exp_flags = b.s1_is_expiry(b.np.array(["2023-01-25", "2023-01-26"], dtype="datetime64[D]"))
        self.assertEqual(exp_flags.tolist(), [1.0, 0.0])
        # Single web server: duplicate ThreadingHTTPServer retired from dashboard.py
        dash_src = (ROOT / "niftybot" / "dashboard.py").read_text()
        self.assertNotIn("ThreadingHTTPServer", dash_src)


if __name__ == "__main__":
    unittest.main()
