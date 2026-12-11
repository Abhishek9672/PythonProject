"""Isolated real-stack FastAPI + ScalpEngine server fixture for Playwright E2E tests.

Runs in an ephemeral temp directory with a deterministic NSE market-hours clock
(2026-11-26 10:30:00 IST) so Playwright exercises the real compiled React SPA,
CSRF token headers, Pydantic validation, cross-process risk locks, and order ticket gates."""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import uvicorn
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import nifty50_bot as _nb_mod  # noqa: E402
from niftybot.api_server import create_app  # noqa: E402

nb: Any = _nb_mod


class ScenarioRequest(BaseModel):
    scenario: str = ""


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="niftybot_e2e_"))
    for name in [
        "STATE_FILE", "TRADE_LOG", "KILL_FILE", "EVENTS_FILE", "DECISIONS_FILE",
        "LOCK_FILE", "DB_FILE", "HOLIDAY_FILE", "RISK_LOCK_FILE",
        "M5_POS_FILE", "M5_TRADES_FILE", "HIST5_DIR", "HIST1_DIR",
        "S1_LOG_FILE", "S1_BLOCKED_FILE",
        "S1_RETRAIN_LOG_FILE", "S1_SPEC_FREEZE_FILE", "FLOW_SNAPSHOT_FILE", "BOT_HEARTBEAT_FILE",
        "RISK_APPROVAL_LOCK_FILE", "RISK_RESERVATIONS_FILE",
    ]:
        nb.rebind(**{name: tmp / name.lower()})

    # The paper ticket trades the standard 5 lots; the live app raises capital to 100k x paper_lots for that (api_server).
    nb.CFG.risk.capital = max(float(nb.CFG.risk.capital), 500_000.0)

    sim_clock = {"now": datetime(2026, 11, 26, 10, 30, 0, tzinfo=nb.IST)}
    eng = nb.ScalpEngine(nb.DataFeed(), enforce_prod=False, clock_fn=lambda: sim_clock["now"])
    eng.status = "ready"
    eng.M = {
        "ok": True,
        "version": "s1-v3",
        "days": 1200,
        "first": "2021-01-01",
        "last": "2026-11-25",
        "trained": "2026-11-26 09:00",
        "thr": 0.5,
        "cost_pts": 1.6,
        "delta": 0.5,
        "features": ["f1", "f2"],
        "setup": {"hold": 15, "tx": 5.0, "ts": 2.5},
        "gate": {"ok": False, "why": "DSR 0.348 < 0.95 (shadow)"},
        "validation": {"purge_bars": 30, "embargo_days": 1, "folds": 12},
        "report": {"selection": {}, "holdout": {}, "direction": {}, "by_regime": {}, "bias_audit": {}},
    }
    sample_r = {
        "bar": "10:30",
        "price": 25000.0,
        "vwap": 24992.0,
        "atr_pts": 10.0,
        "regime": "UP",
        "signal": "WAIT",
        "best": "CALL",
        "ev_best": 0.85,
        "ev_live": 0.85,
        "ev_rs_lot": 55,
        "cost_pts": 1.6,
        "live_cost_pts": 1.6,
        "cost_src": "live",
        "delta": 0.5,
        "conviction": 64,
        "latency_ms": 0.8,
        "why": [],
        "next1": {"p_up": 0.58, "move_pts": 8.0},
        "sides": {
            "CALL": {"p_win": 0.58, "ev": 0.85, "exp_nifty_pts": 4.9},
            "PUT": {"p_win": 0.42, "ev": -1.8, "exp_nifty_pts": -0.4},
        },
        "setup": {"hold": 15, "target_pts": 35.0, "stop_pts": 18.0},
        "quality": {"ok": True, "score": 72, "min_score": 55},
        # manual ticket is only enabled on the side the live profit gate picks (s1_manual_profit_check)
        "profit_gate": {"side": "CALL", "ok": True, "reasons": [], "ev_live": 0.85,
                        "ev_live_by_side": {"CALL": 0.85, "PUT": -1.8}},
        "quote": {"ok": True, "strike": 25000, "leg": "CE", "bid": 150.0, "ask": 151.0, "spread_pts": 1.0},
    }
    eng.conf_R = dict(sample_r)
    eng.live_R = dict(sample_r)
    eng.on_tick(25000.0, "nse", sim_clock["now"].timestamp())

    nb._ACTIVE_SCALP = eng
    nb._dash_set(status="live (e2e)", error=None)
    nb._scalp_set(eng.state())

    app = create_app(start_workers=False)

    @app.get("/api/_e2e/ready")
    def get_e2e_ready() -> Dict[str, Any]:
        return {"ok": True}

    @app.post("/api/_e2e/scenario")
    def set_e2e_scenario(payload: ScenarioRequest) -> Dict[str, Any]:
        scen = payload.scenario
        if scen == "kill_switch":
            eng.last_manual_ts = 0.0
            nb.KILL_FILE.write_text("STOP\n")
        elif scen == "clear_gates":
            eng.last_manual_ts = 0.0
            nb.KILL_FILE.unlink(missing_ok=True)
            nb.RISK_LOCK_FILE.unlink(missing_ok=True)
        nb._scalp_set(eng.state())
        return {"ok": True, "scenario": scen}

    port = int(os.environ.get("E2E_PORT", "8059"))
    try:
        uvicorn.run(app, host="127.0.0.1", port=port, log_level="error", access_log=False)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
