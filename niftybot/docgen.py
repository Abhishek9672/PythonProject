"""Code-generated specification & live parameter documentation (explicit-import module).

Eliminates architecture drift by introspecting actual version, test count, features,
production vs research rules, and trained walk-forward / holdout metrics directly from code & disk."""
from __future__ import annotations

import re
import unittest
from pathlib import Path
from typing import Any, Optional, Tuple

from . import config as _cfg
from . import governance as _gov
from . import scalp as _sc
from .sizing import nifty_lot_size

DOCS_FILE = _cfg.ROOT_DIR / "docs" / "SYSTEM_SPEC.md"
README_FILE = _cfg.ROOT_DIR / "README.md"
_README_START = "<!-- AUTO-DOC:START -->"
_README_END = "<!-- AUTO-DOC:END -->"


def count_project_tests() -> int:
    """Discover and count the exact number of unittest test methods in tests/."""
    tests_dir = _cfg.ROOT_DIR / "tests"
    if not tests_dir.exists():
        return 0
    try:
        suite = unittest.defaultTestLoader.discover(str(tests_dir))
        return int(suite.countTestCases())
    except Exception:
        total = 0
        for f in sorted(tests_dir.glob("test_*.py")):
            total += sum(1 for line in f.read_text().splitlines() if line.lstrip().startswith("def test_"))
        return total


def generate_system_docs(out_path: Optional[Path] = None) -> Tuple[Path, str]:
    """Generate markdown specification directly from live runtime config, saved model, and test suite."""
    target = out_path or DOCS_FILE
    target.parent.mkdir(parents=True, exist_ok=True)

    sc_any: Any = _sc
    gov_any: Any = _gov
    M = sc_any.s1_load_saved() or {}
    prod_cfg = gov_any.PROD_SCALP_CONFIG
    res_cfg = gov_any.RESEARCH_SCALP_CONFIG
    cfg_id = gov_any.s1_config_fingerprint(M, prod_cfg)
    n_tests = count_project_tests()
    is_live = bool(_cfg.IS_LIVE)
    mode_str = "LIVE BROKER" if is_live else "PAPER SIMULATION"
    lat = gov_any.LATENCY.snapshot()
    s1_ver = sc_any.S1_VERSION
    s1_feats = sc_any.S1_FEATURES
    s1_rules = sc_any.S1_RULES
    s1_setups = sc_any.S1_SETUPS
    s1_ev_grid = sc_any.S1_EV_GRID

    def _lat_row(name: str, key: str) -> str:
        s = lat.get(key) or {}
        if not s.get("n"):
            return f"| {name} | unmeasured (0 samples in current process) | — | — | — |"
        return f"| {name} | {s['n']} | {s['p50_ms']} ms | {s['p95_ms']} ms | {s['p99_ms']} ms |"

    rp = M.get("report") or {}
    sel = rp.get("selection") or {}
    hold = rp.get("holdout") or {}
    bias = rp.get("bias_audit") or {}
    val = M.get("validation") or {}
    gate = M.get("gate") or {}
    cap = float(_cfg.CFG.risk.capital)

    md = f"""# NIFTY 50 Bot & 1-Minute Scalper — Auto-Generated System Specification

> **Auto-Generated Document**: Built directly by `niftybot.docgen.generate_system_docs()` (`python nifty50_bot.py docs`). Do not edit manually; all numbers reflect live code constants, saved model artifacts, and discovered unit tests.

## 1. Runtime & Provenance Summary

| Parameter | Live Code Value |
| :--- | :--- |
| **Execution Mode** | `{mode_str}` (`IS_LIVE = {is_live}`) |
| **Backend Tech Stack** | `FastAPI` + `Pydantic v2` + `APScheduler` + `DuckDB / ZSTD Parquet` (`uv` / `ruff` / `mypy`) |
| **Frontend Tech Stack** | `React 18` + `TypeScript` + `Vite` + `Lightweight Charts` + `TanStack Query` (4 Workspaces) |
| **Deployment Targets** | Multi-stage `Dockerfile` + `docker-compose.yml` + `systemd` (`niftybot-api` & `niftybot-worker` + `timer`) |
| **Git Commit SHA** | `{gov_any.git_head_commit()}` |
| **Scalper Model Version** | `{s1_ver}` · Active TF `{M.get('tf', sc_any.S1_DEFAULT_TF)}` · Spec ID `{M.get('spec_id', sc_any.s1_spec_hash())}` |
| **Production Config Fingerprint** | `{cfg_id}` |
| **1-Minute Feature Count** | `{len(s1_feats)}` strictly causal features |
| **Discovered Automated Tests** | `{n_tests}` unit & integration tests |
| **Paper Capital & Lot Size** | `₹{cap:,.0f}` · Lot `{nifty_lot_size()}` |
| **Go-Live Statistical Gate** | `Holdout >= {s1_rules['min_hold_trades']} trades` · `DSR >= {res_cfg['min_dsr_prob']}` · `95% CI > 0` |
| **Practice Stream Status** | `RESEARCH-ONLY` (`practice_research_only = {res_cfg['practice_research_only']}`) — never an execution candidate |

## 2. Purged Walk-Forward & Selection-Bias Audit

| Metric | Value |
| :--- | :--- |
| **Trained Model Status** | `{'READY' if M.get('ok') else 'NOT TRAINED'}` (`{M.get('days', 0)}` days: `{M.get('first', '—')} .. {M.get('last', '—')}`) |
| **Purge & Embargo Window** | Purge `{val.get('purge_bars', res_cfg['purge_bars'])}` bars (`>= max hold`) · Embargo `{val.get('embargo_days', res_cfg['embargo_days'])}` session(s) |
| **Selected Bracket & EV Hurdle** | Hold `{M.get('setup', {}).get('hold', '—')}m` · Target `{M.get('setup', {}).get('tx', '—')}× ATR` · Stop `{M.get('setup', {}).get('ts', '—')}× ATR` · `EV >= {M.get('thr', '—')} pts` |
| **Selection Period (`{sel.get('days', 0)}`d)** | `{sel.get('trades', 0)}` trades · Win `{sel.get('win_pct', '—')}%` · Avg `{sel.get('avg_pts', '—')} pts` · PF `{sel.get('profit_factor', '—')}` |
| **Untouched Holdout (`{hold.get('days', 0)}`d)** | `{hold.get('trades', 0)}` trades · Win `{hold.get('win_pct', '—')}%` · Avg `{hold.get('avg_pts', '—')} pts` · **PF `{hold.get('profit_factor', '—')}`** |
| **Grid Trials Corrected (`N`)** | `{bias.get('n_trials', len(s1_setups) * len(s1_ev_grid))}` (`{len(s1_setups)}` setups × `{len(s1_ev_grid)}` EV hurdles) |
| **Deflated Sharpe Probability (DSR)** | `{bias.get('dsr_prob', '—')}` (per-trade SR `{bias.get('sr_per_trade', '—')}` vs null max hurdle `{bias.get('sr0_hurdle', '—')}`) |
| **Prob. of Backtest Overfitting (PBO)** | `{bias.get('pbo_pct', '—')}%` |
| **Holdout Block-Bootstrap 95% CI** | `{bias.get('holdout_ci95_pts', ['—', '—'])}` option pts/trade (`P(>0) = {bias.get('boot_prob_pos', '—')}`) |
| **Production Gate Verdict** | `{'EDGE PROVEN' if gate.get('ok') else 'SHADOW ONLY'}` — {gate.get('why', 'unverified')} |

## 3. Production Execution Gates & Portfolio Risk Limits (`PROD_SCALP_CONFIG`)

| Gate / Control | Threshold | Enforcement |
| :--- | :--- | :--- |
| **Max Spot Tick Age** | `{prod_cfg['max_spot_age_s']} s` | Blocks signal & manual entries when stale |
| **Max Option-Chain Age** | `{prod_cfg['max_chain_age_s']} s` | Requires live NSE quote (blocks cached close snapshots) |
| **Max Executable Quote Age** | `{prod_cfg['max_quote_age_s']} s` | Rejects stale CE/PE bid-ask quotes |
| **Max Bid-Ask Spread** | `{prod_cfg['max_spread_pts']} pts` (`{prod_cfg['max_spread_pct']}%`) | Hard order reject above `{prod_cfg['reject_spread_pts']} pts` |
| **Max Live vs Model Cost** | `{prod_cfg['max_cost_vs_model_mult']}×` | Re-evaluates net EV using live ask/bid + ToD slippage |
| **Min ATM Strike OI** | `{prod_cfg['min_atm_oi']:,}` | Enforces liquidity & partial-fill depth scaling |
| **Min Pre-Entry Quality Score** | `{prod_cfg['min_quality_score']} / 100` | 7-factor score (edge, freshness, spread, OI, regime, flow, 30m) |
| **Manual Confirmation & Cooldown** | `{prod_cfg['manual_confirm_ttl_s']} s` TTL · `{prod_cfg['manual_cooldown_s']} s` cooldown | 2-step arm+confirm; zero guard bypass |
| **Portfolio Daily Loss Cap** | `{prod_cfg['portfolio_daily_loss_pct']}%` (`₹{cap * prod_cfg['portfolio_daily_loss_pct'] / 100:,.0f}`) | Aggregated across signal, manual, 30m, swing stocks & options |
| **Portfolio Open Risk Cap** | `{prod_cfg['portfolio_max_open_risk_pct']}%` (`₹{cap * prod_cfg['portfolio_max_open_risk_pct'] / 100:,.0f}`) | Aggregated stop-loss exposure across all execution books |
| **Portfolio Option Premium Cap** | `{prod_cfg['portfolio_max_option_prem_pct']}%` (`₹{cap * prod_cfg['portfolio_max_option_prem_pct'] / 100:,.0f}`) | Aggregated long option outlay |
| **Drift Auto-Shadow Triggers** | `mean|z| > {prod_cfg['drift_max_abs_z']}`, `cost > {prod_cfg['drift_max_cost_ratio']}×`, `EV gap < -{prod_cfg['drift_max_ev_shortfall_pts']}p` | Automatically demotes live model to `SHADOW (DRIFT)` |

## 4. Measured Runtime Latency Telemetry (Current Process)

| Stage | Samples | p50 | p95 | p99 |
| :--- | :--- | :--- | :--- | :--- |
{_lat_row("Tick -> Server Receipt", "tick_to_server")}
{_lat_row("1m Feature + Model Inference", "inference")}
{_lat_row("SSE Wire Delivery", "sse_delivery")}
{_lat_row("Browser Frame Render", "browser_render")}

## 5. Observability, Mac Safeguards & Reconciliation Endpoints

- `GET /health` — Incident-grade JSON health probe (`200` healthy / `503` degraded during market hours), per-feed staleness & error counters, worker heartbeat lag (`60s` phone Telegram alert), SSE client count, drift state, and cross-book risk utilization.
- `GET /api/mac-readiness` & `./bot mac-check` (`python nifty50_bot.py mac-check`) — Pre-market Mac laptop readiness guard (replaces Linux VPS guard): verifies AC charger (`pmset -g batt`), `caffeinate -dimsu`, internet reachability, clock sync (`<= 5s`), broker login, and `>= 10 GB` free disk space before allowing live capital.
- `./bot drill` (`python nifty50_bot.py drill`) — Safe paper failure-drill suite exercising Wi-Fi drop (`> 15s` stale feed), `60s` frozen heartbeat alert, mid-trade restart NFO `INTRADAY` + `SL-L` broker reconciliation, and Telegram `/kill` phone emergency flatten.
- `GET /api/metrics` — Rolling `p50 / p95 / p99` latency distributions and push sequence counters.
- `GET /api/reconcile` & `python nifty50_bot.py reconcile` — Daily expected-vs-realized P&L, predicted-vs-observed 1m move accuracy, modelled-vs-quoted spread cost audit, profit-capture % (`peak_rs` vs `realised_rs`), live VIX-vs-Put-IV stand-in parity audit, and blocked-trade reason breakdown.
- `python nifty50_bot.py docs` — Regenerates this specification directly from code and tests.
"""
    target.write_text(md)

    if out_path is None and README_FILE.exists():
        r_txt = README_FILE.read_text()
        ci = bias.get("holdout_ci95_pts", ["—", "—"])
        block = (
            f"{_README_START}\n"
            f"### Live Code & Validation Snapshot (Auto-Synced by `python nifty50_bot.py docs`)\n"
            f"- **Scalper Version & Config Fingerprint**: `{s1_ver}` (`{cfg_id}`) · Mode: `{mode_str}`\n"
            f"- **Modern Tech Stack**: `FastAPI` + `Pydantic v2` + `APScheduler` + `DuckDB/Parquet` + `React/TypeScript/Vite` (`Lightweight Charts` + `TanStack Query`) + `Docker/systemd`\n"
            f"- **Causal 1m Inputs & Automated Tests**: `{len(s1_feats)}` features · `{n_tests}` unit & integration tests\n"
            f"- **Purged Walk-Forward (`{M.get('days', 0)}`d, Purge `{val.get('purge_bars', 30)}` bars, Embargo `{val.get('embargo_days', 1)}`d)**: "
            f"Selection `{sel.get('trades', 0)}` tr (`{sel.get('avg_pts', 0):+.2f}p`, PF `{sel.get('profit_factor', '—')}`) · "
            f"Untouched Holdout `{hold.get('trades', 0)}` tr (`{hold.get('win_pct', '—')}%` win, **`{hold.get('avg_pts', 0):+.2f}p`**, **PF `{hold.get('profit_factor', '—')}`**)\n"
            f"- **Selection-Bias Audit (`{bias.get('n_trials', 48)}` trials)**: Deflated Sharpe `DSR = {bias.get('dsr_prob', '—')}` · "
            f"`PBO = {bias.get('pbo_pct', '—')}%` · Holdout 95% Block-Bootstrap CI `[{ci[0]}, {ci[1]}]p` (`P(>0) = {bias.get('boot_prob_pos', '—')}`)\n"
            f"- **Canonical Full Specification**: [docs/SYSTEM_SPEC.md](docs/SYSTEM_SPEC.md)\n"
            f"{_README_END}"
        )
        if _README_START in r_txt and _README_END in r_txt:
            pre = r_txt.split(_README_START)[0]
            post = r_txt.split(_README_END, 1)[1]
            r_txt = pre + block + post
        r_txt = re.sub(
            r"Runs all \*\*\d+\*\* offline automated unit & integration tests",
            f"Runs all **{n_tests}** offline automated unit & integration tests",
            r_txt,
        )
        README_FILE.write_text(r_txt)

    return target, md


__all__ = ["DOCS_FILE", "README_FILE", "count_project_tests", "generate_system_docs"]
