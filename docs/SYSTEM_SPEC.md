# NIFTY 50 Bot & 1-Minute Scalper — Auto-Generated System Specification

> **Auto-Generated Document**: Built directly by `niftybot.docgen.generate_system_docs()` (`python nifty50_bot.py docs`). Do not edit manually; all numbers reflect live code constants, saved model artifacts, and discovered unit tests.

## 1. Runtime & Provenance Summary

| Parameter | Live Code Value |
| :--- | :--- |
| **Execution Mode** | `PAPER SIMULATION` (`IS_LIVE = False`) |
| **Backend Tech Stack** | `FastAPI` + `Pydantic v2` + `APScheduler` + `DuckDB / ZSTD Parquet` (`uv` / `ruff` / `mypy`) |
| **Frontend Tech Stack** | `React 18` + `TypeScript` + `Vite` + `Lightweight Charts` + `TanStack Query` (4 Workspaces) |
| **Deployment Targets** | Multi-stage `Dockerfile` + `docker-compose.yml` + `systemd` (`niftybot-api` & `niftybot-worker` + `timer`) |
| **Git Commit SHA** | `393e924a8d` |
| **Scalper Model Version** | `s1-v8` · Active TF `5m` · Spec ID `fddc608cd642` |
| **Production Config Fingerprint** | `s1-v8:production:393e924:06adc1e7dd` |
| **1-Minute Feature Count** | `76` strictly causal features |
| **Discovered Automated Tests** | `318` unit & integration tests |
| **Paper Capital & Lot Size** | `₹100,000` · Lot `65` |
| **Go-Live Statistical Gate** | `Holdout >= 100 trades` · `DSR >= 0.95` · `95% CI > 0` |
| **Practice Stream Status** | `RESEARCH-ONLY` (`practice_research_only = True`) — never an execution candidate |

## 2. Purged Walk-Forward & Selection-Bias Audit

| Metric | Value |
| :--- | :--- |
| **Trained Model Status** | `READY` (`1209` days: `2022-01-03 .. 2026-11-27`) |
| **Purge & Embargo Window** | Purge `18` bars (`>= max hold`) · Embargo `1` session(s) |
| **Selected Bracket & EV Hurdle** | Hold `10m` · Target `3.4× ATR` · Stop `1.9× ATR` · `EV >= 0.0 pts` |
| **Selection Period (`969`d)** | `52` trades · Win `57.7%` · Avg `1.56 pts` · PF `1.2` |
| **Untouched Holdout (`120`d)** | `5` trades · Win `60.0%` · Avg `3.52 pts` · **PF `2.07`** |
| **Grid Trials Corrected (`N`)** | `490` (`6` setups × `8` EV hurdles) |
| **Deflated Sharpe Probability (DSR)** | `0.009` (per-trade SR `0.307` vs null max hurdle `1.509`) |
| **Prob. of Backtest Overfitting (PBO)** | `63.6%` |
| **Holdout Block-Bootstrap 95% CI** | `[-5.33, 13.88]` option pts/trade (`P(>0) = 0.807`) |
| **Production Gate Verdict** | `SHADOW ONLY` — no proven edge: historical holdout exhausted (394 peeks) — only post-freeze forward paper trades on new days count (need >= 100 forward trades, DSR >= 0.95, 95% CI > 0) |

## 3. Production Execution Gates & Portfolio Risk Limits (`PROD_SCALP_CONFIG`)

| Gate / Control | Threshold | Enforcement |
| :--- | :--- | :--- |
| **Max Spot Tick Age** | `15.0 s` | Blocks signal & manual entries when stale |
| **Max Option-Chain Age** | `90.0 s` | Requires live NSE quote (blocks cached close snapshots) |
| **Max Executable Quote Age** | `75.0 s` | Rejects stale CE/PE bid-ask quotes |
| **Max Bid-Ask Spread** | `2.5 pts` (`2.8%`) | Hard order reject above `3.5 pts` |
| **Max Live vs Model Cost** | `1.35×` | Re-evaluates net EV using live ask/bid + ToD slippage |
| **Min ATM Strike OI** | `15,000` | Enforces liquidity & partial-fill depth scaling |
| **Min Pre-Entry Quality Score** | `55 / 100` | 7-factor score (edge, freshness, spread, OI, regime, flow, 30m) |
| **Manual Confirmation & Cooldown** | `15.0 s` TTL · `180.0 s` cooldown | 2-step arm+confirm; zero guard bypass |
| **Portfolio Daily Loss Cap** | `2.0%` (`₹2,000`) | Aggregated across signal, manual, 30m, swing stocks & options |
| **Portfolio Open Risk Cap** | `5.0%` (`₹5,000`) | Aggregated stop-loss exposure across all execution books |
| **Portfolio Option Premium Cap** | `35.0%` (`₹35,000`) | Aggregated long option outlay |
| **Drift Auto-Shadow Triggers** | `mean|z| > 1.35`, `cost > 1.5×`, `EV gap < -2.5p` | Automatically demotes live model to `SHADOW (DRIFT)` |

## 4. Measured Runtime Latency Telemetry (Current Process)

| Stage | Samples | p50 | p95 | p99 |
| :--- | :--- | :--- | :--- | :--- |
| Tick -> Server Receipt | unmeasured (0 samples in current process) | — | — | — |
| 1m Feature + Model Inference | unmeasured (0 samples in current process) | — | — | — |
| SSE Wire Delivery | unmeasured (0 samples in current process) | — | — | — |
| Browser Frame Render | unmeasured (0 samples in current process) | — | — | — |

## 5. Observability, Mac Safeguards & Reconciliation Endpoints

- `GET /health` — Incident-grade JSON health probe (`200` healthy / `503` degraded during market hours), per-feed staleness & error counters, worker heartbeat lag (`60s` phone Telegram alert), SSE client count, drift state, and cross-book risk utilization.
- `GET /api/mac-readiness` & `./bot mac-check` (`python nifty50_bot.py mac-check`) — Pre-market Mac laptop readiness guard (replaces Linux VPS guard): verifies AC charger (`pmset -g batt`), `caffeinate -dimsu`, internet reachability, clock sync (`<= 5s`), broker login, and `>= 10 GB` free disk space before allowing live capital.
- `./bot drill` (`python nifty50_bot.py drill`) — Safe paper failure-drill suite exercising Wi-Fi drop (`> 15s` stale feed), `60s` frozen heartbeat alert, mid-trade restart NFO `INTRADAY` + `SL-L` broker reconciliation, and Telegram `/kill` phone emergency flatten.
- `GET /api/metrics` — Rolling `p50 / p95 / p99` latency distributions and push sequence counters.
- `GET /api/reconcile` & `python nifty50_bot.py reconcile` — Daily expected-vs-realized P&L, predicted-vs-observed 1m move accuracy, modelled-vs-quoted spread cost audit, profit-capture % (`peak_rs` vs `realised_rs`), live VIX-vs-Put-IV stand-in parity audit, and blocked-trade reason breakdown.
- `python nifty50_bot.py docs` — Regenerates this specification directly from code and tests.
