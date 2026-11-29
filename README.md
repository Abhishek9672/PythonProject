# Nifty 50 Bot: stocks (10% target / 5% stop) + paper Nifty options

Paper trading with ₹1,00,000 by default. Live trading uses Angel One. Not investment advice.


## Start & stop everything with one command (macOS / Laptop)

```bash
./bot start   # starts FastAPI + 4-Workspace React UI + 1m Scalper + DuckDB + Paper Bot (opens http://127.0.0.1:8050)
./bot stop    # gracefully drains in-flight steps (up to 30s) and stops everything
```
(Or run in the foreground with `python nifty50_bot.py dashboard` / `python nifty50_bot.py`.) This opens `http://127.0.0.1:8050` and runs:
- the **paper trading bot** (if the 9:05 AM auto-start already runs it, the dashboard attaches to and displays that instance instead of starting a duplicate),
- the **1-minute institutional scalper (`s1-v4`)**: 76 causal microstructure, derivatives & session-regime features, side-conditioned per-regime Ridge + `FastHistGBDT` boosters with monotone PAVA tail calibration, wrong-way trend guards, independent CALL/PUT setups & EV thresholds, live-matching bracket outcome simulation (`1R` breakeven lock, `1×ATR` tiered profit trail, target runner, 1m re-scoring), purged & embargoed walk-forward validation, Deflated Sharpe / PBO / block-bootstrap bias audit, 7-gate live execution protection, live ATM option-bid MTM + realistic fill simulation, and 2-step confirmed manual paper orders,
- the **5-minute intraday & 30-minute option advisor** (`NOW / NEXT / 30 MIN` probability cones, 8-factor checklist, HOLD/EXIT tracker), **overnight gap & carry** view, **candlestick patterns & support/resistance levels**, **global cross-asset matrix**, and **unified 6-hour financial wire**,
- the **NSE option-chain & Black-Scholes Greeks engine** (every minute in market hours, seeded from the latest recorded close after hours): live ATM CE/PE bid-ask quotes, spreads, OI walls, Max Pain, PCR, ATM IV, skew, and exact `Δ, Γ, Θ/hr, ν` Greeks saved to `data/option_chain/`,
- the **50-stock & derivatives money-flow recorder** (every 5 seconds in market hours, recorded to `data/flow/` for out-of-sample `flow-test` validation),
- **incident-grade observability & daily reconciliation**: `GET /health` (`200` healthy / `503` degraded), measured end-to-end `p50 / p95 / p99` latency ring buffers (`tick_to_server`, `inference`, `sse_delivery`, `browser_render`), continuous drift monitoring with automatic `SHADOW (DRIFT)` demotion, cross-book portfolio risk enforcement, and `GET /api/reconcile` (`python nifty50_bot.py reconcile`),
- background **history downloads & binary `.fastcache/*.npz` acceleration** (5-year 5-min and 1-min histories load in `< 0.4 s` cold / `< 2 ms` warm).

<!-- AUTO-DOC:START -->
### Live Code & Validation Snapshot (Auto-Synced by `python nifty50_bot.py docs`)
- **Scalper Version & Config Fingerprint**: `s1-v8` (`s1-v8:production:393e924:06adc1e7dd`) · Mode: `PAPER SIMULATION`
- **Modern Tech Stack**: `FastAPI` + `Pydantic v2` + `APScheduler` + `DuckDB/Parquet` + `React/TypeScript/Vite` (`Lightweight Charts` + `TanStack Query`) + `Docker/systemd`
- **Causal 1m Inputs & Automated Tests**: `76` features · `318` unit & integration tests
- **Purged Walk-Forward (`1209`d, Purge `18` bars, Embargo `1`d)**: Selection `52` tr (`+1.56p`, PF `1.2`) · Untouched Holdout `5` tr (`60.0%` win, **`+3.52p`**, **PF `2.07`**)
- **Selection-Bias Audit (`490` trials)**: Deflated Sharpe `DSR = 0.009` · `PBO = 63.6%` · Holdout 95% Block-Bootstrap CI `[-5.33, 13.88]p` (`P(>0) = 0.807`)
- **Canonical Full Specification**: [docs/SYSTEM_SPEC.md](docs/SYSTEM_SPEC.md)
<!-- AUTO-DOC:END -->

## 6-Page Responsive 60fps Terminal (`http://127.0.0.1:8050`)
The web UI (`web/dashboard.html`) uses auto-resizing Retina `<canvas>` charts (`ResizeObserver`), incremental DOM updates (persistent buttons that never drop clicks during tick bursts), a top **Degraded / Safety Block** incident banner, and keyboard shortcuts:
1. **`⚡ Scalper` (`#trade`, Key `1`)**: `1m` / `5m` / `Split` HiDPI Canvas charts (`60m / 120m / All` zoom, crosshair OHLC/VWAP/EMA20, live entry/target/stop brackets), 4-horizon probability strip, persistent Execution Ticket (`ARM CALL [C]`, `ARM PUT [P]`, 2-step `15s` TTL confirmation drawer, `FLATTEN [X]`, trailing profit-lock, 7-factor quality score), live tick tape, and execution/portfolio ledger.
2. **`⛓ Options & Flow` (`#options`, Key `2`)**: ATM Straddle/PCR/IV/OI-Wall KPIs, Option Strike OI DOM ladder, Black-Scholes Greeks (`Δ, Γ, Θ/hr, ν`), 50-stock & option-writer money flow, and 30-Minute Option Advisor.
3. **`◈ Swing Bot` (`#bot`, Key `3`)**: 15-minute Swing & Paper Option Bot open positions, closed trade audit, and scan decisions.
4. **`🌐 Macro & Wire` (`#markets`, Key `4`)**: Global cross-asset table, key levels & candle patterns, overnight gap/carry desk, and unified 6-hour news wire.
5. **`📊 Quant & Research` (`#model`, Key `5`)**: Purged walk-forward & untouched holdout equity curve, DSR/PBO/bootstrap CI audit, regime breakdown, 5-min Brier skill, and the **quarantined research-only Practice telemetry**.
6. **`🛡 Ops & Reconcile` (`#ops`, Key `6`)**: Measured 4-stage `p50 / p95 / p99` latency table (never hardcoded claims), `/health` feed staleness/error counters & worker lag, continuous drift monitor, cross-book portfolio risk table, and daily reconciliation report.

## 1-Minute Scalper Governance, Realism & Risk (`s1-v4`)
- **Purged & Embargoed Walk-Forward + Bias Correction**: `6` ATR bracket setups (`5–30 min` hold, `2.5–8.0× ATR` target, `1.5–4.5× ATR` stop) × `8` EV thresholds evaluated independently for `CALL` and `PUT` (`96` base grid trials) using live-matching exits (`simulate_live_bracket_outcomes`), with `45` 1-minute bars (`>= extended max hold`) purged before each test fold plus a `1`-session embargo. Reports Bailey–López de Prado Deflated Sharpe Ratio (`DSR`), cross-fold `PBO`, and `600`-iteration day-block bootstrap 95% confidence intervals on the untouched 120-day holdout.
- **Step 0 — Profit-Side-First** (`s1_profit_side_select` in `niftybot/scalp_v4.py`): before any other gate, BOTH the ATM CE and PE are priced live and each side's model edge (Δ move + Γ − Θ + vega) is re-netted against **that side's own** spread/slippage. Only the side with the highest live EV that clears its own hurdle, beats the other side by `side_margin`, and is not against trend structure can be entered; if the CE spread kills the CALL edge but PUT still pays, the bot switches to PUT; if neither pays, it WAITs. The manual ticket (`s1_manual_profit_check`) can only arm that side, and only while every edge gate (live EV, room to target, microstructure, quality, drift, events, session/expiry) is green. The 30-min ticket only accepts the advisor's verified side (gain must beat spread + charges + 30-min theta), and swing options must pay `min_net_reward_risk = 1.5` after exit spread, charges and a day of decay.
- **7-Gate Live Execution Stack** (`PROD_SCALP_CONFIG` in `niftybot/governance.py`):
  1. **Data-Feed Health Gate (`s1_feed_gate`)**: Blocks entries and shows a degraded banner if spot (`> 15s`) or live NSE option chain (`> 90s` or `404`/cached) is stale, naming the exact feed.
  2. **Continuous Drift Auto-Shadow (`DriftMonitor`)**: Compares live feature `|z|` shift, tail outlier rate, live-vs-model cost ratio, regime-mix TVD, and realized-vs-expected EV against `M["drift_ref"]`. Breaches automatically demote execution to `SHADOW (DRIFT)`.
  3. **Executable Option Quote Gate (`s1_quote_gate`)**: Requires live ATM CE/PE `bid` & `ask` (`<= 75s` old), spread `<= 2.50 pts` (`2.8%`), ATM OI `>= 15,000`, and live all-in cost `<= 1.35×` modelled cost; recomputes `ev_live` after real spread and time-of-day slippage.
  4. **Pre-Entry Quality Score (`s1_quality_score`)**: 0–100 score across net live edge, quote freshness, spread tightness, OI depth, volatility regime, money-flow lean, and 30m alignment (requires `>= 55 / 100`).
  5. **Cross-Book Portfolio Risk (`portfolio_risk_check`)**: Aggregates `scalp_signal`, `scalp_manual`, `m5_advisor`, `swing_stocks`, and `swing_options` against portfolio daily loss (`3%`), open stop risk (`5%`), option premium outlay (`35%`), and directional concentration (`max 2` same-side Nifty option positions).
  6. **Tightened 2-Step Manual Ticket**: Manual paper scalps never bypass risk guards—they require `arm_manual` -> `confirm_token` (`15s` TTL), fresh feeds, valid spread, `180s` cooldown, circuit-breaker check, and portfolio risk approval (`HTTP 428` if unconfirmed).
  7. **Microstructure Fill Simulation (`s1_sim_entry_fill`, `s1_sim_option_pnl`)**: Models ask-crossing entry, bid-crossing exit, U-shaped time-of-day slippage (`1.85×` open / `1.55×` close), latency adverse selection, extra stop-loss sweep slippage, partial fills on thin 1m volume, hard order rejections (`spread > 3.5p`), and second-order `Δ + 0.5·Γ·ΔS² + Θ·Δt` option pricing. Every trade records its `config_id` SHA-256 fingerprint, quality score, fill ratio, slippage, and spread in `data/scalp_paper_trades.csv`, while blocked candidates log to `data/scalp_blocked.csv`.

## Research-Only Practice Stream (Quarantined)
The `practice` stream (`sniper` default; `trend` / `model` / `sniper` in `S1_PRACTICE`) runs with full realistic tick-by-tick parity (`realistic=True`, live `chain_pub`/`flow_pub`/`vwap`) and remains strictly **`research_only = True`**:
- Quarantined off the Scalper Execution Desk into **Quant & Research (`#model`)**.
- Excluded from `portfolio_exposure` execution totals and never allowed to influence sizing or live trade selection.

## Project layout

```
PythonProject/
  nifty50_bot.py        start here:  python nifty50_bot.py   (opens the dashboard)
  niftybot/             modular package (see niftybot/__init__.py for load order)
    config.py             capital, risk %, filters, market hours, file paths
    data.py, signals.py   Yahoo/NSE feeds, 7-category market score, event & stock filters
    brokers.py, engine.py paper / Angel One / Zerodha brokers, 15-min swing & option bot
    intraday_model.py,    5-minute Ridge/Logit model, binary .fastcache/*.npz history loader,
    history5m.py, intraday_view.py   NOW / NEXT / 30 MIN probability & cone readings
    news.py, advisor.py   6h financial wire + global matrix, 30m checklist & HOLD/EXIT
    overnight.py          overnight gap & carry analysis
    livefeed.py           Angel One WebSocket (Nifty/BankNifty/VIX) -> 1s NSE -> Yahoo + RTT telemetry
    optionchain.py        NSE option chain, bid/ask spreads, OI ladder, Max Pain, BS Greeks
    scalp.py, scalp_v4.py, scalp_engine.py   1-minute s1-v4 scalper: 76 features, GBDT + regime heads, live engine & paper book
    volume.py             15-heavyweight stock volume features + binary .fastcache loader
    flow.py               5-second 50-stock & option-writer money flow recorder + flow-test
    governance.py         PROD vs RESEARCH configs, feed/quote/quality/portfolio gates, drift shadow,
                          realistic bid/ask+Gamma/Theta fill sim, p50/p95/p99 latency, reconciliation
    docgen.py             auto-generates docs/SYSTEM_SPEC.md & syncs README live snapshot
    dashboard.py, cli.py  gzip/RAM/TCP_NODELAY SSE server (/health, /api/reconcile, /api/metrics) & CLI
  web/dashboard.html    6-page responsive 60fps HiDPI Canvas workstation (zero innerHTML)
  docs/SYSTEM_SPEC.md   auto-generated specification from live code, model & test suite
  config/               editable CSVs: events.csv, nifty50_membership.csv, results_calendar.csv
  data/                 runtime state, trading.db, logs, history_5m/, history_1m/, option_chain/,
                        flow/, scalp_paper_trades.csv, scalp_blocked.csv, reports/
  tests/                automated test suite:  python -m unittest discover -s tests
  install_autostart_mac.sh / uninstall_autostart_mac.sh   9:05 AM paper-bot auto-start
```
The first start after updating moves old files from the project folder into `data/` and `config/` automatically (only while no bot is running).

## Setup
```bash
pip install -e .                             # installs all dependencies from pyproject.toml (or: uv pip install -e ".[dev]")
npm --prefix frontend install && npm --prefix frontend run build
python nifty50_bot.py selfcheck              # pre-market checks
python nifty50_bot.py backtest --period 3y   # how the stock rules did historically
python nifty50_bot.py scan                   # today's score, safety checklist, signals
./bot start                                  # launch local laptop terminal & paper bot
```

### Using Claude Code with Your Claude Pro Subscription (Recommended — No API Key Billing)
To run the live pre-trade **Claude Context Analyst** on your **Claude Pro / Max subscription** instead of pay-per-token API billing:
1. Install Claude Code (`npm install -g @anthropic-ai/claude-code` or Homebrew) and sign in once with your Claude account credentials:
   ```bash
   claude
   # run /login inside Claude Code and sign in with your Pro subscription, then /exit
   ```
2. **Do not set `ANTHROPIC_API_KEY`** in `.env` or your shell environment (setting `ANTHROPIC_API_KEY` tells Claude to bill an API account instead of your Pro subscription).
3. Start the terminal normally (`./bot start`). `AsyncContextFilter` (`niftybot/context_filter.py`) auto-detects the `claude` CLI (`claude -p --output-format json`), strips `ANTHROPIC_API_KEY` from the subprocess environment as an extra safeguard, refreshes every `180s` (`NIFTYBOT_CLAUDE_REFRESH_S`) to stay comfortably within Pro 5-hour usage limits, and shows **`Claude Code (Pro)`** on the ticket card. (Set `NIFTYBOT_LLM_BACKEND=api` only if you intentionally want direct API-key billing, or `NIFTYBOT_LLM_BACKEND=off` for offline deterministic mode.)
> **Running Safely on Your Mac Laptop (Points 14–29)**:
> - **Always run natively (`./bot start`)** — `./bot start` automatically wraps execution in `/usr/bin/caffeinate -dimsu` and disables macOS App Nap (`NSAppSleepDisabled`). Never use Docker Desktop on macOS (`flock` and SQLite WAL locks break on macOS VM bind mounts).
> - **Power, Lid & Updates**: Keep the AC charger connected all session (`sudo pmset -c sleep 0 disksleep 0 displaysleep 0`), keep the MacBook lid open unless external display + keyboard + AC power are attached, close heavy CPU apps during `09:15–15:30 IST`, turn off automatic macOS software updates on weekdays, keep a phone hotspot ready as backup Wi-Fi, and maintain `>= 10 GB` free disk space.
> - **Pre-Market Mac Readiness Check & Failure Drills**: Run `./bot mac-check` before market open (live mode automatically blocks unless charger, `caffeinate`, internet, clock sync, broker login, and `>= 10 GB` disk all pass) and `./bot drill` to practise Wi-Fi drop, `60s` heartbeat stall, mid-trade restart reconciliation, and phone `/kill` flatten in paper mode.
> - **Mid-Trade Crash Protection**: Live option trades strictly enforce Angel One `INTRADAY` (`MIS`) product type (15:15–15:20 broker auto square-off), place an exchange-resting `STOPLOSS_LIMIT` (`SL-L`) order at entry, reconcile open NFO positions & `SL-L` orders from Angel One on startup, send `60s` stale-heartbeat alerts + `15s` stale-feed alerts to your phone, and listen for authorized Telegram `/kill` (`/flatten`, `/status`, `/resume`) commands.

## Commands
| Command | What it does |
|---|---|
| `python nifty50_bot.py` / `dashboard` | Starts the 6-page local workstation at `http://127.0.0.1:8050` (`--port 8060`, `--no-browser`), SSE stream, `/health` probe, paper bot, `s1-v3` scalper, option chain & money flow |
| `python nifty50_bot.py scalp` | Loads or trains (`--retrain`) the purged/embargoed `s1-v3` 1-minute scalp model and prints selection, untouched holdout, DSR/PBO/95% bootstrap CI, regime breakdown, and current reading |
| `python nifty50_bot.py reconcile` | Prints the daily reconciliation report (`--date YYYY-MM-DD`): expected EV vs realized paper P&L & slippage, 1m move hit rate, modelled vs quoted NSE spreads, and blocked-trade counts by gate |
| `python nifty50_bot.py docs` | Introspects live Python config, discovered unit test count, and saved model artifact to regenerate `docs/SYSTEM_SPEC.md` and sync `README.md` |
| `python nifty50_bot.py scan` | Market score, safety checklist, option idea and stock signals right now |
| `python nifty50_bot.py run` | Paper trading for today (auto-start runs `run --auto`; add `--live --broker angel` for real orders) |
| `python nifty50_bot.py status` | Regime, positions & protection, P&L, risk used, unresolved orders, broker reconciliation, data freshness, refused trades (`--live` for live) |
| `python nifty50_bot.py report` | Win rate, profit factor, expectancy, drawdown, charges, slippage (`--live` for live) |
| `python nifty50_bot.py selfcheck` | Runs the pre-market checks now |
| `python nifty50_bot.py stop` / `resume` | Kill switch on / off (`resume` requires typing `RESUME` and clears `RISK_LOCK.json`) |
| `python nifty50_bot.py options-test` | What-if: how a CE/PE reacts to Nifty moves (`--days 1`) |
| `python nifty50_bot.py option-buy CE` | Opens a paper swing option manually to test tracking |
| `python nifty50_bot.py cancel-orders` | LIVE emergency: cancels the bot's open BUY orders only |
| `python nifty50_bot.py backtest --period 5y` | Portfolio stock backtest (`--walk-forward` for 24m/6m walk-forward; `--compare` for all 5 strategy variants) |
| `python nifty50_bot.py score-check` | Checks whether logged live market scores predicted next-day Nifty returns |
| `python nifty50_bot.py verify-audit` | Verifies the SHA-256 hash chain of the `trading.db` execution audit log |
| `python nifty50_bot.py nifty-5m` | 5-min / 30-min forecast from CLI (`--watch` every 5m until 3:30 PM, `--detail` for full breakdown) |
| `python nifty50_bot.py overnight` | Overnight CALL/PUT gap & carry analysis (10y daily Nifty + VIX + global cues + theta + event calendar) |
| `python nifty50_bot.py history-5m --years 5` | Downloads 5-min candles for Nifty, Bank Nifty & India VIX into `data/history_5m/` (`upstox` / `angel`) |
| `python nifty50_bot.py history-1m --years 5` | Downloads 1-min candles for Nifty, Bank Nifty & India VIX into `data/history_1m/` |
| `python nifty50_bot.py history-volume --years 5` | Downloads 5-min or `--minutes 1` candles with volume for the 15 heaviest Nifty stocks into `data/history_vol/` |
| `python nifty50_bot.py volume-test` | Tests on unseen days whether 15-stock price-volume inputs add proven edge (`--minutes 1` for 1m flow) |
| `python nifty50_bot.py flow-test` | Tests recorded 5-second live money flow (`data/flow/`) once 15+ trading days are collected |
| `python -m unittest discover -s tests -v` | Runs all **318** offline automated unit & integration tests |

## Daily schedule (automatic on Mac)
- **9:05 AM, Mon–Fri:** the bot starts by itself and runs the pre-market checks. On NSE holidays it exits; it uses NSE's official holiday list.
- **9:15 AM – 3:30 PM:** it checks open positions every minute for target, stop loss, break-even, expiry, and pending sells.
- **9:30 AM – 3:15 PM:** it analyses the market 20 seconds after each 15-minute candle closes (9:30:20, 9:45:20 …), so scans don't drift.
- **Stock buys happen only in the closing window (scans starting 3:00–3:25 PM; in practice the 3:00 and 3:15 scans)**, on a nearly complete daily candle. That's exactly what the backtest measures. To buy at any scan instead, set `stock_entry_mode = "intraday"`, but that mode isn't backtested.
- **Option trades** can happen at any scan once the view is confirmed.
- **Confirmation:** a view must repeat in **2 scans in a row (30 minutes)** before the bot enters, or before it exits an option because the view flipped. Change it with `confirm_scans`.
- **Limits:** at most 2 stock entries and 1 option entry a day. It won't buy a stock again on the same day it exited.
- **3:31 PM:** end-of-day report, audit-chain check and database backup. **3:35 PM:** the bot stops by itself. Positions carry over to the next day.
- **One copy per mode:** an OS file lock means paper and live each run at most once. The lock is released automatically if the process dies.
- **Safe shutdown:** stopping the bot (Ctrl+C or the Mac shutting it down) lets the current step finish, never stopping mid-order. Press Ctrl+C twice to force it.

The Mac must be **on, logged in, plugged in and awake**. Closing the lid sleeps the Mac unless an external display is connected.

## How it decides: the market score
Indicators are grouped into 7 categories, and each category's total is **capped**: trend ±3, volatility ±1, global ±1, macro ±1, institutional ±3, options ±1, breadth ±1. VIX (level and change) counts as one vote, and so do global cues (US close, US futures and Asia). Correlated signals can't stack up. The bot reports:
- **Regime (5 levels):** STRONGLY BULLISH, BULLISH, NEUTRAL/SIDEWAYS, BEARISH, STRONGLY BEARISH.
- **Confidence:** the share of the 7 categories that agree with the direction. It's held at 50% or less if 2 or more categories disagree, and missing data lowers it.
- **CE/PE trades need 50%+ confidence.**
- **Sideways market:** when Nifty's ADX is below 18 and its ATR is compressed, no breakout stock entries and no options.

| Factor | Bullish | Bearish |
|---|---|---|
| Nifty daily trend (EMA 20/50/200) | uptrend +1/+1 | downtrend −1/−1 |
| Nifty 15-min trend | up +1 | down −1 |
| India VIX | falling fast +1 | above 20 −1, rising fast −1 |
| US markets (last close) | up +1 | weak −1, crash −2 |
| Live US futures + Asia | positive +1 | negative −1 |
| Crude oil, rupee | rupee strengthening +1 | crude spike −1, rupee weakening −1 |
| **FII vs DII cash flows** | both buying +2; FII buying while DII books profit +1 | FII selling more than DII buys −1; both selling −2. FII selling that DII fully absorbs scores 0 |
| FII 5-day flow | strong buying +1 | persistent selling −1 |
| FII index-futures long % | above 55% +1 | below 35% −1, below 25% −2 |
| Put-call ratio | above 1.2 +1 | below 0.8 −1. Above 1.7 scores 0 (crowded) |
| Breadth (% of Nifty 50 above 50-EMA) | 60%+ +1 | 40% or less −1 |

- **Score +3 or more = BULLISH:** stocks that pass every filter, plus a Nifty ATM **CE**.
- **Score −3 or less = BEARISH:** no stocks, a Nifty ATM **PE**.
- **In between = NEUTRAL:** stocks if the score is at least +1, no options.
- **Hard blocks** stop stock and CE buys: VIX above 22, VIX up more than 12% in a day, S&P 500 down more than 2.5%, or FII+DII net selling above ₹5,000 Cr.
- **Missing data is never a signal:** if a source is unavailable, that line shows `?` and adds 0 points.
- Every scan is saved to `decisions.csv` with its score, every reason and the outcome.

**Stock filters (all must pass):** trend, RSI 50–70, MACD, ADX ≥ 20, a volume surge, a 20-day breakout, not over-extended, enough volatility, liquidity, beating Nifty over 3 months, no quarterly results within 7 days.
- **Volume projection:** today's volume is projected to a full day using a U-shaped intraday curve (busy open and close), estimated daily from large stocks.
- **Fail closed:** missing data, unknown relative strength, or an unreadable results calendar means the stock is **skipped**.
- **Stale data:** a stock whose data is older than Nifty's latest session is skipped.

## Safety checks before every new trade
If any check fails, there's no new trade. Exits are never blocked. `scan` prints the checklist with PASS/FAIL.

| Check | Fails when |
|---|---|
| Market session open | Outside 9:15–3:30 on a trading day |
| Nifty data fresh | The latest 15-minute Nifty candle is more than 30 minutes old |
| Nifty data valid | Missing values, zero prices, broken high/low/close, duplicate candles |
| No major event window | `config/events.csv` lists an event now. Included to Mar 2027: RBI policy, Fed (FOMC), US CPI and US jobs-report days. US events happen after Indian market close, so they block the **next session's first 45 minutes** (`after_close`). Budget 2027 is in the file but commented out until the date is announced |
| Results not due | No quarterly results within 7 days. Checked in `config/results_calendar.csv` (yours, optional), then NSE's board-meeting calendar, then Yahoo. If none can be read, the stock is **skipped** |
| Kill switch off | You ran `python nifty50_bot.py stop` |
| Daily loss limit | Today's loss, **including open-position losses**, is 2% of capital or more |
| Weekly loss limit | This week's loss is 3% or more |
| Max drawdown | Equity is 10% or more below its peak |
| Consecutive losses | 3 losses in a row with the last one today (trading pauses until tomorrow) |
| Reward/risk | Target ÷ stop is below 1.5:1 |
| Positions match broker | Live only: a position the bot holds is missing at Angel One |

**Checked again right before every single order:** the account limits above, plus:
- **Open risk:** at most 5% of capital, if every open stop loss were hit.
- **Capital in use:** at most 100% of capital.
- **Reconciliation:** your positions must match the broker.
- **Price drift:** the live price must be within 1% of the analysed price.

**Sizing:** 1% risk per stock trade, at most 20% of capital in one stock. Size is cut to 75% when VIX is above 16 and to 50% above 20.

**Stock entry window:** 3:00–3:25 PM, judged by when the scan *started*, so a slow 3:15 scan still counts. This matches the backtest, which buys at the close.

**Direction checks:** no stock buying while Nifty's 15-minute trend is down or after a gap-up reversal. A CE needs the 15-minute trend up and a PE needs it down. With NSE prices, options also need a spread of 2% or less, open interest of at least 5,000 and volume of at least 5,000.

## Risk Manager
Every BUY needs an approval from the Risk Manager. The order code refuses a buy without one, or for a different stock or a larger quantity. An approval expires after 60 seconds. It checks:
- **Account:** all account limits, including **monthly loss 6%**.
- **Exposure:** total open risk, **including entry orders still working**, and capital in use.
- **Positions:** risk on this trade, the number of positions, and trades per day.
- **Broker:** startup checks, broker reconciliation, and any order with an unresolved status.

Every decision is saved in `trading.db` (`risk_checks`), and `status` shows the last refused trades.

**Risk lock:** a weekly, monthly or drawdown breach writes `RISK_LOCK.json`. Trading stays locked, even after a new week starts, until you review and run `resume` and type RESUME. Daily-loss and losing-streak pauses reset by themselves the next trading day.

**Sizing:** smaller when VIX is high and when the stock itself moves a lot (ATR above 2.5% a day). If even 1 share or 1 lot is over the risk budget, there's no trade.

## Fat-finger guards
These checks are separate from the sizing maths and apply to every order:
- **Size caps:** at most 5,000 shares per order, and one order at most 30% of capital.
- **Price check:** a BUY price must be within 7% of the previous close.
- **Sells:** a SELL can never be larger than the position.
- **Live funds:** sizing uses `min(configured capital, available cash + bot positions)`, read from Angel. If funds can't be read, there's no trade.

## How orders are handled
- **Recorded before sending:** every order is saved to `trading.db` *before* it is sent.
- **Explicit states:** CREATED → SUBMITTED → OPEN → PARTIALLY_FILLED → COMPLETE / CANCEL_PENDING → CANCELLED / REJECTED / FAILED / UNKNOWN. Illegal changes, like COMPLETE back to OPEN, are refused and logged. The record keeps requested, filled and remaining quantity, plus the actual average price.
- **No duplicate orders:** if a request errors, the bot checks Angel's order book several times. It retries only when it has *confirmed* the order isn't there. If the order book can't be read either, the order is marked UNKNOWN and is **never resubmitted**.
- **Confirmed cancellations:** an unfilled buy is cancelled only after Angel confirms it. Until then it stays CANCEL_PENDING, and late fills are added to the position.
- **One unresolved order blocks new orders:** while any order's outcome is unclear, no new entry goes out. Each scan tries to resolve it.
- **Unique order tag:** every order carries a tag (Angel `ordertag`, Kite `tag`). After a lost response, the bot finds its own order by that tag, not by guessing from symbol and quantity.
- **No double sell:**
  - The bot cancels the GTT legs and **confirms** the cancellation. If a leg fired meanwhile, the bot waits for that order instead of selling.
  - It checks the order book for a GTT-triggered or manual sell, then checks **again right before** sending its own sell.
  - A working sell is adopted and waited on; a filled one is recorded with Angel's actual fill price.
- **A triggered GTT doesn't mean sold:** the position is closed only when the order book shows a completed sell, or the shares are confirmed gone. If a triggered GTT produces no order after 3 checks, fresh GTTs are placed.
- **Never unprotected:**
  - If the bot's own sell fails, the GTTs are put back.
  - If **any** working sell (a stop-loss limit, or an adopted +10% target limit) stays unfilled for 30 seconds while the price is below the stop, it's cancelled and replaced with a market sell. So an adopted target order never leaves a position without a stop.
  - The break-even stop moves up only after Angel confirms the new GTT. It's set at entry **plus charges**, not exactly entry.
- **Holdings checks:** a failed holdings call is never read as "zero shares". Same-day buys are counted from today's positions, because Angel shows them in holdings only from the next day. "Sold outside the bot" is concluded only after 3 consistent checks.
- **Saved before protection:** a filled buy is saved **before** any GTT call. On restart, any filled order not reflected in saved positions is restored.
- **Protection confirmed:** a position counts as protected only after Angel confirms both GTTs are active. The bot retries 3 times and then every 15 minutes, with an alert on each failure. The policy `unprotected_policy` decides what happens next. The default, `exit_before_close`, sells at 3:20 PM if a position is still unprotected, so it isn't held overnight without protection. **Exception: shares bought today** (Angel may not accept GTTs on them until they settle) are kept, with one CRITICAL alert, and re-protected at the next start. Set `same_day_unprotected_policy = "exit"` to sell them instead.
- **Reconciliation** at startup and every scan: quantity mismatches (these block new trades), open orders the bot didn't place, missing GTTs (the position is re-protected), and untracked or duplicate GTTs. Results are saved in the database.
- **Confirmed exits:** a stock leaves the bot's positions only after the sale is confirmed. While a sell is pending, no second sell is sent. A failed sell keeps the position and retries every minute.
- **Broker-side exits:** if Angel's GTT (or you) already sold the shares, the bot detects it from your holdings and doesn't sell again.
- **Recovery after a crash:** on restart, every order with an unknown outcome is checked with the broker. A filled buy becomes a position again, with new stop-loss/target GTTs.
- **Tamper-evident history:** the `events` table in `trading.db` is append-only, and every event is **hash-chained** to the previous one. Even if someone removes the database protection and edits a record, `verify-audit` and the nightly report detect it.
- **P&L after charges:** profit and loss in `trade_log.csv` is net of estimated charges (STT, exchange, stamp, GST, DP; see `CostConfig`). It also records slippage against the price at decision time. Paper fills are 0.05% worse than the quote.
- **Separate live files:** live trading uses its own state, trade log, database, reports, logs (`bot_live.log`, `bot_live.jsonl`), risk lock, holiday, FII, instrument and volume-profile files, so a paper and a live process never write the same file.
- **Alerts on trouble:** an order with UNKNOWN status during an entry raises a CRITICAL alert and stops further entries. If a held position's price can't be read 5 checks in a row, you get a CRITICAL alert. In live mode, if broker funds can't be read, no entry is tried.
- **Instrument checks:** live buys are limited to current Nifty 50 stocks. Tick size and the NIFTY option lot size come from Angel's daily instrument list (`instruments_cache.json`).

## Data quality
- **Retries:** every Yahoo and NSE source is retried with backoff (1 s, 2 s).
- **Freshness:** `status` shows when each source last worked and how old its data is.
- **Completed candles only:** intraday signals use finished 15-minute candles. Missing or duplicate candles fail the "Nifty data valid" check.
- **Unavailable is not neutral:** a missing source shows `?`, scores 0 and lowers confidence.
- **Option data:** includes OI change, IV and today's put-call ratio change. Option prices are labelled as a real NSE quote or a THEORETICAL estimate. Estimates are used only in paper mode.
- **Logs:** `bot.log` for humans, `bot.jsonl` for structured logs (including the full error traceback). Credentials are masked everywhere, tracebacks included.
- **Restarts:** the 2-scans-in-a-row confirmation survives a restart. Earlier views from today are reloaded from the database.
- **Database backups:** made each evening in `backups/`, keeping the last 30.
- **Single copy:** an OS file lock (macOS/Linux `flock`, Windows `msvcrt`). The OS releases it if the bot crashes, so there's no stale lock.

## Alerts and daily report
- **Mac notifications:** on by default for buys, sells, failures, recoveries and the end-of-day summary. Set `NOTIFY_MAC=0` to turn them off.
- **Telegram (optional):** create a bot with @BotFather, then set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`.
- **3:31 PM report:** P&L, open positions and their protection status, and why each scan traded or didn't. It's saved in `reports/daily_YYYY-MM-DD.txt`. In live mode it also checks for leftover open orders and reconciles with the broker.

## Nifty options (paper only - results are SIMULATED and not predictive)
- **Risk at the stop uses the option's own implied volatility** (worked out from the price paid), not India VIX. On 26-Nov-2026 the old method said the 25900 CE would be worth ~299 at the Nifty stop (loss ~Rs 2,000); it went out at 272.30 (Rs 3,831), over the 3% (Rs 3,000) limit. With the fix the expected loss is ~Rs 4,200, so that trade is refused for a Rs 1 lakh account.
- **Weekly loss limit is off in paper trading** (`weekly_limit_in_paper = False` in `SafetyConfig`); it still applies, and still sets the risk lock, in live trading. A risk lock created by the weekly limit is ignored in paper trading; locks from the monthly limit or max drawdown still block until `resume`. The daily loss limit stays on.
- **Daily loss limit closes open options** (`close_on_daily_limit`, on by default): once today's loss including open positions passes the daily limit (2% = Rs 2,000), open options are closed, not just new trades blocked.
- **Live price for exits:** when the dashboard is running, the bot's Nifty / Bank Nifty / VIX prices come from its live NSE feed (every 1.5 s); Yahoo is the fallback, and a live price up to 2 minutes old is used if Yahoo fails, so exits keep working through short internet or Yahoo outages.
- One position at a time: an ATM strike on the nearest weekly expiry **at least 10 days away**, so time decay is slower.
- **Exits based on Nifty's move**, so time decay alone can't stop you out: exit when Nifty moves 0.35% against or 0.7% in favour (2:1). There's also a −35% premium safety stop, a **3-trading-day time limit**, square-off 1 day before expiry, and an exit on a confirmed opposite view. `exit_basis = "premium"` restores the old 30%/15% premium rule.
- **Realistic paper fills:** you pay the ask and receive the bid when NSE quotes are available. Otherwise half of an estimated 1% spread is charged each way.
- Sizing uses the expected loss at the stop, estimated with Black-Scholes. With ₹1 lakh this is usually 1 lot, and sometimes none.
- **No quote, still exits:** if the NSE option quote is missing, the Nifty-move, time and expiry exits still run, priced by estimate (marked in the trade log).
- Option P&L is marked **[SIMULATED]** in the trade log. Paper option results overstate what real fills would give. According to SEBI studies, about 9 in 10 individual F&O traders lose money.

## Live trading on Angel One
1. Create a SmartAPI app (Trading APIs) at https://smartapi.angelbroking.com and enable TOTP.
2. **Register a static IP.** Since 1 April 2026, Angel One accepts API orders and GTTs only from the registered static IP. A normal home connection has a changing IP, so you'll need one from your ISP or a cloud server.
3. Set these environment variables. Never write them into the script.
   ```bash
   export ANGEL_API_KEY="..."  ANGEL_CLIENT_CODE="..."  ANGEL_PIN="..."
   export ANGEL_TOTP_SECRET="..."  ANGEL_STATIC_IP="your.static.ip"
   ```
4. Run `python nifty50_bot.py run --live` and type YES. Auto-start never runs live.
5. **The first 3 live entries are 1 share each** (`live_pilot_trades`), whatever the signal size.

## Before going live: checklist
1. **Backtest:** run `backtest --period 10y --walk-forward` and judge the **walk-forward** result and the per-year table, not the total. If the chosen settings jump around between windows, or most test windows lose, the edge isn't stable. Some survivorship bias remains before 2024.
2. **Paper trade for several weeks.** Then run `score-check`: if BULLISH days aren't clearly better than BEARISH days, the score thresholds aren't working yet.
3. **Run `python -m unittest discover -s tests -v`;** all tests must pass.
4. **Confirm with Angel One:** static IP registered, order-rate limits, and current retail-algo rules. These keep changing.
5. **During the 1-share pilot trades, check by hand in the Angel app:**
   - Both GTTs appear, with the right trigger directions.
   - The stop-loss GTT's limit order actually fills.
   - The shares appear the next day as T1 holdings.
   - `status --live` shows "protected at broker".

In live mode:
- **Login and IP:** the bot logs in daily with TOTP and refuses to start if your IP isn't the registered one.
- **Buys:** each buy is a DELIVERY limit order 0.3% above the last price.
- **Exits:** two GTTs are placed at −5% and +10%, and checked to be active. You get an alert if they aren't.
- **While the bot runs:** it checks prices every minute as a backup, and cancels the other GTT when one fires.
- **If the Mac was off:** when one GTT fires, the other stays active until the bot runs again. Check your GTT list in the Angel One app.

## Notes
- **Data delay:** paper trading uses Yahoo prices, which can lag by up to 15 minutes. Live mode uses Angel's prices.
- **NSE blocking:** NSE often blocks automated requests. Those inputs then show `?` and score 0.
- **Backtest scope:** it's a portfolio simulation of the stock rules: max 5 positions, 2 entries a day, capital limits, VIX and ATR sizing, real charges and slippage, the break-even move, and a time stop in trading days. It's run twice: without a gate, and with the historical market score (trend, VIX, US markets, crude, rupee, breadth) **plus** daily versions of the live blocks: sideways market (ADX < 18 and compressed ATR), gap-up reversal, and a weak day (closed below open and below yesterday, standing in for the 15-minute downtrend). FII/DII, put-call ratio, results dates, 15-minute data and options have no free history, so they aren't replayed; the backtest can't fully match live.
- **Index membership:** `config/nifty50_membership.csv` holds Nifty 50 changes since 2024, from NSE Indices' semi-annual review press releases. Add new reviews (announced each Feb and Aug) yourself. Before 2024, today's members are assumed.
- **Results calendar (optional):** create `config/results_calendar.csv` with `symbol,date` lines (e.g. `TCS,2027-01-08`) for dates you know.
- **Nifty 50 list:** it's downloaded daily, with a built-in backup list current as of Nov 2026.
- **Charges:** they are estimates. Compare them with a real contract note and adjust `CostConfig`.
- **Retail algo rules:** these apply to live API trading. Confirm your setup with Angel One before going live.
