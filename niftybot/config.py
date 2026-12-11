#!/usr/bin/env python3
"""
Nifty 50 swing-trading bot
==========================

Exit rules (fixed):
    * Target     : +10 % from entry  -> book profit
    * Stop loss  : -5 %  from entry  -> cut loss
    * Optional   : once +5 % is reached, stop loss moves up to entry (break-even)

Entry rules: a stock is bought only when ALL market-level filters and ALL
stock-level filters pass (see MarketFilters / StockFilters below).

Data sources:
    * Yahoo Finance (yfinance) - prices of Nifty 50 stocks, Nifty 50 index,
      India VIX, S&P 500, Nasdaq, Brent crude, USD/INR
    * NSE India website        - FII / DII cash-market flows (optional)
    * Angel One SmartAPI       - live quotes + order placement (live mode, default)
    * Zerodha Kite Connect     - alternative broker (--broker zerodha)

Modes:
    python nifty50_bot.py scan        # one-time scan, print signals, no orders
    python nifty50_bot.py backtest    # test the rules on ~2 years of history
    python nifty50_bot.py run         # loop through market hours (paper by default)
    python nifty50_bot.py run --live  # REAL orders via Angel One (read README first)

This is not investment advice. Paper-trade it first.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import threading
import shutil
import signal
import sqlite3
import subprocess
import uuid
import logging
import math
import os
import sys
import time
from dataclasses import dataclass, field, asdict, replace
from datetime import datetime, date, time as dtime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import warnings
warnings.filterwarnings("ignore", message=".*urllib3 v2 only supports OpenSSL.*")

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# CONFIGURATION - edit these to suit you
# ---------------------------------------------------------------------------

IST = ZoneInfo("Asia/Kolkata")


def today_ist() -> date:
    return datetime.now(IST).date()
# Folder layout:  <project>/niftybot (code)  web/ (page)  config/ (files you edit)  data/ (everything generated)
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
CONFIG_DIR = ROOT_DIR / "config"
WEB_DIR = ROOT_DIR / "web"
BASE_DIR = DATA_DIR                               # generated files live here


def load_dotenv_file(
    path: Path | None = None,
    override: bool = False,
    environ: dict[str, str] | None = None,
) -> dict[str, str]:
    """Load KEY=VALUE pairs from a local .env file without overriding existing environment variables."""
    env_path = path if path is not None else (ROOT_DIR / ".env")
    target_env = os.environ if environ is None else environ
    loaded: dict[str, str] = {}
    if not env_path.is_file():
        return loaded
    try:
        raw = env_path.read_text(encoding="utf-8")
    except OSError:
        return loaded
    for line in raw.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("export "):
            s = s[7:].strip()
        if "=" not in s:
            continue
        key, val = s.split("=", 1)
        key = key.strip()
        if not key or not key.replace("_", "").isalnum():
            continue
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        elif " #" in val:
            val = val.split(" #", 1)[0].rstrip()
        if override or key not in target_env:
            target_env[key] = val
            loaded[key] = val
    return loaded


TEST_MODE_ENV = "NIFTYBOT_TEST_MODE"


def is_test_runner() -> bool:
    """True only inside the test suite. Decided by an explicit flag (`NIFTYBOT_TEST_MODE=1`, set by tests/helpers.py,
    tests/conftest.py and scripts/run_tests.sh) or by the interpreter actually running `python -m unittest` /
    `python -m pytest` - never by searching command-line text, so a production path that merely contains the
    word "unittest" or "pytest" can no longer switch off real-money safeguards."""
    if os.environ.get(TEST_MODE_ENV) == "1" or os.environ.get("PYTEST_CURRENT_TEST"):
        return True
    spec = getattr(sys.modules.get("__main__"), "__spec__", None)
    return str(getattr(spec, "name", "") or "").split(".")[0] in ("unittest", "pytest")


if not is_test_runner():
    load_dotenv_file()


def rebind(**names):
    """Change a module-level setting everywhere at once (all niftybot modules + nifty50_bot)."""
    import sys as _sys
    for mod in list(_sys.modules.values()):
        mn = getattr(mod, "__name__", "") or ""
        if mn.startswith("niftybot") or mn in ("nifty50_bot", "__main__"):
            d = getattr(mod, "__dict__", None)
            if d is None:
                continue
            for k, v in names.items():
                if k in d:
                    d[k] = v


# runtime files that used to sit next to nifty50_bot.py -> data/;  files you edit -> config/
_OLD_RUNTIME = ("bot_state.json", "live_state.json", "trade_log.csv", "live_trade_log.csv", "decisions.csv",
                "live_decisions.csv", "trading.db*", "trading_live.db*", "bot.log*", "bot.jsonl*", "bot_live.log*",
                "bot_live.jsonl*", "*fii_dii_history.csv", "*nse_holidays.json", "*instruments_cache.json",
                "*volume_profile.json", "RISK_LOCK*.json", "STOP", "bot.lock", "bot_live.lock",
                "dashboard_last.json", "m5_position.json", "m5_paper_trades.csv", "nifty_5m_log.csv",
                "autostart.log", "backtest_*.csv", "walk_forward_folds.csv", "strategy_comparison.csv", "wf_*.csv",
                "*_old_*.csv", "history_5m", "reports", "reports_live", "backups", "backups_live")
_OLD_CONFIG = ("events.csv", "nifty50_membership.csv", "results_calendar.csv")


def _lock_held(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        import fcntl
    except ImportError:
        return False
    fd = os.open(path, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(fd, fcntl.LOCK_UN)
        return False
    except OSError:
        return True
    finally:
        os.close(fd)


def migrate_layout(root: Path | None = None) -> list[str]:
    """One-time move of the old flat layout into data/ and config/. Skipped while an old bot runs."""
    root = root or ROOT_DIR
    data, conf = root / "data", root / "config"
    data.mkdir(exist_ok=True)
    conf.mkdir(exist_ok=True)
    if _lock_held(root / "bot.lock") or _lock_held(root / "bot_live.lock"):
        print("NOTE: a bot from the old layout is still running - stop it, then start again to finish "
              "moving files into data/ and config/.")
        return []
    moved = []
    for pats, dest in ((_OLD_RUNTIME, data), (_OLD_CONFIG, conf)):
        for pat in pats:
            for src in sorted(root.glob(pat)):
                tgt = dest / src.name
                if src.parent != root:
                    continue
                if not tgt.exists():
                    os.replace(src, tgt)
                    moved.append(src.name)
                elif src.is_dir() and tgt.is_dir():          # merge folders, never overwrite a file
                    for child in sorted(src.iterdir()):
                        if not (tgt / child.name).exists():
                            os.replace(child, tgt / child.name)
                            moved.append(f"{src.name}/{child.name}")
                    try:
                        src.rmdir()                          # only if now empty
                    except OSError:
                        pass
    return moved


migrate_layout()
try:
    WEB_DIR.mkdir(exist_ok=True)
except OSError as _exc_web:
    # A read-only install (systemd ProtectSystem=strict) must not stop the bot: this crash loop left a live
    # position unmanaged on 11-Dec. The web folder is optional at runtime.
    print(f"niftybot: web folder not writable ({_exc_web}); continuing", file=sys.stderr)
STATE_FILE = BASE_DIR / "bot_state.json"
TRADE_LOG = BASE_DIR / "trade_log.csv"
FII_HISTORY = BASE_DIR / "fii_dii_history.csv"
HOLIDAY_FILE = BASE_DIR / "nse_holidays.json"
LOCK_FILE = BASE_DIR / "bot.lock"
KILL_FILE = BASE_DIR / "STOP"                 # kill switch: if this file exists, no new trades
RISK_LOCK_FILE = BASE_DIR / "RISK_LOCK.json"  # set after a weekly/monthly/drawdown breach
EVENTS_FILE = CONFIG_DIR / "events.csv"         # economic event calendar (no-trade windows)
RESULTS_FILE = CONFIG_DIR / "results_calendar.csv"  # optional: symbol,date of known results days
DECISIONS_FILE = BASE_DIR / "decisions.csv"   # audit log of every 15-min decision
DB_FILE = BASE_DIR / "trading.db"             # orders + append-only execution events
REPORTS_DIR = BASE_DIR / "reports"            # end-of-day reports
INSTRUMENTS_FILE = BASE_DIR / "instruments_cache.json"


IS_LIVE = False                     # True only in a live-trading process (set by use_live_files)


def use_live_files():
    """Live trading keeps completely separate state, logs and caches from paper trading, so a
    paper and a live process never write (or rotate) the same file."""
    live = dict(
        STATE_FILE=BASE_DIR / "live_state.json", TRADE_LOG=BASE_DIR / "live_trade_log.csv",
        DECISIONS_FILE=BASE_DIR / "live_decisions.csv", DB_FILE=BASE_DIR / "trading_live.db",
        REPORTS_DIR=BASE_DIR / "reports_live", LOG_FILE=BASE_DIR / "bot_live.log",
        JSON_LOG_FILE=BASE_DIR / "bot_live.jsonl", FII_HISTORY=BASE_DIR / "live_fii_dii_history.csv",
        HOLIDAY_FILE=BASE_DIR / "live_nse_holidays.json", RISK_LOCK_FILE=BASE_DIR / "RISK_LOCK_live.json",
        INSTRUMENTS_FILE=BASE_DIR / "live_instruments_cache.json",
        VOLUME_PROFILE_FILE=BASE_DIR / "live_volume_profile.json", IS_LIVE=True)
    rebind(**live)                                   # every module now uses the live files
    from .logs import setup_file_logging
    setup_file_logging(live["LOG_FILE"], live["JSON_LOG_FILE"])
LOG_FILE = BASE_DIR / "bot.log"
JSON_LOG_FILE = BASE_DIR / "bot.jsonl"


@dataclass
class RiskConfig:
    capital: float = 100_000.0          # total trading capital (INR) - 1 lakh, paper trading
    target_pct: float = 10.0            # profit booking %
    stop_loss_pct: float = 5.0          # stop loss %
    risk_per_trade_pct: float = 1.0     # max % of capital lost if SL hits
    max_position_pct: float = 20.0      # max % of capital in one stock
    max_open_positions: int = 5
    max_new_trades_per_day: int = 2     # stock entries per day
    max_option_trades_per_day: int = 1  # option entries per day
    daily_loss_limit_pct: float = 2.0   # stop opening trades after this loss/day
    breakeven_trigger_pct: float = 5.0  # move SL to entry after +5 % (0 = off)
    max_holding_days: int = 30          # exit after this many TRADING days (same in backtest; 0 = off)
    max_drawdown_pct: float = 10.0      # stop new trades if equity falls this far from its peak
    monthly_loss_limit_pct: float = 6.0 # month-to-date net loss limit
    atr_ref_pct: float = 2.5            # stocks moving more than this per day get smaller size
    live_pilot_trades: int = 3          # first N LIVE entries are 1 share each, to verify real
                                        # fills, GTT behaviour and T1 holdings before full size
    max_open_risk_pct: float = 5.0      # total loss if ALL open stop losses hit
    max_capital_use_pct: float = 100.0  # stock value + option premium held, % of capital
    paper_slippage_pct: float = 0.25    # realistic paper slippage aligned with 0.30% live limit collar
    drawdown_cut_pct: float = 5.0       # cut position size once portfolio equity falls this % from peak
    drawdown_size_mult: float = 0.5     # position-size multiplier during >= drawdown_cut_pct drawdown
    max_sector_positions: int = 2       # max open stocks from a single sector (caps Nifty financials concentration)
    max_sector_pct: float = 35.0        # max % of capital in any single sector
    max_portfolio_beta_pct: float = 150.0  # max net Nifty-beta-equivalent exposure (% of capital)
    # smaller positions when India VIX is high: (VIX up to, size multiplier)
    vix_size_steps: tuple = ((16.0, 1.0), (20.0, 0.75), (99.0, 0.5))


@dataclass
class MarketFilters:
    """
    The market is scored from -11 (very bearish) to +11 (very bullish): seven capped
    categories (see category_caps).
    Each check adds or subtracts points; `scan` prints every line.
    Hard blocks stop ALL new stock buys regardless of score.
    """
    # hard blocks for stock buying
    max_india_vix: float = 22.0          # VIX above this = too much fear
    max_vix_jump_pct: float = 12.0       # VIX jumped >12 % in a day
    sp500_crash_pct: float = -2.5        # S&P 500 fell more than this last session
    heavy_inst_selling_cr: float = -5000.0  # FII + DII combined net below this
    # scoring thresholds
    global_weak_pct: float = -1.0        # avg of S&P/Nasdaq below -> -1
    global_strong_pct: float = 0.8       # avg above -> +1
    max_crude_jump_pct: float = 4.0      # crude spike -> -1
    usdinr_move_pct: float = 0.5         # rupee weakens -> -1, strengthens -> +1
    long_trend_band_pct: float = 0.3     # EMA50 within this % of EMA200 = flat (0), not up/down
    fii_5d_heavy_sell_cr: float = -10000.0  # 5-day FII selling streak -> -1
    fii_5d_strong_buy_cr: float = 5000.0    # 5-day FII buying -> +1
    fii_fut_long_bull_pct: float = 55.0  # FII index-futures long % above -> +1
    fii_fut_long_bear_pct: float = 35.0  # below -> -1 (below 25 -> -2)
    pcr_bull: float = 1.2                # put-call ratio above -> +1
    pcr_bear: float = 0.8                # below -> -1
    pcr_extreme: float = 1.7             # above -> 0 (crowded, reversal risk)
    breadth_bull_pct: float = 60.0       # % of Nifty 50 above 50-EMA -> +1
    breadth_bear_pct: float = 40.0       # -> -1
    # decisions
    min_score_for_stocks: int = 1        # buy stocks only if score >= this
    bull_score: int = 3                  # >= this: BULLISH (options: buy CE)
    bear_score: int = -3                 # <= this: BEARISH (options: buy PE)
    strong_score: int = 6                # |score| >= this (with confidence) = STRONGLY bullish/bearish
    min_confidence_options: int = 50     # % of categories agreeing, needed for CE/PE
    sideways_adx: float = 18.0           # Nifty daily ADX below this ...
    sideways_atr_ratio: float = 0.8      # ... and ATR below 80 % of its 100-day median = SIDEWAYS
    # each category's total is capped so correlated indicators can't stack up
    # VIX (level+change) and global cues (US close + US futures + Asia) are each ONE vote
    category_caps: tuple = (("trend", 3), ("volatility", 1), ("global", 1), ("macro", 1),
                            ("institutional", 3), ("options", 1), ("breadth", 1))


@dataclass
class OptionsConfig:
    """Nifty index options - PAPER TRADING ONLY in this version."""
    enabled: bool = True
    lot_size: int = 65                   # Nifty lot size from Jan 2026
    paper_lots: int = 5                  # standard paper-trading size: 5 lots (325 qty)
    strike_step: int = 50
    target_pct: float = 30.0             # on option premium (see README for why not 10 %)
    stop_loss_pct: float = 15.0          # on option premium
    max_risk_pct: float = 1.5            # max % of capital lost if SL hits (aligned with stock risk budget)
    max_premium_pct: float = 25.0        # max % of capital spent on premium
    debit_spread_enabled: bool = True    # cap risk via vertical debit spread when naked 1-lot exceeds risk budget
    spread_width_pts: int = 200          # OTM short-leg distance in Nifty points for vertical debit spreads
    min_days_to_expiry: int = 10         # longer expiry = slower time decay (was 5)
    exit_days_before_expiry: int = 1     # square off this many days before expiry
    # exits based on NIFTY's move, so time decay alone can't trigger a stop
    exit_basis: str = "underlying"       # "underlying" (default) or "premium" (old 30/15 rule)
    underlying_stop_pct: float = 0.35    # exit if Nifty moves this % against the trade
    underlying_target_pct: float = 0.7   # exit if Nifty moves this % in favour (2:1)
    premium_hard_stop_pct: float = 35.0  # safety net on the premium itself
    close_on_daily_limit: bool = True    # close open options once today's loss (incl. open) passes the daily limit
    max_hold_days: int = 3               # trading days; limits theta bleed
    est_half_spread_pct: float = 1.0     # paper fills pay half the bid-ask spread each way
    min_net_reward_risk: float = 1.5     # PROFIT CHECK: (target exit - entry - charges) / (entry - stop exit + charges)
    max_vix: float = 25.0                # premiums too expensive above this
    risk_free: float = 0.065             # for premium estimate when NSE data blocked


@dataclass
class StockFilters:
    ema_fast: int = 20
    ema_mid: int = 50
    ema_slow: int = 200
    rsi_period: int = 14
    rsi_min: float = 50.0
    rsi_max: float = 70.0               # avoid overbought
    adx_min: float = 20.0               # needs a real trend
    volume_mult: float = 1.5            # today's volume >= 1.5x 20-day average
    breakout_lookback: int = 20         # close above prior 20-day high
    max_dist_from_ema20_pct: float = 8.0  # don't chase extended moves
    min_atr_pct: float = 1.2            # stock must move enough to reach +10 %
    min_avg_turnover_cr: float = 50.0   # liquidity: 20-day avg turnover
    rs_days: int = 63                   # must beat Nifty over ~3 months
    skip_results_within_days: int = 7   # skip if quarterly results are this close
    results_unknown_skip: bool = True   # no results calendar available -> skip the stock


@dataclass
class CostConfig:
    """
    Approximate Indian charges (Nov 2026). Check a real contract note and adjust.
    STT: delivery 0.1 % buy+sell; option premium 0.15 % on sell (from 1-Apr-2026).
    """
    brokerage_delivery: float = 0.0          # Angel One advertises zero delivery brokerage
    brokerage_option_per_order: float = 20.0
    stt_delivery_pct: float = 0.1
    stt_option_sell_pct: float = 0.15
    exch_equity_pct: float = 0.00297         # NSE transaction charge (approx)
    exch_option_pct: float = 0.03503         # on premium (approx)
    sebi_per_crore: float = 10.0
    stamp_delivery_buy_pct: float = 0.015
    stamp_option_buy_pct: float = 0.003
    gst_pct: float = 18.0
    dp_charge_per_sell: float = 20.0         # depository charge per stock sold (approx)


def trade_costs(asset: str, buy_value: float, sell_value: float, cc: "CostConfig" = None) -> float:
    """Estimated round-trip charges in rupees for one trade."""
    cc = cc or CFG.costs
    turnover = buy_value + sell_value
    sebi = turnover * cc.sebi_per_crore / 1e7
    if asset == "option":
        brok = 2 * cc.brokerage_option_per_order
        stt = sell_value * cc.stt_option_sell_pct / 100
        exch = turnover * cc.exch_option_pct / 100
        stamp = buy_value * cc.stamp_option_buy_pct / 100
        dp = 0.0
    else:
        brok = 2 * cc.brokerage_delivery
        stt = turnover * cc.stt_delivery_pct / 100
        exch = turnover * cc.exch_equity_pct / 100
        stamp = buy_value * cc.stamp_delivery_buy_pct / 100
        dp = cc.dp_charge_per_sell if sell_value > 0 else 0.0
    gst = (brok + exch + sebi) * cc.gst_pct / 100
    return round(brok + stt + exch + sebi + stamp + gst + dp, 2)


@dataclass
class SafetyConfig:
    max_data_age_min: int = 30          # latest 15-min Nifty candle older than this = stale data
    # Real-money option scalping is refused until the frozen spec's forward test proves an edge
    # (>= go_live_min_trades post-freeze trades, Deflated Sharpe >= go_live_min_dsr, 95% CI > 0).
    # Turning this off is a deliberate decision to trade an unproven strategy with real money.
    require_forward_edge_for_live: bool = True
    weekly_loss_limit_pct: float = 3.0  # stop new trades for the week after this loss
    weekly_limit_in_paper: bool = True  # enforce weekly loss limit in paper trading to match live
    sl_gtt_buffer_pct: float = 2.5      # GTT stop-loss limit buffer below trigger (fills up to 2.5% gap-down)
    max_consecutive_losses: int = 3     # this many losing trades in a row -> stop for the day
    min_reward_risk: float = 1.5        # target/stop ratio must be at least this
    max_entry_drift_pct: float = 1.0    # skip if live price moved >1 % from the analysed price
    gap_pct: float = 0.8                # opening gap of this size counts as a gap day
    max_option_spread_pct: float = 2.0  # bid-ask spread limit (when NSE prices available)
    min_option_oi: float = 5000         # open interest (contracts) at the chosen strike
    min_option_volume: float = 5000     # contracts traded today at the chosen strike
    # live: what to do if broker stop-loss/target (GTT) cannot be confirmed for a position
    #   "monitor"           - alert, rely on the bot's 1-minute checks only
    #   "exit_now"          - sell immediately
    #   "exit_before_close" - keep retrying; sell at 15:20 if still unprotected (default)
    unprotected_policy: str = "exit_before_close"
    protection_deadline: dtime = dtime(15, 20)
    # fat-finger guards - independent of the sizing maths
    max_order_qty: int = 5000            # absolute share/contract cap per order
    max_order_value_pct: float = 30.0    # one order may not exceed this % of capital
    max_price_dev_pct: float = 7.0       # BUY price must be within 7 % of the previous close
    # exits
    pending_sell_timeout_sec: int = 180  # (kept for compatibility)
    stop_breach_grace_sec: int = 30      # pending sell + price below stop for this long -> cancel + market
    price_fail_alert: int = 5            # consecutive failed price checks on a held position -> CRITICAL
    # A same-day buy whose GTT can't be confirmed (e.g. T1 shares not accepted) is NOT force-sold
    # at 15:20: it is kept, alerted, and re-protected at the next start. Verify on the pilot trades.
    same_day_unprotected_policy: str = "keep_and_alert"   # or "exit" to follow unprotected_policy
    triggered_wait_checks: int = 3       # GTT triggered but no order after 3 checks -> re-protect
    gone_checks: int = 3                 # shares missing 3 checks in a row before 'sold outside bot'
    broker_candle_check: bool = True     # live: re-check signals on Angel's own daily candles


@dataclass
class Config:
    risk: RiskConfig = field(default_factory=RiskConfig)
    market: MarketFilters = field(default_factory=MarketFilters)
    stock: StockFilters = field(default_factory=StockFilters)
    options: OptionsConfig = field(default_factory=OptionsConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    costs: CostConfig = field(default_factory=CostConfig)
    entry_start: dtime = dtime(9, 30)   # first entry scan (skips the volatile first 15 min)
    entry_end: dtime = dtime(15, 16)    # last entry scan (the 15:15 candle close + delay)
    # Stocks: "close" = buy only in the closing window on a near-complete daily candle - the
    # same thing the backtest measures. "intraday" = buy at any 15-min scan (not backtested).
    stock_entry_mode: str = "close"
    # judged by the time the SCAN STARTED, so a slow 15:15 scan still counts
    stock_entry_window: tuple = (dtime(15, 0), dtime(15, 25))
    scan_every_min: int = 15            # re-analyse the market this often during the day
    scan_delay_sec: int = 20            # scan this many seconds after each 15-min candle closes
    confirm_scans: int = 2              # view must repeat this many scans in a row before
                                        # entering or flipping (2 = 30 min). 1 = no confirmation
    auto_stop: dtime = dtime(15, 35)    # 'run --auto' exits after this time
    monitor_interval_sec: int = 60      # price check interval for open positions
    market_open: dtime = dtime(9, 15)
    market_close: dtime = dtime(15, 30)
    scalp_entry_start: dtime = dtime(9, 20)   # unified intraday option/scalp entry window start (skips 9:15 open whip)
    scalp_entry_end: dtime = dtime(15, 10)    # unified intraday option/scalp entry window end


CFG = Config()

SCALP_ENTRY_START = CFG.scalp_entry_start
SCALP_ENTRY_END = CFG.scalp_entry_end

NIFTY50_SECTORS: dict[str, str] = {
    "HDFCBANK": "Financials", "ICICIBANK": "Financials", "SBIN": "Financials", "KOTAKBANK": "Financials",
    "AXISBANK": "Financials", "BAJFINANCE": "Financials", "BAJAJFINSV": "Financials", "HDFCLIFE": "Financials",
    "SBILIFE": "Financials", "SHRIRAMFIN": "Financials", "JIOFIN": "Financials", "BSE": "Financials",
    "PNB": "Financials", "BANKBARODA": "Financials", "YESBANK": "Financials", "SAMMAANCAP": "Financials",
    "HDFC": "Financials", "INDUSINDBK": "Financials",
    "TCS": "IT", "INFY": "IT", "HCLTECH": "IT", "TECHM": "IT", "WIPRO": "IT", "LTM": "IT", "LTIM": "IT",
    "RELIANCE": "Energy", "ONGC": "Energy", "NTPC": "Energy", "POWERGRID": "Energy", "COALINDIA": "Energy",
    "CAIRN": "Energy", "IOC": "Energy", "TATAPOWER": "Energy", "HINDPETRO": "Energy", "GAIL": "Energy", "BPCL": "Energy",
    "M&M": "Auto", "MARUTI": "Auto", "BAJAJ-AUTO": "Auto", "EICHERMOT": "Auto", "TMPV": "Auto", "TATAMOTORS": "Auto",
    "BOSCHLTD": "Auto", "HEROMOTOCO": "Auto",
    "HINDUNILVR": "Consumer", "ITC": "Consumer", "NESTLEIND": "Consumer", "TATACONSUM": "Consumer",
    "TITAN": "Consumer", "TRENT": "Consumer", "ASIANPAINT": "Consumer", "ETERNAL": "Consumer",
    "BRITANNIA": "Consumer", "ZEEL": "Consumer",
    "SUNPHARMA": "Healthcare", "CIPLA": "Healthcare", "DRREDDY": "Healthcare", "APOLLOHOSP": "Healthcare",
    "MAXHEALTH": "Healthcare", "AUROPHARMA": "Healthcare", "LUPIN": "Healthcare", "DIVISLAB": "Healthcare",
    "TATASTEEL": "Metals", "JSWSTEEL": "Metals", "HINDALCO": "Metals", "VEDL": "Metals",
    "LT": "Industrials", "BEL": "Industrials", "ADANIENT": "Industrials", "ADANIPORTS": "Industrials",
    "BHEL": "Industrials",
    "ULTRACEMCO": "Materials", "GRASIM": "Materials", "ACC": "Materials", "AMBUJACEM": "Materials",
    "SHREECEM": "Materials", "UPL": "Materials",
    "BHARTIARTL": "Telecom", "INDUSTOWER": "Telecom", "IDEA": "Telecom",
    "INDIGO": "Transport",
}

# Former NSE symbols mapped for historical backtest Yahoo Finance fallback when tickers rename
HISTORICAL_SYMBOL_ALIASES: dict[str, tuple[str, ...]] = {
    "TMPV": ("TATAMOTORS",),
    "ETERNAL": ("ZOMATO",),
    "LTM": ("LTIM",),
    "SAMMAANCAP": ("IBULHSGFIN",),
    "INDUSTOWER": ("INFRATEL",),
    "HINDPETRO": ("HPCL",),
}

# Nifty 50 constituents. The bot downloads the live list from NSE Indices
# each run (get_nifty50_list); this list is only the fallback if that fails.
# Fallback last updated Nov 2026 (after the 30-Sep-2026 rebalance: BSE in,
# WIPRO out; TATAMOTORS renamed TMPV after the Oct-2025 demerger).
NIFTY50_FALLBACK = [
    "ADANIENT", "ADANIPORTS", "APOLLOHOSP", "ASIANPAINT", "AXISBANK",
    "BAJAJ-AUTO", "BAJFINANCE", "BAJAJFINSV", "BEL", "BHARTIARTL",
    "BSE", "CIPLA", "COALINDIA", "DRREDDY", "EICHERMOT",
    "ETERNAL", "GRASIM", "HCLTECH", "HDFCBANK", "HDFCLIFE",
    "HINDALCO", "HINDUNILVR", "ICICIBANK", "INDIGO", "INFY",
    "ITC", "JIOFIN", "JSWSTEEL", "KOTAKBANK", "LT",
    "M&M", "MARUTI", "MAXHEALTH", "NESTLEIND", "NTPC",
    "ONGC", "POWERGRID", "RELIANCE", "SBILIFE", "SBIN",
    "SHRIRAMFIN", "SUNPHARMA", "TATACONSUM", "TATASTEEL", "TCS",
    "TECHM", "TITAN", "TMPV", "TRENT", "ULTRACEMCO",
]

NIFTY50_URLS = [
    "https://www.niftyindices.com/IndexConstituent/ind_nifty50list.csv",
    "https://nsearchives.nseindia.com/content/indices/ind_nifty50list.csv",
]


_N50: tuple = (None, None)


def get_nifty50_list() -> list[str]:
    """Current Nifty 50 symbols from NSE Indices (cached per day); falls back to the list above."""
    global _N50
    if _N50[0] == today_ist():
        return _N50[1]
    _N50 = (today_ist(), _fetch_nifty50_list())
    rebind(_N50=_N50)
    return _N50[1]


def _fetch_nifty50_list() -> list[str]:
    import io
    import requests
    for url in NIFTY50_URLS:
        try:
            r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
            r.raise_for_status()
            syms = pd.read_csv(io.StringIO(r.text))["Symbol"].str.strip().tolist()
            if 45 <= len(syms) <= 55:
                return syms
        except Exception:
            continue
    logging.getLogger("nifty50_bot").warning(
        "Could not download live Nifty 50 list - using built-in list")
    return NIFTY50_FALLBACK

YF = {
    "nifty": "^NSEI",
    "vix": "^INDIAVIX",
    "banknifty": "^NSEBANK",
    "sp500": "^GSPC",
    "nasdaq": "^IXIC",
    "crude": "BZ=F",
    "usdinr": "INR=X",
    "es_fut": "ES=F",       # S&P 500 futures - trade during Indian hours
    "nq_fut": "NQ=F",       # Nasdaq futures
    "nikkei": "^N225",
    "hangseng": "^HSI",
    "gold": "GC=F",
    "dxy": "DX-Y.NYB",      # US dollar index
    "us10y": "^TNX",        # US 10-year yield
}
