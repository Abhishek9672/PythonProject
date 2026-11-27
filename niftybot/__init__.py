"""
niftybot - Nifty 50 paper-trading bot, 5-minute view and local dashboard.

Start everything with:   python nifty50_bot.py        (same as: python nifty50_bot.py dashboard)

Modules, in load order (each one builds on the ones before it):
    config          settings, file locations, Nifty 50 list, data symbols
    logs            logging with credential masking
    indicators      EMA, RSI, ADX, ATR, MACD ...
    data            Yahoo Finance + NSE data feed
    signals         market view (score), event calendar, stock filters, scan
    options         Nifty option ideas (paper)
    sizing          position sizing, Angel One instrument list
    execdb          execution database (orders/audit) and alerts
    brokers         paper, Angel One and Zerodha brokers
    state           bot state, trade log, risk manager
    engine          the trading bot itself
    backtest        backtests, walk-forward, strategy comparison
    intraday_model  5-minute model: inputs, candle patterns, training, testing
    history5m       5-minute history on disk (Yahoo, Upstox, Angel One)
    intraday_view   NOW / NEXT / 30 MIN reading
    news            news headlines, global market snapshot
    advisor         CALL / PUT checks, signal checklist, paper HOLD/EXIT
    overnight       overnight CALL / PUT analysis
    livefeed        live Nifty price: Angel One stream, NSE, Yahoo
    optionchain     Nifty option chain: IV, PCR, OI, straddle, live spread cost (recorded)
    scalp           1-minute scalping: model, honest test, live reading, paper scalps
    volume          price-volume inputs from the heavyweight stocks, and the test of whether they help
    flow            live money flow every 5 s (50 stocks + futures order book / OI), recorded, testable
    dashboard       local web server for web/dashboard.html
    cli             command line

The code was one file before; to keep its behaviour identical, every module can use every name
from every other module (linked below), and settings that change while running (live-mode file
locations, the holiday list) are changed everywhere at once with config.rebind().
"""
from __future__ import annotations

from importlib import import_module as _imp

MODULES = ("config", "logs", "indicators", "data", "signals", "options", "sizing", "execdb", "brokers",
           "state", "engine", "backtest", "intraday_model", "history5m", "intraday_view", "news", "advisor",
           "overnight", "livefeed", "optionchain", "scalp", "volume", "flow", "governance", "docgen",
           "dashboard", "cli")
_mods = [_imp(f"{__name__}.{m}") for m in MODULES]

_names: dict = {}
for _m in _mods:
    for _k, _v in vars(_m).items():
        if not _k.startswith("__"):
            _names.setdefault(_k, _v)
for _m in _mods:                       # names defined later become visible to earlier modules too
    for _k, _v in _names.items():
        _m.__dict__.setdefault(_k, _v)

modules = dict(zip(MODULES, _mods))   # niftybot.modules["engine"] etc. (niftybot.backtest is the function)
globals().update({k: v for k, v in _names.items()})
__all__ = list(_names)
