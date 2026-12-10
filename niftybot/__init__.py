"""
niftybot - Nifty 50 paper-trading bot, 5-minute view and local dashboard.

Start everything with:   ./bot start   (or python nifty50_bot.py dashboard)

All modules in `niftybot` use strict explicit imports with zero implicit cross-module globals.
"""
from __future__ import annotations

from importlib import import_module as _imp

MODULES = (
    "config",
    "logs",
    "indicators",
    "data",
    "signals",
    "sizing",
    "options",
    "execdb",
    "angel_apps",
    "brokers",
    "order_updates",
    "live_scalp",
    "state",
    "engine_ops",
    "engine",
    "backtest",
    "intraday_model",
    "history5m",
    "news",
    "advisor",
    "intraday_view",
    "overnight",
    "governance",
    "livefeed",
    "optionchain",
    "scalp_v4",
    "scalp_parity",
    "scalp",
    "volume",
    "flow",
    "context_analyst",
    "context_filter",
    "scalp_pipeline",
    "ma_filter",
    "pipeline_reasons",
    "option_recorder",
    "portfolio_risk",
    "scalp_engine",
    "docgen",
    "mac_guard",
    "watchdog",
    "dashboard",
    "cli",
)

EXPLICIT_IMPORT_MODULES = frozenset({
    *MODULES,
    "angel_mode",
    "schemas",
    "lakehouse",
    "scheduler",
    "api_server",
    "worker_service",
})

_mods = [_imp(f"{__name__}.{m}") for m in MODULES]

_names: dict = {}
for _m in _mods:
    for _k, _v in vars(_m).items():
        if not _k.startswith("__"):
            _names.setdefault(_k, _v)

modules = dict(zip(MODULES, _mods))
globals().update({k: v for k, v in _names.items()})
__all__ = list(_names)
