"""
niftybot - Nifty 50 paper-trading bot, 5-minute view and local dashboard.

Start everything with:   ./bot start   (or python nifty50_bot.py dashboard)

Modules are migrating progressively from shared-namespace imports to strict explicit imports.
Modules listed in `EXPLICIT_IMPORT_MODULES` receive ZERO implicit cross-module globals.
"""
from __future__ import annotations

from importlib import import_module as _imp

EXPLICIT_IMPORT_MODULES = frozenset({
    "config",
    "logs",
    "indicators",
    "data",
    "signals",
    "sizing",
    "options",
    "execdb",
    "brokers",
    "state",
    "engine_ops",
    "engine",
    "optionchain",
    "scalp",
    "flow",
    "scalp_engine",
    "context_filter",
    "governance",
    "portfolio_risk",
    "docgen",
    "watchdog",
    "dashboard",
    "schemas",
    "lakehouse",
    "scheduler",
    "api_server",
    "worker_service",
})

MODULES = (
    "config",
    "logs",
    "indicators",
    "data",
    "signals",
    "sizing",
    "options",
    "execdb",
    "brokers",
    "state",
    "engine_ops",
    "engine",
    "backtest",
    "intraday_model",
    "history5m",
    "intraday_view",
    "news",
    "advisor",
    "overnight",
    "livefeed",
    "governance",
    "optionchain",
    "scalp",
    "volume",
    "flow",
    "context_filter",
    "portfolio_risk",
    "scalp_engine",
    "docgen",
    "watchdog",
    "dashboard",
    "cli",
)
_mods = [_imp(f"{__name__}.{m}") for m in MODULES]

_names: dict = {}
for _m in _mods:
    for _k, _v in vars(_m).items():
        if not _k.startswith("__"):
            _names.setdefault(_k, _v)
for _m_name, _m in zip(MODULES, _mods):
    if _m_name in EXPLICIT_IMPORT_MODULES:
        continue
    for _k, _v in _names.items():
        _m.__dict__.setdefault(_k, _v)

modules = dict(zip(MODULES, _mods))
globals().update({k: v for k, v in _names.items()})
__all__ = list(_names)
