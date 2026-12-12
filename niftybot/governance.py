"""Institutional execution governance, realistic microstructure fill simulation,
cross-book portfolio risk, continuous drift detection, statistical overfitting audits,
measured latency percentiles, and daily trade/block reconciliation."""
from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import math
import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from datetime import time as dtime

import numpy as np
import pandas as pd

from .advisor import M5_OPTION_RULES
from .config import (
    BASE_DIR,
    CFG,
    HOLIDAY_FILE,
    IST,
    ROOT_DIR,
    today_ist,
    trade_costs,
)
from .indicators import norm_cdf
from .logs import log
from .signals import KNOWN_HOLIDAYS
from .sizing import nifty_lot_size


# ---------------------------------------------------------------------------
# 1. SEPARATED PRODUCTION vs RESEARCH CONFIGURATION & FINGERPRINTING
# ---------------------------------------------------------------------------
class _FrozenConfigMapping:
    """Read-only mapping interface for frozen config dataclasses (blocks runtime mutation)."""

    def __getitem__(self, key: str):
        try:
            return getattr(self, key)
        except AttributeError as e:
            raise KeyError(key) from e

    def get(self, key: str, default=None):
        return getattr(self, key, default)

    def keys(self):
        return [f.name for f in dataclasses.fields(self)]

    def __iter__(self):
        return iter(self.keys())

    def __len__(self):
        return len(dataclasses.fields(self))

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and hasattr(self, key)

    def items(self):
        return [(k, getattr(self, k)) for k in self.keys()]

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class ProdScalpConfig(_FrozenConfigMapping):
    env: str = "production"
    # Feed freshness gates (seconds)
    max_spot_age_s: float = 15.0
    max_chain_age_s: float = 90.0
    max_flow_age_s: float = 35.0
    require_live_chain: bool = True
    require_flow_feed: bool = False          # flow blocks when attached & failing; optional if flow watcher disabled
    # Executable option quote gates
    max_quote_age_s: float = 75.0
    max_spread_pts: float = 2.50
    max_spread_pct: float = 2.80
    reject_spread_pts: float = 3.50           # hard order-rejection spread ceiling at fill time
    max_cost_vs_model_mult: float = 1.35      # reject if live all-in cost > 1.35x modelled cost
    min_atm_oi: int = 15000                   # minimum open interest on ATM strike
    # Pre-entry composite quality gate (0..100)
    min_quality_score: int = 55
    # Manual ticket safety controls (zero risk bypass)
    manual_confirm_ttl_s: float = 15.0
    manual_cooldown_s: float = 180.0          # 3-minute minimum cooldown between manual scalps
    manual_requires_profit_side: bool = True  # manual CALL/PUT only on the side the live profit gate picked, all edge gates green
    # Cross-book portfolio risk limits (% of CFG.risk.capital) - unified with CFG.risk.daily_loss_limit_pct (2.0%)
    portfolio_daily_loss_pct: float = 2.0
    portfolio_max_open_risk_pct: float = 5.0
    portfolio_max_option_prem_pct: float = 35.0
    max_directional_positions: int = 2
    # Deterministic tick-level rupee stop, profit-only trail & dead-money scratch
    max_position_loss_rs: float = 2000.0      # hard net rupee stop per 1m scalp position
    live_mirror_min_ev_pts: float = 0.0       # practice trades copied to Angel need at least this expected value
    live_learning_mode: bool = True           # below-EV practice trades still go to Angel, at probe size, so the bot learns
    live_probe_lots: int = 1                  # lots for those learning trades (the day lock and loss cap still apply)
    live_apply_learner: bool = True           # playbooks the 1-lot learner marks as losing stay on paper until they recover
    live_exit_mode: str = "simple"            # "simple": real-money scalps use niftybot/simple_exit.py; "strategy": the strategy's exits
    simple_stop_pts: float = 30.0             # simple exit: stop this many NIFTY pts from entry
    simple_trail_arm_pts: float = 15.0        # simple exit: start trailing once NIFTY moved this far in favour
    simple_trail_giveback: float = 0.40       # simple exit: give back this share of the best move
    simple_max_hold_min: float = 30.0         # simple exit: close after this many minutes (and by 15:10)
    edge_gate_on: bool = True                 # real money only for playbooks with a positive forward paper record (edge_gate.py)
    edge_since: str = "2026-12-14"            # paper trades from this date count (first day with the simple exit on paper)
    edge_window: int = 40                     # score each playbook on its last this-many paper trades
    edge_min_trades: int = 20                 # fewer paper trades than this: paper only
    edge_k: float = 1.0                       # average minus k standard errors must be above zero for 1 lot
    edge_proven_trades: int = 40              # at least this many trades ...
    edge_proven_k: float = 1.5                # ... and average minus this many standard errors above zero: selected lots
    edge_charges_rs: float = 71.0             # brokerage and taxes per 1-lot round trip, taken off each paper trade
    edge_slip_pts: float = 1.0                # option points taken off each paper trade (real fills are worse)
    edge_cut_k: float = 1.0                   # learning mode: drop a playbook to paper when average + this many standard errors < 0
    live_min_mom30_pts: float = 35.0         # real money only when NIFTY moved >= this many pts in the trade's direction over 30 min (0 = off)
    tf5m_risk_pct: float = 2.5                # max % of capital at ATR stop on 5m/15m scalps (₹2,500 on ₹1L)
    tf5m_max_position_loss_rs: float = 2500.0 # hard per-position stop budget for 5m/15m scalps
    trail_arm_net_rs: float = 2150.0          # arm ₹2,000 trail ONLY once net profit >= +₹2,150 (locks >= +₹150 net)
    trail_step_rs: float = 2000.0             # exit when net P&L pulls back ₹2,000 from peak_net_rs
    dead_money_sec: int = 180                 # scratch stalling scalps after 180s if impulse failed
    dead_money_min_atr_frac: float = 0.35     # minimum MFE fraction of 1m ATR within dead_money_sec
    enable_live_playbook_filter: bool = True  # enforce rolling 1-lot expectancy & VWAP-chasing learner on live orders
    require_llm_context: bool = False         # when True (or ANTHROPIC_API_KEY set + enforced), gates auto-signals on context filter
    # Drift thresholds that automatically demote model to SHADOW mode
    drift_max_abs_z: float = 1.35
    drift_max_outlier_frac: float = 0.22
    drift_max_cost_ratio: float = 1.50
    drift_max_regime_tvd: float = 0.55
    drift_min_trades_eval: int = 8
    drift_max_ev_shortfall_pts: float = 2.50


@dataclass(frozen=True)
class ResearchScalpConfig(_FrozenConfigMapping):
    env: str = "research"
    purge_bars: int = 30                      # >= max holding horizon (30m) purged before every test fold
    embargo_days: int = 1                     # 1 full session embargo between train & test blocks
    bootstrap_iters: int = 600
    min_dsr_prob: float = 0.95                # strict Deflated Sharpe go-live requirement
    min_hold_trades: int = 100                # minimum untouched holdout trades for live approval
    require_ci_positive: bool = True          # 95% block-bootstrap CI lower bound must exceed 0
    seal_holdout_in_fit: bool = True          # never fit live Ridge weights or calibrators on holdout bars
    practice_research_only: bool = True       # practice stream is strictly telemetry; never an execution candidate


PROD_SCALP_CONFIG = ProdScalpConfig()
RESEARCH_SCALP_CONFIG = ResearchScalpConfig()

S1_BLOCKED_FILE = BASE_DIR / "scalp_blocked.csv"
S1_RETRAIN_LOG_FILE = BASE_DIR / "scalp_retrain_log.jsonl"
BOT_HEARTBEAT_FILE = BASE_DIR / "bot_heartbeat.json"
RISK_APPROVAL_LOCK_FILE = BASE_DIR / "risk_approval.lock"
RISK_RESERVATIONS_FILE = BASE_DIR / "risk_reservations.json"
RISK_LOCK_TIMEOUT_S = 2.0
RESERVATION_TTL_S = 60.0
S1_OPEN_POS_MAX_AGE_S = 30.0
BLOCKED_COLS = ["time", "bar", "source", "side", "spot", "model_ev", "live_ev", "model_cost", "live_cost",
                "spread_pts", "quality_score", "primary_reason", "all_reasons", "config_id"]


class RiskLockTimeoutError(RuntimeError):
    """Raised when cross_process_risk_lock cannot acquire the non-blocking flock within timeout_s."""


_RISK_PROC_RLOCK = threading.RLock()
_RISK_PROC_STATE: dict = {"depth": 0, "fd": None}
_REAL_OS_SLEEP = time.sleep


@contextlib.contextmanager
def cross_process_risk_lock(timeout_s: float = RISK_LOCK_TIMEOUT_S):
    """Re-entrant cross-thread AND non-blocking bounded cross-process file lock (`LOCK_NB` with retry
    up to `timeout_s`). Raises `RiskLockTimeoutError` if contended past `timeout_s` so exits never stall."""
    deadline = time.monotonic() + max(0.01, float(timeout_s))
    got_rlock = _RISK_PROC_RLOCK.acquire(timeout=max(0.01, float(timeout_s)))
    if not got_rlock:
        raise RiskLockTimeoutError(f"in-process risk lock busy after {timeout_s:.2f}s")
    try:
        if _RISK_PROC_STATE["depth"] == 0:
            RISK_APPROVAL_LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(RISK_APPROVAL_LOCK_FILE, os.O_CREAT | os.O_RDWR)
            locked = False
            try:
                while True:
                    try:
                        try:
                            import fcntl
                            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except ImportError:
                            import msvcrt
                            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                        locked = True
                        break
                    except OSError as lock_err:
                        if time.monotonic() >= deadline:
                            raise RiskLockTimeoutError(
                                f"cross-process risk lock busy after {timeout_s:.2f}s - entry refused"
                            ) from lock_err
                        _REAL_OS_SLEEP(0.02)
            except BaseException:
                if not locked:
                    os.close(fd)
                raise
            _RISK_PROC_STATE["fd"] = fd
        _RISK_PROC_STATE["depth"] += 1
        try:
            yield
        finally:
            _RISK_PROC_STATE["depth"] -= 1
            if _RISK_PROC_STATE["depth"] == 0 and _RISK_PROC_STATE["fd"] is not None:
                fd_close = _RISK_PROC_STATE["fd"]
                _RISK_PROC_STATE["fd"] = None
                try:
                    import fcntl
                    fcntl.flock(fd_close, fcntl.LOCK_UN)
                except ImportError:
                    try:
                        import msvcrt
                        msvcrt.locking(fd_close, msvcrt.LK_UNLCK, 1)
                    except Exception as e:
                        log.debug("Windows unlock of risk_approval.lock failed: %s", e)
                except Exception as e:
                    log.debug("Unlock of risk_approval.lock failed: %s", e)
                os.close(fd_close)
    finally:
        _RISK_PROC_RLOCK.release()

# Official historical NSE Capital Market / F&O weekday trading holidays (2016-2025)
# Covers the full 10-year walk-forward backtest window so `s1_is_expiry` and session gates shift holiday expiries accurately.
HISTORICAL_NSE_HOLIDAYS: frozenset[date] = frozenset(
    date.fromisoformat(s)
    for s in (
        # 2016
        "2016-01-26", "2016-03-07", "2016-03-24", "2016-03-25", "2016-04-14", "2016-04-15",
        "2016-04-19", "2016-07-06", "2016-08-15", "2016-09-05", "2016-09-13", "2016-10-11",
        "2016-10-12", "2016-10-31", "2016-11-14",
        # 2017
        "2017-01-26", "2017-02-24", "2017-03-13", "2017-04-04", "2017-04-14", "2017-05-01",
        "2017-06-26", "2017-08-15", "2017-08-25", "2017-10-02", "2017-10-19", "2017-10-20",
        "2017-12-25",
        # 2018
        "2018-01-26", "2018-02-13", "2018-03-02", "2018-03-29", "2018-03-30", "2018-05-01",
        "2018-08-15", "2018-08-22", "2018-09-13", "2018-09-20", "2018-10-02", "2018-10-18",
        "2018-11-07", "2018-11-08", "2018-11-23", "2018-12-25",
        # 2019
        "2019-03-04", "2019-03-21", "2019-04-17", "2019-04-19", "2019-04-29", "2019-05-01",
        "2019-06-05", "2019-08-12", "2019-08-15", "2019-09-02", "2019-09-10", "2019-10-02",
        "2019-10-08", "2019-10-21", "2019-10-28", "2019-11-12", "2019-12-25",
        # 2020
        "2020-02-21", "2020-03-10", "2020-04-02", "2020-04-06", "2020-04-10", "2020-04-14",
        "2020-05-01", "2020-05-25", "2020-10-02", "2020-11-16", "2020-11-30", "2020-12-25",
        # 2021
        "2021-01-26", "2021-03-11", "2021-03-29", "2021-04-02", "2021-04-14", "2021-04-21",
        "2021-05-13", "2021-07-21", "2021-08-19", "2021-09-10", "2021-10-15", "2021-11-04",
        "2021-11-05", "2021-11-19",
        # 2022
        "2022-01-26", "2022-03-01", "2022-03-18", "2022-04-14", "2022-04-15", "2022-05-03",
        "2022-08-09", "2022-08-15", "2022-08-31", "2022-10-05", "2022-10-24", "2022-10-26",
        "2022-11-08",
        # 2023
        "2023-01-26", "2023-03-07", "2023-03-30", "2023-04-04", "2023-04-07", "2023-04-14",
        "2023-05-01", "2023-06-29", "2023-08-15", "2023-09-19", "2023-10-02", "2023-10-24",
        "2023-11-14", "2023-11-27", "2023-12-25",
        # 2024
        "2024-01-22", "2024-01-26", "2024-03-08", "2024-03-25", "2024-03-29", "2024-04-11",
        "2024-04-17", "2024-05-01", "2024-05-20", "2024-06-17", "2024-07-17", "2024-08-15",
        "2024-10-02", "2024-11-01", "2024-11-15", "2024-11-20", "2024-12-25",
        # 2025
        "2025-02-26", "2025-03-14", "2025-03-31", "2025-04-10", "2025-04-14", "2025-04-18",
        "2025-05-01", "2025-08-15", "2025-08-27", "2025-10-02", "2025-10-21", "2025-10-22",
        "2025-11-05", "2025-12-25",
    )
)

_HOLIDAY_MEM: dict = {"path": None, "mtime": None, "dates": set()}


def nse_holiday_dates(include_historical: bool = True) -> set[date]:
    """Fast cached set of NSE equity/derivatives holiday dates from HISTORICAL_NSE_HOLIDAYS (2019-2025),
    KNOWN_HOLIDAYS, and HOLIDAY_FILE."""
    out: set[date] = set(HISTORICAL_NSE_HOLIDAYS) if include_historical else set()
    if KNOWN_HOLIDAYS:
        out.update(KNOWN_HOLIDAYS)
    try:
        if HOLIDAY_FILE.exists():
            st_m = HOLIDAY_FILE.stat().st_mtime_ns
            if _HOLIDAY_MEM["path"] == str(HOLIDAY_FILE) and _HOLIDAY_MEM["mtime"] == st_m:
                out.update(_HOLIDAY_MEM["dates"])
            else:
                raw = json.loads(HOLIDAY_FILE.read_text())
                parsed = {date.fromisoformat(x) for x in (raw.get("dates") or [])}
                _HOLIDAY_MEM.update(path=str(HOLIDAY_FILE), mtime=st_m, dates=parsed)
                out.update(parsed)
    except Exception as e:
        log.warning("Could not read NSE holiday cache %s: %s", HOLIDAY_FILE, e)
    return out


def december_holiday_rollover_warning(day: date | None = None) -> str | None:
    """Every December, verify that next year's NSE trading holidays are already populated;
    return an actionable warning string if missing so operators add December's NSE circular on time."""
    cur = day or today_ist()
    if cur.month != 12:
        return None
    next_yr = cur.year + 1
    has_next = any(d.year == next_yr for d in nse_holiday_dates(include_historical=True))
    if has_next:
        return None
    return (
        f"NSE holiday calendar reminder: December {cur.year} has arrived and no {next_yr} NSE trading "
        f"holidays are loaded yet — add {next_yr} dates to HISTORICAL_NSE_HOLIDAYS / config/nse_holidays.json before Jan 1."
    )


def is_nse_trading_session(now: datetime, start: dtime = dtime(9, 15), end: dtime = dtime(15, 30)) -> bool:
    """True only on non-holiday NSE weekdays within [start, end] IST."""
    if now.weekday() >= 5:
        return False
    if not (start <= now.time() <= end):
        return False
    return now.date() not in nse_holiday_dates()


def is_regular_session_timestamp(ts_val: object) -> bool:
    """True if an ISO / 'YYYY-MM-DD HH:MM:SS' timestamp falls inside regular NSE session hours (09:15..15:30)
    and not on an NSE holiday (excludes after-hours test rows like 18:03 / 22:04 / 23:13)."""
    s = str(ts_val or "").strip()
    if len(s) < 16:
        return False
    try:
        d = date.fromisoformat(s[:10])
        if d in nse_holiday_dates():
            return False
        hhmm = s[11:16]
        return "09:15" <= hhmm <= "15:30"
    except Exception:
        return False


def s1_write_open_pos(pos: dict | None, unrealised_rs: float = 0.0) -> None:
    """Point 20: Persist open execution scalp position atomically in SQLite (`ExecDB`) only."""
    try:
        from . import config as _c
        from .scalp_v4 import sync_write_open_pos

        sync_write_open_pos(pos, unrealised_rs, _c.DB_FILE)
    except Exception as e:
        log.warning("Could not persist open scalp position in SQLite: %s", e)


def shift_expiry_for_holidays(d: date, holidays: set[date] | None = None) -> date:
    """When scheduled NSE weekly expiry falls on a holiday or weekend, shift to the preceding trading day."""
    hols = nse_holiday_dates() if holidays is None else holidays
    cur = d
    for _ in range(10):
        if cur.weekday() < 5 and cur not in hols:
            return cur
        cur -= timedelta(days=1)
    return cur


def s1_read_open_pos(day: date | None = None, now_ts: float | None = None,
                     max_age_s: float = S1_OPEN_POS_MAX_AGE_S, strict: bool = False) -> tuple[dict | None, float]:
    """Point 20: Read cross-process open execution scalp position strictly from SQLite (`ExecDB`)."""
    from . import config as _c
    from .scalp_v4 import sync_read_open_pos

    return sync_read_open_pos(
        _c.DB_FILE, is_regular_session_timestamp,
        day=day, now_ts=now_ts, max_age_s=max_age_s, strict=strict,
    )


def write_risk_reservation(approval_id: str, book: str, asset: str, symbol: str, qty: int,
                           value_rs: float, risk_rs: float, direction: str = "",
                           ttl_s: float = RESERVATION_TTL_S, now_ts: float | None = None) -> dict:
    """Persist a pending risk reservation atomically under `cross_process_risk_lock` so concurrent
    processes cannot overspend the shared risk budget while an order is in flight to the broker."""
    cur_t = float(now_ts if now_ts is not None else time.time())
    items = active_risk_reservations(now_ts=cur_t)
    items = [r for r in items if r.get("id") != approval_id]
    rec = {
        "id": str(approval_id),
        "book": str(book),
        "asset": str(asset),
        "symbol": str(symbol),
        "qty": int(qty),
        "value_rs": round(float(value_rs), 2),
        "risk_rs": round(float(risk_rs), 2),
        "direction": str(direction or ""),
        "created_ts": cur_t,
        "expires_ts": cur_t + float(ttl_s),
    }
    items.append(rec)
    RISK_RESERVATIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = RISK_RESERVATIONS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps({"reservations": items}, default=str))
    os.replace(tmp, RISK_RESERVATIONS_FILE)
    return rec


def release_risk_reservation(approval_id: str | None) -> None:
    """Clear a pending risk reservation upon fill, cancel, or terminal order error."""
    if not approval_id or not RISK_RESERVATIONS_FILE.exists():
        return
    try:
        with cross_process_risk_lock(timeout_s=0.5):
            if not RISK_RESERVATIONS_FILE.exists():
                return
            raw = json.loads(RISK_RESERVATIONS_FILE.read_text())
            items = [r for r in (raw.get("reservations") or [])
                     if r.get("id") != approval_id and float(r.get("expires_ts") or 0.0) > time.time()]
            if not items:
                RISK_RESERVATIONS_FILE.unlink(missing_ok=True)
            else:
                tmp = RISK_RESERVATIONS_FILE.with_suffix(".tmp")
                tmp.write_text(json.dumps({"reservations": items}, default=str))
                os.replace(tmp, RISK_RESERVATIONS_FILE)
    except Exception as e:
        log.warning("Could not release risk reservation %s: %s", approval_id, e)


def active_risk_reservations(now_ts: float | None = None,
                             exclude_ids: set[str] | None = None) -> list[dict]:
    """Return all unexpired pending risk reservations across processes, pruning expired ones."""
    if not RISK_RESERVATIONS_FILE.exists():
        return []
    cur_t = float(now_ts if now_ts is not None else time.time())
    raw = json.loads(RISK_RESERVATIONS_FILE.read_text())
    all_items = list(raw.get("reservations") or [])
    live_items = [r for r in all_items if float(r.get("expires_ts") or 0.0) > cur_t]
    if len(live_items) != len(all_items):
        try:
            if not live_items:
                RISK_RESERVATIONS_FILE.unlink(missing_ok=True)
            else:
                tmp = RISK_RESERVATIONS_FILE.with_suffix(".tmp")
                tmp.write_text(json.dumps({"reservations": live_items}, default=str))
                os.replace(tmp, RISK_RESERVATIONS_FILE)
        except Exception as e:
            log.debug("Could not prune expired risk reservations: %s", e)
    if exclude_ids:
        return [r for r in live_items if r.get("id") not in exclude_ids]
    return live_items


def git_head_commit() -> str:
    """Read current Git HEAD short SHA directly from .git without spawning a shell."""
    try:
        git_dir = ROOT_DIR / ".git"
        head_file = git_dir / "HEAD"
        if not head_file.exists():
            return "nogit"
        head = head_file.read_text().strip()
        if head.startswith("ref: "):
            ref_path = git_dir / head[5:]
            if ref_path.exists():
                return ref_path.read_text().strip()[:10]
            packed = git_dir / "packed-refs"
            if packed.exists():
                target_ref = head[5:]
                for ln in packed.read_text().splitlines():
                    if ln and not ln.startswith("#") and ln.endswith(" " + target_ref):
                        return ln.split()[0][:10]
            return "unborn"
        return head[:10]
    except Exception as e:
        log.debug("Could not read git HEAD commit: %s", e)
        return "nogit"


def s1_last_retrain_spec_hash() -> str | None:
    """Return the spec_hash of the most recent logged training run, if any."""
    try:
        if not S1_RETRAIN_LOG_FILE.exists():
            return None
        lines = [ln for ln in S1_RETRAIN_LOG_FILE.read_text().splitlines() if ln.strip()]
        if not lines:
            return None
        return json.loads(lines[-1]).get("spec_hash")
    except Exception as e:
        log.warning("Could not read last retrain spec hash: %s", e)
        return None


def s1_retrain_run_count(only_peeks: bool = True) -> int:
    """Count logged training runs. When `only_peeks=True` (default for DSR N_trials),
    counts only manual `--retrain` runs and model/rule specification changes - NOT routine
    scheduled daily walk-forward data refreshes where zero human re-tuning occurred."""
    try:
        if not S1_RETRAIN_LOG_FILE.exists():
            return 0
        cnt = 0
        for ln in S1_RETRAIN_LOG_FILE.read_text().splitlines():
            if not ln.strip():
                continue
            if not only_peeks:
                cnt += 1
                continue
            try:
                rec = json.loads(ln)
                kind = rec.get("kind", "manual_retrain")
                if kind in ("manual_retrain", "spec_change"):
                    cnt += 1
            except Exception:
                cnt += 1
        return cnt
    except Exception as e:
        log.warning("Could not read retrain log %s: %s", S1_RETRAIN_LOG_FILE, e)
        return 0


def s1_retrain_extra_trials(default_grid_n: int = 48) -> int:
    """Cumulative extra trials to add to DSR `n_trials` from historical retrain peeks:
    - `scheduled_daily_refresh`: +0 trials (routine walk-forward roll, unchanged spec)
    - `manual_retrain`: +1 trial (same spec re-evaluated manually)
    - `spec_change`: +grid_n (48) trials (full setup x EV grid re-searched under new spec)."""
    try:
        if not S1_RETRAIN_LOG_FILE.exists():
            return 0
        total = 0
        for ln in S1_RETRAIN_LOG_FILE.read_text().splitlines():
            if not ln.strip():
                continue
            try:
                rec = json.loads(ln)
                if "trials_added" in rec:
                    total += max(0, int(rec["trials_added"]))
                else:
                    kind = rec.get("kind", "manual_retrain")
                    if kind == "spec_change":
                        total += int(default_grid_n)
                    elif kind == "manual_retrain":
                        total += 1
            except Exception:
                total += 1
        return total
    except Exception as e:
        log.warning("Could not read retrain trial count from %s: %s", S1_RETRAIN_LOG_FILE, e)
        return 0


def s1_record_retrain_run(M: dict, kind: str = "manual_retrain", spec_hash: str = "",
                          grid_n: int = 48) -> int:
    """Append an immutable training run record (`manual_retrain` | `spec_change` | `scheduled_daily_refresh`).
    A `spec_change` adds the full `grid_n` (48) trials to DSR; `scheduled_daily_refresh` adds 0."""
    try:
        S1_RETRAIN_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        prev_total = s1_retrain_run_count(only_peeks=False)
        run_no = prev_total + 1
        trials_added = int(grid_n) if kind == "spec_change" else (1 if kind == "manual_retrain" else 0)
        rp = (M or {}).get("report") or {}
        hold = rp.get("holdout") or {}
        bias = rp.get("bias_audit") or {}
        rec = {
            "run": run_no,
            "kind": kind,
            "trials_added": trials_added,
            "spec_hash": spec_hash,
            "ts": datetime.now(IST).isoformat(timespec="seconds"),
            "git_commit": git_head_commit(),
            "version": (M or {}).get("version"),
            "fingerprint": (M or {}).get("fingerprint"),
            "days": (M or {}).get("days"),
            "setup": (M or {}).get("setup"),
            "thr": (M or {}).get("thr"),
            "hold_trades": hold.get("trades", 0),
            "hold_avg_pts": hold.get("avg_pts"),
            "dsr_prob": bias.get("dsr_prob"),
            "n_trials": bias.get("n_trials"),
            "gate_ok": ((M or {}).get("gate") or {}).get("ok", False),
        }
        with S1_RETRAIN_LOG_FILE.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
        return s1_retrain_extra_trials(grid_n)
    except Exception as e:
        log.warning("Could not append retrain audit record: %s", e)
        return 0


def s1_config_fingerprint(M: dict | None, prod_cfg: ProdScalpConfig | dict | None = None) -> str:
    """Deterministic versioned SHA-256 fingerprint over model, features, setup, CFG dataclasses, prod & research configs, and git commit."""
    cfg = prod_cfg or PROD_SCALP_CONFIG
    prod_map = cfg.to_dict() if hasattr(cfg, "to_dict") else {k: cfg[k] for k in sorted(cfg)}
    res_map = RESEARCH_SCALP_CONFIG.to_dict()
    git_sha = git_head_commit()
    payload = {
        "git": git_sha,
        "version": (M or {}).get("version", "untrained"),
        "model_fp": (M or {}).get("fingerprint", ""),
        "setup": (M or {}).get("setup", {}),
        "thr": (M or {}).get("thr"),
        "cost_pts": (M or {}).get("cost_pts"),
        "n_features": len((M or {}).get("features") or []),
        "prod": prod_map,
        "research": res_map,
        "bot_cfg": dataclasses.asdict(CFG),
    }
    raw = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":")).encode()
    digest = hashlib.sha256(raw).hexdigest()[:10]
    from . import scalp as _sc
    ver = (M or {}).get("version") or getattr(_sc, "S1_VERSION", "s1-v3")
    env_name = prod_map.get("env", "prod")
    return f"{ver}:{env_name}:{git_sha[:7]}:{digest}"


# ---------------------------------------------------------------------------
# 2. MEASURED LATENCY TELEMETRY (p50 / p95 / p99 - NEVER STATIC CLAIMS)
# ---------------------------------------------------------------------------
class LatencyTracker:
    """Thread-safe ring buffers measuring actual p50 / p95 / p99 latencies in milliseconds."""
    CHANNELS = ("tick_to_server", "inference", "sse_delivery", "browser_render")

    def __init__(self, maxlen: int = 512):
        self._lock = threading.Lock()
        self._bufs: dict[str, deque] = {k: deque(maxlen=maxlen) for k in self.CHANNELS}
        self._counts: dict[str, int] = {k: 0 for k in self.CHANNELS}

    def record(self, channel: str, ms: float | None):
        if ms is None or not np.isfinite(ms) or ms < 0 or ms > 60000:
            return
        with self._lock:
            if channel not in self._bufs:
                self._bufs[channel] = deque(maxlen=512)
                self._counts[channel] = 0
            self._bufs[channel].append(float(ms))
            self._counts[channel] += 1

    def stats(self, channel: str) -> dict:
        with self._lock:
            arr = list(self._bufs.get(channel) or ())
            total = self._counts.get(channel, 0)
        if not arr:
            return {"n": 0, "total": total, "last_ms": None, "p50_ms": None, "p95_ms": None, "p99_ms": None}
        a = np.asarray(arr, float)
        p50, p95, p99 = np.percentile(a, [50, 95, 99])
        return {
            "n": len(arr),
            "total": total,
            "last_ms": round(float(a[-1]), 2),
            "p50_ms": round(float(p50), 2),
            "p95_ms": round(float(p95), 2),
            "p99_ms": round(float(p99), 2),
        }

    def snapshot(self) -> dict:
        return {ch: self.stats(ch) for ch in self.CHANNELS}


LATENCY = LatencyTracker()


# ---------------------------------------------------------------------------
# 3. SELECTION-BIAS AUDIT: DEFLATED SHARPE, PBO & BLOCK BOOTSTRAP 95% CI
# ---------------------------------------------------------------------------
def _norm_ppf(p: float) -> float:
    """Acklam rational approximation to standard normal inverse CDF."""
    p = min(max(float(p), 1e-9), 1.0 - 1e-9)
    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00)
    pl, ph = 0.02425, 1.0 - 0.02425
    if p < pl:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    if p <= ph:
        q = p - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
        ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)


def s1_overfit_metrics(hold_tr: np.ndarray, dates: np.ndarray, grid: list[dict],
                       fold_scores: np.ndarray | None = None, n_boot: int = 600, seed: int = 42,
                       extra_trials: int = 0) -> dict:
    """Selection-bias correction: Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014),
    cross-fold Probability of Backtest Overfitting (PBO), and day-block bootstrap 95% CI.
    Includes cumulative retrain peeks (`extra_trials`) in N_trials to penalize holdout snooping."""
    base_trials = max(1, len(grid))
    retrain_peeks = max(0, int(extra_trials))
    n_trials = base_trials + retrain_peeks
    out = {
        "n_trials": n_trials,
        "grid_trials": base_trials,
        "retrain_peeks": retrain_peeks,
        "effective_trials": float(n_trials),
        "dsr_prob": 0.0,
        "sr_per_trade": 0.0,
        "sr0_hurdle": 0.0,
        "pbo_pct": None,
        "holdout_ci95_pts": [0.0, 0.0],
        "boot_prob_pos": 0.0,
    }
    # 1) PBO estimate across walk-forward folds + average pairwise correlation rho across trials
    avg_rho = 0.0
    if fold_scores is not None and fold_scores.ndim == 2 and fold_scores.shape[0] >= 3 and fold_scores.shape[1] >= 2:
        med = np.nanmedian(fold_scores, axis=1)
        K, M_t = fold_scores.shape
        under = 0
        valid_f = 0
        for fk in range(K):
            ins = np.delete(fold_scores, fk, axis=0)
            tot_ins = np.nansum(ins, axis=0)
            best_j = int(np.nanargmax(tot_ins))
            oos_val = fold_scores[fk, best_j]
            if np.isfinite(oos_val) and np.isfinite(med[fk]):
                valid_f += 1
                if oos_val <= med[fk]:
                    under += 1
        if valid_f > 0:
            out["pbo_pct"] = round(100.0 * under / valid_f, 1)
        col_sd = np.nanstd(fold_scores, axis=0)
        active_cols = fold_scores[:, col_sd > 1e-8]
        if active_cols.shape[1] >= 2:
            corr = np.corrcoef(active_cols, rowvar=False)
            iu = np.triu_indices(corr.shape[0], k=1)
            vals = corr[iu]
            vals = vals[np.isfinite(vals)]
            if len(vals):
                avg_rho = float(np.clip(np.mean(vals), 0.0, 0.85))

    if not len(hold_tr):
        return out

    net = hold_tr[:, 2].astype(float)
    n_tr = len(net)
    mu = float(np.mean(net))
    sd = float(np.std(net, ddof=1)) if n_tr > 1 else 0.0

    # 2) Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014 Eq. 8 & Sec. 3 effective trials under H0)
    # Effective independent trials across correlated grid + independent retrain peeks
    n_eff = max(1.0, avg_rho + (1.0 - avg_rho) * base_trials + retrain_peeks)
    out["effective_trials"] = round(n_eff, 1)
    # Null sampling standard error of per-trade Sharpe over n_tr holdout trades under H0 (mu = 0)
    sigma_sr0 = 1.0 / math.sqrt(max(n_tr - 1, 1))
    euler_gamma = 0.5772156649
    if n_eff > 1.001:
        sr0 = sigma_sr0 * (
            (1.0 - euler_gamma) * _norm_ppf(1.0 - 1.0 / n_eff)
            + euler_gamma * _norm_ppf(1.0 - 1.0 / (n_eff * math.e))
        )
    else:
        sr0 = 0.0
    out["sr0_hurdle"] = round(sr0, 4)

    if sd > 1e-8 and n_tr >= 5:
        sr_hat = mu / sd
        z_c = (net - mu) / sd
        skew = float(np.mean(z_c ** 3))
        kurt = float(np.mean(z_c ** 4))
        denom = math.sqrt(max(1e-6, 1.0 - skew * sr_hat + ((kurt - 1.0) / 4.0) * (sr_hat ** 2)))
        dsr_z = (sr_hat - sr0) * math.sqrt(max(1, n_tr - 1)) / denom
        out["sr_per_trade"] = round(sr_hat, 4)
        out["dsr_prob"] = round(norm_cdf(dsr_z), 3)

    # 3) Day-Clustered Block Bootstrap 95% CI on net option pts/trade
    tr_days = np.array([dates[int(i)] for i in hold_tr[:, 0]])
    uniq_days, inv = np.unique(tr_days, return_inverse=True)
    n_d = len(uniq_days)
    if n_d >= 3:
        day_sums = np.bincount(inv, weights=net, minlength=n_d)
        day_cnts = np.bincount(inv, minlength=n_d).astype(float)
        rng = np.random.default_rng(seed)
        idx_b = rng.integers(0, n_d, size=(n_boot, n_d))
        tot_s = day_sums[idx_b].sum(axis=1)
        tot_c = np.maximum(1.0, day_cnts[idx_b].sum(axis=1))
        means = tot_s / tot_c
        lo, hi = np.percentile(means, [2.5, 97.5])
        out["holdout_ci95_pts"] = [round(float(lo), 2), round(float(hi), 2)]
        out["boot_prob_pos"] = round(float(np.mean(means > 0.0)), 3)
    else:
        out["holdout_ci95_pts"] = [round(mu, 2), round(mu, 2)]
        out["boot_prob_pos"] = 1.0 if mu > 0 else 0.0
    return out


# ---------------------------------------------------------------------------
# 4. CONTINUOUS DRIFT DETECTION & AUTOMATIC SHADOW MODE
# ---------------------------------------------------------------------------
def s1_drift_reference(X: np.ndarray, regimes: np.ndarray, feat_names: list[str], cost_pts: float,
                       hold_st: dict) -> dict:
    """Compact training distribution reference saved inside scalp_model.json."""
    mu = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0)
    sd[sd == 0] = 1.0
    reg_counts = {r: float(np.mean(regimes == r)) for r in ("UP", "DOWN", "RANGE", "VOLATILE")}
    return {
        "features": feat_names,
        "mu": [round(float(v), 5) for v in mu],
        "sd": [round(float(v), 5) for v in sd],
        "regime_mix": {k: round(v, 4) for k, v in reg_counts.items()},
        "model_cost_pts": round(float(cost_pts), 2),
        "expected_win_pct": hold_st.get("win_pct", 50.0),
        "expected_avg_pts": hold_st.get("avg_pts", 0.0),
    }


class DriftMonitor:
    """Continuously compares live feature vectors, regime mix, fill costs, and realized EV vs training reference.
    Automatically triggers shadow mode when drift exceeds production safety limits."""

    def __init__(self, maxlen: int = 180):
        self._lock = threading.Lock()
        self.x_buf: deque = deque(maxlen=maxlen)
        self.reg_buf: deque = deque(maxlen=maxlen)
        self.cost_buf: deque = deque(maxlen=60)
        self.last_eval: dict = {"ok": True, "shadow_active": False, "reasons": [], "metrics": {}}

    def observe(self, x_row: np.ndarray, regime: str, live_cost: float | None = None):
        with self._lock:
            self.x_buf.append(np.asarray(x_row, float))
            self.reg_buf.append(str(regime))
            if live_cost is not None and live_cost > 0:
                self.cost_buf.append(float(live_cost))

    def evaluate(self, M: dict | None, trades_df: pd.DataFrame | None = None,
                 cfg: dict | None = None) -> dict:
        cfg = cfg or PROD_SCALP_CONFIG
        ref = (M or {}).get("drift_ref")
        if not ref:
            return {"ok": True, "shadow_active": False, "reasons": [], "metrics": {}}

        with self._lock:
            xs = list(self.x_buf)
            regs = list(self.reg_buf)
            costs = list(self.cost_buf)

        reasons = []
        metrics: dict = {"samples": len(xs)}

        # 1) Feature distribution shift
        if len(xs) >= 10 and len(ref.get("mu", ())) == len(xs[-1]):
            mu = np.asarray(ref["mu"], float)
            sd = np.maximum(np.asarray(ref["sd"], float), 1e-6)
            mat = np.vstack(xs[-60:])
            z = np.abs((mat - mu) / sd)
            mean_abs_z = float(np.mean(z))
            outlier_frac = float(np.mean(z > 3.5))
            top_feat_idx = int(np.argmax(np.mean(z, axis=0)))
            fname = (ref.get("features") or [str(top_feat_idx)])[top_feat_idx]
            metrics.update(mean_abs_z=round(mean_abs_z, 3), outlier_frac=round(outlier_frac, 3),
                           top_drift_feature=fname, top_drift_z=round(float(np.mean(z[:, top_feat_idx])), 2))
            if mean_abs_z > cfg["drift_max_abs_z"]:
                reasons.append(f"feature shift mean|z|={mean_abs_z:.2f} > {cfg['drift_max_abs_z']}")
            if outlier_frac > cfg["drift_max_outlier_frac"]:
                reasons.append(f"tail feature drift {outlier_frac * 100:.1f}% > {cfg['drift_max_outlier_frac'] * 100:.0f}%")

        # 2) Live fill/quote cost ratio vs training assumption
        model_cost = max(float(ref.get("model_cost_pts") or (M or {}).get("cost_pts") or 2.0), 0.5)
        if costs:
            live_cost_med = float(np.median(costs[-20:]))
            cost_ratio = live_cost_med / model_cost
            metrics.update(live_cost_pts=round(live_cost_med, 2), model_cost_pts=model_cost,
                           cost_ratio=round(cost_ratio, 2))
            if cost_ratio > cfg["drift_max_cost_ratio"]:
                reasons.append(f"live cost {live_cost_med:.2f}p is {cost_ratio:.2f}x modelled {model_cost:.2f}p")

        # 3) Regime-mix Total Variation Distance (only after >= 30 minutes observed)
        if len(regs) >= 30 and ref.get("regime_mix"):
            rmix = ref["regime_mix"]
            tvd = 0.5 * sum(abs(regs.count(k) / len(regs) - float(rmix.get(k, 0.25)))
                            for k in ("UP", "DOWN", "RANGE", "VOLATILE"))
            metrics["regime_tvd"] = round(float(tvd), 3)
            if tvd > cfg["drift_max_regime_tvd"]:
                reasons.append(f"regime mix TVD {tvd:.2f} > {cfg['drift_max_regime_tvd']}")

        # 4) Expected vs Realized EV drift on recent closed signal trades
        if trades_df is not None and not trades_df.empty and "kind" in trades_df.columns:
            sig_t = trades_df[trades_df["kind"] == "signal"].tail(20)
            min_n = int(cfg["drift_min_trades_eval"])
            if len(sig_t) >= min_n:
                real_pts = pd.to_numeric(sig_t["option_pts"], errors="coerce").dropna()
                exp_ev = pd.to_numeric(sig_t["ev"], errors="coerce").dropna()
                if len(real_pts) >= min_n and len(exp_ev) >= min_n:
                    gap = float(real_pts.mean() - exp_ev.mean())
                    win_r = float((real_pts > 0).mean() * 100.0)
                    metrics.update(recent_trades=len(real_pts), realized_avg_pts=round(float(real_pts.mean()), 2),
                                   expected_ev_pts=round(float(exp_ev.mean()), 2), ev_gap_pts=round(gap, 2),
                                   realized_win_pct=round(win_r, 1))
                    if gap < -float(cfg["drift_max_ev_shortfall_pts"]):
                        reasons.append(f"realized EV lags model by {gap:+.2f}p over last {len(real_pts)} trades")

        res = {
            "ok": len(reasons) == 0,
            "shadow_active": len(reasons) > 0,
            "reasons": reasons,
            "metrics": metrics,
        }
        with self._lock:
            self.last_eval = res
        return res


# ---------------------------------------------------------------------------
# 5. DATA-FEED HEALTH GATING & EXECUTABLE OPTION QUOTE GATING
# ---------------------------------------------------------------------------
def s1_feed_gate(now: datetime, spot_ts: float | None, spot_src: str | None,
                 chain_pub: dict | None, flow_pub: dict | None,
                 cfg: dict | None = None, enforce_chain: bool = True) -> dict:
    """Evaluate freshness & error status of spot, option-chain, and orderflow feeds.
    Blocks new trades and flags degraded mode whenever a required feed is stale or failing."""
    cfg = cfg or PROD_SCALP_CONFIG
    now_ep = now.timestamp()
    is_open = is_nse_trading_session(now)
    feeds: dict[str, dict] = {}
    blocked: list[str] = []
    reasons: list[str] = []

    # 1) Spot feed
    spot_age = round(max(0.0, now_ep - spot_ts), 1) if spot_ts else None
    spot_ok = spot_age is not None and spot_age <= cfg["max_spot_age_s"]
    feeds["spot"] = {"ok": bool(spot_ok or not is_open), "age_s": spot_age,
                     "max_age_s": cfg["max_spot_age_s"], "source": spot_src or "none"}
    if is_open and not spot_ok:
        blocked.append("spot")
        max_sp = cfg["max_spot_age_s"]
        reasons.append("spot feed stale (no tick)" if spot_age is None else f"spot feed stale ({spot_age:.1f}s > {max_sp}s)")

    # 2) Option Chain feed
    if enforce_chain:
        c_err = (chain_pub or {}).get("error")
        c_cached = bool((chain_pub or {}).get("cached"))
        c_age = (chain_pub or {}).get("age_s")
        c_has_atm = bool((chain_pub or {}).get("atm"))
        c_ok = bool(chain_pub and c_has_atm and not c_cached and c_age is not None
                    and c_age <= cfg["max_chain_age_s"] and not c_err)
        feeds["option_chain"] = {
            "ok": bool(c_ok or not is_open),
            "age_s": c_age,
            "max_age_s": cfg["max_chain_age_s"],
            "cached": c_cached,
            "error": c_err,
        }
        if is_open and not c_ok:
            blocked.append("option_chain")
            if c_err:
                reasons.append(f"option_chain error ({str(c_err)[:70]})")
            elif c_cached or not c_has_atm:
                reasons.append("option_chain has no live NSE quote yet")
            else:
                reasons.append(f"option_chain stale ({c_age}s > {cfg['max_chain_age_s']}s)")

    # 3) Orderflow / 50-stock feed (diagnostic + optional hard gate)
    if flow_pub is not None:
        f_errs = (flow_pub or {}).get("errors") or {}
        f_age = (flow_pub or {}).get("age_s")
        # Degraded if both NSE stocks and Yahoo fallback failed, or age exceeds limit
        stocks_dead = "stocks" in f_errs
        f_ok = bool(f_age is not None and f_age <= cfg["max_flow_age_s"] and not stocks_dead)
        feeds["orderflow"] = {
            "ok": bool(f_ok or not is_open),
            "age_s": f_age,
            "max_age_s": cfg["max_flow_age_s"],
            "errors": f_errs,
        }
        if is_open and not f_ok and cfg.get("require_flow_feed", False):
            blocked.append("orderflow")
            reasons.append("orderflow feed stale/unavailable")

    degraded = bool(is_open and (blocked or any(not v.get("ok", True) for v in feeds.values())))
    return {
        "ok": len(blocked) == 0,
        "market_open": is_open,
        "degraded": degraded,
        "blocked_feeds": blocked,
        "reasons": reasons,
        "feeds": feeds,
    }


def s1_tod_slippage_pts(now: datetime, base_slip: float = 0.35) -> float:
    """Time-of-day slippage curve in option points: wider in 9:15-9:30 open & 15:00-15:30 gamma close."""
    mins = now.hour * 60 + now.minute - (9 * 60 + 15)
    if mins < 15:
        mult = 1.85
    elif mins < 30:
        mult = 1.35
    elif mins >= 345:
        mult = 1.55
    elif mins >= 315:
        mult = 1.25
    else:
        mult = 1.0
    return round(base_slip * mult, 2)


def s1_quote_gate(chain_pub: dict | None, side: str, modelled_cost_pts: float, now: datetime,
                  latency_ms: float = 20.0, atr_pts: float = 10.0, cfg: dict | None = None) -> dict:
    """Validate live executable option bid/ask, spread, liquidity, and true all-in round-trip cost."""
    cfg = cfg or PROD_SCALP_CONFIG
    leg = "ce" if side == "CALL" else "pe"
    if not chain_pub or not chain_pub.get("atm") or chain_pub.get("cached"):
        return {"ok": False, "reason": f"no live {leg.upper()} executable quote", "live_cost_pts": None}

    age_s = float(chain_pub.get("age_s") or 0.0)
    if age_s > cfg["max_quote_age_s"]:
        return {"ok": False, "reason": f"option quote age {age_s:.0f}s > {cfg['max_quote_age_s']:.0f}s",
                "live_cost_pts": None}

    ltp = chain_pub.get(leg)
    bid = chain_pub.get(f"{leg}_bid")
    ask = chain_pub.get(f"{leg}_ask")
    oi = int(chain_pub.get(f"{leg}_oi") or 0)
    vol = int(chain_pub.get(f"{leg}_vol") or 0)

    # Fall back to chain average spread only when per-leg bid/ask wasn't split, never when missing both
    if (bid is None or ask is None or ask < bid or bid <= 0) and ltp and chain_pub.get("spread_pts") is not None:
        sp = float(chain_pub["spread_pts"])
        bid, ask = round(max(0.05, float(ltp) - 0.5 * sp), 2), round(float(ltp) + 0.5 * sp, 2)

    if not bid or not ask or ask < bid or bid <= 0:
        return {"ok": False, "reason": f"missing valid {leg.upper()} bid/ask quote", "live_cost_pts": None}

    spread = round(float(ask - bid), 2)
    mid = round(0.5 * float(ask + bid), 2)
    spread_pct = round(spread / max(mid, 1.0) * 100.0, 2)
    lot = nifty_lot_size()
    charges_pts = round(trade_costs("option", ask * lot, bid * lot) / lot, 2)
    tod_slip = s1_tod_slippage_pts(now)
    adv_sel = round(0.03 * float(atr_pts) * min(max(latency_ms, 1.0) / 250.0, 1.5), 2)
    live_cost = round(spread + 2.0 * tod_slip + adv_sel + charges_pts, 2)

    reasons = []
    if spread > cfg["max_spread_pts"]:
        reasons.append(f"{leg.upper()} spread {spread:.2f}p > {cfg['max_spread_pts']:.2f}p max")
    if spread_pct > cfg["max_spread_pct"]:
        reasons.append(f"{leg.upper()} spread {spread_pct:.1f}% > {cfg['max_spread_pct']:.1f}% max")
    if oi > 0 and oi < cfg["min_atm_oi"]:
        reasons.append(f"ATM {leg.upper()} OI {oi:,} < {cfg['min_atm_oi']:,} min liquidity")
    max_allowed_cost = round(max(modelled_cost_pts * cfg["max_cost_vs_model_mult"], modelled_cost_pts + 0.75), 2)
    if live_cost > max_allowed_cost:
        reasons.append(f"live all-in cost {live_cost:.2f}p > {max_allowed_cost:.2f}p budget (model {modelled_cost_pts:.2f}p)")

    return {
        "ok": len(reasons) == 0,
        "reason": "; ".join(reasons),
        "reasons": reasons,
        "strike": int(chain_pub["atm"]),
        "expiry": chain_pub.get("expiry"),
        "leg": leg.upper(),
        "bid": round(float(bid), 2),
        "ask": round(float(ask), 2),
        "mid": mid,
        "spread_pts": spread,
        "spread_pct": spread_pct,
        "oi": oi,
        "vol": vol,
        "tod_slip_pts": tod_slip,
        "adverse_pts": adv_sel,
        "charges_pts": charges_pts,
        "live_cost_pts": live_cost,
        "age_s": age_s,
    }


# ---------------------------------------------------------------------------
# 6. PRE-ENTRY COMPOSITE QUALITY SCORE (0..100)
# ---------------------------------------------------------------------------
def s1_quality_score(R: dict, quote_g: dict | None, feed_g: dict | None,
                     view30: str | None = None, flow_pub: dict | None = None,
                     cfg: dict | None = None) -> dict:
    """7-factor pre-entry execution quality score (0..100). Trades require score >= min_quality_score."""
    cfg = cfg or PROD_SCALP_CONFIG
    side = R.get("best", "CALL")
    ev_live = float(R.get("ev_live", R.get("ev_best", -5.0)))
    thr = float(R.get("thr", 0.0))

    # 1) Model edge after live costs (0..25)
    edge_surplus = ev_live - thr
    s_edge = float(np.clip(12.0 + 10.0 * edge_surplus, 0.0, 25.0)) if ev_live > 0 else float(np.clip(5.0 + 4.0 * ev_live, 0.0, 8.0))

    # 2) Feed & quote freshness (0..15)
    if quote_g and quote_g.get("age_s") is not None:
        age_r = float(quote_g["age_s"]) / max(cfg["max_quote_age_s"], 1.0)
        s_fresh = float(np.clip(15.0 * (1.0 - 0.75 * age_r), 0.0, 15.0))
    elif feed_g and feed_g.get("ok"):
        s_fresh = 10.0
    else:
        s_fresh = 0.0

    # 3) Spread tightness (0..15)
    if quote_g and quote_g.get("spread_pts") is not None:
        sp_r = float(quote_g["spread_pts"]) / max(cfg["max_spread_pts"], 0.5)
        s_spread = float(np.clip(15.0 * (1.15 - 0.85 * sp_r), 0.0, 15.0))
    else:
        s_spread = 8.0

    # 4) Liquidity / ATM OI depth (0..15)
    if quote_g and quote_g.get("oi"):
        oi = float(quote_g["oi"])
        s_liq = float(np.clip(15.0 * min(oi / 120000.0, 1.0), 3.0, 15.0)) if oi >= cfg["min_atm_oi"] else 0.0
    else:
        s_liq = 9.0

    # 5) Volatility regime stability (0..10)
    reg = R.get("regime", "RANGE")
    room_ratio = float(R.get("atr_pts", 8.0)) / max(float(R.get("cost_pts", 2.0)), 0.5)
    if reg in ("UP", "DOWN") and room_ratio >= 3.0:
        s_vol = 10.0
    elif reg == "RANGE":
        s_vol = 7.0 if room_ratio >= 2.5 else 4.0
    else:   # VOLATILE
        s_vol = 6.0 if room_ratio >= 4.5 else 2.5

    # 6) Live Money-Flow agreement (0..10)
    fl_lbl = ((flow_pub or {}).get("lean") or {}).get("label")
    if fl_lbl == "BUYERS IN CONTROL":
        s_flow = 10.0 if side == "CALL" else 2.0
    elif fl_lbl == "SELLERS IN CONTROL":
        s_flow = 10.0 if side == "PUT" else 2.0
    else:
        s_flow = 5.5

    # 7) 30-Minute timeframe alignment (0..10)
    if view30 in ("CALL", "PUT"):
        s_m30 = 10.0 if view30 == side else 2.5
    else:
        s_m30 = 5.5

    total = int(round(s_edge + s_fresh + s_spread + s_liq + s_vol + s_flow + s_m30))
    min_q = int(cfg["min_quality_score"])
    return {
        "score": total,
        "min_score": min_q,
        "ok": total >= min_q,
        "components": {
            "edge": round(s_edge, 1),
            "freshness": round(s_fresh, 1),
            "spread": round(s_spread, 1),
            "liquidity": round(s_liq, 1),
            "regime": round(s_vol, 1),
            "flow": round(s_flow, 1),
            "m30": round(s_m30, 1),
        },
    }


# ---------------------------------------------------------------------------
# 7. REALISTIC BID/ASK + SLIPPAGE + PARTIAL/REJECT + GAMMA/THETA FILL ENGINE
# ---------------------------------------------------------------------------
def s1_sim_entry_fill(side: str, requested_lots: int, spot_px: float, now: datetime,
                      chain_pub: dict | None = None, latency_ms: float = 15.0,
                      atr_pts: float = 10.0, cfg: dict | None = None) -> dict:
    """Simulate realistic option entry fill: ask crossing, time-of-day slippage, latency adverse selection,
    liquidity partial fills, and wide-spread order rejections."""
    cfg = cfg or PROD_SCALP_CONFIG
    leg = "ce" if side == "CALL" else "pe"
    tod_slip = s1_tod_slippage_pts(now)
    adv_pts = round(0.03 * float(atr_pts) * min(max(latency_ms, 1.0) / 250.0, 1.5), 2)

    if chain_pub and chain_pub.get("atm") and not chain_pub.get("cached"):
        ltp = float(chain_pub.get(leg) or M5_OPTION_RULES["premium"])
        sp = float(chain_pub.get(f"{leg}_spread") or chain_pub.get("spread_pts") or 0.8)
        bid = float(chain_pub.get(f"{leg}_bid") or max(0.05, ltp - 0.5 * sp))
        ask = float(chain_pub.get(f"{leg}_ask") or (ltp + 0.5 * sp))
        spread = round(max(0.0, ask - bid), 2)
        if spread > cfg["reject_spread_pts"]:
            return {"status": "REJECTED", "filled_lots": 0, "requested_lots": requested_lots,
                    "reason": f"order rejected: {leg.upper()} spread {spread:.2f}p > {cfg['reject_spread_pts']:.2f}p ceiling"}
        # Liquidity partial-fill model when top-of-book / 1-min volume is thin
        vol = int(chain_pub.get(f"{leg}_vol") or 0)
        oi = int(chain_pub.get(f"{leg}_oi") or 0)
        if 0 < oi < cfg["min_atm_oi"] // 2:
            return {"status": "REJECTED", "filled_lots": 0, "requested_lots": requested_lots,
                    "reason": f"order rejected: thin ATM OI ({oi:,})"}
        max_liq_lots = requested_lots
        if vol > 0:
            # Cap single market/IOC sweep at ~2% of cumulative Near/ATM contract volume (minimum 1 lot if liquid)
            depth_lots = max(1, int(vol // (nifty_lot_size() * 4)))
            max_liq_lots = min(requested_lots, depth_lots)
        filled_lots = max(1, max_liq_lots)
        greeks = ((chain_pub.get("greeks") or {}).get(side)) or {}
        delta = float(greeks.get("delta") or 0.5)
        gamma = float(greeks.get("gamma") or 0.0012)
        theta_hr = float(greeks.get("theta_hr") or -4.5)
        mid = 0.5 * (bid + ask)
        fill_prem = round(ask + tod_slip + delta * adv_pts, 2)
        entry_half_cost = round(fill_prem - mid, 2)
        entry_strike = int(chain_pub["atm"])
        src = "live_bid_ask"
    else:
        mid = float(M5_OPTION_RULES["premium"])
        spread = 1.0
        delta, gamma, theta_hr = 0.5, 0.0010, -4.0
        filled_lots = requested_lots
        fill_prem = round(mid + 0.5 * spread + tod_slip + delta * adv_pts, 2)
        entry_half_cost = round(fill_prem - mid, 2)
        entry_strike = None
        src = "model_microstructure"

    return {
        "status": "PARTIAL" if filled_lots < requested_lots else "FILLED",
        "filled_lots": int(filled_lots),
        "requested_lots": int(requested_lots),
        "fill_ratio": round(filled_lots / max(requested_lots, 1), 2),
        "mid_entry": round(mid, 2),
        "fill_premium": fill_prem,
        "entry_strike": entry_strike,
        "spread_pts": round(spread, 2),
        "entry_slip_pts": round(tod_slip + delta * adv_pts, 2),
        "entry_half_cost_pts": entry_half_cost,
        "delta": round(delta, 4),
        "gamma": round(gamma, 6),
        "theta_hr": round(theta_hr, 3),
        "fill_source": src,
    }


# A live position's broker LTP older than this is ignored (falls back to the chain bid / model).
LIVE_LTP_MAX_AGE_S = 5.0


def s1_sim_option_pnl(P: dict, spot_px: float, now: datetime, exit_reason: str | None = None,
                      chain_pub: dict | None = None) -> dict:
    """Compute realistic mark-to-market or exit option P&L using Delta + 0.5*Gamma*dS^2 + Theta*dt
    minus entry half-spread/slippage, exit bid-crossing/slippage, and brokerage/STT/GST charges."""
    sg = int(P["sg"])
    raw_dir_pts = sg * (float(spot_px) - float(P["entry"]))
    delta = float(P.get("delta", 0.5))
    gamma = float(P.get("gamma", 0.0))
    theta_hr = float(P.get("theta_hr", 0.0))

    try:
        t_in = datetime.strptime(P["entry_time"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=IST)
        held_hr = max(0.0, (now - t_in).total_seconds() / 3600.0)
    except Exception:
        held_hr = 0.05

    # Second-order Taylor expansion in underlying move (signed move dS = spot - entry; for PUT signed delta is -delta)
    dS = float(spot_px) - float(P["entry"])
    signed_delta = delta if P["side"] == "CALL" else -delta
    theo_opt_change = signed_delta * dS + 0.5 * gamma * (dS ** 2) + theta_hr * held_hr

    # Entry execution drag + exit bid-crossing & slippage
    entry_half = float(P.get("entry_half_cost_pts", 0.5 * float(P.get("cost", 2.0))))
    leg = "ce" if P["side"] == "CALL" else "pe"
    if chain_pub and chain_pub.get("atm") and not chain_pub.get("cached"):
        exit_sp = float(chain_pub.get(f"{leg}_spread") or chain_pub.get("spread_pts") or P.get("spread_pts", 0.8))
    else:
        exit_sp = float(P.get("spread_pts", 0.8))

    tod_exit = s1_tod_slippage_pts(now)
    # Stop-losses cross fast markets. Target exits are sent as MARKET SELLs live (no resting target order),
    # so paper charges them the same time-of-day slippage as any other market exit - no optimistic discount.
    if exit_reason == "stop":
        exit_slip = round(tod_exit + 0.35 * exit_sp + 0.20, 2)
    else:
        exit_slip = tod_exit

    exit_half = round(0.5 * exit_sp + exit_slip, 2)
    lot = nifty_lot_size()
    prem_in = float(P.get("premium", M5_OPTION_RULES["premium"]))

    # Live positions: price P&L (and so rupee stops / trails / exits) on the broker's own LTP for the HELD
    # contract when it is fresh, not on the Taylor model or a 60-90 s old NSE chain snapshot.
    live_bid_used = False
    ltp_wall = float(P.get("live_opt_ltp_wall") or 0.0)
    if P.get("live_opened") and P.get("live_opt_ltp") and 0.0 <= time.time() - ltp_wall <= LIVE_LTP_MAX_AGE_S:
        prem_out = max(0.05, float(P["live_opt_ltp"]) - 0.5 * exit_sp - exit_slip)
        charges_pts = round(trade_costs("option", prem_in * lot, prem_out * lot) / lot, 2)
        total_exec_cost = round(exit_half + charges_pts, 2)
        net_opt_pts = round((prem_out - prem_in) - charges_pts, 2)
        live_bid_used = True
        P["pnl_source"] = "broker_ltp"

    # Item #14: Price exits on the held strike's live option bid (even when spot moved and ATM shifted!)
    if (
        not live_bid_used
        and chain_pub
        and chain_pub.get("atm")
        and not chain_pub.get("cached")
        and float(chain_pub.get("age_s") or 0.0) <= 75.0
    ):
        ent_k = int(P["entry_strike"]) if P.get("entry_strike") is not None else int(chain_pub["atm"])
        raw_bid = None
        if ent_k == int(chain_pub["atm"]):
            raw_bid = chain_pub.get(f"{leg}_bid")
            if raw_bid is None and chain_pub.get(leg):
                raw_bid = max(0.05, float(chain_pub[leg]) - 0.5 * exit_sp)
        if raw_bid is None and isinstance(chain_pub.get("ladder"), list):
            for lrow in chain_pub["ladder"]:
                if isinstance(lrow, dict) and lrow.get("strike") is not None and int(lrow["strike"]) == ent_k:
                    raw_bid = lrow.get(f"{leg}_bid")
                    if raw_bid is None and lrow.get(f"{leg}_ltp"):
                        raw_bid = max(0.05, float(lrow[f"{leg}_ltp"]) - 0.5 * exit_sp)
                    break
        if raw_bid is not None and float(raw_bid) > 0:
            prem_out = max(0.05, float(raw_bid) - exit_slip)
            charges_pts = round(trade_costs("option", prem_in * lot, prem_out * lot) / lot, 2)
            total_exec_cost = round(entry_half + exit_half + charges_pts, 2)
            net_opt_pts = round((prem_out - prem_in) - charges_pts, 2)
            live_bid_used = True

    if not live_bid_used:
        prem_out = max(0.05, prem_in + theo_opt_change - entry_half - exit_half)
        charges_pts = round(trade_costs("option", prem_in * lot, prem_out * lot) / lot, 2)
        total_exec_cost = round(entry_half + exit_half + charges_pts, 2)
        net_opt_pts = round(theo_opt_change - total_exec_cost, 2)
    return {
        "nifty_pts": round(raw_dir_pts, 2),
        "theo_opt_pts": round(theo_opt_change, 2),
        "exec_cost_pts": total_exec_cost,
        "slippage_pts": round(float(P.get("entry_slip_pts", 0.0)) + exit_slip, 2),
        "option_pts": net_opt_pts,
        "exit_premium": round(prem_out, 2),
        "mtm_source": "live_option_bid" if live_bid_used else "greeks_taylor",
    }
