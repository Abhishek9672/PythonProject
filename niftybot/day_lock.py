"""Day profit lock and real-money daily loss cap.

Once the day's real net P&L (after estimated charges) reaches the target (default Rs 3,000), that amount is
locked: a floor is set at the target and only ever moves up, keeping `keep_frac_above` of every rupee made
above the target. New trades may risk only the cushion above the floor. If net P&L falls back to the floor,
every live position is closed and new entries stop for the day.

Before the target is reached, a real-money daily loss cap stops the day at `-daily_loss_cap_rs`.

Fast-market guard (cuts risk, never adds it):
- give-back: when net has fallen `giveback_rs` or more from the day's peak, the next trades risk half as much;
- losing streak: after `streak_losses` losing live trades in a row, new entries pause for `streak_pause_min`.

This module is pure logic plus a small JSON state file per day, so it can be tested without a broker.
P&L comes from the broker's position book (`AngelOneBroker.nfo_day_pnl`), which also sees trades placed by
another machine on the same account, so the lock and the cap cover every bot on the account.

Nothing here can guarantee a profit. The floor is checked every few seconds; a fast move or a gap between
checks, slippage on the exit, or a broker outage can close the day below the floor.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

log = logging.getLogger("niftybot.day_lock")

DEFAULTS: dict[str, Any] = {
    "enabled": True,
    "target_rs": 3000.0,          # lock this much once the day's net reaches it
    "keep_frac_above": 0.5,       # the floor keeps this share of every rupee made above the target
    "daily_loss_cap_rs": 1500.0,  # stop the day at this real net loss (before the target is reached)
    "giveback_rs": 1000.0,        # net fell this far from the day's peak -> next trades risk half as much
    "giveback_risk_mult": 0.5,
    "streak_losses": 2,           # this many losing live trades in a row ...
    "streak_pause_min": 10.0,     # ... pause new entries for this many minutes
    "charges_per_order_rs": 24.0,  # brokerage Rs 20 + 18% GST, per executed order (estimate)
    "charges_turnover_frac": 0.0015,  # STT on sells + exchange fees + stamp duty, on turnover (estimate)
    "max_pnl_age_s": 60.0,        # broker P&L older than this blocks new live entries (fail closed)
    "trade_after_lock": True,     # False: once profit is locked, no new trades today (open ones stay protected)
    "loss_cap_max_rs": 25000.0,   # sanity limit: a daily loss cap above this is refused as a likely typo
    "month_loss_cap_rs": 3000.0,  # real money stops for the rest of the month at this month-to-date loss (0 = off)
    "month_target_rs": 6000.0,    # once the month makes this much, lock it in like the day lock (0 = off)
    "month_keep_frac": 0.5,       # ... keeping this share of every rupee above the month target
    "month_cap_max_rs": 100000.0,  # sanity limit for the month loss cap
    "real_money_mode": "learning",  # edge gate: "learning" (drop clearly losing playbooks), "strict", "every"
    "lots_until_proven": 1,        # real-money lots per trade until a playbook is proven (1-4)
}

REAL_MONEY_MODES = ("learning", "strict", "every")

SAVED_KEYS = ("enabled", "target_rs", "keep_frac_above", "daily_loss_cap_rs", "trade_after_lock",
              "month_loss_cap_rs", "month_target_rs", "month_keep_frac", "real_money_mode", "lots_until_proven")
LIMIT_KEYS = ("enabled", "target_rs", "keep_frac_above", "daily_loss_cap_rs",
              "month_loss_cap_rs", "month_target_rs", "month_keep_frac")   # change the money limits

_ENV = {
    "target_rs": "NIFTYBOT_DAY_TARGET_RS",
    "keep_frac_above": "NIFTYBOT_DAY_KEEP_FRAC",
    "daily_loss_cap_rs": "NIFTYBOT_DAY_LOSS_CAP_RS",
}


def load_settings(settings_file: Path | None = None) -> dict[str, Any]:
    """Defaults, then environment overrides, then the UI-saved settings file."""
    out = dict(DEFAULTS)
    for k, env in _ENV.items():
        v = os.environ.get(env)
        if v not in (None, ""):
            try:
                out[k] = float(v)
            except ValueError:
                pass
    if settings_file is not None and settings_file.exists():
        try:
            saved = json.loads(settings_file.read_text())
            for k in SAVED_KEYS:
                if k in saved:
                    out[k] = saved[k]
        except Exception as exc:
            log.warning("day lock: settings file unreadable, using defaults: %s", exc)
    return validate_settings(out)


def validate_settings(s: dict[str, Any]) -> dict[str, Any]:
    out = dict(s)
    out["enabled"] = bool(out.get("enabled", True))
    out["target_rs"] = max(0.0, float(out.get("target_rs") or 0.0))
    out["keep_frac_above"] = min(1.0, max(0.0, float(out.get("keep_frac_above") or 0.0)))
    out["daily_loss_cap_rs"] = max(0.0, float(out.get("daily_loss_cap_rs") or 0.0))
    out["trade_after_lock"] = bool(out.get("trade_after_lock", True))
    out["month_loss_cap_rs"] = max(0.0, float(out.get("month_loss_cap_rs") or 0.0))
    out["month_target_rs"] = max(0.0, float(out.get("month_target_rs") or 0.0))
    out["month_keep_frac"] = min(1.0, max(0.0, float(out.get("month_keep_frac") or 0.0)))
    mode = str(out.get("real_money_mode") or "learning")
    out["real_money_mode"] = mode if mode in REAL_MONEY_MODES else "learning"
    try:
        lots = int(out.get("lots_until_proven") or 1)
    except (TypeError, ValueError):
        lots = 1
    out["lots_until_proven"] = min(4, max(1, lots))
    return out


def check_new_settings(new: dict[str, Any], settings: dict[str, Any] | None = None) -> str | None:
    """Reason to refuse a settings change from the dashboard, or None."""
    lim = float((settings or DEFAULTS).get("loss_cap_max_rs") or DEFAULTS["loss_cap_max_rs"])
    cap = new.get("daily_loss_cap_rs")
    if cap is not None and float(cap) > lim:
        return f"daily loss cap Rs {float(cap):,.0f} is above the Rs {lim:,.0f} limit - check for a typo"
    mlim = float((settings or DEFAULTS).get("month_cap_max_rs") or DEFAULTS["month_cap_max_rs"])
    mcap = new.get("month_loss_cap_rs")
    if mcap is not None and float(mcap) > mlim:
        return f"monthly loss cap Rs {float(mcap):,.0f} is above the Rs {mlim:,.0f} limit - check for a typo"
    return None


def settings_change_blocked(new: dict[str, Any], current: dict[str, Any], live_position_open: bool) -> str | None:
    """While a real-money position is open the money limits stay as they are; the on/off for trading after the
    lock may still change, since it only affects new entries."""
    if not live_position_open:
        return None
    changed = [k for k in LIMIT_KEYS if k in new and new[k] is not None and new[k] != current.get(k)]
    if changed:
        return "a live position is open - change the target, keep share, loss cap or on/off after it closes"
    return None


def save_settings(settings_file: Path, new: dict[str, Any]) -> dict[str, Any]:
    cur = load_settings(settings_file)
    for k in SAVED_KEYS:
        if k in new and new[k] is not None:
            cur[k] = new[k]
    cur = validate_settings(cur)
    settings_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = settings_file.with_suffix(".tmp")
    tmp.write_text(json.dumps({k: cur[k] for k in SAVED_KEYS}))
    os.replace(tmp, settings_file)
    return cur


def estimate_charges(orders: int, turnover_rs: float, settings: dict[str, Any]) -> float:
    return round(max(0, int(orders)) * float(settings["charges_per_order_rs"])
                 + max(0.0, float(turnover_rs)) * float(settings["charges_turnover_frac"]), 2)


@dataclass
class DayLockState:
    day: str
    peak_net: float = 0.0
    floor: float | None = None          # set once the target is reached; only moves up
    halted: bool = False
    halt_reason: str = ""
    halted_at: str = ""
    loss_streak: int = 0
    pause_until: str = ""               # ISO time; new entries paused until then
    last_net: float = 0.0
    last_source: str = ""
    last_update: str = ""
    closed_trades_seen: int = 0
    events: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, path: Path, day: date) -> DayLockState:
        if path.exists():
            try:
                js = json.loads(path.read_text())
                if js.get("day") == str(day):
                    known = {k: js[k] for k in cls.__dataclass_fields__ if k in js}
                    return cls(**known)
            except Exception as exc:
                log.warning("day lock: state file unreadable, starting the day fresh: %s", exc)
        return cls(day=str(day))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self)))
        os.replace(tmp, path)


@dataclass
class Decision:
    net: float
    peak: float
    floor: float | None
    locked: bool
    halted: bool
    flatten: bool                       # close every live position now
    reason: str
    risk_budget_rs: float               # the most the next trade may lose (0 = no new entries)
    risk_mult: float                    # 1.0 normal, <1.0 when the fast-market guard cut risk
    paused_until: str = ""

    def public(self) -> dict[str, Any]:
        return asdict(self)


def record_closed_trade(state: DayLockState, rs: float, now: datetime, settings: dict[str, Any]) -> None:
    """Feed one closed live trade into the losing-streak guard."""
    if rs < 0:
        state.loss_streak += 1
        if state.loss_streak >= int(settings["streak_losses"]):
            until = now.timestamp() + float(settings["streak_pause_min"]) * 60.0
            state.pause_until = datetime.fromtimestamp(until, now.tzinfo).isoformat(timespec="seconds")
            state.events.append(f"{now:%H:%M} {state.loss_streak} losses in a row: paused {settings['streak_pause_min']:.0f} min")
            state.loss_streak = 0
    else:
        state.loss_streak = 0


def update(state: DayLockState, net: float, now: datetime, settings: dict[str, Any], source: str = "") -> Decision:
    """Advance the lock with the latest day net P&L (realised + open, after estimated charges)."""
    net = round(float(net), 2)
    state.last_net, state.last_source, state.last_update = net, source, now.isoformat(timespec="seconds")
    if not settings.get("enabled", True):
        return Decision(net, state.peak_net, None, False, False, False, "day lock off", float("inf"), 1.0)

    target = float(settings["target_rs"])
    keep = float(settings["keep_frac_above"])
    cap = float(settings["daily_loss_cap_rs"])
    state.peak_net = max(state.peak_net, net)

    if target > 0 and state.peak_net >= target:
        new_floor = round(target + keep * (state.peak_net - target), 2)
        if state.floor is None:
            state.events.append(f"{now:%H:%M} target Rs {target:,.0f} reached: Rs {new_floor:,.0f} locked")
        if state.floor is None or new_floor > state.floor:
            state.floor = new_floor
    floor = state.floor
    locked = floor is not None

    flatten = False
    if not state.halted:
        if floor is not None and net < floor:
            state.halted, flatten = True, True
            state.halt_reason = f"profit lock: net Rs {net:,.0f} fell to the Rs {floor:,.0f} floor"
        elif not locked and cap > 0 and net <= -cap:
            state.halted, flatten = True, True
            state.halt_reason = f"daily loss cap: net Rs {net:,.0f} reached -Rs {cap:,.0f}"
        if state.halted:
            state.halted_at = now.isoformat(timespec="seconds")
            state.events.append(f"{now:%H:%M} stopped for the day ({state.halt_reason})")

    if state.halted:
        return Decision(net, state.peak_net, state.floor, locked, True, flatten, state.halt_reason, 0.0, 0.0)

    risk_mult = 1.0
    reasons = []
    if float(settings["giveback_rs"]) > 0 and state.peak_net - net >= float(settings["giveback_rs"]):
        risk_mult = float(settings["giveback_risk_mult"])
        reasons.append(f"gave back Rs {state.peak_net - net:,.0f} from the peak: half risk")
    budget = (net - floor) if floor is not None else ((net + cap) if cap > 0 else float("inf"))
    budget = max(0.0, budget) * risk_mult if budget != float("inf") else budget
    paused = ""
    if state.pause_until:
        try:
            if now < datetime.fromisoformat(state.pause_until):
                paused = state.pause_until
                reasons.append(f"losing streak pause until {state.pause_until[11:16]}")
        except ValueError:
            state.pause_until = ""
    if floor is not None and not settings.get("trade_after_lock", True):
        budget = 0.0
        reasons.insert(0, f"Rs {floor:,.0f} locked; new trades are off after the lock (switch on to keep trading)")
    elif floor is not None:
        reasons.insert(0, f"Rs {floor:,.0f} locked; risking only the Rs {max(0.0, net - floor):,.0f} above it")
    return Decision(net, state.peak_net, state.floor, locked, False, False, "; ".join(reasons),
                    0.0 if paused else budget, risk_mult, paused)


def entry_block_reason(dec: Decision | None, risk_rs: float | None = None) -> str | None:
    """Reason to refuse a new entry, or None. `risk_rs` is the trade's planned rupee loss at its stop."""
    if dec is None:
        return None
    if dec.halted:
        return f"stopped for the day: {dec.reason}"
    if dec.paused_until:
        return f"paused after a losing streak until {dec.paused_until[11:16]}"
    if dec.risk_budget_rs <= 0:
        return "no risk budget left today" + (f" ({dec.reason})" if dec.reason else "")
    if risk_rs is not None and risk_rs > dec.risk_budget_rs:
        return f"trade risk Rs {risk_rs:,.0f} is more than today's budget Rs {dec.risk_budget_rs:,.0f}"
    return None


def lots_within_budget(dec: Decision | None, risk_per_lot_rs: float, wanted_lots: int) -> int:
    """Largest lot count (<= wanted) whose planned stop loss fits today's risk budget."""
    if dec is None or dec.risk_budget_rs == float("inf"):
        return int(wanted_lots)
    if risk_per_lot_rs <= 0:
        return int(wanted_lots)
    return max(0, min(int(wanted_lots), int(dec.risk_budget_rs // float(risk_per_lot_rs))))


def replay(trade_rs: list[float], settings: dict[str, Any] | None = None, charges_per_trade_rs: float = 0.0,
           scale_by_budget: bool = True) -> dict[str, Any]:
    """Replay a day's closed trades (gross Rs, in order) through the lock, using only closed-trade P&L.
    Trades after a stop are skipped; with `scale_by_budget`, a give-back halves the next trade's P&L.
    A rough check only: it ignores open-trade swings between closes, so a real floor breach can be deeper."""
    s = validate_settings({**DEFAULTS, **(settings or {})})
    st = DayLockState(day="replay")
    t0 = datetime(2000, 1, 1, 9, 15)
    net, taken, skipped = 0.0, 0, 0
    dec = update(st, 0.0, t0, s)
    for i, rs in enumerate(trade_rs):
        now = datetime.fromtimestamp(t0.timestamp() + 300 * (i + 1))
        if dec.halted:
            skipped += 1
            continue
        mult = dec.risk_mult if scale_by_budget else 1.0
        got = float(rs) * mult - charges_per_trade_rs * (1 if mult > 0 else 0)
        net += got
        taken += 1
        record_closed_trade(st, got, now, s)
        st.pause_until = ""  # paper replay has no clock between trades
        dec = update(st, net, now, s)
    return {"net": round(net, 2), "peak": st.peak_net, "floor": st.floor, "halted": st.halted,
            "reason": st.halt_reason, "trades_taken": taken, "trades_skipped": skipped}


# ---- month lock: the same idea as the day lock, over the calendar month ----------------------------------------
# Real (broker) net P&L for the month = the finished days' final readings saved in day_lock_<date>.json (days the
# lock read from Angel; paper days are skipped) + today's live reading. Before the month target, real money stops
# for the rest of the month at -month_loss_cap_rs; once the month reaches month_target_rs, a floor keeps the target
# plus month_keep_frac of everything above it, and falling back to the floor stops real money for the month.
# New live trades may risk only what is left above the month's floor (or above the month loss cap).

@dataclass
class MonthState:
    month: str
    peak_net: float = 0.0
    floor: float | None = None
    halted: bool = False
    halt_reason: str = ""
    last_net: float = 0.0
    events: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, path: Path, month: str) -> MonthState:
        if path.exists():
            try:
                js = json.loads(path.read_text())
                if js.get("month") == month:
                    return cls(**{k: js[k] for k in cls.__dataclass_fields__ if k in js})
            except Exception as exc:
                log.warning("month lock: state file unreadable, starting the month fresh: %s", exc)
        return cls(month=month)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self)))
        os.replace(tmp, path)


@dataclass
class MonthDecision:
    net: float
    floor: float | None
    halted: bool
    flatten: bool
    reason: str
    risk_budget_rs: float


def month_net_before(base_dir: Path, day: date) -> tuple[float, int]:
    """Real net of this month's finished days, from the day lock's own state files (broker readings only)."""
    total, days = 0.0, 0
    for f in sorted(base_dir.glob(f"day_lock_{day:%Y-%m}-*.json")):
        d = f.stem[len("day_lock_"):]
        if d >= str(day):
            continue
        try:
            js = json.loads(f.read_text())
        except Exception as exc:
            log.warning("month lock: %s unreadable, counted as 0: %s", f.name, exc)
            continue
        if str(js.get("last_source") or "") != "broker":
            continue
        total += float(js.get("last_net") or 0.0)
        days += 1
    return round(total, 2), days


def month_update(st: MonthState, net: float, now: datetime, settings: dict[str, Any]) -> MonthDecision:
    net = round(float(net), 2)
    st.last_net = net
    st.peak_net = max(st.peak_net, net)
    target = float(settings.get("month_target_rs") or 0.0)
    keep = float(settings.get("month_keep_frac") or 0.0)
    cap = float(settings.get("month_loss_cap_rs") or 0.0)
    if target > 0 and st.peak_net >= target:
        new_floor = round(target + keep * (st.peak_net - target), 2)
        if st.floor is None:
            st.events.append(f"{now:%d-%b %H:%M} month target Rs {target:,.0f} reached: Rs {new_floor:,.0f} locked")
        if st.floor is None or new_floor > st.floor:
            st.floor = new_floor
    flatten = False
    if not st.halted:
        if st.floor is not None and net < st.floor:
            st.halted, flatten = True, True
            st.halt_reason = f"month profit lock: month net Rs {net:,.0f} fell to the Rs {st.floor:,.0f} floor"
        elif st.floor is None and cap > 0 and net <= -cap:
            st.halted, flatten = True, True
            st.halt_reason = f"monthly loss cap: month net Rs {net:,.0f} reached -Rs {cap:,.0f}"
        if st.halted:
            st.events.append(f"{now:%d-%b %H:%M} real money stopped for the month ({st.halt_reason})")
    if st.halted:
        return MonthDecision(net, st.floor, True, flatten, st.halt_reason, 0.0)
    if st.floor is not None:
        budget = max(0.0, net - st.floor)
        why = f"month: Rs {st.floor:,.0f} locked; risking only the Rs {budget:,.0f} above it"
    elif cap > 0:
        budget = max(0.0, net + cap)
        why = ""
    else:
        budget, why = float("inf"), ""
    return MonthDecision(net, st.floor, False, False, why, budget)

