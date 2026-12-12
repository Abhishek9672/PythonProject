"""1-minute scalper execution book (`ScalpPaper`), live tick engine (`ScalpEngine`),
server-authoritative order ticket gates, and CLI status formatter."""
from __future__ import annotations

import math
import os
import threading
import time
from collections import deque
from datetime import date, datetime, timedelta

import pandas as pd

from . import edge_gate, simple_exit
from .advisor import M5_OPTION_RULES
from .config import CFG, IST, KILL_FILE, RISK_LOCK_FILE, today_ist
from .context_filter import (
    AsyncContextFilter,
    apply_live_scalp_gates,
    context_ab_summary,
    enrich_scalp_today_recent,
    evaluate_ticket_gates,
    fetch_archived_scalp_trades_db,
    manage_scalp_tick,
    manual_ticket_precheck,
    persist_closed_scalp,
    rotate_csv_if_oversized,
    seed_scalp_trades_db,
    settle_live_scalp_close,
)
from .execdb import Alerter
from .flow import flow_last_recorded
from .governance import (
    PROD_SCALP_CONFIG,
    DriftMonitor,
    RiskLockTimeoutError,
    cross_process_risk_lock,
    is_nse_trading_session,
    is_regular_session_timestamp,
    s1_config_fingerprint,
    s1_feed_gate,
    s1_sim_entry_fill,
    s1_sim_option_pnl,
    s1_write_open_pos,
)
from .history5m import HIST1_DIR, hist5_merge
from .live_scalp import anchor_reconciled_spot, evaluate_live_playbook_learning
from .logs import log
from .ma_filter import MA_FILTER, ma_filter_check
from .optionchain import oc_last_recorded, oc_premium_at
from .portfolio_risk import RISK_BUDGET, portfolio_exposure, portfolio_risk_check
from .scalp import (
    S1_LOG_FILE,
    S1_PAPER_RISK,
    S1_PRACTICE,
    S1_RULES,
    S1_SYMS,
    TickBars,
    _merge_prefer,
    s1_clean,
    s1_combine,
    s1_cost_pts,
    s1_days,
    s1_get_model,
    s1_history,
    s1_practice_check,
    s1_public,
    s1_reading,
)
from .scalp_parity import execute_scalp_desk_action
from .scalp_pipeline import (
    build_chart_bars_1m,
    build_engine_pipeline_bundle,
    ensure_fii_dii_history,
    fetch_and_append_nse_fii_dii,
    s1_resample_ohlcv,
)
from .scalp_v4 import (
    STOP_EXIT_REASONS,
    build_live_related_factor_row,
    build_scalp_close_row,
    build_scalp_today_report,
    enrich_open_position_status,
    load_scalp_trades_synced,
    rescore_open_position,
    s1_write_bar_log,
)
from .sizing import drawdown_multiplier, nifty_lot_size

_PAPER_LOTS_MEM: dict = {"mtime": None, "lots": 0}


def _live_paper_lots() -> int:
    """Return standard paper lot count (`CFG.options.paper_lots` = 5, or `data/practice_mode.json` override)."""
    import json as _json

    from . import config as _c

    if _c.IS_LIVE:
        return 0
    explicit = int(S1_PRACTICE.get("paper_lots") or 0)
    if _c.is_test_runner():
        return explicit
    default_lots = max(1, int(getattr(_c.CFG.options, "paper_lots", 5) or 5))
    pm_file = _c.BASE_DIR / "practice_mode.json"
    try:
        if pm_file.exists():
            mt = pm_file.stat().st_mtime_ns
            if _PAPER_LOTS_MEM["mtime"] != mt:
                js = _json.loads(pm_file.read_text())
                _PAPER_LOTS_MEM["mtime"] = mt
                _PAPER_LOTS_MEM["lots"] = max(0, int(js.get("paper_lots") or default_lots))
            if _PAPER_LOTS_MEM["lots"] > 0:
                S1_PRACTICE["paper_lots"] = _PAPER_LOTS_MEM["lots"]
                return int(_PAPER_LOTS_MEM["lots"])
    except Exception as exc:
        log.debug("_live_paper_lots: ignored error: %s", exc)
    use_lots = explicit if explicit > 0 else default_lots
    S1_PRACTICE["paper_lots"] = use_lots
    return use_lots


# ---------------------------------------------------------------- paper scalps
def s1_account() -> dict:
    """Paper scalping account: the bot's capital (Rs 1 lakh per lot in paper mode) and its option limits from config.py."""
    p_lots = _live_paper_lots()
    cap = max(float(CFG.risk.capital), 100_000.0 * p_lots) if p_lots > 1 else float(CFG.risk.capital)
    return {"capital": cap, "risk_pct": float(CFG.options.max_risk_pct),
            "premium_pct": float(CFG.options.max_premium_pct), "lot": int(nifty_lot_size())}


def s1_size(stop_pts: float, cost: float, premium: float | None, delta: float = 0.5,
            capital: float | None = None, drawdown_pct: float | None = None, tf_min: int = 1) -> dict:
    """Lots allowed: ATR stop risk <= min(risk_pct of capital, hard cap) AND premium <= premium_pct, drawdown-scaled."""
    A = s1_account()
    cap = A["capital"] if capital is None else float(capital)
    dd_mult = drawdown_multiplier(drawdown_pct)
    lot = A["lot"]
    prem = float(premium) if premium and premium > 0 else float(M5_OPTION_RULES["premium"])
    risk_lot = (delta * abs(stop_pts) + cost) * lot
    paper_fixed_lots = _live_paper_lots() if capital is None else 0
    if paper_fixed_lots > 0 and abs(float(stop_pts)) <= 95.0:
        eff_cap = max(cap, 100_000.0 * paper_fixed_lots)
        lots = paper_fixed_lots
        return {
            "lots": lots,
            "premium": round(prem, 2),
            "used": round(prem * lot * lots, 0),
            "risk_rs": round(risk_lot * lots, 0),
            "risk_pct": round(risk_lot * lots / eff_cap * 100, 2),
            "by_risk": lots,
            "by_premium": lots,
            "dd_mult": dd_mult,
            "skip": "",
        }
    max_risk_budget = min(cap * A["risk_pct"] / 100.0, float(PROD_SCALP_CONFIG["max_position_loss_rs"])) * dd_mult
    by_risk = int(max_risk_budget // risk_lot) if risk_lot > 0 else 0
    if by_risk == 0 and int(tf_min) >= 5 and risk_lot > 0:
        one_lot_5m_cap = min(
            cap * float(PROD_SCALP_CONFIG["tf5m_risk_pct"]) / 100.0,
            float(PROD_SCALP_CONFIG["tf5m_max_position_loss_rs"]),
        ) * dd_mult
        if risk_lot <= one_lot_5m_cap:
            by_risk = 1
    by_prem = int(cap * A["premium_pct"] / 100 * dd_mult // (prem * lot))
    # 1-lot Angel One real pilot floor on funded ₹25k-₹1L accounts: allow 1 lot when premium <= 55% of cash
    # (leaving >=45% cash cushion) and 1-lot stop risk <= the hard per-position rupee loss cap
    # (no % of cash limit - removed 10-Dec on request; the hard ₹ stop still exits the position at that loss).
    if capital is not None and cap >= 25_000.0 and risk_lot > 0:
        if by_prem == 0 and (prem * lot) <= (cap * 0.55 * dd_mult):
            by_prem = 1
        hard_cap_key = "tf5m_max_position_loss_rs" if int(tf_min) >= 5 else "max_position_loss_rs"
        if by_risk == 0 and risk_lot <= float(PROD_SCALP_CONFIG[hard_cap_key]) * dd_mult:
            by_risk = 1
    lots = max(0, min(by_risk, by_prem))
    why = "" if lots else ("stop too wide for the risk limit" if by_risk < 1 else "premium too high for the account")
    return {"lots": lots, "premium": round(prem, 2), "used": round(prem * lot * lots, 0),
            "risk_rs": round(risk_lot * lots, 0), "risk_pct": round(risk_lot * lots / max(cap, 1.0) * 100, 2),
            "by_risk": by_risk, "by_premium": by_prem, "dd_mult": dd_mult, "skip": why}


class ScalpPaper:
    """Paper/live scalp book: opens on a confirmed signal or 2-step manual order; exits on target/stop/trail/time."""
    COLS = ["kind", "side", "entry_time", "entry", "target", "stop", "exit_by", "exit_time", "exit",
            "reason", "nifty_pts", "option_pts", "rs_lot", "regime", "ev", "lots", "premium", "used", "rs",
            "config_id", "quality_score", "fill_ratio", "slippage_pts", "spread_pts", "valid",
            "vwap_dist_atr", "entry_iv", "iv_chg", "peak_opt_pts", "peak_rs", "capture_pct", "trigger"]

    def __init__(self, trail: bool = False, realistic: bool = False, persist_open: bool = False, live_adapter=None):
        self.day_lock = None   # DayLockMonitor, set by ScalpEngine
        self.pos: dict | None = None
        self.last_skip: dict | None = None
        self.trail = trail
        self.realistic = realistic
        self.persist_open = persist_open
        self.live_adapter = live_adapter
        self.last_exit_time: datetime | None = None
        self.last_exit_bar: str = ""
        self.last_exit_side: str = ""
        self.last_exit_reason: str = ""
        self._io_lock = threading.Lock()
        self._last_disk_sync_t: float = 0.0
        self._last_disk_sig: tuple | None = None

    def _prepare_open_sync(self, unrealised_rs: float = 0.0, force: bool = True) -> tuple[dict | None, float] | None:
        if not self.persist_open:
            return None
        if self.pos is None:
            self._last_disk_sig = None
            self._last_disk_sync_t = 0.0
            return (None, 0.0)
        sig = (
            self.pos.get("entry_time"),
            self.pos.get("stop"),
            bool(self.pos.get("trailed")),
            bool(self.pos.get("rupee_trailed")),
        )
        now_m = time.monotonic()
        if force or sig != self._last_disk_sig or (now_m - self._last_disk_sync_t) >= 2.0:
            self._last_disk_sig = sig
            self._last_disk_sync_t = now_m
            return (dict(self.pos), unrealised_rs)
        return None

    def _sync_open_disk(self, unrealised_rs: float = 0.0, force: bool = True):
        payload = self._prepare_open_sync(unrealised_rs=unrealised_rs, force=force)
        if payload is not None:
            with self._io_lock:
                s1_write_open_pos(payload[0], unrealised_rs=payload[1])

    def entry_guard(
        self,
        now: datetime,
        kind_filter: str | None = None,
        side: str | None = None,
        bar: str | None = None,
        tf_min: int = 1,
    ) -> str | None:
        """Return a reason to block new entries after a material bad run or immediate post-stop re-entry."""
        stop_cd_s = max(float(S1_PAPER_RISK.get("stop_cooldown_s", 180.0)), float(max(1, int(tf_min)) * 60))
        if (
            self.last_exit_time is not None
            and self.last_exit_time.date() == now.date()
            and self.last_exit_reason in STOP_EXIT_REASONS
        ):
            same_dir = not side or not self.last_exit_side or side == self.last_exit_side
            elapsed_s = (now - self.last_exit_time).total_seconds()
            if same_dir and elapsed_s >= 0.0:
                if elapsed_s < stop_cd_s:
                    return f"post-stop cooldown: {int(math.ceil(stop_cd_s - elapsed_s))}s left after {self.last_exit_side or 'last'} {self.last_exit_reason}"
                if bar and self.last_exit_bar and str(bar) == str(self.last_exit_bar):
                    return f"post-stop cooldown: wait for fresh closed bar after {self.last_exit_bar} stop-out"

        t = self.trades()
        if t.empty:
            return None
        today = t[t["entry_time"].astype(str).str[:10] == str(now.date())]
        if kind_filter and "kind" in today.columns:
            today = today[today["kind"] == kind_filter]
        elif "kind" in today.columns:
            today = today[today["kind"].isin(["signal", "manual"])]
            if len(today):
                v_mask = pd.to_numeric(today["valid"], errors="coerce").fillna(1).astype(int) == 1
                today = today[v_mask]
        if today.empty:
            return None
        last_row = today.iloc[-1]
        last_why = str(last_row.get("reason") or "")
        if last_why in STOP_EXIT_REASONS and self.last_exit_time is None:
            try:
                xt = datetime.strptime(str(last_row.get("exit_time") or "")[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=IST)
                same_d_db = not side or side == str(last_row.get("side") or "")
                el_db_s = (now - xt).total_seconds()
                if same_d_db and 0.0 <= el_db_s < stop_cd_s:
                    return f"post-stop cooldown: {int(math.ceil(stop_cd_s - el_db_s))}s left after {last_row.get('side')} {last_why}"
            except Exception as exc:
                log.debug("entry_guard: ignored error: %s", exc)
        is_disc_prac = bool(kind_filter == "practice" and S1_PRACTICE.get("mode") == "discovery")
        live_prac = bool(kind_filter == "practice" and self.live_adapter is not None and getattr(self.live_adapter, "mirror_practice", False))
        use_live_guard = self.live_adapter is not None and (kind_filter != "practice" or live_prac)
        live_cash = self.live_adapter.live_capital() if use_live_guard else None
        if live_cash is not None and live_cash <= 0.0:
            if kind_filter != "practice":
                return "live broker funds unavailable — new live entries paused"
            live_cash = None
        if live_cash is not None:
            lots_cap = float(max(1, int(getattr(self.live_adapter, "pilot_max_lots", 1))))
            r_lots = pd.to_numeric(today["lots"], errors="coerce").fillna(1.0).clip(lower=1.0) if "lots" in today.columns else 1.0
            pnl = float((pd.to_numeric(today["rs"], errors="coerce").fillna(0.0) * (lots_cap / r_lots).clip(upper=1.0)).sum())
            loss_pct_cap = 10.0 if is_disc_prac else float(S1_PAPER_RISK["daily_loss_pct"])
            eff_cap_guard = max(float(live_cash), 25_000.0)
        else:
            pnl = float(pd.to_numeric(today["rs"], errors="coerce").fillna(0).sum())
            loss_pct_cap = float(S1_PRACTICE.get("discovery_daily_loss_pct", 15.0)) if is_disc_prac else float(S1_PAPER_RISK["daily_loss_pct"])
            paper_lots_n = max(1, int(S1_PRACTICE.get("paper_lots") or 1)) if self.live_adapter is None else 1
            eff_cap_guard = max(float(s1_account()["capital"]), 100_000.0 * paper_lots_n) if paper_lots_n > 1 else float(s1_account()["capital"])
        limit = -eff_cap_guard * loss_pct_cap / 100
        if pnl <= limit:
            return f"daily loss ₹{abs(pnl):,.0f} reached the ₹{abs(limit):,.0f} circuit breaker"
        losses = 0
        for pnl_one in pd.to_numeric(today["rs"], errors="coerce").fillna(0).iloc[::-1]:
            if pnl_one >= 0:
                break
            losses += 1
        max_consec = int(S1_PRACTICE.get("discovery_max_consecutive_losses", 15)) if is_disc_prac else int(S1_PAPER_RISK["max_consecutive_losses"])
        if losses >= max_consec:
            return f"{losses} consecutive paper losses - paused for the day"
        return None

    def open(self, R: dict, now: datetime, premium: float | None = None, kind: str | None = None,
             side: str | None = None, bypass_guard: bool = False, chain_pub: dict | None = None,
             config_id: str = "", quality_score: int | None = None, drawdown_pct: float | None = None,
             defer_side_effects: bool = False):
        if self.pos is not None or (getattr(self, "shadow_only", False) and kind not in (None, "shadow")):
            return None
        if kind is None:
            if R["signal"].startswith("BUY") and not getattr(self, "shadow_only", False):
                kind = "signal"
            elif R.get("shadow"):
                kind = "shadow"
            else:
                return None
        side = side or R["best"]
        if not bypass_guard:
            blocked = self.entry_guard(
                now,
                kind if kind == "practice" else None,
                side=side,
                bar=str(R.get("bar") or ""),
                tf_min=int(R.get("tf_min") or 1),
            )
            if blocked:
                self.last_skip = {"time": now.strftime("%H:%M"), "side": side, "kind": kind, "why": blocked, "risk_1lot": 0}
                return None
        sg = 1 if side == "CALL" else -1
        st = R["setup"]
        delta = float(R.get("delta", 0.5))
        live_skip_note = str(R.get("_live_skip_reason") or "")
        want_live_prac = bool(
            kind == "practice"
            and self.live_adapter is not None
            and bool(getattr(self.live_adapter, "mirror_practice", False))
            and not bool(R.get("_live_skip_by_learner"))
        )
        live_k = bool(self.live_adapter) and (kind in ("signal", "manual") or want_live_prac)
        if live_k and hasattr(self.live_adapter, "has_active_live_position") and self.live_adapter.has_active_live_position():
            if kind == "practice":
                live_k = False
                live_skip_note = "another live NFO position is already open (1-position mutex)"
            else:
                self.last_skip = {"time": now.strftime("%H:%M"), "side": side, "kind": kind,
                                  "why": "another live NFO position is already open", "risk_1lot": 0}
                return None
        live_block = self.live_adapter.entry_block_reason(now) if live_k else None
        if live_block and kind == "practice":
            live_k = False
            live_skip_note = live_block
            live_block = None
        # Mirrored practice: the paper book keeps its own size (e.g. 5L) and Angel takes the SAME trade with the lots
        # selected in the UI (only capped by what Angel cash can pay for) - no separate risk sizing for the live leg.
        mirror_prac = bool(live_k and kind == "practice")
        live_cap_rs = self.live_adapter.live_capital() if live_k else None
        z = s1_size(st["stop_pts"], R["cost_pts"], premium, delta=delta, drawdown_pct=drawdown_pct,
                    tf_min=int(R.get("tf_min") or 1), capital=None if mirror_prac else live_cap_rs)
        if live_block or (live_k and not mirror_prac and self.live_adapter.cap_lots(z["lots"]) <= 0):
            z = {**z, "lots": 0, "skip": live_block or z["skip"] or "live broker funds unavailable"}
        if not z["lots"]:
            self.last_skip = {"time": now.strftime("%H:%M"), "side": side, "kind": kind, "why": z["skip"],
                              "risk_1lot": round((delta * st["stop_pts"] + R["cost_pts"]) * s1_account()["lot"], 0)}
            return None

        paper_std_lots = _live_paper_lots() if (not live_k or mirror_prac) else 0
        lots = self.live_adapter.cap_lots(z["lots"]) if (live_k and not mirror_prac) else (paper_std_lots if paper_std_lots > 0 else z["lots"])
        # When user arms multi-lot pilot (e.g. 5L) on a ₹25k-₹5L account, allow up to `pilot_max_lots`
        # whenever actual Angel cash covers `premium * lot * lots <= 92%` of cash (leaving >=8% cushion).
        if live_k and not mirror_prac and self.live_adapter.pilot_max_lots > lots and live_cap_rs is not None and 25_000.0 <= live_cap_rs < 500_000.0:
            lot_sz_live = s1_account()["lot"]
            affordable = int((live_cap_rs * 0.92) // max(1.0, float(z["premium"]) * lot_sz_live))
            if affordable > lots:
                lots = self.live_adapter.cap_lots(affordable)
        live_lots_mirror = 0
        if mirror_prac:
            lot_sz_m = s1_account()["lot"]
            one_lot_rs = max(1.0, float(z["premium"]) * lot_sz_m)
            affordable_m = int(((live_cap_rs or 0.0) * 0.92) // one_lot_rs)
            live_lots_mirror = max(0, min(int(self.live_adapter.pilot_max_lots), affordable_m))
            if live_lots_mirror <= 0:
                live_k = False
                live_skip_note = (f"Angel cash Rs {float(live_cap_rs or 0.0):,.0f} cannot pay for 1 lot "
                                  f"(premium Rs {one_lot_rs:,.0f}) - paper only")
            elif live_lots_mirror < int(self.live_adapter.pilot_max_lots):
                log.warning("[LIVE] Angel cash covers only %d of the %d selected lots - sending %d",
                            live_lots_mirror, int(self.live_adapter.pilot_max_lots), live_lots_mirror)
            if R.get("_live_probe"):
                live_lots_mirror = min(live_lots_mirror, max(1, int(PROD_SCALP_CONFIG["live_probe_lots"])))
        lock_live = bool(live_k)
        lock_paper = bool(self.live_adapter is None and kind in ("signal", "manual"))
        if self.day_lock is not None and (lock_live or lock_paper):
            # Day profit lock / real-money loss cap: the planned stop loss of the new trade must fit today's budget.
            stop_for_risk = (simple_exit.settings()["stop_pts"] if (lock_live and simple_exit.enabled())
                             else abs(float(st["stop_pts"])))
            risk_per_lot = (delta * stop_for_risk + float(R["cost_pts"])) * s1_account()["lot"]
            want_l = live_lots_mirror if mirror_prac else lots
            allowed_l, lock_why = self.day_lock.entry_check(risk_per_lot, want_l, now, live=lock_live)
            if allowed_l < want_l:
                if mirror_prac:
                    if allowed_l <= 0:
                        live_k, live_lots_mirror, live_skip_note = False, 0, f"day lock: {lock_why} - paper only"
                    else:
                        live_lots_mirror = allowed_l
                elif allowed_l <= 0:
                    self.last_skip = {"time": now.strftime("%H:%M"), "side": side, "kind": kind,
                                      "why": f"day lock: {lock_why}", "risk_1lot": round(risk_per_lot, 0)}
                    return None
                else:
                    lots = allowed_l
        prem_used = z["premium"]
        used_rs = round(prem_used * s1_account()["lot"] * lots, 0)
        risk_rs = round((delta * abs(st["stop_pts"]) + R["cost_pts"]) * s1_account()["lot"] * lots, 0)
        fill_meta = {"gamma": 0.0, "theta_hr": 0.0, "entry_half_cost_pts": 0.5 * R["cost_pts"],
                     "entry_slip_pts": 0.0, "spread_pts": round(R["cost_pts"] * 0.5, 2),
                     "fill_ratio": 1.0, "fill_status": "FILLED"}

        if self.realistic:
            fill = s1_sim_entry_fill(side, lots, float(R["price"]), now, chain_pub=chain_pub,
                                     latency_ms=float(R.get("latency_ms", 15.0)), atr_pts=float(R.get("atr_pts", 10.0)))
            if fill["status"] == "REJECTED":
                self.last_skip = {"time": now.strftime("%H:%M"), "side": side, "kind": kind, "why": fill["reason"],
                                  "risk_1lot": 0}
                return None
            lots = max(int(fill["filled_lots"]), paper_std_lots) if paper_std_lots > 0 else min(int(fill["filled_lots"]), lots)
            delta = float(fill["delta"])
            prem_used = float(fill["fill_premium"]) if premium is None else round(float(premium) + fill["entry_slip_pts"], 2)
            lot_sz = s1_account()["lot"]
            used_rs = round(prem_used * lot_sz * lots, 0)
            risk_rs = round((delta * abs(st["stop_pts"]) + R["cost_pts"]) * lot_sz * lots, 0)
            fill_meta = {
                "gamma": fill["gamma"], "theta_hr": fill["theta_hr"],
                "entry_half_cost_pts": fill["entry_half_cost_pts"],
                "entry_slip_pts": fill["entry_slip_pts"], "spread_pts": fill["spread_pts"],
                "fill_ratio": fill["fill_ratio"], "fill_status": fill["status"],
                "entry_strike": fill.get("entry_strike"),
            }

        init_stop = round(R["price"] - sg * st["stop_pts"], 2)
        ev_val = R.get("ev_live") if R.get("ev_live") is not None else (
            R["sides"][side]["ev"] if "sides" in R and side in R["sides"] else R["ev_best"])
        entry_ts = now.strftime("%Y-%m-%d %H:%M:%S")
        is_valid = int(is_regular_session_timestamp(entry_ts))
        entry_vwap = R.get("vwap")
        on_vwap_side = bool(entry_vwap and sg * (float(R["price"]) - float(entry_vwap)) >= 0)
        ctx_snap = R.get("context") or {}
        hold_m = int(st.get("hold_min") or st["hold"])
        ext_hold_m = hold_m + max(5, hold_m // 2)
        sess_close_cap = now.replace(hour=15, minute=10 if live_k else 25, second=0, microsecond=0)  # live flat by 15:10
        exit_dt = now + timedelta(minutes=hold_m)
        hard_dt = now + timedelta(minutes=ext_hold_m)
        if now < sess_close_cap:
            exit_dt = min(exit_dt, sess_close_cap)
            hard_dt = min(hard_dt, sess_close_cap)
        atr_entry = float(R.get("atr_pts") or 0.0)
        vwap_dist_atr = round((float(R["price"]) - float(entry_vwap)) / max(atr_entry, 1.0), 2) if entry_vwap else round(float(R.get("vwap_dist_atr") or 0.0), 2)
        oc_snap = chain_pub or {}
        entry_iv_val = (oc_snap.get("pe_iv") if side == "PUT" and oc_snap.get("pe_iv") is not None else oc_snap.get("atm_iv")) if not oc_snap.get("cached") else None
        if entry_iv_val is None:
            entry_iv_val = R.get("vix_lvl")
        iv_chg_val = oc_snap.get("put_iv_jump_30m") if side == "PUT" and oc_snap.get("put_iv_jump_30m") is not None else (
            oc_snap.get("iv_jump_30m") if oc_snap.get("iv_jump_30m") is not None else oc_snap.get("iv_chg")
        )
        if iv_chg_val is None:
            iv_chg_val = R.get("vix_jump_30m_pct", 0.0)
        trig_lbl = ((R.get("sides") or {}).get(side) or {}).get("trigger") or R.get("trigger")
        self.pos = {"kind": kind, "side": side, "sg": sg, "entry_time": entry_ts, "entry_bar": str(R.get("bar") or ""),
                    "entry": R["price"], "target": round(R["price"] + sg * st["target_pts"], 2),
                    "stop": init_stop, "init_stop": init_stop, "target_pts": st["target_pts"], "stop_pts": st["stop_pts"],
                    "atr_pts": atr_entry, "tf_min": int(R.get("tf_min") or 1),
                    "entry_vwap": entry_vwap, "entry_on_vwap_side": on_vwap_side,
                    "vwap_dist_atr": vwap_dist_atr,
                    "entry_iv": round(float(entry_iv_val), 2) if entry_iv_val is not None else None,
                    "entry_iv_chg": round(float(iv_chg_val), 2) if iv_chg_val is not None else 0.0,
                    "trigger": trig_lbl,
                    "exit_by": exit_dt.strftime("%Y-%m-%d %H:%M:%S"),
                    "hard_exit_by": hard_dt.strftime("%Y-%m-%d %H:%M:%S"),
                    "cost": R["cost_pts"], "regime": R["regime"], "delta": delta,
                    "ev": ev_val,
                    "lots": lots, "premium": prem_used, "used": used_rs, "risk_rs": risk_rs,
                    "config_id": config_id or R.get("config_id", ""),
                    "quality_score": quality_score if quality_score is not None else (R.get("quality") or {}).get("score"),
                    "context_decision": ctx_snap.get("decision", "NO_TRADE"),
                    "context_confidence": ctx_snap.get("confidence", 0),
                    "context_source": ctx_snap.get("source", "uninitialized"),
                    "context_hash": ctx_snap.get("inputs_hash", ""),
                    "valid": is_valid,
                    "mfe_pts": 0.0, "mae_pts": 0.0, "peak_opt_pts": -round(float(R["cost_pts"]), 2),
                    "peak_net_rs": -round(R["cost_pts"] * s1_account()["lot"] * lots, 0),
                    "trailed": False, "rupee_trailed": False, "auto_partial_done": False,
                    "live_skipped_reason": live_skip_note, **fill_meta}
        if live_k and live_lots_mirror > 0:
            self.pos["live_lots"] = int(live_lots_mirror)
        if simple_exit.enabled() and (live_k or (kind == "practice" and simple_exit.for_paper_practice())):
            # Real-money trades, and paper playbook trades so their record matches what real money would get:
            # fixed stop, trail and time limit instead of the strategy's exits (simple_exit.py).
            simple_exit.arm(self.pos, now)
            self.pos["risk_rs"] = round((delta * float(self.pos["stop_pts"]) + R["cost_pts"]) * s1_account()["lot"] * lots, 0)
        log.info(
            "SCALP_ENTRY_DIAG side=%s kind=%s regime=%s d_vwap_atr=%+.2f entry_iv=%s iv_chg=%s vix_jump_30m=%s put_iv_jump_30m=%s trigger=%s",
            side, kind, R.get("regime"), vwap_dist_atr, self.pos["entry_iv"], self.pos["entry_iv_chg"],
            R.get("vix_jump_30m_pct"), oc_snap.get("put_iv_jump_30m"), trig_lbl,
        )
        if not defer_side_effects:
            self._flush_open_side_effects(self.pos)
        return self.pos

    def _flush_open_side_effects(self, pos: dict | None) -> None:
        """Run live NFO BUY + broker SL-L placement and disk snapshot outside `ScalpEngine.lock`."""
        if not pos:
            return
        can_live = not pos.get("live_skipped_reason") and (
            pos.get("kind") in ("signal", "manual")
            or (pos.get("kind") == "practice" and bool(getattr(self.live_adapter, "mirror_practice", False)))
        )
        if self.live_adapter and can_live:
            self.live_adapter.on_open(pos)
            if pos.get("live_entry_rejected"):
                why_rej = str(pos.get("live_entry_error") or "live NFO BUY order did not fill")
                self.last_skip = {
                    "time": str(pos.get("entry_time") or "")[11:16], "side": pos.get("side"), "kind": pos.get("kind"),
                    "why": why_rej, "risk_1lot": 0,
                }
                if pos.get("kind") == "manual":
                    if self.pos is pos:
                        self.pos = None   # manual ticket asked for a REAL order: report the failure, open nothing
                else:
                    self._keep_as_paper_after_live_reject(pos, why_rej)
        self._sync_open_disk(0.0)

    @staticmethod
    def _keep_as_paper_after_live_reject(pos: dict, why: str) -> None:
        """Auto trade whose Angel entry was rejected / unfilled: keep the SAME trade running in the paper book, so
        Paper Lab records every signal 1:1 with what live attempted. `live_closed` makes the live adapter ignore it
        (no retry BUY, no stop order, no SELL); it then follows normal paper exits."""
        pos["live_closed"] = True
        pos["live_skipped_reason"] = f"Angel entry failed - paper only: {why}"
        for k in ("sl_unprotected", "sl_emergency_exit_required", "sl_next_retry_at", "sl_fail_count"):
            pos.pop(k, None)
        log.warning("[LIVE] %s %s entry not filled at Angel (%s) - kept as PAPER trade", pos.get("kind"), pos.get("side"), why)

    def status(self, price: float | None, delta: float = 0.5, now: datetime | None = None,
               chain_pub: dict | None = None, persist_disk: bool = True,
               flow_pub: dict | None = None, vwap: float | None = None) -> dict | None:
        P = self.pos
        if not P:
            return None
        now_dt = now or datetime.now(IST)
        px = float(price or P["entry"])
        pts = P["sg"] * (px - P["entry"])
        if self.realistic:
            sim = s1_sim_option_pnl(P, px, now_dt, None, chain_pub)
            opt = sim["option_pts"]
        else:
            use_d = float(P.get("delta", delta))
            opt = use_d * pts - P["cost"]
        mfe = max(float(P.get("mfe_pts", 0.0)), pts)
        mae = min(float(P.get("mae_pts", 0.0)), pts)
        P["mfe_pts"] = mfe
        P["mae_pts"] = mae
        lot_sz = s1_account()["lot"]
        rs_now = round(opt * lot_sz * P["lots"], 0)
        peak_rs = max(float(P.get("peak_net_rs", rs_now)), rs_now)
        P["peak_net_rs"] = peak_rs
        P["peak_opt_pts"] = max(float(P.get("peak_opt_pts", opt)), float(opt))
        if persist_disk:
            self._sync_open_disk(rs_now)
        base_st = {k: P[k] for k in ("kind", "side", "entry_time", "entry", "target", "stop", "exit_by",
                                     "lots", "premium", "used", "risk_rs")} | {
            "init_stop": P.get("init_stop", P["stop"]), "trailed": bool(P.get("trailed", False)),
            "rupee_trailed": bool(P.get("rupee_trailed", False)), "peak_net_rs": round(peak_rs, 0),
            "fill_ratio": P.get("fill_ratio", 1.0), "fill_status": P.get("fill_status", "FILLED"),
            "config_id": P.get("config_id", ""), "quality_score": P.get("quality_score"),
            "valid": int(P.get("valid", 1)),
            "mfe_pts": round(mfe, 1), "mae_pts": round(mae, 1),
            "nifty_pts": round(pts, 1), "option_pts": round(opt, 1),
            "rs": rs_now}
        return enrich_open_position_status(base_st, P, px, now_dt, lot_sz, chain_pub=chain_pub, flow_pub=flow_pub, vwap=vwap)

    def _pop_close_transition(
        self, price: float, now: datetime, reason: str = "manual exit",
        delta: float = 0.5, chain_pub: dict | None = None,
    ) -> tuple[dict, dict] | None:
        P = self.pos
        if not P:
            return None
        if self.realistic:
            sim = s1_sim_option_pnl(P, float(price), now, reason, chain_pub)
            pts, opt, slip = sim["nifty_pts"], sim["option_pts"], sim["slippage_pts"]
        else:
            use_d = float(P.get("delta", delta))
            pts = P["sg"] * (price - P["entry"])
            opt = use_d * pts - P["cost"]
            slip = 0.0
        lot = s1_account()["lot"]
        valid_flag = int(P["valid"]) if "valid" in P else int(is_regular_session_timestamp(P.get("entry_time")))
        row = build_scalp_close_row(P, float(price), now, reason, pts, opt, slip, lot, valid_flag, chain_pub=chain_pub)
        if valid_flag == 1 and P.get("kind") in ("signal", "manual", "practice"):
            self.last_exit_time = now
            self.last_exit_bar = str(P.get("last_rescore_bar") or P.get("entry_bar") or "")
            self.last_exit_side = str(P.get("side") or "")
            self.last_exit_reason = str(reason or "")
        self.pos = None
        self._last_disk_sig = None
        self._last_disk_sync_t = 0.0
        return row, P

    def _flush_pending_partials(self) -> list[dict]:
        """Persist any automatic 50% staged partial rows queued during `manage_scalp_tick`."""
        P = self.pos
        if not P or not P.get("_pending_partial_rows"):
            return []
        rows_p = list(P.pop("_pending_partial_rows", []))
        if rows_p:
            if self.live_adapter and P.get("live_opened"):
                for prow in rows_p:
                    if hasattr(self.live_adapter, "on_partial_close"):
                        if P.get("live_lots"):
                            # Mirrored practice: Angel books the same 50% of ITS OWN lots (1 lot -> nothing to book)
                            lv_now = int(P["live_lots"])
                            booked_lv = lv_now // 2
                            if booked_lv > 0:
                                self.live_adapter.on_partial_close(P, booked_lv)
                                P["live_lots"] = max(1, lv_now - booked_lv)
                        else:
                            self.live_adapter.on_partial_close(P, int(prow.get("lots") or 0))
            with self._io_lock:
                from . import config as _c

                for prow in rows_p:
                    persist_closed_scalp(prow, P, self.COLS, db_file=_c.DB_FILE)
        return rows_p

    def _flush_close_transition(self, row: dict, closed_pos: dict) -> dict:
        pending = settle_live_scalp_close(self.live_adapter, row, closed_pos, s1_account()["lot"])
        if pending is not None:
            if self.pos is None:
                self.pos = closed_pos
            self._sync_open_disk(0.0, force=True)
            return pending
        with self._io_lock:
            from . import config as _c

            for prow in closed_pos.pop("_pending_partial_rows", []) or []:
                persist_closed_scalp(prow, closed_pos, self.COLS, db_file=_c.DB_FILE)
            persist_closed_scalp(row, closed_pos, self.COLS, db_file=_c.DB_FILE)
            if self.persist_open and self.pos is None:
                s1_write_open_pos(None, unrealised_rs=0.0)
        counts = (closed_pos.get("live_opened") and not closed_pos.get("live_entry_rejected")) or (
            self.live_adapter is None and closed_pos.get("kind") in ("signal", "manual"))
        if self.day_lock is not None and counts:
            try:
                self.day_lock.on_live_close(float(row.get("rs") or 0.0), datetime.now(IST))
            except Exception as exc:
                log.warning("day lock: close not recorded: %s", exc)
        return row

    def close_now(self, price: float, now: datetime, reason: str = "manual exit", delta: float = 0.5,
                  chain_pub: dict | None = None) -> dict | None:
        tr = self._pop_close_transition(price, now, reason, delta, chain_pub=chain_pub)
        return self._flush_close_transition(*tr) if tr is not None else None

    def step_tick_in_memory(
        self, price: float, now: datetime, delta: float = 0.5, chain_pub: dict | None = None,
        flow_pub: dict | None = None, vwap: float | None = None,
    ) -> tuple[tuple[dict, dict] | None, tuple[dict | None, float] | None]:
        """Pure in-memory tick step safe inside `ScalpEngine.lock`; returns `(close_transition, open_sync)`."""
        P = self.pos
        if not P or not price:
            return None, None
        anchor_reconciled_spot(P, float(price))
        reason, net_rs, _ = manage_scalp_tick(
            P, float(price), now, delta=delta, trail=self.trail, realistic=self.realistic,
            chain_pub=chain_pub, flow_pub=flow_pub, vwap=vwap,
        )
        if not reason:
            return None, self._prepare_open_sync(net_rs, force=False)
        return self._pop_close_transition(float(price), now, reason, delta, chain_pub=chain_pub), None

    def on_tick(self, price: float, now: datetime, delta: float = 0.5, chain_pub: dict | None = None,
                flow_pub: dict | None = None, vwap: float | None = None) -> dict | None:
        close_tr, open_sync = self.step_tick_in_memory(
            price, now, delta=delta, chain_pub=chain_pub, flow_pub=flow_pub, vwap=vwap
        )
        if close_tr is not None:
            return self._flush_close_transition(*close_tr)
        self._flush_pending_partials()
        if self.live_adapter and self.pos is not None:
            self.live_adapter.sync_live_protection(self.pos)
            if self.pos.get("sl_skipped_market_filled") or self.pos.get("sl_filled_at_broker"):
                why_brk = "sl_skipped_market_exit" if self.pos.get("sl_skipped_market_filled") else "broker_sl_fill"
                brk_tr = self._pop_close_transition(float(price), now, why_brk, delta, chain_pub=chain_pub)
                if brk_tr is not None:
                    return self._flush_close_transition(*brk_tr)
        if open_sync is not None:
            with self._io_lock:
                s1_write_open_pos(open_sync[0], unrealised_rs=open_sync[1])
        return None

    @staticmethod
    def trades(strict: bool = False) -> pd.DataFrame:
        from . import config as _c

        return load_scalp_trades_synced(
            ScalpPaper.COLS, _c.DB_FILE, is_regular_session_timestamp,
            oc_premium_at, s1_size, s1_account()["lot"], strict=strict,
        )

    @staticmethod
    def seed_trades(rows: list[dict] | pd.DataFrame) -> None:
        from . import config as _c

        seed_scalp_trades_db(rows, ScalpPaper.COLS, db_file=_c.DB_FILE)

    @staticmethod
    def archived_trades() -> pd.DataFrame:
        from . import config as _c

        return fetch_archived_scalp_trades_db(ScalpPaper.COLS, db_file=_c.DB_FILE)

    @staticmethod
    def today(day: date | None = None) -> dict:
        day = day or today_ist()
        A = s1_account()
        try:
            exp = RISK_BUDGET.exposure(day=day)
            A["portfolio_equity"] = exp.get("portfolio_equity_rs", A["capital"])
            A["all_books_net_today_rs"] = exp.get("net_today_rs", 0.0)
            A["all_time_realised_rs"] = exp.get("all_time_realised_rs", 0.0)
            A["shared_capital"] = True
        except Exception:
            A["portfolio_equity"] = A["capital"]
            A["shared_capital"] = True
        t_df = ScalpPaper.trades()
        rep = build_scalp_today_report(t_df, A, day)
        return enrich_scalp_today_recent(rep, t_df, A, day)


def s1_log(R: dict, model_id: str):
    s1_write_bar_log(R, model_id, S1_LOG_FILE, rotate_csv_if_oversized)


# ---------------------------------------------------------------- live engine
class ScalpEngine:
    """Keeps 1-minute candles (saved history + Yahoo today + live ticks), the trained model,
    low-latency tick readings, live tape, 1m chart series, and paper/manual/practice scalps."""

    def __init__(self, feed, publish=None, chain=None, enforce_prod: bool = True, clock_fn=None, alert_fn=None,
                 live_adapter=None):
        self.feed, self.publish, self.chain = feed, publish or (lambda d: None), chain
        self.enforce_prod = enforce_prod
        self.clock_fn = clock_fn or (lambda: datetime.now(IST))
        self.alert_fn = alert_fn
        self.alerter = Alerter()
        self._trail_notified_ts: str = ""
        self.bars = TickBars()
        self.M: dict | None = None
        self.status = "starting"
        self.tail: dict = {}
        self.today: dict = {}
        self.today_t = 0.0
        self.last_conf: pd.Timestamp | None = None
        self.conf_R: dict | None = None
        self.live_R: dict | None = None
        self.paper = ScalpPaper(trail=True, realistic=True, persist_open=True, live_adapter=live_adapter)
        self.live_reconcile_status: dict | None = None
        self.last_px: float | None = None
        self.last_tick_ts: float = 0.0
        self.last_tick_src: str = ""
        self.last_manual_ts: float = 0.0
        self._manual_arm: dict | None = None
        self._last_block_bar: str = ""
        self.heartbeat_t: float = 0.0
        self.drift = DriftMonitor()
        self.context_filter = AsyncContextFilter(max_spread_pts=float(PROD_SCALP_CONFIG["max_spread_pts"]))
        self.last_gates: dict = {}
        self.dl_error: str | None = None
        self.flow = None
        # Item #14: Practice uses the identical realistic microstructure fill/slippage/MTM model as paper
        self.practice = ScalpPaper(trail=True, realistic=True)
        from .day_lock_engine import DayLockMonitor

        self.day_lock = DayLockMonitor(self)
        self.paper.day_lock = self.day_lock
        self.practice.day_lock = self.day_lock
        self.practice_check: dict | None = None
        self.practice_last: datetime | None = None
        self.view30 = lambda: None
        self.struct_fn = lambda: None
        self.tape: deque = deque(maxlen=60)
        self.bars_1m: list[dict] = []
        self.bars_1m_date: str | None = None
        self.prev_day_hl: tuple[float | None, float | None] = (None, None)
        self._base_frames: dict = {"minute": None, "frames": None}
        self._today_cache: tuple = (0.0, None)
        self._trades_df_cache: tuple = (0.0, None)
        self._today_fetching: set[str] = set()
        self.lock = threading.Lock()

    def reconcile_live_startup(self, now: datetime | None = None) -> dict | None:
        """Point 5 & 22: Reconcile open NFO INTRADAY/MIS positions & SL-L orders when `live_adapter` is attached."""
        if self.paper.live_adapter is None:
            return None
        now_r = now or self.clock_fn()
        res = self.paper.live_adapter.reconcile_on_startup(self.paper, now=now_r, lot_size=s1_account()["lot"],
                                                           spot_fn=lambda: self.last_px)
        pos_r = self.paper.pos
        if pos_r is not None and pos_r.get("live_closed") and (pos_r.get("sl_filled_at_broker") or pos_r.get("sl_skipped_market_filled")):
            why_r = "closed at broker while bot was down" + (" (exit price not found)" if pos_r.get("live_exit_price_unknown") else "")
            tr_r = self.paper._pop_close_transition(float(self.last_px or pos_r.get("entry") or 0.0), now_r, why_r,
                                                    float(pos_r.get("delta", 0.5)))
            if tr_r is not None:
                row_r = self.paper._flush_close_transition(*tr_r)
                self.invalidate_today()
                self._notify_scalp_event(f"SCALP closed at broker while down {row_r.get('side')}: Rs {float(row_r.get('rs') or 0):+,.0f}",
                                         "WARNING")
        self.live_reconcile_status = res
        return res

    def _notify_scalp_event(self, msg: str, level: str = "INFO") -> None:
        """Item #62: Non-blocking push notification (Telegram / webhook / custom alert_fn) for trade events."""
        if self.alert_fn is not None:
            try:
                self.alert_fn(msg, level)
            except Exception as exc:
                log.debug("Custom scalp alert_fn failed: %s", exc)
            return
        if os.getenv("TELEGRAM_BOT_TOKEN") or os.getenv("NIFTYBOT_WEBHOOK_URL") or os.getenv("NIFTYBOT_SCALP_ALERTS") == "1":
            threading.Thread(target=self.alerter, args=(msg, level), daemon=True, name="scalp-push-alert").start()

    def on_tick(self, price: float | None, source: str = "", ts: float | None = None, extra: dict | None = None):
        now_ts = ts or time.time()
        if price:
            prev = self.last_px
            self.bars.add("nifty", price, now_ts)
            self.last_px = price
            self.last_tick_ts = now_ts
            if source:
                self.last_tick_src = source
            if prev is None or round(price, 2) != round(prev, 2):
                chg = 0.0 if prev is None else round(price - prev, 2)
                self.tape.appendleft({"t": datetime.fromtimestamp(now_ts, IST).strftime("%H:%M:%S"),
                                      "p": round(float(price), 2), "d": chg, "src": source or "live"})
            if self.paper.pos is not None or self.practice.pos is not None:
                close_tr = None
                close_prac_tick = None
                open_sync = None
                live_pos_ref = None
                now_dt_tick = datetime.fromtimestamp(now_ts, IST)
                with self.lock:
                    oc_p = self.chain.public() if self.chain is not None else None
                    fl_p = self.flow.public() if self.flow is not None else None
                    cur_vwap = (self.live_R or self.conf_R or {}).get("vwap")
                    if self.paper.pos is not None:
                        close_tr, open_sync = self.paper.step_tick_in_memory(
                            float(price), now_dt_tick, self._live_delta(self.paper.pos["side"]),
                            chain_pub=oc_p, flow_pub=fl_p, vwap=cur_vwap,
                        )
                        if close_tr is None and self.paper.live_adapter is not None:
                            live_pos_ref = self.paper.pos
                    if self.practice.pos is not None:
                        close_prac_tick, _ = self.practice.step_tick_in_memory(
                            float(price), now_dt_tick, self._live_delta(self.practice.pos["side"]),
                            chain_pub=oc_p, flow_pub=fl_p, vwap=cur_vwap,
                        )
                if close_tr is not None:
                    closed_row = self.paper._flush_close_transition(*close_tr)
                    self.invalidate_today()
                    if closed_row.get("kind") in ("signal", "manual"):
                        self._notify_scalp_event(
                            f"SCALP EXIT {closed_row['side']} ({closed_row['reason']}): Rs {closed_row['rs']:+,.0f}",
                            "WARNING" if float(closed_row.get("rs", 0)) < 0 else "INFO",
                        )
                else:
                    if self.paper._flush_pending_partials():
                        self.invalidate_today()
                    if live_pos_ref is not None and self.paper.live_adapter is not None:
                        self.paper.live_adapter.sync_live_protection(live_pos_ref)
                        if live_pos_ref.get("sl_skipped_market_filled") or live_pos_ref.get("sl_filled_at_broker"):
                            why_b = "sl_skipped_market_exit" if live_pos_ref.get("sl_skipped_market_filled") else "broker_sl_fill"
                            b_tr = None
                            with self.lock:
                                if self.paper.pos is live_pos_ref:
                                    b_tr = self.paper._pop_close_transition(
                                        float(price), now_dt_tick, why_b, self._live_delta(live_pos_ref["side"]),
                                        chain_pub=self.chain.public() if self.chain is not None else None,
                                    )
                            if b_tr is not None:
                                closed_b = self.paper._flush_close_transition(*b_tr)
                                self.invalidate_today()
                                self._notify_scalp_event(
                                    f"SCALP BROKER EXIT {closed_b['side']} ({why_b}): Rs {closed_b['rs']:+,.0f}",
                                    "WARNING",
                                )
                    cur_p = self.paper.pos
                    if cur_p and cur_p.get("kind") in ("signal", "manual") and cur_p.get("trailed"):
                        if self._trail_notified_ts != str(cur_p.get("entry_time")):
                            self._trail_notified_ts = str(cur_p.get("entry_time"))
                            self._notify_scalp_event(
                                f"SCALP TRAIL ARMED {cur_p['side']} @ stop {cur_p['stop']}", "INFO"
                            )
                    if open_sync is not None:
                        with self.paper._io_lock:
                            if self.paper.pos is not None:
                                s1_write_open_pos(open_sync[0], unrealised_rs=open_sync[1])
                if close_prac_tick is not None:
                    self.practice._flush_close_transition(*close_prac_tick)
                    self.practice_last = now_dt_tick
                    self.invalidate_today()
                elif self.practice.pos is not None:
                    self.practice._flush_pending_partials()
                    pr_ref = self.practice.pos
                    if pr_ref is not None and self.practice.live_adapter is not None:
                        self.practice.live_adapter.sync_live_protection(pr_ref)
                        if pr_ref.get("sl_skipped_market_filled") or pr_ref.get("sl_filled_at_broker"):
                            why_pb = "sl_skipped_market_exit" if pr_ref.get("sl_skipped_market_filled") else "broker_sl_fill"
                            pb_tr = None
                            with self.lock:
                                if self.practice.pos is pr_ref:
                                    pb_tr = self.practice._pop_close_transition(
                                        float(price), now_dt_tick, why_pb, self._live_delta(pr_ref["side"]),
                                        chain_pub=self.chain.public() if self.chain is not None else None,
                                    )
                            if pb_tr is not None:
                                self.practice._flush_close_transition(*pb_tr)
                                self.practice_last = now_dt_tick
                                self.invalidate_today()
        for k, v in (extra or {}).items():
            if k in ("bank", "vix") and v:
                self.bars.add(k, v, now_ts)

    def load_tails(self):
        """Last few days of saved 1-minute history (+ the last 7 days from Yahoo, saved for next time)."""
        for k, sym in S1_SYMS.items():
            try:
                y = s1_clean(self.feed.intraday(sym, "1m", "7d"))
                if y is not None and len(y):
                    done = y[y.index.date < today_ist()]
                    if len(done):
                        hist5_merge(sym, done, folder=HIST1_DIR)
            except Exception as e:
                log.info("Yahoo 1-min %s unavailable: %s", sym, e)
            h = s1_history(sym)
            if h is not None and len(h):
                past = h[h.index.date < today_ist()]
                days = sorted(set(past.index.date))[-S1_RULES["tail_days"]:]
                self.tail[k] = past[past.index.date >= days[0]] if days else None
            else:
                self.tail[k] = None
        self._base_frames = {"minute": None, "frames": None}

    def train(self, force: bool = False):
        try:
            ensure_fii_dii_history()
            if self.feed is not None:
                fetch_and_append_nse_fii_dii(feed=self.feed)
            self.status = f"training the {s1_public(self.M).get('tf', '15m')} model..."
            self.publish(self.state())
            self.M = s1_get_model(force, progress=lambda s: (setattr(self, "status", s), self.publish(self.state())))
            self.status = "ready" if self.M.get("ok") else "; ".join(
                x for x in (self.M.get("reason", "not ready"), self.dl_error) if x)
        except Exception as e:
            log.warning("Scalp model training failed: %s", e)
            self.status = f"training failed: {str(e)[:120]}"
        if (self.M or {}).get("ok"):
            self._seed_closed_snapshot()
        self.publish(self.state())

    def _today(self, k: str, sym: str) -> pd.DataFrame | None:
        hit = self.today.get(k)
        if hit is None:
            try:
                y = s1_clean(self.feed.intraday(sym, "1m", "1d"), min_bars=1)
                y = y[y.index.date == today_ist()] if y is not None else None
                hit = (time.time(), y)
            except Exception:
                hit = (time.time(), None)
            self.today[k] = hit
        elif time.time() - hit[0] > 55 and k not in self._today_fetching:
            self._today_fetching.add(k)
            def _bg_refresh(_k: str = k, _sym: str = sym, _prev: pd.DataFrame | None = hit[1]) -> None:
                try:
                    y = s1_clean(self.feed.intraday(_sym, "1m", "1d"), min_bars=1)
                    y = y[y.index.date == today_ist()] if y is not None else None
                    self.today[_k] = (time.time(), y if y is not None else _prev)
                except Exception:
                    self.today[_k] = (time.time(), _prev)
                finally:
                    self._today_fetching.discard(_k)
            threading.Thread(target=_bg_refresh, daemon=True, name=f"scalp-bg-{k}").start()
        return hit[1]

    def frames(self, now: datetime, forming: bool) -> dict:
        upto = None if forming else pd.Timestamp(now.replace(second=0, microsecond=0))
        out = {}
        for k, sym in S1_SYMS.items():
            today = _merge_prefer(self._today(k, sym), self.bars.frame(k))
            out[k] = s1_combine(self.tail.get(k), today, None, upto)
        return out

    def _fast_forming_frames(self, now: datetime, n_tail: int) -> dict:
        """Caches completed frames once per minute and appends only the active 1-min tick bar in <0.5 ms."""
        minute = pd.Timestamp(now.replace(second=0, microsecond=0))
        if self._base_frames.get("minute") != minute or self._base_frames.get("frames") is None:
            fr = self.frames(now, forming=False)
            self._base_frames = {"minute": minute, "frames": {
                k: (v.tail(n_tail) if v is not None and len(v) else None) for k, v in fr.items()
            }}
        out = {}
        for k in S1_SYMS:
            base = self._base_frames["frames"].get(k)
            tb = self.bars.frame(k)
            cur = tb[tb.index >= minute] if len(tb) else tb
            if base is not None and len(base) and len(cur):
                out[k] = pd.concat([base[base.index < cur.index[0]], cur])
            elif len(cur):
                out[k] = cur
            else:
                out[k] = base
        return out

    def cost(self) -> tuple[float | None, str]:
        oc = self.chain.last if self.chain is not None else None
        if oc and oc.get("cost_pts") and time.time() - oc.get("t", 0) < 300:
            return float(oc["cost_pts"]), "live option chain"
        return None, "estimate"

    def _live_delta(self, side: str = "CALL") -> float:
        oc = self.chain.last if self.chain is not None else None
        if oc and time.time() - oc.get("t", 0) < 300:
            g = (oc.get("greeks") or {}).get(side) or {}
            if g.get("delta"):
                return float(g["delta"])
        return float((self.M or {}).get("delta", 0.5))

    def _update_chart_bars(self, d: pd.DataFrame | None, now: datetime):
        b_date, b_list, p_hl = build_chart_bars_1m(d, now)
        if b_date is not None:
            self.bars_1m_date = b_date
            self.bars_1m = b_list
            if p_hl != (None, None):
                self.prev_day_hl = p_hl

    def _seed_closed_snapshot(self, now: datetime | None = None):
        """Populate 1-minute chart candles and last-session close reading when market is closed."""
        if not self.M or not self.M.get("ok"):
            return
        now = now or datetime.now(IST)
        try:
            fr = self.frames(now, forming=True)
            d = fr.get("nifty")
            if d is None or len(d) < 60:
                return
            self._update_chart_bars(d, now)
            if self.conf_R is None:
                c, src = self.cost()
                tf_m = int((self.M or {}).get("tf_min", 1))
                d_use = s1_resample_ohlcv(d, tf_m) if tf_m > 1 else d
                b_use = s1_resample_ohlcv(fr.get("bank"), tf_m) if tf_m > 1 else fr.get("bank")
                v_use = s1_resample_ohlcv(fr.get("vix"), tf_m) if tf_m > 1 else fr.get("vix")
                if d_use is None or len(d_use) < 25:
                    return
                last_dt = d_use.index[-1].to_pydatetime()
                R = s1_reading(self.M, d_use.tail(900), b_use, v_use, last_dt, c, True, src)
                R["session_date"] = str(d_use.index[-1].date())
                self.conf_R = R
        except Exception as e:
            log.info("Closed-session scalp seed skipped: %s", e)

    def _today_cached(self, day: date | None = None) -> dict:
        if time.time() - self._today_cache[0] > 2.0 or self._today_cache[1] is None:
            self._today_cache = (time.time(), ScalpPaper.today(day=day))
        return self._today_cache[1]

    def invalidate_today(self):
        self._today_cache = (0.0, None)
        self._trades_df_cache = (0.0, None)

    def _trades_df_cached(self) -> pd.DataFrame:
        if time.time() - self._trades_df_cache[0] > 2.0 or self._trades_df_cache[1] is None:
            self._trades_df_cache = (time.time(), ScalpPaper.trades())
        return self._trades_df_cache[1]

    def _apply_live_gates(self, R: dict, now: datetime, log_blocks: bool = False) -> dict:
        """Apply stale-feed, executable-quote, drift-shadow, quality-score, and cross-book portfolio risk gates."""
        return apply_live_scalp_gates(self, R, now, log_blocks, s1_size)

    def _manual_precheck(self, side: str, now: datetime, acquire_lock: bool = True) -> tuple[bool, str, dict]:
        return manual_ticket_precheck(self, side, now, acquire_lock, s1_size, s1_cost_pts)

    def build_ticket_gates(self, now: datetime, feed_g: dict | None = None,
                           port_exp: dict | None = None, oc_pub: dict | None = None) -> dict:
        """Authoritative server-evaluated gate checklist for the UI order ticket."""
        return evaluate_ticket_gates(
            self, now, feed_g=feed_g, port_exp=port_exp, oc_pub=oc_pub,
            kill_file=KILL_FILE, risk_lock_file=RISK_LOCK_FILE, size_fn=s1_size,
        )

    def action(self, req: dict, now: datetime | None = None) -> tuple[int, dict]:
        """Interactive scalper desk actions with strict 2-step manual confirmation & full risk enforcement."""
        return execute_scalp_desk_action(self, req, now or self.clock_fn(), s1_account, S1_PRACTICE)

    # ---- one update
    def step(self, now: datetime | None = None) -> dict:
        now = now or self.clock_fn()
        self.heartbeat_t = time.time()
        M = self.M
        is_open = is_nse_trading_session(now)
        close_paper = None
        sync_paper = None
        live_pos_step = None
        close_prac = None
        max_tick_age = float(PROD_SCALP_CONFIG["max_spot_age_s"])
        tick_fresh_for_step = (self.last_tick_ts <= 0.0) or ((now.timestamp() - self.last_tick_ts) <= max_tick_age)
        with self.lock:
            oc_step = self.chain.public() if self.chain is not None else None
            fl_step = self.flow.public() if self.flow is not None else None
            vw_step = (self.live_R or self.conf_R or {}).get("vwap")
            if self.paper.pos and self.last_px and tick_fresh_for_step:
                close_paper, sync_paper = self.paper.step_tick_in_memory(
                    self.last_px, now, (M or {}).get("delta", 0.5),
                    chain_pub=oc_step, flow_pub=fl_step, vwap=vw_step,
                )
                if close_paper is None and self.paper.live_adapter is not None:
                    live_pos_step = self.paper.pos
            elif self.paper.pos and self.paper.live_adapter is not None:
                live_pos_step = self.paper.pos
            if self.practice.pos and self.last_px and tick_fresh_for_step:
                close_prac, _ = self.practice.step_tick_in_memory(
                    self.last_px, now, (M or {}).get("delta", 0.5),
                    chain_pub=oc_step, flow_pub=fl_step, vwap=vw_step,
                )
        if close_paper is not None:
            self.paper._flush_close_transition(*close_paper)
            self.invalidate_today()
        else:
            if live_pos_step is not None and self.paper.live_adapter is not None:
                self.paper.live_adapter.sync_live_protection(live_pos_step)
                if live_pos_step.get("sl_skipped_market_filled") or live_pos_step.get("sl_filled_at_broker"):
                    why_bs = "sl_skipped_market_exit" if live_pos_step.get("sl_skipped_market_filled") else "broker_sl_fill"
                    bs_tr = None
                    with self.lock:
                        if self.paper.pos is live_pos_step and self.last_px:
                            bs_tr = self.paper._pop_close_transition(
                                float(self.last_px), now, why_bs, (M or {}).get("delta", 0.5),
                                chain_pub=self.chain.public() if self.chain is not None else None,
                            )
                    if bs_tr is not None:
                        self.paper._flush_close_transition(*bs_tr)
                        self.invalidate_today()
            if sync_paper is not None:
                with self.paper._io_lock:
                    if self.paper.pos is not None:
                        s1_write_open_pos(sync_paper[0], unrealised_rs=sync_paper[1])
        if close_prac is not None:
            self.practice._flush_close_transition(*close_prac)
            self.practice_last = now
            self.invalidate_today()
        if not M or not M.get("ok") or not is_open:
            if M and M.get("ok") and not self.bars_1m:
                self._seed_closed_snapshot(now)
            return self.state(now)
        # Point 17: Alert if live spot feed is stale > 15s during market hours (switch to phone hotspot fallback)
        if self.last_tick_ts > 0 and (now.timestamp() - self.last_tick_ts) > float(PROD_SCALP_CONFIG["max_spot_age_s"]):
            if (now.timestamp() - float(getattr(self, "_stale_alert_t", 0.0))) >= 120.0:
                self._stale_alert_t = now.timestamp()
                self._notify_scalp_event(
                    f"FEED STALE ({now.timestamp() - self.last_tick_ts:.0f}s > 15s) — check Wi-Fi or switch Mac to phone hotspot",
                    "WARNING",
                )
        c, src = self.cost()
        oc_live = self.chain.public() if self.chain is not None else None
        fl_live = self.flow.public() if self.flow is not None else None
        live_greeks = (oc_live or {}).get("greeks") if oc_live and not oc_live.get("cached") else None
        rel_live = build_live_related_factor_row(oc_live, fl_live)
        minute = pd.Timestamp(now.replace(second=0, microsecond=0))
        tf_m = int((M or {}).get("tf_min", 1))
        if tf_m > 1:
            mins_open = (minute.hour * 60 + minute.minute) - (9 * 60 + 15)
            bar_boundary = minute.replace(hour=9, minute=15) + pd.Timedelta(minutes=max(0, (mins_open // tf_m) * tf_m))
        else:
            mins_open = (minute.hour * 60 + minute.minute) - (9 * 60 + 15)
            bar_boundary = minute
        n_tail = 900
        try:
            if (self.last_conf is None or bar_boundary > self.last_conf) and mins_open >= tf_m:
                fr = self.frames(now, forming=False)
                d = fr["nifty"]
                if d is not None and len(d) and d.index[-1].date() == now.date():
                    if tf_m > 1:
                        d_closed = d[d.index < bar_boundary]
                        b_closed = fr["bank"][fr["bank"].index < bar_boundary] if fr.get("bank") is not None else None
                        v_closed = fr["vix"][fr["vix"].index < bar_boundary] if fr.get("vix") is not None else None
                        d_tf = s1_resample_ohlcv(d_closed, tf_m)
                        b_tf = s1_resample_ohlcv(b_closed, tf_m)
                        v_tf = s1_resample_ohlcv(v_closed, tf_m)
                        exp_bar = bar_boundary - pd.Timedelta(minutes=tf_m)
                        bar_ready = bool(d_tf is not None and len(d_tf) and d_tf.index[-1] == exp_bar)
                    else:
                        d_tf, b_tf, v_tf = d, fr["bank"], fr["vix"]
                        fresh = d.index[-1] == minute - pd.Timedelta(minutes=1)
                        bar_ready = bool(fresh or (now.second >= 20 and d.index[-1] >= minute - pd.Timedelta(minutes=2)))
                    if bar_ready and d_tf is not None and len(d_tf):
                        R_raw = s1_reading(
                            M, d_tf.tail(n_tail), b_tf, v_tf, now, c, True, src,
                            drift_monitor=self.drift, related=rel_live, greeks_by_side=live_greeks,
                        )
                        R = self._apply_live_gates(R_raw, now, log_blocks=True)
                        self.last_conf, self.conf_R = bar_boundary, R
                        s1_log(R, s1_config_fingerprint(M))
                        oc_pub = oc_live
                        # Point 6: Re-score open positions ONLY on completed decision candles (`self.conf_R`)!
                        rescore_paper_tr = None
                        rescore_prac_tr = None
                        px_bar = float(self.last_px or R["price"])
                        with self.lock:
                            if self.paper.pos is not None and not simple_exit.applies(self.paper.pos):
                                st_p = self.paper.status(px_bar, (M or {}).get("delta", 0.5), now, oc_live, persist_disk=False)
                                why_rs = rescore_open_position(self.paper.pos, R, now, px_bar, net_rs=float((st_p or {}).get("rs") or 0.0))
                                if why_rs:
                                    rescore_paper_tr = self.paper._pop_close_transition(
                                        px_bar, now, why_rs, self._live_delta(self.paper.pos["side"]), chain_pub=oc_live
                                    )
                                    self.invalidate_today()
                            if self.practice.pos is not None and not simple_exit.applies(self.practice.pos):
                                st_pr = self.practice.status(px_bar, (M or {}).get("delta", 0.5), now, oc_live, persist_disk=False)
                                why_pr = rescore_open_position(self.practice.pos, R, now, px_bar, net_rs=float((st_pr or {}).get("rs") or 0.0))
                                if why_pr:
                                    rescore_prac_tr = self.practice._pop_close_transition(
                                        px_bar, now, why_pr, self._live_delta(self.practice.pos["side"]), chain_pub=oc_live
                                    )
                                    self.invalidate_today()
                        if rescore_paper_tr is not None:
                            self.paper._flush_close_transition(*rescore_paper_tr)
                        if rescore_prac_tr is not None:
                            self.practice._flush_close_transition(*rescore_prac_tr)
                            self.practice_last = now
                        prem = (R.get("quote") or {}).get("ask") or (
                            (oc_pub or {}).get("ce" if R["best"] == "CALL" else "pe")
                            if oc_pub and not oc_pub.get("cached") else None)
                        bar_age_s = (now - bar_boundary.to_pydatetime()).total_seconds() if tf_m > 1 else 0.0
                        entry_bar_fresh = (tf_m <= 1) or (bar_age_s <= 95.0)
                        if not entry_bar_fresh:
                            log.info("Skipping stale %sm candle entry (%s closed %.0fs ago)", tf_m, R.get("bar"), bar_age_s)
                            R["signal"] = "WAIT"
                        # Acquire cross_process_risk_lock OUTSIDE self.lock so tick exits are never blocked
                        if entry_bar_fresh:
                            try:
                                with cross_process_risk_lock():
                                    if R["signal"].startswith("BUY"):
                                        if getattr(self, "shadow_only", False):
                                            R["signal"] = "WAIT"
                                        else:
                                            re_port = portfolio_risk_check(
                                                R["best"],
                                                ((R.get("setup") or {}).get("stop_pts", 20.0) * R["delta"] + R["live_cost_pts"]) * nifty_lot_size(),
                                                (prem or M5_OPTION_RULES["premium"]) * nifty_lot_size(),
                                                self,
                                                day=now.date(),
                                            )
                                            if not re_port["ok"]:
                                                R["signal"] = "WAIT"
                                    opened_auto = None
                                    with self.lock:
                                        opened_auto = self.paper.open(
                                            R, now, prem, chain_pub=oc_pub, config_id=R.get("config_id", ""),
                                            defer_side_effects=True,
                                        )
                                        if opened_auto:
                                            self.invalidate_today()
                                    if opened_auto:
                                        self.paper._flush_open_side_effects(opened_auto)
                                        if opened_auto.get("sl_emergency_exit_required"):
                                            em_tr = None
                                            with self.lock:
                                                em_tr = self.paper._pop_close_transition(
                                                    float(opened_auto["entry"]), now, "unprotected_sl_flatten",
                                                    R["delta"], chain_pub=oc_pub,
                                                )
                                                self.invalidate_today()
                                            if em_tr is not None:
                                                self.paper._flush_close_transition(*em_tr)
                                        elif opened_auto.get("kind") in ("signal", "manual"):
                                            self._notify_scalp_event(
                                                f"AUTO SCALP {opened_auto['side']} x{opened_auto['lots']}L @ {opened_auto['entry']}",
                                                "INFO",
                                            )
                            except RiskLockTimeoutError as exc_lock:
                                log.warning("Scalper signal skipped due to risk lock timeout: %s", exc_lock)
                                R["signal"] = "WAIT"
                            prac_def_1 = None
                            with self.lock:
                                if S1_PRACTICE["on"]:
                                    self._ma_frame = d_tf
                                    self.try_practice(R, now, self.chain.last if self.chain is not None else None)
                                    prac_def_1 = getattr(self, "_deferred_prac_open", None)
                                    self._deferred_prac_open = None
                            if prac_def_1 is not None:
                                self.practice._flush_open_side_effects(prac_def_1)
            fr_live = self._fast_forming_frames(now, n_tail * max(1, tf_m // 2))
            d_live = fr_live["nifty"]
            if d_live is not None and len(d_live) and d_live.index[-1].date() == now.date():
                d_l_tf = s1_resample_ohlcv(d_live, tf_m) if tf_m > 1 else d_live
                b_l_tf = s1_resample_ohlcv(fr_live["bank"], tf_m) if tf_m > 1 else fr_live["bank"]
                v_l_tf = s1_resample_ohlcv(fr_live["vix"], tf_m) if tf_m > 1 else fr_live["vix"]
                if d_l_tf is not None and len(d_l_tf):
                    R_l = s1_reading(
                        M, d_l_tf.tail(n_tail), b_l_tf, v_l_tf, now, c, False, src,
                        related=rel_live, greeks_by_side=live_greeks,
                    )
                    self.live_R = self._apply_live_gates(R_l, now, log_blocks=False)
                    if S1_PRACTICE["on"]:
                        bar_el_s = (now - bar_boundary.to_pydatetime()).total_seconds() if tf_m > 1 else 60.0
                        prac_def_2 = None
                        with self.lock:
                            self._ma_frame = d_l_tf
                            self.try_practice(self.live_R, now, self.chain.last if self.chain is not None else None,
                                              intra_bar=True, bar_elapsed_s=bar_el_s)
                            prac_def_2 = getattr(self, "_deferred_prac_open", None)
                            self._deferred_prac_open = None
                        if prac_def_2 is not None:
                            self.practice._flush_open_side_effects(prac_def_2)
                self._update_chart_bars(d_live, now)
                # Point 6: On 1m legacy bars ONLY, allow 1m rescore; on 15m/5m bars, between candle closes ONLY trail, stop & 2-of-3 reversal run!
                if tf_m <= 1:
                    rescore_paper_1m = None
                    px_now = float(self.last_px or R_l["price"])
                    with self.lock:
                        if self.paper.pos is not None and not simple_exit.applies(self.paper.pos):
                            st_p = self.paper.status(px_now, (M or {}).get("delta", 0.5), now, oc_live, persist_disk=False)
                            why_rs = rescore_open_position(self.paper.pos, self.live_R, now, px_now, net_rs=float((st_p or {}).get("rs") or 0.0))
                            if why_rs:
                                rescore_paper_1m = self.paper._pop_close_transition(
                                    px_now, now, why_rs, self._live_delta(self.paper.pos["side"]), chain_pub=oc_live
                                )
                                self.invalidate_today()
                    if rescore_paper_1m is not None:
                        self.paper._flush_close_transition(*rescore_paper_1m)
                self.paper._flush_pending_partials()
                self.practice._flush_pending_partials()
            self.status = "ready (drift shadow)" if (self.drift.last_eval or {}).get("shadow_active") else "ready"
        except Exception as e:
            if self.paper.pos is not None:
                log.warning("Scalp reading failed while position is OPEN: %s", e)
                if (now.timestamp() - float(getattr(self, "_step_err_alert_t", 0.0))) >= 60.0:
                    self._step_err_alert_t = now.timestamp()
                    self._notify_scalp_event(
                        f"SCALP STEP ERROR with open {self.paper.pos.get('side')} position: {str(e)[:100]}",
                        "WARNING",
                    )
            else:
                log.warning("Scalp reading failed: %s", e)
            self.status = f"reading failed: {str(e)[:100]}"
        return self.state(now)

    # No-chase rule for the practice playbooks: in a RANGE market, do not take a second same-side momentum entry
    # soon after the last exit when the trigger bar has ALREADY travelled >= 1x ATR in the trade direction.
    # (9-Dec 15:00 PUT entered at the low of a 25-pt drop, 3 min after a winning PUT, and bounced back 14.65 pts.)
    # Playbooks switched off for practice/live (10-Dec review of 86 practice trades: vwap_reclaim_brk 8 trades,
    # 25% win, -Rs 233/lot avg - the only playbook losing on both count and average).
    PRACTICE_DISABLED_PLAYBOOKS = ("vwap_reclaim_brk",)
    CHASE_STRATEGIES = ("momentum_impulse",)
    CHASE_ATR_MULT = 1.0
    CHASE_LOOKBACK_MIN = 15.0

    def _trigger_bar_move(self, R: dict) -> float | None:
        """Signed points the trigger bar (`R['bar']`, `R['tf_min']` minutes) has moved so far, from 1-minute bars."""
        try:
            hh, mm = (int(x) for x in str(R.get("bar") or "").split(":"))
        except ValueError:
            return None
        start, tf = hh * 60 + mm, max(1, int(R.get("tf_min") or 5))
        rows = []
        for b1 in self.bars_1m or []:
            try:
                bh, bm = (int(x) for x in str(b1.get("t") or "").split(":"))
            except ValueError:
                continue
            if start <= bh * 60 + bm < start + tf:
                rows.append(b1)
        if not rows:
            return None
        return float(rows[-1]["c"]) - float(rows[0]["o"])

    def _range_chase_guard(self, chk: dict, R: dict, now: datetime) -> dict:
        if not chk.get("ok") or str(chk.get("strategy") or "") not in self.CHASE_STRATEGIES:
            return chk
        if str(R.get("regime") or "").upper() != "RANGE":
            return chk
        last_t, last_side = self.practice.last_exit_time, str(self.practice.last_exit_side or "")
        side = str(chk.get("side") or "")
        if last_t is None or last_side != side or last_t.date() != now.date():
            return chk
        if (now - last_t).total_seconds() > self.CHASE_LOOKBACK_MIN * 60.0:
            return chk
        atr = float(R.get("atr_pts") or 0.0)
        move = self._trigger_bar_move(R)
        if atr <= 0 or move is None:
            return chk
        travelled = move if side == "CALL" else -move
        if travelled < self.CHASE_ATR_MULT * atr:
            return chk
        detail = (f"RANGE market: {side} trigger bar already moved {travelled:.1f} pts (>= {self.CHASE_ATR_MULT:g}x ATR "
                  f"{atr:.1f}) right after a {last_side} exit - not chasing")
        return {**chk, "ok": False, "checks": [*chk.get("checks", []), {"name": "no chase", "ok": False, "detail": detail}]}

    def _ma_trend_guard(self, chk: dict) -> dict:
        """MA 4/9/20/50 stack + price-vs-MA-average filter (niftybot/ma_filter.py) on the trigger-timeframe bars.
        Observe-only while the Angel real-money mirror is attached, unless MA_FILTER['enforce_with_live_mirror']."""
        if not MA_FILTER.get("enabled") or not chk.get("ok") or chk.get("side") not in ("CALL", "PUT"):
            return chk
        if not hasattr(self, "_ma_frame"):
            return chk  # called outside the bar loop (no candles handed over) - nothing to judge
        fr = self._ma_frame
        closes = fr["Close"] if fr is not None and len(fr) and "Close" in fr.columns else None
        res = ma_filter_check(closes, chk["side"])
        ad = self.practice.live_adapter
        mirrored = ad is not None and bool(getattr(ad, "mirror_practice", False))
        if res["ok"] or (mirrored and not MA_FILTER.get("enforce_with_live_mirror")):
            detail = res["detail"] if res["ok"] else f"would block ({res['detail']}) - not enforced while Angel mirror is on"
            return {**chk, "ma_filter": res, "checks": [*chk.get("checks", []), {"name": "MA trend", "ok": True, "detail": detail}]}
        return {**chk, "ok": False, "ma_filter": res,
                "checks": [*chk.get("checks", []), {"name": "MA trend", "ok": False, "detail": res["detail"]}]}

    def _live_mirror_block(self, chk: dict, R: dict, now: datetime) -> str | None:
        """Safety checks for a practice trade that would be copied to Angel with real money.
        These are the market-safety gates the signal stream already has; the playbook logic is unchanged.
        A failure keeps the trade on paper only."""
        from .governance import PROD_SCALP_CONFIG, s1_quote_gate

        if RISK_LOCK_FILE.exists():
            return "risk lock is on"
        g = self.last_gates or {}
        feed_g = g.get("feed") or {}
        if feed_g and not feed_g.get("ok", True):
            return "price feed stale: " + "; ".join(feed_g.get("reasons") or [])[:80]
        ev_g = g.get("event") or {}
        if ev_g and not ev_g.get("ok", True):
            return "event window: " + "; ".join(ev_g.get("reasons") or [])[:80]
        side = str(chk.get("side") or "")
        oc_pub = self.chain.public() if self.chain is not None else None
        if self.chain is not None or self.enforce_prod:
            q = s1_quote_gate(oc_pub, side, float((self.M or {}).get("cost_pts", R.get("cost_pts", 2.0))), now,
                              float(R.get("latency_ms", 15.0)), float(R.get("atr_pts", 10.0)))
            if not q.get("ok"):
                return "option quote rejected: " + str(q.get("reason") or "")[:80]
        sd = (R.get("sides") or {}).get(side) or {}
        ev_pts = sd.get("ev_live", sd.get("ev"))
        min_ev = float(PROD_SCALP_CONFIG["live_mirror_min_ev_pts"])
        if ev_pts is not None and float(ev_pts) < min_ev:
            why_ev = f"expected value {float(ev_pts):+.1f} pts is below {min_ev:+.1f} for real money"
            if not bool(PROD_SCALP_CONFIG["live_learning_mode"]):
                return why_ev
            chk["live_probe"] = why_ev   # learning mode: take it with real money at probe size
        min_mom = float(PROD_SCALP_CONFIG["live_min_mom30_pts"])
        if min_mom > 0:
            mom = self._move_with_trade(side, 30)
            chk["mom30_pts"] = None if mom is None else round(mom, 1)
            if mom is None or mom < min_mom:
                got = "unknown" if mom is None else f"{mom:+.0f}"
                return f"30-min move with the trade {got} pts is below {min_mom:.0f} (1-year test: counter-momentum entries lose)"
        return None

    def _move_with_trade(self, side: str, minutes: int) -> float | None:
        """NIFTY points moved in the trade's direction over the last `minutes`, from the trigger-timeframe bars
        (crosses into the previous session early in the day, as the 1-year test did). None when not available."""
        fr = getattr(self, "_ma_frame", None)
        if fr is None or not len(fr) or "Close" not in fr.columns:
            return None
        try:
            last_t = fr.index[-1]
            past = fr["Close"].loc[:last_t - pd.Timedelta(minutes=minutes)]
            if past.empty:
                return None
            move = float(fr["Close"].iloc[-1]) - float(past.iloc[-1])
        except (TypeError, KeyError, ValueError):
            return None
        return move if side == "CALL" else -move

    def try_practice(self, R: dict, now: datetime, oc: dict | None = None, intra_bar: bool = False, bar_elapsed_s: float = 60.0):
        """Practice scalp check on every bar & live tick (fast intra-bar discovery breakouts + post-stop cooldown)."""
        if getattr(self, "shadow_only", False):
            return {"ok": False, "mode": "shadow", "checks": [{"name": "mode", "ok": False, "detail": "Shadow mode active (orders paused)"}]}
        if KILL_FILE.exists():
            # The kill switch means no new trades anywhere, the practice stream included.
            self.practice_check = {"ok": False, "checks": [{"name": "kill switch", "ok": False, "detail": "kill switch is on"}]}
            return self.practice_check
        try:
            v30 = self.view30()
        except Exception:
            v30 = None
        fl = None
        if self.flow is not None:
            try:
                fl = ((self.flow.public() or {}).get("lean") or {}).get("label")
            except Exception:
                fl = None
        last_ex = self.practice.last_exit_time or self.practice_last
        oi_ln = str((oc or {}).get("oi_lean") or "") if oc and not oc.get("cached") else None
        chk = s1_practice_check(
            R, v30, fl, self.practice_last, now, last_exit=last_ex,
            last_exit_reason=self.practice.last_exit_reason or None,
            last_exit_side=self.practice.last_exit_side or None,
            last_exit_bar=self.practice.last_exit_bar or None,
            oi_lean=oi_ln if oi_ln in ("CALL", "PUT") else None,
        )
        chk = self._range_chase_guard(chk, R, now)
        if chk.get("ok") and str(chk.get("strategy") or "") in self.PRACTICE_DISABLED_PLAYBOOKS:
            chk = {**chk, "ok": False, "checks": [*chk.get("checks", []), {
                "name": "playbook", "ok": False, "detail": f"{chk.get('strategy')} switched off (losing in forward review)"}]}
        chk = self._ma_trend_guard(chk)
        self.practice_check = chk
        bar_key = f"{now.date()}:{R.get('bar', '')}"
        st_nm = str(chk.get("strategy") or "")
        fast_strats = ("momentum_impulse", "day_hl_breakout", "orb_breakout", "pdh_pdl_break")
        min_el_s = 10.0 if st_nm in fast_strats else 15.0
        can_open_now = not intra_bar or (
            S1_PRACTICE.get("mode") == "discovery" and bar_elapsed_s >= min_el_s
            and bar_key != getattr(self, "_last_prac_bar", "") and bool(st_nm)
        )
        if chk["ok"] and can_open_now and self.practice.pos is None:
            if intra_bar and bar_key == getattr(self, "_last_prac_bar", ""):
                return chk
            fresh = oc and time.time() - oc.get("t", 0) < 300
            prem = (oc or {}).get("ce" if chk["side"] == "CALL" else "pe") if fresh else None
            oc_pub = self.chain.public() if self.chain is not None else None
            R_open = R
            if chk.get("strategy_setup") or chk.get("strategy"):
                R_open = dict(R)
                if chk.get("strategy_setup"):
                    R_open["setup"] = chk["strategy_setup"]
                if chk.get("strategy"):
                    R_open["trigger"] = chk["strategy"]
                    if "sides" in R_open and chk["side"] in R_open["sides"]:
                        R_open["sides"] = {**R_open["sides"], chk["side"]: {**R_open["sides"][chk["side"]], "trigger": chk["strategy"]}}
            if self.practice.live_adapter is not None and bool(getattr(self.practice.live_adapter, "mirror_practice", False)):
                trades_all = ScalpPaper.trades()
                learn = evaluate_live_playbook_learning(
                    R_open, chk["side"], now, trades_df=trades_all,
                    adj_score=chk.get("adj_score"), flow_confirmed=bool(fl and fl != "MIXED"),
                )
                chk["live_learning"] = {k: v for k, v in learn.items() if k != "summary"}
                # Not applied: every paper trade is mirrored to Angel 1:1 (10-Dec). The learner verdict is still shown.
                live_why = self._live_mirror_block(chk, R_open, now)
                if not live_why and bool(PROD_SCALP_CONFIG["live_apply_learner"]) and not learn.get("ok", True):
                    live_why = "learner: " + str(learn.get("reason") or "playbook is losing")[:120]
                if not live_why and edge_gate.enforced():
                    # Real money only for playbooks whose own recent paper record pays after costs (edge_gate.py).
                    eg = edge_gate.verdict(trades_all, str(chk.get("strategy") or ""), now)
                    chk["edge"] = eg
                    if eg["level"] == "paper":
                        live_why = "edge gate: " + str(eg.get("reason") or "")[:160]
                    elif eg["level"] == "probation":
                        chk.setdefault("live_probe", str(eg.get("reason") or "probation"))
                if not live_why and chk.get("live_probe"):
                    R_open = dict(R_open) if R_open is R else R_open
                    R_open["_live_probe"] = True
                    chk["live_probe_note"] = f"probe size {int(PROD_SCALP_CONFIG['live_probe_lots'])} lot - {chk['live_probe']}"
                if live_why:
                    R_open = dict(R_open) if R_open is R else R_open
                    R_open["_live_skip_by_learner"] = True       # existing flag: paper trade, no Angel order
                    R_open["_live_skip_reason"] = f"real-money safety check: {live_why}"
                    chk["live_blocked"] = live_why
            defer_lv = self.practice.live_adapter is not None and self.lock.locked()
            opened_pr = self.practice.open(R_open, now, prem, kind="practice", side=chk["side"], chain_pub=oc_pub, defer_side_effects=defer_lv)
            if opened_pr:
                if defer_lv:
                    self._deferred_prac_open = opened_pr
                self.practice_last = now
                self._last_prac_bar = bar_key
                self.invalidate_today()
        return chk

    def state(self, now: datetime | None = None) -> dict:
        now = now or self.clock_fn()
        oc = self.chain.public() if self.chain is not None else None
        oc_ui = oc or oc_last_recorded(now)
        fl = self.flow.public() if self.flow is not None else None
        fl_ui = fl or flow_last_recorded()
        need_chain = bool(self.chain is not None or self.enforce_prod)
        feed_g = s1_feed_gate(now, self.last_tick_ts or None, self.last_tick_src, oc, fl, enforce_chain=need_chain)
        cooldown_left = max(0, int(math.ceil(PROD_SCALP_CONFIG["manual_cooldown_s"] - (now.timestamp() - self.last_manual_ts)))) \
            if self.last_manual_ts > 0 else 0
        port_exp = portfolio_exposure(self, day=now.date())
        ticket_gates = self.build_ticket_gates(now, feed_g=feed_g, port_exp=port_exp, oc_pub=oc)
        is_open_sess = is_nse_trading_session(now)
        active_R = (self.live_R or self.conf_R) if is_open_sess else (self.conf_R or self.live_R)
        vw_now = (self.live_R or self.conf_R or {}).get("vwap")
        pos_ui = self.paper.status(self.last_px, (self.M or {}).get("delta", 0.5), now, oc, flow_pub=fl, vwap=vw_now)
        bundle = build_engine_pipeline_bundle(
            self, now, is_open_sess, active_R, pos_ui, ticket_gates, oc, self._trades_df_cached()
        )
        from .pipeline_reasons import enrich_pipeline_reasons
        enrich_pipeline_reasons(bundle.get("pipeline"), active_R, ticket_gates, getattr(self, "practice_check", None), pos_ui)
        from .angel_mode import get_angel_execution_status
        last_tick_iso = datetime.fromtimestamp(self.last_tick_ts, IST).strftime("%a %H:%M") if self.last_tick_ts > 0 else None
        return {"status": self.status, "model": s1_public(self.M), "signal": self.conf_R, "live": self.live_R,
                "position": pos_ui, "execution_mode": get_angel_execution_status(self),
                **bundle,
                "trail": self.paper.trail, "manual_cooldown_s": cooldown_left,
                "feed_gate": feed_g, "drift": self.drift.last_eval,
                "context": (active_R or {}).get("context") or self.context_filter.current(now_ts=now.timestamp()),
                "context_audit": context_ab_summary(),
                "portfolio": port_exp,
                "ticket_gates": ticket_gates,
                "config_id": s1_config_fingerprint(self.M),
                "sent_ms": round(time.time() * 1000.0, 2),
                "last_tick_label": last_tick_iso,
                "today": self._today_cached(day=now.date()), "skipped": self.paper.last_skip, "chain": oc_ui,
                "history_days": s1_days(), "bars_1m": self.bars_1m, "bars_1m_date": self.bars_1m_date,
                "tape": list(self.tape),
                "flow": fl_ui,
                "practice": {"on": S1_PRACTICE["on"], "research_only": True,
                             "paper_lots": _live_paper_lots(),
                             "check": self.practice_check, "mode": S1_PRACTICE["mode"],
                             "tested": S1_PRACTICE["tested"].get(S1_PRACTICE["mode"], ""),
                             "position": self.practice.status(self.last_px, (self.M or {}).get("delta", 0.5), now, oc, flow_pub=fl, vwap=vw_now),
                             "skipped": self.practice.last_skip},
                "day_lock": self.day_lock.public(now),
                "open": is_open_sess}
