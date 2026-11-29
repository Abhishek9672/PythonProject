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

from .advisor import M5_OPTION_RULES
from .config import CFG, IST, KILL_FILE, RISK_LOCK_FILE, SCALP_ENTRY_END, SCALP_ENTRY_START, today_ist
from .context_filter import (
    AsyncContextFilter,
    context_ab_summary,
    deterministic_context_analyst,
    evaluate_microstructure_gates,
    evaluate_ticket_gates,
    extract_engine_context_inputs,
    manage_scalp_tick,
    persist_closed_scalp,
    resolve_context_filter_mode,
    rotate_csv_if_oversized,
)
from .execdb import Alerter, ExecDB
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
    s1_quality_score,
    s1_quote_gate,
    s1_sim_entry_fill,
    s1_sim_option_pnl,
    s1_write_open_pos,
)
from .history5m import HIST1_DIR, hist5_merge
from .logs import log
from .optionchain import oc_last_recorded, oc_premium_at
from .portfolio_risk import (
    RISK_BUDGET,
    evaluate_strategy_kill_rules,
    portfolio_exposure,
    portfolio_risk_check,
    s1_log_blocked,
)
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
    check_room_to_target,
    check_scalp_event_gate,
    check_session_and_expiry_window,
    ensure_fii_dii_history,
    fetch_and_append_nse_fii_dii,
    s1_resample_ohlcv,
)
from .scalp_v4 import (
    build_live_related_factor_row,
    build_scalp_close_row,
    build_scalp_today_report,
    enrich_open_position_status,
    load_scalp_trades_synced,
    rescore_open_position,
    s1_manual_profit_check,
    s1_profit_side_select,
    s1_write_bar_log,
)
from .sizing import drawdown_multiplier, nifty_lot_size


# ---------------------------------------------------------------- paper scalps
def s1_account() -> dict:
    """Paper scalping account: the bot's capital (Rs 1 lakh) and its option limits from config.py."""
    return {"capital": float(CFG.risk.capital), "risk_pct": float(CFG.options.max_risk_pct),
            "premium_pct": float(CFG.options.max_premium_pct), "lot": int(nifty_lot_size())}


def s1_size(stop_pts: float, cost: float, premium: float | None, delta: float = 0.5,
            capital: float | None = None, drawdown_pct: float | None = None) -> dict:
    """How many lots a scalp may use: ATR stop risk <= min(risk_pct of capital, ₹2,000 hard position cap)
    AND premium paid <= premium_pct of capital, scaled down during portfolio drawdowns."""
    A = s1_account()
    cap = A["capital"] if capital is None else float(capital)
    dd_mult = drawdown_multiplier(drawdown_pct)
    lot = A["lot"]
    prem = float(premium) if premium and premium > 0 else float(M5_OPTION_RULES["premium"])
    risk_lot = (delta * abs(stop_pts) + cost) * lot
    max_risk_budget = min(cap * A["risk_pct"] / 100.0, float(PROD_SCALP_CONFIG["max_position_loss_rs"])) * dd_mult
    by_risk = int(max_risk_budget // risk_lot) if risk_lot > 0 else 0
    by_prem = int(cap * A["premium_pct"] / 100 * dd_mult // (prem * lot))
    lots = max(0, min(by_risk, by_prem))
    why = "" if lots else ("stop too wide for the risk limit" if by_risk < 1 else "premium too high for the account")
    return {"lots": lots, "premium": round(prem, 2), "used": round(prem * lot * lots, 0),
            "risk_rs": round(risk_lot * lots, 0), "risk_pct": round(risk_lot * lots / cap * 100, 2),
            "by_risk": by_risk, "by_premium": by_prem, "dd_mult": dd_mult, "skip": why}


class ScalpPaper:
    """Opens a paper scalp on a confirmed signal (or 2-step verified manual order) and closes it on
    target / stop / trailing-lock / time from live ticks, with realistic bid/ask/slippage/gamma/theta fills."""
    COLS = ["kind", "side", "entry_time", "entry", "target", "stop", "exit_by", "exit_time", "exit",
            "reason", "nifty_pts", "option_pts", "rs_lot", "regime", "ev", "lots", "premium", "used", "rs",
            "config_id", "quality_score", "fill_ratio", "slippage_pts", "spread_pts", "valid",
            "vwap_dist_atr", "entry_iv", "iv_chg", "peak_opt_pts", "peak_rs", "capture_pct"]

    def __init__(self, trail: bool = False, realistic: bool = False, persist_open: bool = False, live_adapter=None):
        self.pos: dict | None = None
        self.last_skip: dict | None = None
        self.trail = trail
        self.realistic = realistic
        self.persist_open = persist_open
        self.live_adapter = live_adapter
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

    def entry_guard(self, now: datetime, kind_filter: str | None = None) -> str | None:
        """Return a reason to block new entries after a material bad run."""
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
        pnl = float(pd.to_numeric(today["rs"], errors="coerce").fillna(0).sum())
        limit = -s1_account()["capital"] * S1_PAPER_RISK["daily_loss_pct"] / 100
        if pnl <= limit:
            return f"daily paper loss ₹{abs(pnl):,.0f} reached the ₹{abs(limit):,.0f} circuit breaker"
        losses = 0
        for pnl_one in pd.to_numeric(today["rs"], errors="coerce").fillna(0).iloc[::-1]:
            if pnl_one >= 0:
                break
            losses += 1
        if losses >= S1_PAPER_RISK["max_consecutive_losses"]:
            return f"{losses} consecutive paper losses - paused for the day"
        return None

    def open(self, R: dict, now: datetime, premium: float | None = None, kind: str | None = None,
             side: str | None = None, bypass_guard: bool = False, chain_pub: dict | None = None,
             config_id: str = "", quality_score: int | None = None, drawdown_pct: float | None = None,
             defer_side_effects: bool = False):
        if self.pos is not None:
            return None
        if kind is None:
            if R["signal"].startswith("BUY"):
                kind = "signal"
            elif R.get("shadow"):
                kind = "shadow"
            else:
                return None
        side = side or R["best"]
        if not bypass_guard:
            blocked = self.entry_guard(now, kind if kind == "practice" else None)
            if blocked:
                self.last_skip = {"time": now.strftime("%H:%M"), "side": side, "kind": kind, "why": blocked,
                                  "risk_1lot": 0}
                return None
        sg = 1 if side == "CALL" else -1
        st = R["setup"]
        delta = float(R.get("delta", 0.5))
        z = s1_size(st["stop_pts"], R["cost_pts"], premium, delta=delta, drawdown_pct=drawdown_pct)
        if not z["lots"]:
            self.last_skip = {"time": now.strftime("%H:%M"), "side": side, "kind": kind, "why": z["skip"],
                              "risk_1lot": round((delta * st["stop_pts"] + R["cost_pts"]) * s1_account()["lot"], 0)}
            return None

        lots = self.live_adapter.cap_lots(z["lots"]) if (self.live_adapter and kind in ("signal", "manual")) else z["lots"]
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
            lots = int(fill["filled_lots"])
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
        sess_close_cap = now.replace(hour=15, minute=25, second=0, microsecond=0)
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
                    "trailed": False, "rupee_trailed": False, "auto_partial_done": False, **fill_meta}
        log.info(
            "SCALP_ENTRY_DIAG side=%s kind=%s regime=%s d_vwap_atr=%+.2f entry_iv=%s iv_chg=%s vix_jump_30m=%s put_iv_jump_30m=%s trigger=%s",
            side, kind, R.get("regime"), vwap_dist_atr, self.pos["entry_iv"], self.pos["entry_iv_chg"],
            R.get("vix_jump_30m_pct"), oc_snap.get("put_iv_jump_30m"), trig_lbl,
        )
        if not defer_side_effects:
            self._flush_open_side_effects(self.pos)
        return self.pos

    def _flush_open_side_effects(self, pos: dict | None) -> None:
        """Run broker SL-L placement and disk snapshot outside `ScalpEngine.lock`."""
        if not pos:
            return
        if self.live_adapter and pos.get("kind") in ("signal", "manual"):
            self.live_adapter.on_open(pos)
        self._sync_open_disk(0.0)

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
        lot_sz = s1_account()["lot"]
        rs_now = round(opt * lot_sz * P["lots"], 0)
        if persist_disk:
            self._sync_open_disk(rs_now)
        peak_rs = max(float(P.get("peak_net_rs", rs_now)), rs_now)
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
            with self._io_lock:
                from . import config as _c

                for prow in rows_p:
                    persist_closed_scalp(prow, P, self.COLS, db_file=_c.DB_FILE)
        return rows_p

    def _flush_close_transition(self, row: dict, closed_pos: dict) -> dict:
        if self.live_adapter and closed_pos.get("sl_order_id"):
            self.live_adapter.on_close(closed_pos)
        with self._io_lock:
            from . import config as _c

            for prow in closed_pos.pop("_pending_partial_rows", []) or []:
                persist_closed_scalp(prow, closed_pos, self.COLS, db_file=_c.DB_FILE)
            persist_closed_scalp(row, closed_pos, self.COLS, db_file=_c.DB_FILE)
            if self.persist_open and self.pos is None:
                s1_write_open_pos(None, unrealised_rs=0.0)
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
        if open_sync is not None:
            with self._io_lock:
                s1_write_open_pos(open_sync[0], unrealised_rs=open_sync[1])
        return None

    @staticmethod
    def trades(strict: bool = False) -> pd.DataFrame:
        """Point 20: All paper scalps read strictly from canonical SQLite `scalp_trades`.
        When `strict=True`, raises on unreadable/corrupted `DB_FILE` instead of returning empty."""
        from . import config as _c

        return load_scalp_trades_synced(
            ScalpPaper.COLS, _c.DB_FILE, is_regular_session_timestamp,
            oc_premium_at, s1_size, s1_account()["lot"], strict=strict,
        )

    @staticmethod
    def seed_trades(rows: list[dict] | pd.DataFrame) -> None:
        """Replace SQLite `scalp_trades` rows atomically (used by tests & one-time migrations)."""
        from . import config as _c

        df = rows.copy() if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
        if not len(df):
            if _c.DB_FILE.exists():
                with ExecDB(_c.DB_FILE) as db:
                    db.replace_scalp_trades([], ScalpPaper.COLS)
            return
        if "valid" not in df.columns and "entry_time" in df.columns:
            df["valid"] = df["entry_time"].map(is_regular_session_timestamp).astype(int)
        norm = df.reindex(columns=ScalpPaper.COLS)
        recs = norm.where(pd.notna(norm), None).to_dict("records")
        _c.DB_FILE.parent.mkdir(parents=True, exist_ok=True)
        with ExecDB(_c.DB_FILE) as db:
            db.replace_scalp_trades(recs, ScalpPaper.COLS)

    @staticmethod
    def archived_trades() -> pd.DataFrame:
        """Fetch archived off-hours invalid manual trades from SQLite `scalp_trades_archive`."""
        from . import config as _c

        arch_cols = [*ScalpPaper.COLS, "archived_at"]
        if not _c.DB_FILE.exists():
            return pd.DataFrame(columns=arch_cols)
        with ExecDB(_c.DB_FILE) as db:
            rows = db.fetch_archived_scalp_trades(ScalpPaper.COLS)
        return pd.DataFrame(rows, columns=arch_cols) if rows else pd.DataFrame(columns=arch_cols)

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
        return build_scalp_today_report(ScalpPaper.trades(), A, day)


def s1_log(R: dict, model_id: str):
    s1_write_bar_log(R, model_id, S1_LOG_FILE, rotate_csv_if_oversized)


# ---------------------------------------------------------------- live engine
class ScalpEngine:
    """Keeps 1-minute candles (saved history + Yahoo today + live ticks), the trained model,
    low-latency tick readings, live tape, 1m chart series, and paper/manual/practice scalps."""

    def __init__(self, feed, publish=None, chain=None, enforce_prod: bool = True, clock_fn=None, alert_fn=None):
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
        self.paper = ScalpPaper(trail=True, realistic=True, persist_open=True)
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
        self.practice_check: dict | None = None
        self.practice_last: datetime | None = None
        self.view30 = lambda: None
        self.struct_fn = lambda: None
        self.tape: deque = deque(maxlen=24)
        self.bars_1m: list[dict] = []
        self.bars_1m_date: str | None = None
        self.prev_day_hl: tuple[float | None, float | None] = (None, None)
        self._base_frames: dict = {"minute": None, "frames": None}
        self._today_cache: tuple = (0.0, None)
        self.lock = threading.Lock()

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
        if hit is None or time.time() - hit[0] > 55:
            try:
                y = s1_clean(self.feed.intraday(sym, "1m", "1d"), min_bars=1)
                y = y[y.index.date == today_ist()] if y is not None else None
                hit = (time.time(), y)
            except Exception:
                hit = (time.time(), hit[1] if hit else None)
            self.today[k] = hit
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

    def _apply_live_gates(self, R: dict, now: datetime, log_blocks: bool = False) -> dict:
        """Apply stale-feed, executable-quote, drift-shadow, quality-score, and cross-book portfolio risk gates."""
        oc_pub = self.chain.public() if self.chain is not None else None
        fl_pub = self.flow.public() if self.flow is not None else None
        need_chain = bool(self.chain is not None or self.enforce_prod)
        cfg_id = s1_config_fingerprint(self.M)
        R["config_id"] = cfg_id

        feed_g = s1_feed_gate(now, self.last_tick_ts or None, self.last_tick_src, oc_pub, fl_pub,
                              enforce_chain=need_chain)
        drift_g = self.drift.evaluate(self.M, ScalpPaper.trades())

        # ---- STEP 1: PROFIT-SIDE-FIRST. Price BOTH legs live, net each side's model edge against its OWN
        # executable cost, and only then pick CALL or PUT. Every later gate is evaluated for that side only.
        M_ = self.M or {}
        quotes = {s_: s1_quote_gate(oc_pub, s_, float(M_.get("cost_pts", R["cost_pts"])), now,
                                    float(R.get("latency_ms", 15.0)), float(R.get("atr_pts", 10.0)))
                  for s_ in ("CALL", "PUT")} if need_chain else {}
        live_cost_by_side = {s_: (q_ or {}).get("live_cost_pts") for s_, q_ in quotes.items()}
        force_thr_test = float(M_.get("thr", 0.0)) <= -50.0
        thr_overridden = ("_init_thr" in M_) and float(M_.get("thr", 0.0)) != float(M_.get("_init_thr", 0.0))
        for side_d in R.get("sides", {}).values():
            side_d["blocked_wrong_way"] = bool(side_d.get("blocked_wrong_way")) and not force_thr_test
        live_greeks = (oc_pub or {}).get("greeks") if oc_pub and not oc_pub.get("cached") else None
        profit = s1_profit_side_select(
            R, M_, live_cost_by_side,
            side_margin=0.0 if thr_overridden else float(M_.get("side_margin", S1_RULES["side_margin"])),
            exclude=[s_ for s_, q_ in quotes.items() if q_ is not None and not q_.get("ok")],
            require_positive=not force_thr_test,
            greeks_by_side=live_greeks,
            is_expiry=1.0 if (oc_pub or {}).get("expiry_today") else 0.0,
            iv_chg=float((oc_pub or {}).get("iv_chg") or 0.0),
        )
        R["profit_side"] = profit
        gate_why = None if (M_.get("gate") or {}).get("ok", True) else (M_.get("gate") or {}).get("why")
        # Model-cost EV/margin reasons from `s1_reading` are superseded by the live, per-side decision above
        R["why"] = [w for w in R["why"] if not (str(w).startswith("expected ") or str(w).startswith("side margin "))]
        R["signal"] = ("BUY " + R["best"]) if (profit["ok"] and not R["why"]) else "WAIT"
        R["shadow"] = bool(profit["ok"] and gate_why and R["why"] == [gate_why])

        quote_g = quotes.get(R["best"]) if need_chain else None
        R["live_cost_pts"] = live_cost_by_side.get(R["best"]) or R["cost_pts"]
        ev_live = float(R["ev_live"])
        R["ev_rs_lot"] = round(ev_live * nifty_lot_size(), 0)

        try:
            v30 = self.view30()
        except Exception as e:
            log.debug("ScalpEngine view30 callback failed: %s", e)
            v30 = None
        qual_g = s1_quality_score(R, quote_g, feed_g, v30, fl_pub)
        kill_g = evaluate_strategy_kill_rules(self.M, ScalpPaper.trades())
        prem_est = (quote_g or {}).get("ask") or (oc_pub or {}).get("ce" if R["best"] == "CALL" else "pe")
        sz_est = s1_size(R["setup"]["stop_pts"], R["live_cost_pts"], prem_est, delta=R["delta"])
        port_g = portfolio_risk_check(R["best"], sz_est["risk_rs"], sz_est["used"], self, day=now.date())

        R["quality"] = qual_g
        R["quote"] = quote_g
        R["feed_gate"] = feed_g
        R["drift"] = drift_g
        R["kill_rules"] = kill_g

        # Item #38: LLM removed from per-minute hot path! Evaluate deterministic context (<0.1ms, zero network/CLI)
        ctx_in = extract_engine_context_inputs(self, R, now, oc_pub, fl_pub)
        cur_ctx = self.context_filter.current(now_ts=now.timestamp())
        if cur_ctx.get("source") in ("uninitialized", None) or cur_ctx.get("expired"):
            det_v, det_ov = deterministic_context_analyst(ctx_in, max_spread_pts=self.context_filter.max_spread_pts)
            ctx_verdict = det_v.model_dump() | {
                "source": "deterministic_engine",
                "expired": False,
                "hard_rule_overrides": det_ov,
            }
        else:
            ctx_verdict = cur_ctx
        micro_g = evaluate_microstructure_gates(R["best"], ctx_in, iv_change_pts=(oc_pub or {}).get("iv_chg"))
        event_g = check_scalp_event_gate(now, chain_pub=oc_pub)
        room_g = check_room_to_target(
            R["best"], float(R["price"]), float(R["setup"]["stop_pts"]),
            reading=R, bars_1m=self.bars_1m, chain_pub=oc_pub, prev_day_hl=self.prev_day_hl,
            target_pts=float(R["setup"].get("target_pts") or 0.0),
        )
        use_tf_m = int(R.get("tf_min") or M_.get("tf_min") or 1)
        time_g = check_session_and_expiry_window(
            now, int(R["setup"]["hold"]), chain_pub=oc_pub, tf_min=use_tf_m,
        )
        R["context"] = ctx_verdict
        R["micro_gate"] = micro_g
        R["event_gate"] = event_g
        R["room_gate"] = room_g
        R["time_gate"] = time_g

        self.last_gates = {"feed": feed_g, "quote": quote_g, "drift": drift_g, "quality": qual_g,
                           "portfolio": port_g, "kill_rules": kill_g, "micro": micro_g, "context": ctx_verdict,
                           "event": event_g, "room": room_g, "time": time_g}

        raw_intent = R["signal"].startswith("BUY")
        block_reasons = []
        if not profit["ok"]:
            block_reasons.append(("no_profit_side", "PROFIT SIDE: " + "; ".join(profit["reasons"])))
        if kill_g["killed"]:
            msg = "STRATEGY KILLED: " + "; ".join(kill_g["reasons"])
            block_reasons.append(("strategy_killed", msg))
            if R["signal"].startswith("BUY"):
                R["signal"] = "WAIT"
                R["shadow"] = True
        if drift_g["shadow_active"]:
            msg = "DRIFT SHADOW: " + "; ".join(drift_g["reasons"])
            block_reasons.append(("drift_shadow", msg))
            if R["signal"].startswith("BUY"):
                R["signal"] = "WAIT"
                R["shadow"] = True
                R["drift_shadow"] = True
        if not feed_g["ok"]:
            msg = "FEED STALE: " + "; ".join(feed_g["reasons"])
            block_reasons.append(("stale_feed", msg))
            R["signal"] = "WAIT"
        if quote_g is not None and not quote_g["ok"]:
            msg = "QUOTE REJECTED: " + quote_g["reason"]
            block_reasons.append(("quote_invalid", msg))
            R["signal"] = "WAIT"
        if need_chain and not qual_g["ok"]:
            msg = f"quality score {qual_g['score']} < {qual_g['min_score']} min"
            block_reasons.append(("low_quality", msg))
            R["signal"] = "WAIT"
        if not port_g["ok"]:
            msg = "PORTFOLIO LIMIT: " + "; ".join(port_g["reasons"])
            block_reasons.append(("portfolio_risk", msg))
            R["signal"] = "WAIT"
        if need_chain and not micro_g["ok"]:
            msg = "MICROSTRUCTURE GATE: " + "; ".join(micro_g["reasons"])
            block_reasons.append(("microstructure", msg))
            R["signal"] = "WAIT"
        if not event_g["ok"] and not force_thr_test:
            msg = "EVENT GATE: " + "; ".join(event_g["reasons"])
            block_reasons.append(("event_gate", msg))
            R["signal"] = "WAIT"
        if need_chain and not room_g["ok"] and not force_thr_test:
            msg = "ROOM TO TARGET: " + str(room_g["detail"])
            block_reasons.append(("room_to_target", msg))
            R["signal"] = "WAIT"
        if not time_g["ok"] and not force_thr_test:
            msg = "SESSION/EXPIRY WINDOW: " + "; ".join(time_g["reasons"])
            block_reasons.append(("time_window", msg))
            R["signal"] = "WAIT"
        ab_check = context_ab_summary()
        enforce_ctx, ctx_mode = resolve_context_filter_mode(ab_check)
        ctx_verdict["mode"] = ctx_mode
        if enforce_ctx:
            want_dec = "BUY_CE" if R["best"] == "CALL" else "BUY_PE"
            if ctx_verdict.get("decision") != want_dec:
                msg = f"CONTEXT FILTER ({ctx_verdict.get('source')}): {ctx_verdict.get('decision')} (conf {ctx_verdict.get('confidence')}%)"
                block_reasons.append(("context_filter", msg))
                R["signal"] = "WAIT"

        for _, txt in block_reasons:
            if txt not in R["why"]:
                R["why"].append(txt)

        # Single authoritative "will this side end in profit" verdict, reused by the manual ticket:
        # everything that blocks the auto signal EXCEPT the statistical go-live (holdout) gate.
        pg_reasons = [w for w in R["why"] if w != gate_why]
        R["profit_gate"] = {"side": R["best"], "ok": bool(profit["ok"] and not pg_reasons),
                            "reasons": pg_reasons, "ev_live": ev_live,
                            "ev_live_by_side": profit.get("ev_live_by_side", {})}

        if log_blocks and raw_intent and block_reasons and self._last_block_bar != R["bar"]:
            self._last_block_bar = R["bar"]
            s1_log_blocked({
                "time": now.strftime("%Y-%m-%d %H:%M:%S"), "bar": R["bar"], "source": "auto_signal",
                "side": R["best"], "spot": R["price"], "model_ev": R["ev_best"], "live_ev": ev_live,
                "model_cost": R["cost_pts"], "live_cost": R["live_cost_pts"],
                "spread_pts": (quote_g or {}).get("spread_pts"), "quality_score": qual_g["score"],
                "primary_reason": block_reasons[0][0],
                "all_reasons": " | ".join(x[1] for x in block_reasons), "config_id": cfg_id,
            })
        return R

    def _manual_precheck(self, side: str, now: datetime, acquire_lock: bool = True) -> tuple[bool, str, dict]:
        """Enforce every safety gate on manual paper ticket: fresh data, valid ATM quote & max spread,
        cooldown spacing, account sizing, entry circuit-breaker, and cross-book portfolio limits."""
        if side not in ("CALL", "PUT"):
            return False, "side must be CALL or PUT", {}
        if self.paper.pos is not None:
            return False, "a scalp position is already open - flatten it first", {"reason_code": "open_position"}
        R = self.live_R or self.conf_R
        px = self.last_px or (R and R.get("price"))
        if not px:
            return False, "waiting for live Nifty price", {"reason_code": "no_price"}

        need_chain = bool(self.chain is not None or self.enforce_prod)
        oc_pub = self.chain.public() if self.chain is not None else None
        fl_pub = self.flow.public() if self.flow is not None else None
        now_ep = now.timestamp()

        if not is_nse_trading_session(now, SCALP_ENTRY_START, SCALP_ENTRY_END):
            return False, "market closed, holiday, or outside 09:20-15:10 IST unified trading window", {"reason_code": "session_closed"}

        ev_g = check_scalp_event_gate(now, chain_pub=oc_pub)
        if not ev_g["ok"]:
            return False, "blocked by event/expiry gate: " + "; ".join(ev_g["reasons"]), {"reason_code": "event_gate"}

        feed_g = s1_feed_gate(now, self.last_tick_ts or None, self.last_tick_src, oc_pub, fl_pub,
                              enforce_chain=need_chain)
        if not feed_g["ok"]:
            return False, "blocked by stale feed: " + "; ".join(feed_g["reasons"]), {"reason_code": "stale_feed"}
        if self.last_tick_ts and (now_ep - self.last_tick_ts) > PROD_SCALP_CONFIG["max_spot_age_s"] and need_chain:
            return False, f"spot price is stale ({now_ep - self.last_tick_ts:.1f}s old)", {"reason_code": "stale_feed"}

        cooldown_left = PROD_SCALP_CONFIG["manual_cooldown_s"] - (now_ep - self.last_manual_ts)
        if self.last_manual_ts > 0 and cooldown_left > 0:
            return False, f"manual cooldown active - wait {int(math.ceil(cooldown_left))}s", {"reason_code": "cooldown"}

        guard_err = self.paper.entry_guard(now)
        if guard_err:
            return False, guard_err, {"reason_code": "circuit_breaker"}
        if PROD_SCALP_CONFIG.get("manual_requires_profit_side", True):
            ps_err = s1_manual_profit_check(R, side)
            if ps_err:
                return False, ps_err[1], {"reason_code": ps_err[0]}

        delta = self._live_delta(side)
        model_cost = (self.M or {}).get("cost_pts") or s1_cost_pts()
        quote_g = s1_quote_gate(oc_pub, side, float(model_cost), now) if need_chain else None
        if quote_g is not None and not quote_g["ok"]:
            return False, "option quote rejected: " + quote_g["reason"], {"reason_code": "quote_invalid"}

        base_R = dict(R) if R else {
            "signal": f"BUY {side}", "best": side, "price": float(px),
            "cost_pts": model_cost, "regime": "MANUAL", "ev_best": 0.0,
            "delta": delta, "setup": {"hold": 15, "target_pts": 35.0, "stop_pts": 18.0},
        }
        base_R["price"] = float(px)
        base_R["delta"] = delta
        if quote_g and quote_g.get("live_cost_pts"):
            base_R["cost_pts"] = quote_g["live_cost_pts"]

        prem = (quote_g or {}).get("ask") or (
            (oc_pub or {}).get("ce" if side == "CALL" else "pe") if oc_pub and not oc_pub.get("cached") else None)
        sz = s1_size(base_R["setup"]["stop_pts"], base_R["cost_pts"], prem, delta=delta)
        if not sz["lots"]:
            return False, sz["skip"] or "position size 0 lots under risk cap", {"reason_code": "sizing"}

        port_g = portfolio_risk_check(side, sz["risk_rs"], sz["used"], self, day=now.date(),
                                      acquire_lock=acquire_lock)
        if not port_g["ok"]:
            return False, "; ".join(port_g["reasons"]), {"reason_code": "portfolio_risk"}

        return True, "", {"base_R": base_R, "prem": prem, "sz": sz, "quote": quote_g, "oc_pub": oc_pub}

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
        with self.lock:
            oc_step = self.chain.public() if self.chain is not None else None
            fl_step = self.flow.public() if self.flow is not None else None
            vw_step = (self.live_R or self.conf_R or {}).get("vwap")
            if self.paper.pos and self.last_px:
                close_paper, sync_paper = self.paper.step_tick_in_memory(
                    self.last_px, now, (M or {}).get("delta", 0.5),
                    chain_pub=oc_step, flow_pub=fl_step, vwap=vw_step,
                )
                if close_paper is None and self.paper.live_adapter is not None:
                    live_pos_step = self.paper.pos
            if self.practice.pos and self.last_px:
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
            if sync_paper is not None:
                with self.paper._io_lock:
                    if self.paper.pos is not None:
                        s1_write_open_pos(sync_paper[0], unrealised_rs=sync_paper[1])
        if close_prac is not None:
            self.practice._flush_close_transition(*close_prac)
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
                            if self.paper.pos is not None:
                                st_p = self.paper.status(px_bar, (M or {}).get("delta", 0.5), now, oc_live, persist_disk=False)
                                why_rs = rescore_open_position(self.paper.pos, R, now, px_bar, net_rs=float((st_p or {}).get("rs") or 0.0))
                                if why_rs:
                                    rescore_paper_tr = self.paper._pop_close_transition(
                                        px_bar, now, why_rs, self._live_delta(self.paper.pos["side"]), chain_pub=oc_live
                                    )
                                    self.invalidate_today()
                            if self.practice.pos is not None:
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
                        prem = (R.get("quote") or {}).get("ask") or (
                            (oc_pub or {}).get("ce" if R["best"] == "CALL" else "pe")
                            if oc_pub and not oc_pub.get("cached") else None)
                        # Acquire cross_process_risk_lock OUTSIDE self.lock so tick exits are never blocked
                        try:
                            with cross_process_risk_lock():
                                if R["signal"].startswith("BUY"):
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
                        with self.lock:
                            if S1_PRACTICE["on"]:
                                self.try_practice(R, now, self.chain.last if self.chain is not None else None)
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
                self._update_chart_bars(d_live, now)
                # Point 6: On 1m legacy bars ONLY, allow 1m rescore; on 15m/5m bars, between candle closes ONLY trail, stop & 2-of-3 reversal run!
                if tf_m <= 1:
                    rescore_paper_1m = None
                    px_now = float(self.last_px or R_l["price"])
                    with self.lock:
                        if self.paper.pos is not None:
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
            log.info("Scalp reading failed: %s", e)
            self.status = f"reading failed: {str(e)[:100]}"
        return self.state(now)

    def try_practice(self, R: dict, now: datetime, oc: dict | None = None):
        """Practice scalp after the profit check (one at a time, at most every gap_min minutes)."""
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
        chk = s1_practice_check(R, v30, fl, self.practice_last, now)
        self.practice_check = chk
        if chk["ok"] and self.practice.pos is None:
            fresh = oc and time.time() - oc.get("t", 0) < 300
            prem = (oc or {}).get("ce" if chk["side"] == "CALL" else "pe") if fresh else None
            oc_pub = self.chain.public() if self.chain is not None else None
            if self.practice.open(R, now, prem, kind="practice", side=chk["side"], chain_pub=oc_pub):
                self.practice_last = now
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
        active_R = self.conf_R or self.live_R
        vw_now = (self.live_R or self.conf_R or {}).get("vwap")
        pos_ui = self.paper.status(self.last_px, (self.M or {}).get("delta", 0.5), now, oc, flow_pub=fl, vwap=vw_now)
        is_open_sess = is_nse_trading_session(now)
        bundle = build_engine_pipeline_bundle(
            self, now, is_open_sess, active_R, pos_ui, ticket_gates, oc, ScalpPaper.trades()
        )
        last_tick_iso = datetime.fromtimestamp(self.last_tick_ts, IST).strftime("%a %H:%M") if self.last_tick_ts > 0 else None
        return {"status": self.status, "model": s1_public(self.M), "signal": self.conf_R, "live": self.live_R,
                "position": pos_ui,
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
                             "check": self.practice_check, "mode": S1_PRACTICE["mode"],
                             "tested": S1_PRACTICE["tested"].get(S1_PRACTICE["mode"], ""),
                             "position": self.practice.status(self.last_px, (self.M or {}).get("delta", 0.5), now, oc, flow_pub=fl, vwap=vw_now),
                             "skipped": self.practice.last_skip},
                "open": is_open_sess}
