"""1-minute scalper execution book (`ScalpPaper`), live tick engine (`ScalpEngine`),
server-authoritative order ticket gates, and CLI status formatter."""
from __future__ import annotations

import json
import math
import threading
import time
import uuid
from collections import deque
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from .advisor import M5_OPTION_RULES
from .config import (
    CFG,
    DB_FILE,
    IST,
    KILL_FILE,
    RISK_LOCK_FILE,
    SCALP_ENTRY_END,
    SCALP_ENTRY_START,
    today_ist,
)
from .context_filter import (
    AsyncContextFilter,
    context_ab_summary,
    evaluate_microstructure_gates,
    evaluate_ticket_gates,
    extract_engine_context_inputs,
    manage_scalp_tick,
    persist_closed_scalp,
    resolve_context_filter_mode,
    rotate_csv_if_oversized,
)
from .execdb import ExecDB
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
    S1_ARCHIVE_FILE,
    S1_LOG_FILE,
    S1_PAPER_RISK,
    S1_PRACTICE,
    S1_RULES,
    S1_SYMS,
    S1_TRADES_FILE,
    TickBars,
    _atomic_write_csv,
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
from .scalp_v4 import (
    apply_open_position_action,
    archive_invalid_manual_rows,
    build_daily_and_recent_summary,
    build_live_related_factor_row,
    enrich_open_position_status,
    rescore_open_position,
    s1_write_bar_log,
    scalp_trade_breakdown,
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
            "config_id", "quality_score", "fill_ratio", "slippage_pts", "spread_pts", "valid"]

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
        ext_hold_m = int(st["hold"]) + max(5, int(st["hold"]) // 2)
        self.pos = {"kind": kind, "side": side, "sg": sg, "entry_time": entry_ts,
                    "entry": R["price"], "target": round(R["price"] + sg * st["target_pts"], 2),
                    "stop": init_stop, "init_stop": init_stop, "target_pts": st["target_pts"], "stop_pts": st["stop_pts"],
                    "atr_pts": float(R.get("atr_pts") or 0.0),
                    "entry_vwap": entry_vwap, "entry_on_vwap_side": on_vwap_side,
                    "exit_by": (now + timedelta(minutes=st["hold"])).strftime("%Y-%m-%d %H:%M:%S"),
                    "hard_exit_by": (now + timedelta(minutes=ext_hold_m)).strftime("%Y-%m-%d %H:%M:%S"),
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
                    "mfe_pts": 0.0, "mae_pts": 0.0, "peak_net_rs": -round(R["cost_pts"] * s1_account()["lot"] * lots, 0),
                    "trailed": False, "rupee_trailed": False, **fill_meta}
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
        row = {"kind": P["kind"], "side": P["side"], "entry_time": P["entry_time"], "entry": P["entry"],
               "target": P["target"], "stop": P["stop"], "exit_by": P["exit_by"],
               "exit_time": now.strftime("%Y-%m-%d %H:%M:%S"), "exit": round(price, 2), "reason": reason,
               "nifty_pts": round(pts, 2), "option_pts": round(opt, 2),
               "rs_lot": round(opt * lot, 0), "regime": P["regime"], "ev": P["ev"],
               "lots": P["lots"], "premium": P["premium"], "used": P["used"], "rs": round(opt * lot * P["lots"], 0),
               "config_id": P.get("config_id", ""), "quality_score": P.get("quality_score"),
               "fill_ratio": P.get("fill_ratio", 1.0), "slippage_pts": round(slip, 2),
               "spread_pts": P.get("spread_pts"), "valid": valid_flag}
        self.pos = None
        self._last_disk_sig = None
        self._last_disk_sync_t = 0.0
        return row, P

    def _flush_close_transition(self, row: dict, closed_pos: dict) -> dict:
        if self.live_adapter and closed_pos.get("sl_order_id"):
            self.live_adapter.on_close(closed_pos)
        with self._io_lock:
            persist_closed_scalp(row, closed_pos, self.COLS, trades_file=S1_TRADES_FILE)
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
        if self.live_adapter and self.pos is not None:
            self.live_adapter.sync_live_protection(self.pos)
        if open_sync is not None:
            with self._io_lock:
                s1_write_open_pos(open_sync[0], unrealised_rs=open_sync[1])
        return None

    @staticmethod
    def trades(strict: bool = False) -> pd.DataFrame:
        """All paper scalps, with lots, rupees, and write-time `valid` filled in for legacy rows.
        When `strict=True`, raises on unreadable/corrupted `S1_TRADES_FILE` instead of returning empty."""
        if not S1_TRADES_FILE.exists():
            return pd.DataFrame(columns=ScalpPaper.COLS)
        try:
            t = pd.read_csv(S1_TRADES_FILE)
        except Exception:
            if strict:
                raise
            return pd.DataFrame(columns=ScalpPaper.COLS)
        if strict:
            for req_c in ("kind", "entry_time", "option_pts"):
                if req_c not in t.columns:
                    raise ValueError(f"S1_TRADES_FILE missing required column {req_c!r}")
            if len(t) and pd.to_numeric(t["option_pts"], errors="coerce").isna().all():
                raise ValueError("S1_TRADES_FILE has non-numeric option_pts")
        had_valid = "valid" in t.columns
        t = t.reindex(columns=ScalpPaper.COLS)
        if not had_valid or t["valid"].isna().any():
            na_v = t["valid"].isna()
            t.loc[na_v, "valid"] = t.loc[na_v, "entry_time"].map(is_regular_session_timestamp).astype(int)
        old = t["lots"].isna()
        if old.any():
            lot = s1_account()["lot"]
            for i in t.index[old]:
                r = t.loc[i]
                cost = 0.5 * float(r["nifty_pts"]) - float(r["option_pts"])
                et = str(r["entry_time"])
                prem = oc_premium_at(et[:10], et[11:16], str(r["side"]))
                z = s1_size(abs(float(r["entry"]) - float(r["stop"])), cost, prem, drawdown_pct=0.0)
                n = max(1, z["lots"])
                t.loc[i, ["lots", "premium", "used", "rs"]] = [n, z["premium"], z["premium"] * lot * n,
                                                              round(float(r["option_pts"]) * lot * n, 0)]
        return t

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
        out = {"account": A}
        t = ScalpPaper.trades()
        if not len(t):
            return out
        t = t.sort_values("entry_time")
        v_col = pd.to_numeric(t["valid"], errors="coerce").fillna(1).astype(int) == 1
        exec_valid = t[t["kind"].isin(["signal", "manual"]) & v_col]
        shared_exec_before = float(pd.to_numeric(
            exec_valid.loc[exec_valid["entry_time"].astype(str).str[:10] < str(day), "rs"], errors="coerce"
        ).fillna(0.0).sum()) if len(exec_valid) else 0.0
        shared_exec_today_rs = float(pd.to_numeric(
            exec_valid.loc[exec_valid["entry_time"].astype(str).str[:10] == str(day), "rs"], errors="coerce"
        ).fillna(0.0).sum()) if len(exec_valid) else 0.0

        for kind in ("signal", "manual", "practice", "shadow"):
            allk = t[t["kind"] == kind]
            if kind in ("signal", "manual") and len(allk):
                allk = allk[pd.to_numeric(allk["valid"], errors="coerce").fillna(1).astype(int) == 1]
            k = allk[allk["entry_time"].astype(str).str[:10] == str(day)]
            if not len(allk):
                continue
            if kind in ("signal", "manual"):
                # Unified shared capital pool across execution books (never separate ₹1L balances per book)
                other_today_before = shared_exec_today_rs - float(k["rs"].sum())
                start = A["capital"] + shared_exec_before + other_today_before
            else:
                before = float(allk.loc[allk["entry_time"].astype(str).str[:10] < str(day), "rs"].sum())
                start = A["capital"] + before
            bal = start + k["rs"].cumsum()
            peak = np.maximum.accumulate(np.r_[start, bal.to_numpy()])
            dd = float((np.r_[start, bal.to_numpy()] - peak).min()) if len(k) else 0.0
            gains = float(k.loc[k["rs"] > 0, "rs"].sum()) if len(k) else 0.0
            losses = float(abs(k.loc[k["rs"] <= 0, "rs"].sum())) if len(k) else 0.0
            pf = round(gains / losses, 2) if losses > 0 else (99.0 if gains > 0 else 0.0)
            rows = k.assign(balance=bal.round(0), entry_time=k["entry_time"].astype(str).str[11:16],
                            exit_time=k["exit_time"].astype(str).str[11:16])
            out[kind] = {"trades": int(len(k)), "wins": int((k["rs"] > 0).sum()),
                         "win_pct": round(float((k["rs"] > 0).mean() * 100), 1) if len(k) else 0.0,
                         "profit_factor": pf,
                         "option_pts": round(float(k["option_pts"].sum()), 1),
                         "rs": round(float(k["rs"].sum()), 0),
                         "rs_lot": round(float(k["rs_lot"].sum()), 0),
                         "start": round(start, 0), "balance": round(start + float(k["rs"].sum()), 0),
                         "portfolio_equity": round(float(A["portfolio_equity"]), 0),
                         "pct": round(float(k["rs"].sum()) / A["capital"] * 100, 2) if A["capital"] else 0.0,
                         "best": round(float(k["rs"].max()), 0) if len(k) else 0.0,
                         "worst": round(float(k["rs"].min()), 0) if len(k) else 0.0,
                         "max_dd": round(dd, 0),
                         "curve": [round(float(x), 0) for x in np.r_[start, bal.to_numpy()][-30:]],
                         "all_time": {"trades": int(len(allk)), "rs": round(float(allk["rs"].sum()), 0),
                                      "since": str(allk["entry_time"].astype(str).str[:10].min()),
                                      "balance": round(A["portfolio_equity"] if kind in ("signal", "manual")
                                                       else A["capital"] + float(allk["rs"].sum()), 0)},
                         "last": rows.iloc[::-1][["side", "entry_time", "exit_time", "reason", "lots", "option_pts",
                                                  "rs", "balance"]].head(15).to_dict("records")}
        out["breakdown"] = scalp_trade_breakdown(exec_valid)
        out.update(build_daily_and_recent_summary(t, day))
        return out


def s1_log(R: dict, model_id: str):
    s1_write_bar_log(R, model_id, S1_LOG_FILE, rotate_csv_if_oversized)


# ---------------------------------------------------------------- live engine
class ScalpEngine:
    """Keeps 1-minute candles (saved history + Yahoo today + live ticks), the trained model,
    low-latency tick readings, live tape, 1m chart series, and paper/manual/practice scalps."""

    def __init__(self, feed, publish=None, chain=None, enforce_prod: bool = True, clock_fn=None):
        self.feed, self.publish, self.chain = feed, publish or (lambda d: None), chain
        self.enforce_prod = enforce_prod
        self.clock_fn = clock_fn or (lambda: datetime.now(IST))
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
        self._base_frames: dict = {"minute": None, "frames": None}
        self._today_cache: tuple = (0.0, None)
        self.lock = threading.Lock()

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
                    self.paper._flush_close_transition(*close_tr)
                    self.invalidate_today()
                else:
                    if live_pos_ref is not None and self.paper.live_adapter is not None:
                        self.paper.live_adapter.sync_live_protection(live_pos_ref)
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
            self.status = "training the 1-minute model..."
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
        if d is None or not len(d):
            return
        use_day = now.date()
        day_df = d[d.index.date == use_day]
        if not len(day_df):
            use_day = d.index[-1].date()
            day_df = d[d.index.date == use_day]
        if not len(day_df):
            return
        prev_df = d[d.index.date < use_day]
        prev_close = round(float(prev_df["Close"].iloc[-1]), 2) if len(prev_df) else None
        day_open = round(float(day_df["Open"].iloc[0]), 2)
        c = day_df["Close"].to_numpy(float)
        h = day_df["High"].to_numpy(float)
        lo = day_df["Low"].to_numpy(float)
        tp = (h + lo + c) / 3.0
        vwap = np.cumsum(tp) / (np.arange(len(tp)) + 1.0)
        e20 = pd.Series(c).ewm(span=20, adjust=False).mean().to_numpy()
        e50 = pd.Series(c).ewm(span=50, adjust=False).mean().to_numpy()
        n_keep = min(len(day_df), 180)
        td = day_df.iloc[-n_keep:]
        self.bars_1m_date = str(use_day)
        self.bars_1m = [
            {"t": idx.strftime("%H:%M"), "o": round(float(r.Open), 2), "h": round(float(r.High), 2),
             "l": round(float(r.Low), 2), "c": round(float(r.Close), 2),
             "vwap": round(float(v), 2), "e20": round(float(e), 2),
             "regime": "UP" if (float(r.Close) > v and e >= e5) else ("DOWN" if (float(r.Close) < v and e <= e5) else "RANGE"),
             "day_open": day_open, "prev_close": prev_close}
            for (idx, r), v, e, e5 in zip(td.iterrows(), vwap[-n_keep:], e20[-n_keep:], e50[-n_keep:])
        ]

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
                last_dt = d.index[-1].to_pydatetime()
                R = s1_reading(self.M, d.tail(900), fr.get("bank"), fr.get("vix"), last_dt, c, True, src)
                R["session_date"] = str(d.index[-1].date())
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
        quote_g = s1_quote_gate(oc_pub, R["best"], float((self.M or {}).get("cost_pts", R["cost_pts"])),
                                now, float(R.get("latency_ms", 15.0)), float(R.get("atr_pts", 10.0))) if need_chain else None
        drift_g = self.drift.evaluate(self.M, ScalpPaper.trades())

        if quote_g and quote_g.get("live_cost_pts") is not None:
            live_cost = float(quote_g["live_cost_pts"])
            exp_n = float(R["sides"][R["best"]]["exp_nifty_pts"])
            ev_live = round(float(R["delta"]) * exp_n - live_cost, 2)
            R["live_cost_pts"] = live_cost
        else:
            ev_live = float(R["ev_best"])
            R["live_cost_pts"] = R["cost_pts"]
        R["ev_live"] = ev_live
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

        # Async 60s Context Filter (Anthropic Claude + deterministic fallback) & microstructure gates
        ctx_in = extract_engine_context_inputs(self, R, now, oc_pub, fl_pub)
        self.context_filter.maybe_refresh_async(lambda: ctx_in, now_ts=now.timestamp())
        ctx_verdict = self.context_filter.current(now_ts=now.timestamp())
        micro_g = evaluate_microstructure_gates(R["best"], ctx_in, iv_change_pts=(oc_pub or {}).get("iv_chg"))
        R["context"] = ctx_verdict
        R["micro_gate"] = micro_g

        self.last_gates = {"feed": feed_g, "quote": quote_g, "drift": drift_g, "quality": qual_g,
                           "portfolio": port_g, "kill_rules": kill_g, "micro": micro_g, "context": ctx_verdict}

        raw_intent = R["signal"].startswith("BUY")
        block_reasons = []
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
        thr = float((self.M or {}).get("thr", 0.0))
        if need_chain and ev_live < thr:
            msg = f"live EV {ev_live:+.2f}p < {thr:+.2f}p after spread/slippage"
            block_reasons.append(("cost_eroded_edge", msg))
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
        """Interactive scalper desk actions with strict 2-step manual confirmation & full risk enforcement.
        Never nests `cross_process_risk_lock` inside `self.lock` so tick exits can never stall."""
        now = now or self.clock_fn()
        act = str(req.get("action") or "")
        if act == "open":
            side = str(req.get("side") or "").upper()
            tok = str(req.get("confirm_token") or "")
            with self.lock:
                arm = self._manual_arm
                if not arm or not tok or arm.get("token") != tok or arm.get("side") != side or time.time() > arm.get("exp", 0):
                    return 428, {"error": "confirmation required or expired - click ARM first, then CONFIRM within 15s"}
                self._manual_arm = None
            try:
                with cross_process_risk_lock():
                    with self.lock:
                        ok, err, ctx = self._manual_precheck(side, now)
                        if not ok:
                            return 409, {"error": err}
                        cfg_id = s1_config_fingerprint(self.M)
                        pos = self.paper.open(
                            ctx["base_R"], now, ctx["prem"], kind="manual", side=side,
                            bypass_guard=False, chain_pub=ctx["oc_pub"], config_id=cfg_id,
                            defer_side_effects=True,
                        )
                        if not pos:
                            return 409, {"error": (self.paper.last_skip or {}).get("why", "order rejected")}
                        self.last_manual_ts = now.timestamp()
                        self.invalidate_today()
                        st_now = self.paper.status(
                            ctx["base_R"]["price"], ctx["base_R"]["delta"], now, ctx["oc_pub"], persist_disk=False,
                        )
                    self.paper._flush_open_side_effects(pos)
                    return 200, {"ok": True, "position": st_now}
            except RiskLockTimeoutError as exc:
                return 409, {"error": str(exc)}
        if act == "clear_manual":
            try:
                with cross_process_risk_lock():
                    with self.lock:
                        archived_n, kept_n, arch_path = archive_invalid_manual_rows(
                            ScalpPaper.trades, _atomic_write_csv, S1_TRADES_FILE, S1_ARCHIVE_FILE, now
                        )
                        open_untouched = self.paper.pos is not None
                        self.invalidate_today()
                    with ExecDB(DB_FILE) as db:
                        db.event("-", "ARCHIVE_INVALID_MANUAL_TRADES", json.dumps({
                            "archived_rows": archived_n, "kept_rows": kept_n,
                            "archive_file": str(arch_path), "open_position_untouched": open_untouched,
                        }))
                    return 200, {"ok": True, "archived_rows": archived_n, "kept_rows": kept_n,
                                 "open_position_untouched": open_untouched}
            except RiskLockTimeoutError as exc:
                return 409, {"error": str(exc)}
        if act in ("book_half", "tighten_trail"):
            partial_row = None
            pos_ref = None
            resp: dict = {}
            with self.lock:
                if self.paper.pos is None:
                    return 409, {"error": "no open scalp position"}
                px = float(self.last_px or self.paper.pos["entry"])
                oc_pub = self.chain.public() if self.chain is not None else None
                d_val = self._live_delta(self.paper.pos["side"])
                if self.paper.realistic:
                    sim = s1_sim_option_pnl(self.paper.pos, px, now, "book_50pct" if act == "book_half" else None, oc_pub)
                    opt_p, slip_p = float(sim["option_pts"]), float(sim["slippage_pts"])
                else:
                    opt_p = d_val * self.paper.pos["sg"] * (px - self.paper.pos["entry"]) - self.paper.pos["cost"]
                    slip_p = 0.0
                partial_row, resp = apply_open_position_action(
                    act, self.paper.pos, px, now, s1_account()["lot"], opt_p, slip_p
                )
                pos_ref = self.paper.pos
                self.invalidate_today()
            if partial_row is not None:
                with self.paper._io_lock:
                    persist_closed_scalp(partial_row, pos_ref or {}, self.paper.COLS, trades_file=S1_TRADES_FILE)
            if pos_ref is not None:
                if self.paper.live_adapter is not None:
                    self.paper.live_adapter.sync_live_protection(pos_ref)
                self.paper._sync_open_disk(0.0, force=True)
            return 200, resp
        if act == "close":
            target_book = str(req.get("book") or "paper")
            close_tr = None
            with self.lock:
                book = self.practice if target_book == "practice" else self.paper
                if book.pos is None:
                    return 409, {"error": "no open scalp position"}
                px = self.last_px or book.pos["entry"]
                oc_pub = self.chain.public() if self.chain is not None else None
                close_tr = book._pop_close_transition(
                    float(px), now, "manual flatten", self._live_delta(book.pos["side"]), chain_pub=oc_pub,
                )
                self.invalidate_today()
            row = book._flush_close_transition(*close_tr) if close_tr is not None else None
            return 200, {"ok": True, "closed": row}
        with self.lock:
            if act == "arm_manual":
                side = str(req.get("side") or "").upper()
                ok, err, ctx = self._manual_precheck(side, now)
                if not ok:
                    s1_log_blocked({
                        "time": now.strftime("%Y-%m-%d %H:%M:%S"), "bar": now.strftime("%H:%M"),
                        "source": "manual_arm", "side": side, "spot": self.last_px,
                        "primary_reason": ctx.get("reason_code", "manual_blocked"), "all_reasons": err,
                        "config_id": s1_config_fingerprint(self.M),
                    })
                    return 409, {"error": err}
                tok = uuid.uuid4().hex[:12]
                qg = ctx.get("quote") or {}
                sz = ctx["sz"]
                bR = ctx["base_R"]
                ttl = float(PROD_SCALP_CONFIG["manual_confirm_ttl_s"])
                self._manual_arm = {"token": tok, "side": side, "exp": time.time() + ttl}
                return 200, {
                    "ok": True,
                    "armed": {
                        "confirm_token": tok,
                        "side": side,
                        "ttl_s": int(ttl),
                        "spot": bR["price"],
                        "strike": qg.get("strike") or int(round(bR["price"] / 50.0) * 50),
                        "leg": "CE" if side == "CALL" else "PE",
                        "ask": qg.get("ask") or sz["premium"],
                        "spread_pts": qg.get("spread_pts"),
                        "lots": sz["lots"],
                        "risk_rs": sz["risk_rs"],
                        "used_rs": sz["used"],
                    }
                }
            if act == "cancel_arm":
                self._manual_arm = None
                return 200, {"ok": True}
            if act == "toggle_trail":
                on = not self.paper.trail
                self.paper.trail = self.practice.trail = on
                return 200, {"ok": True, "trail": on}
            if act == "practice_mode":
                mode = str(req.get("mode") or "")
                if mode == "off":
                    S1_PRACTICE["on"] = False
                elif mode in ("trend", "model", "sniper"):
                    S1_PRACTICE["on"] = True
                    S1_PRACTICE["mode"] = mode
                else:
                    return 400, {"error": "unknown practice mode"}
                return 200, {"ok": True, "on": S1_PRACTICE["on"], "mode": S1_PRACTICE["mode"], "research_only": True}
        return 400, {"error": "unknown scalp action"}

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
        c, src = self.cost()
        oc_live = self.chain.public() if self.chain is not None else None
        fl_live = self.flow.public() if self.flow is not None else None
        rel_live = build_live_related_factor_row(oc_live, fl_live)
        minute = pd.Timestamp(now.replace(second=0, microsecond=0))
        n_tail = 900
        try:
            if self.last_conf is None or minute > self.last_conf:
                fr = self.frames(now, forming=False)
                d = fr["nifty"]
                if d is not None and len(d) and d.index[-1].date() == now.date():
                    fresh = d.index[-1] == minute - pd.Timedelta(minutes=1)
                    if fresh or (now.second >= 20 and d.index[-1] >= minute - pd.Timedelta(minutes=2)):
                        R_raw = s1_reading(M, d.tail(n_tail), fr["bank"], fr["vix"], now, c, True, src,
                                           drift_monitor=self.drift, related=rel_live)
                        R = self._apply_live_gates(R_raw, now, log_blocks=True)
                        self.last_conf, self.conf_R = minute, R
                        s1_log(R, s1_config_fingerprint(M))
                        oc_pub = oc_live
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
                        except RiskLockTimeoutError as exc_lock:
                            log.warning("Scalper signal skipped due to risk lock timeout: %s", exc_lock)
                            R["signal"] = "WAIT"
                        with self.lock:
                            if S1_PRACTICE["on"]:
                                self.try_practice(R, now, self.chain.last if self.chain is not None else None)
            fr_live = self._fast_forming_frames(now, n_tail)
            d_live = fr_live["nifty"]
            if d_live is not None and len(d_live) and d_live.index[-1].date() == now.date():
                R_l = s1_reading(M, d_live.tail(n_tail), fr_live["bank"], fr_live["vix"], now, c, False, src,
                                 related=rel_live)
                self.live_R = self._apply_live_gates(R_l, now, log_blocks=False)
                self._update_chart_bars(d_live, now)
                # Item #11: Re-score open positions every minute against `live_R`
                rescore_paper_tr = None
                rescore_prac_tr = None
                px_now = float(self.last_px or R_l["price"])
                with self.lock:
                    if self.paper.pos is not None:
                        st_p = self.paper.status(px_now, (M or {}).get("delta", 0.5), now, oc_live, persist_disk=False)
                        rs_p = float((st_p or {}).get("rs") or 0.0)
                        why_rs = rescore_open_position(self.paper.pos, self.live_R, now, px_now, net_rs=rs_p)
                        if why_rs:
                            rescore_paper_tr = self.paper._pop_close_transition(
                                px_now, now, why_rs, self._live_delta(self.paper.pos["side"]), chain_pub=oc_live
                            )
                            self.invalidate_today()
                    if self.practice.pos is not None:
                        st_pr = self.practice.status(px_now, (M or {}).get("delta", 0.5), now, oc_live, persist_disk=False)
                        rs_pr = float((st_pr or {}).get("rs") or 0.0)
                        why_pr = rescore_open_position(self.practice.pos, self.live_R, now, px_now, net_rs=rs_pr)
                        if why_pr:
                            rescore_prac_tr = self.practice._pop_close_transition(
                                px_now, now, why_pr, self._live_delta(self.practice.pos["side"]), chain_pub=oc_live
                            )
                            self.invalidate_today()
                if rescore_paper_tr is not None:
                    self.paper._flush_close_transition(*rescore_paper_tr)
                if rescore_prac_tr is not None:
                    self.practice._flush_close_transition(*rescore_prac_tr)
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
        need_chain = bool(self.chain is not None or self.enforce_prod)
        feed_g = s1_feed_gate(now, self.last_tick_ts or None, self.last_tick_src, oc, fl, enforce_chain=need_chain)
        cooldown_left = max(0, int(math.ceil(PROD_SCALP_CONFIG["manual_cooldown_s"] - (now.timestamp() - self.last_manual_ts)))) \
            if self.last_manual_ts > 0 else 0
        port_exp = portfolio_exposure(self, day=now.date())
        ticket_gates = self.build_ticket_gates(now, feed_g=feed_g, port_exp=port_exp, oc_pub=oc)
        vw_now = (self.live_R or self.conf_R or {}).get("vwap")
        last_tick_iso = datetime.fromtimestamp(self.last_tick_ts, IST).strftime("%a %H:%M") if self.last_tick_ts > 0 else None
        return {"status": self.status, "model": s1_public(self.M), "signal": self.conf_R, "live": self.live_R,
                "position": self.paper.status(self.last_px, (self.M or {}).get("delta", 0.5), now, oc, flow_pub=fl, vwap=vw_now),
                "trail": self.paper.trail, "manual_cooldown_s": cooldown_left,
                "feed_gate": feed_g, "drift": self.drift.last_eval,
                "context": self.context_filter.current(now_ts=now.timestamp()),
                "context_audit": context_ab_summary(),
                "portfolio": port_exp,
                "ticket_gates": ticket_gates,
                "config_id": s1_config_fingerprint(self.M),
                "sent_ms": round(time.time() * 1000.0, 2),
                "last_tick_label": last_tick_iso,
                "today": self._today_cached(day=now.date()), "skipped": self.paper.last_skip, "chain": oc_ui,
                "history_days": s1_days(), "bars_1m": self.bars_1m, "bars_1m_date": self.bars_1m_date,
                "tape": list(self.tape),
                "flow": fl,
                "practice": {"on": S1_PRACTICE["on"], "research_only": True,
                             "check": self.practice_check, "mode": S1_PRACTICE["mode"],
                             "tested": S1_PRACTICE["tested"].get(S1_PRACTICE["mode"], ""),
                             "position": self.practice.status(self.last_px, (self.M or {}).get("delta", 0.5), now, oc, flow_pub=fl, vwap=vw_now),
                             "skipped": self.practice.last_skip},
                "open": is_nse_trading_session(now)}
