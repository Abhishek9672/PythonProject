"""1-minute scalper execution book (`ScalpPaper`), live tick engine (`ScalpEngine`),
server-authoritative order ticket gates, and CLI status formatter."""
from __future__ import annotations

import json
import math
import os
import threading
import time
import uuid
from collections import deque
from datetime import date, datetime, timedelta
from pathlib import Path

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
    detect_tick_reversal,  # noqa: F401
    evaluate_microstructure_gates,
    extract_engine_context_inputs,
    manage_scalp_tick,
    record_context_audit,
    s1_text,  # noqa: F401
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
from .optionchain import oc_premium_at
from .portfolio_risk import (
    RISK_BUDGET,
    evaluate_book_kill_rules,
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


def _csv_append(path: Path, row: dict, cols: list[str]):
    """Append one row; an older file with different columns is rewritten once with the new ones."""
    if path.exists():
        with open(path) as f:
            head = f.readline().strip().split(",")
        if head != cols:
            old_df = pd.read_csv(path)
            if "valid" not in old_df.columns and "entry_time" in old_df.columns:
                old_df["valid"] = old_df["entry_time"].map(is_regular_session_timestamp).astype(int)
            old_df.reindex(columns=cols).to_csv(path, index=False)
    pd.DataFrame([row]).reindex(columns=cols).to_csv(path, mode="a", header=not path.exists(), index=False)


class ScalpPaper:
    """Opens a paper scalp on a confirmed signal (or 2-step verified manual order) and closes it on
    target / stop / trailing-lock / time from live ticks, with realistic bid/ask/slippage/gamma/theta fills."""
    COLS = ["kind", "side", "entry_time", "entry", "target", "stop", "exit_by", "exit_time", "exit",
            "reason", "nifty_pts", "option_pts", "rs_lot", "regime", "ev", "lots", "premium", "used", "rs",
            "config_id", "quality_score", "fill_ratio", "slippage_pts", "spread_pts", "valid"]

    def __init__(self, trail: bool = False, realistic: bool = False, persist_open: bool = False):
        self.pos: dict | None = None
        self.last_skip: dict | None = None
        self.trail = trail
        self.realistic = realistic
        self.persist_open = persist_open

    def _sync_open_disk(self, unrealised_rs: float = 0.0):
        if self.persist_open:
            s1_write_open_pos(self.pos, unrealised_rs=unrealised_rs)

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
             config_id: str = "", quality_score: int | None = None, drawdown_pct: float | None = None):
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

        lots = z["lots"]
        prem_used = z["premium"]
        used_rs = z["used"]
        risk_rs = z["risk_rs"]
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
            }

        init_stop = round(R["price"] - sg * st["stop_pts"], 2)
        ev_val = R.get("ev_live") if R.get("ev_live") is not None else (
            R["sides"][side]["ev"] if "sides" in R and side in R["sides"] else R["ev_best"])
        entry_ts = now.strftime("%Y-%m-%d %H:%M:%S")
        is_valid = int(is_regular_session_timestamp(entry_ts))
        entry_vwap = R.get("vwap")
        on_vwap_side = bool(entry_vwap and sg * (float(R["price"]) - float(entry_vwap)) >= 0)
        ctx_snap = R.get("context") or {}
        self.pos = {"kind": kind, "side": side, "sg": sg, "entry_time": entry_ts,
                    "entry": R["price"], "target": round(R["price"] + sg * st["target_pts"], 2),
                    "stop": init_stop, "init_stop": init_stop, "target_pts": st["target_pts"], "stop_pts": st["stop_pts"],
                    "atr_pts": float(R.get("atr_pts") or 0.0),
                    "entry_vwap": entry_vwap, "entry_on_vwap_side": on_vwap_side,
                    "exit_by": (now + timedelta(minutes=st["hold"])).strftime("%Y-%m-%d %H:%M:%S"),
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
        self._sync_open_disk(0.0)
        return self.pos

    def status(self, price: float | None, delta: float = 0.5, now: datetime | None = None,
               chain_pub: dict | None = None) -> dict | None:
        P = self.pos
        if not P:
            return None
        px = float(price or P["entry"])
        pts = P["sg"] * (px - P["entry"])
        if self.realistic:
            sim = s1_sim_option_pnl(P, px, now or datetime.now(IST), None, chain_pub)
            opt = sim["option_pts"]
        else:
            use_d = float(P.get("delta", delta))
            opt = use_d * pts - P["cost"]
        mfe = max(float(P.get("mfe_pts", 0.0)), pts)
        mae = min(float(P.get("mae_pts", 0.0)), pts)
        rs_now = round(opt * s1_account()["lot"] * P["lots"], 0)
        self._sync_open_disk(rs_now)
        peak_rs = max(float(P.get("peak_net_rs", rs_now)), rs_now)
        return {k: P[k] for k in ("kind", "side", "entry_time", "entry", "target", "stop", "exit_by",
                                  "lots", "premium", "used", "risk_rs")} | {
            "init_stop": P.get("init_stop", P["stop"]), "trailed": bool(P.get("trailed", False)),
            "rupee_trailed": bool(P.get("rupee_trailed", False)), "peak_net_rs": round(peak_rs, 0),
            "fill_ratio": P.get("fill_ratio", 1.0), "fill_status": P.get("fill_status", "FILLED"),
            "config_id": P.get("config_id", ""), "quality_score": P.get("quality_score"),
            "valid": int(P.get("valid", 1)),
            "mfe_pts": round(mfe, 1), "mae_pts": round(mae, 1),
            "nifty_pts": round(pts, 1), "option_pts": round(opt, 1),
            "rs": rs_now}

    def close_now(self, price: float, now: datetime, reason: str = "manual exit", delta: float = 0.5,
                  chain_pub: dict | None = None) -> dict | None:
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
        _csv_append(S1_TRADES_FILE, row, self.COLS)
        if valid_flag == 1 and P.get("kind") in ("signal", "shadow", "manual") and P.get("context_source") != "uninitialized":
            exp_dec = "BUY_CE" if P["side"] == "CALL" else "BUY_PE"
            try:
                record_context_audit({
                    "exit_time": row["exit_time"],
                    "kind": P["kind"],
                    "side": P["side"],
                    "context_source": P.get("context_source", ""),
                    "context_decision": P.get("context_decision", "NO_TRADE"),
                    "context_confidence": P.get("context_confidence", 0),
                    "inputs_hash": P.get("context_hash", ""),
                    "filter_agreed": P.get("context_decision") == exp_dec,
                    "net_rs": row["rs"],
                    "reason": reason,
                })
            except Exception as exc_aud:
                log.debug("Context audit log skipped: %s", exc_aud)
        self.pos = None
        self._sync_open_disk(0.0)
        return row

    def on_tick(self, price: float, now: datetime, delta: float = 0.5, chain_pub: dict | None = None,
                flow_pub: dict | None = None, vwap: float | None = None) -> dict | None:
        P = self.pos
        if not P or not price:
            return None
        reason, net_rs, _ = manage_scalp_tick(
            P, float(price), now, delta=delta, trail=self.trail, realistic=self.realistic,
            chain_pub=chain_pub, flow_pub=flow_pub, vwap=vwap,
        )
        if not reason:
            self._sync_open_disk(net_rs)
            return None
        return self.close_now(float(price), now, reason, delta, chain_pub=chain_pub)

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
        return out


def s1_log(R: dict, model_id: str):
    """Every confirmed reading, written before its outcome is known (compare later with history_1m)."""
    row = {"time": datetime.now(IST).strftime("%Y-%m-%d ") + R["bar"], "price": R["price"], "regime": R["regime"],
           "p_up_1m": R["next1"]["p_up"], "p_call": R["sides"]["CALL"]["p_win"], "p_put": R["sides"]["PUT"]["p_win"],
           "ev_call": R["sides"]["CALL"]["ev"], "ev_put": R["sides"]["PUT"]["ev"], "signal": R["signal"],
           "target_pts": R["setup"]["target_pts"], "stop_pts": R["setup"]["stop_pts"], "hold": R["setup"]["hold"],
           "cost_pts": R["cost_pts"], "model": model_id}
    try:
        pd.DataFrame([row]).to_csv(S1_LOG_FILE, mode="a", header=not S1_LOG_FILE.exists(), index=False)
    except Exception as e:
        log.info("scalp log write failed: %s", e)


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
        self.practice = ScalpPaper(trail=True, realistic=False)
        self.practice_check: dict | None = None
        self.practice_last: datetime | None = None
        self.view30 = lambda: None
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
            if self.paper.pos is not None:
                with self.lock:
                    if self.paper.pos is not None:
                        oc_p = self.chain.public() if self.chain is not None else None
                        fl_p = self.flow.public() if self.flow is not None else None
                        cur_vwap = (self.live_R or self.conf_R or {}).get("vwap")
                        if self.paper.on_tick(
                            float(price),
                            datetime.fromtimestamp(now_ts, IST),
                            self._live_delta(self.paper.pos["side"]),
                            chain_pub=oc_p,
                            flow_pub=fl_p,
                            vwap=cur_vwap,
                        ):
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
        c = day_df["Close"].to_numpy(float)
        h = day_df["High"].to_numpy(float)
        lo = day_df["Low"].to_numpy(float)
        tp = (h + lo + c) / 3.0
        vwap = np.cumsum(tp) / (np.arange(len(tp)) + 1.0)
        e20 = pd.Series(c).ewm(span=20, adjust=False).mean().to_numpy()
        n_keep = min(len(day_df), 180)
        td = day_df.iloc[-n_keep:]
        vwap_tail = vwap[-n_keep:]
        e20_tail = e20[-n_keep:]
        self.bars_1m_date = str(use_day)
        self.bars_1m = [
            {"t": idx.strftime("%H:%M"), "o": round(float(r.Open), 2), "h": round(float(r.High), 2),
             "l": round(float(r.Low), 2), "c": round(float(r.Close), 2),
             "vwap": round(float(v), 2), "e20": round(float(e), 2)}
            for (idx, r), v, e in zip(td.iterrows(), vwap_tail, e20_tail)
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
        micro_g = evaluate_microstructure_gates(R["best"], ctx_in)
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
        enforce_ctx = bool(PROD_SCALP_CONFIG["require_llm_context"] or os.environ.get("ANTHROPIC_API_KEY", "").strip())
        if enforce_ctx and not ab_check.get("auto_demote"):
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
        """Authoritative server-evaluated gate checklist for the UI order ticket.
        Eliminates client-side gate formulas and hardcoded risk/capital constants."""
        need_chain = bool(self.chain is not None or self.enforce_prod)
        oc = oc_pub if oc_pub is not None else (self.chain.public() if self.chain is not None else None)
        fl = self.flow.public() if self.flow is not None else None
        fg = feed_g if feed_g is not None else s1_feed_gate(
            now, self.last_tick_ts or None, self.last_tick_src, oc, fl, enforce_chain=need_chain
        )
        exp = port_exp if port_exp is not None else portfolio_exposure(self, day=now.date())
        R = self.live_R or self.conf_R
        px = self.last_px or (R and R.get("price"))
        now_ep = now.timestamp()

        session_ok = bool(is_nse_trading_session(now, SCALP_ENTRY_START, SCALP_ENTRY_END))
        session_reason = (
            "09:20–15:10 IST unified trading session active"
            if session_ok
            else "Outside 09:20–15:10 IST, weekend, or NSE holiday"
        )

        spot_stale = bool(
            need_chain and self.last_tick_ts and (now_ep - self.last_tick_ts) > PROD_SCALP_CONFIG["max_spot_age_s"]
        )
        feed_ok = bool(px) and bool(fg.get("ok")) and not spot_stale
        if not px:
            feed_reason = "Waiting for live Nifty spot tick"
        elif not fg.get("ok"):
            feed_reason = "; ".join(fg.get("reasons") or ["Feed stale"])
        elif spot_stale:
            feed_reason = f"Spot tick stale ({now_ep - self.last_tick_ts:.1f}s > {PROD_SCALP_CONFIG['max_spot_age_s']}s)"
        else:
            feed_reason = "Spot, option chain & money flow fresh"

        model_cost = float((self.M or {}).get("cost_pts") or (R or {}).get("cost_pts") or s1_cost_pts())
        pref_side = str((R or {}).get("best") or "CALL")
        q_pref = s1_quote_gate(oc, pref_side, model_cost, now) if need_chain else {"ok": True, "reason": "Quote check ok"}
        quote_ok = bool(q_pref.get("ok"))
        quote_reason = (
            f"ATM {q_pref.get('strike', '')} {q_pref.get('leg', pref_side)} spread {q_pref.get('spread_pts', 0)}p ok".strip()
            if quote_ok
            else str(q_pref.get("reason") or "Option quote unavailable or spread too wide")
        )

        kill_chk = evaluate_book_kill_rules("scalp", M=self.M)
        kill_reasons: list[str] = []
        if KILL_FILE.exists():
            kill_reasons.append("Global KILL SWITCH active")
        if RISK_LOCK_FILE.exists():
            kill_reasons.append("Global RISK LOCK active")
        if kill_chk.get("killed"):
            kill_reasons.extend(kill_chk.get("reasons") or [])
        kill_ok = len(kill_reasons) == 0
        kill_reason = "No kill switch, risk lock, or book kill rule triggered" if kill_ok else "; ".join(kill_reasons)

        guard_err = self.paper.entry_guard(now)
        stop_pts = float(((R or {}).get("setup") or {}).get("stop_pts", 18.0))
        live_cost = float((q_pref or {}).get("live_cost_pts") or (R or {}).get("live_cost_pts") or model_cost)
        prem_est = (q_pref or {}).get("ask") or ((oc or {}).get("ce" if pref_side == "CALL" else "pe") if oc and not oc.get("cached") else None)
        sz_est = s1_size(stop_pts, live_cost, prem_est, delta=self._live_delta(pref_side))
        port_chk = portfolio_risk_check(
            pref_side, sz_est["risk_rs"], sz_est["used"], self, day=now.date(), acquire_lock=False
        )
        risk_reasons: list[str] = []
        if guard_err:
            risk_reasons.append(guard_err)
        if not sz_est["lots"]:
            risk_reasons.append(sz_est["skip"] or "0 lots under risk cap")
        for pr in port_chk.get("reasons") or []:
            if pr not in kill_reasons and "kill switch" not in pr.lower() and "risk lock" not in pr.lower():
                risk_reasons.append(pr)
        risk_ok = len(risk_reasons) == 0 and bool(exp.get("ledger_ok", True))
        lims = exp.get("limits") or {}
        risk_reason = (
            f"Day net ₹{exp.get('net_today_rs', 0):,.0f} vs −₹{lims.get('daily_loss_cap_rs', 0):,.0f} ({lims.get('daily_loss_pct', 2.0)}%) cap"
            if risk_ok
            else "; ".join(risk_reasons or exp.get("ledger_errors") or ["Risk cap breached"])
        )

        cd_left = (
            max(0, int(math.ceil(PROD_SCALP_CONFIG["manual_cooldown_s"] - (now_ep - self.last_manual_ts))))
            if self.last_manual_ts > 0
            else 0
        )
        pos_open = self.paper.pos is not None
        cd_ok = cd_left <= 0 and not pos_open
        if pos_open:
            cd_reason = "Scalp position already open — flatten first"
        elif cd_left > 0:
            cd_reason = f"Manual cooldown active ({cd_left}s left)"
        else:
            cd_reason = "No manual cooldown & flat book"

        thr = float((self.M or {}).get("thr", 0.0))
        ev_live = float((R or {}).get("ev_live", (R or {}).get("ev_best", -99.0))) if R else None
        qual = (R or {}).get("quality") or {}
        qual_ok = bool(qual.get("ok", True)) if R else False
        edge_ok = bool(R is not None and ev_live is not None and ev_live >= thr and qual_ok)
        if R is None:
            edge_reason = "Waiting for model bar reading"
        else:
            q_txt = f", Quality {qual.get('score', '—')}/{qual.get('min_score', PROD_SCALP_CONFIG['min_quality_score'])}" if qual else ""
            edge_reason = f"Live EV {ev_live:+.2f}p vs {thr:+.2f}p hurdle{q_txt}"

        drift_eval = self.drift.last_eval or (R or {}).get("drift") or {}
        drift_ok = not bool(drift_eval.get("shadow_active"))
        drift_reason = (
            "Feature, cost & EV distributions within bounds"
            if drift_ok
            else "; ".join(drift_eval.get("reasons") or ["Drift shadow active"])
        )

        can_call, call_err, _ = self._manual_precheck("CALL", now, acquire_lock=False)
        can_put, put_err, _ = self._manual_precheck("PUT", now, acquire_lock=False)

        gates = [
            {"id": "session", "label": "Session 09:20–15:10", "ok": session_ok, "blocks_manual": True, "reason": session_reason},
            {"id": "feeds", "label": "Feeds Fresh", "ok": feed_ok, "blocks_manual": True, "reason": feed_reason},
            {"id": "quote", "label": "Quote & Spread", "ok": quote_ok, "blocks_manual": True, "reason": quote_reason},
            {"id": "risk_budget", "label": "Shared Risk Budget", "ok": risk_ok, "blocks_manual": True, "reason": risk_reason},
            {"id": "kill_rules", "label": "Kill Rules & Locks", "ok": kill_ok, "blocks_manual": True, "reason": kill_reason},
            {
                "id": "cooldown",
                "label": f"Cooldown {cd_left}s" if cd_left > 0 else ("Position Open" if pos_open else "No Cooldown"),
                "ok": cd_ok,
                "blocks_manual": True,
                "reason": cd_reason,
            },
            {"id": "edge_quality", "label": "Edge & Quality", "ok": edge_ok, "blocks_manual": False, "reason": edge_reason},
            {"id": "drift", "label": "Drift Monitor", "ok": drift_ok, "blocks_manual": False, "reason": drift_reason},
        ]
        return {
            "gates": gates,
            "can_arm": bool(can_call or can_put),
            "can_arm_call": bool(can_call),
            "can_arm_put": bool(can_put),
            "call_reason": call_err,
            "put_reason": put_err,
            "block_reason": "" if (can_call or can_put) else (call_err or put_err),
            "session_ok": session_ok,
            "feed_ok": feed_ok,
            "cooldown_s": cd_left,
        }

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
                        pos = self.paper.open(ctx["base_R"], now, ctx["prem"], kind="manual", side=side,
                                              bypass_guard=False, chain_pub=ctx["oc_pub"], config_id=cfg_id)
                        if not pos:
                            return 409, {"error": (self.paper.last_skip or {}).get("why", "order rejected")}
                        self.last_manual_ts = now.timestamp()
                        self.invalidate_today()
                        st_now = self.paper.status(ctx["base_R"]["price"], ctx["base_R"]["delta"], now, ctx["oc_pub"])
                    return 200, {"ok": True, "position": st_now}
            except RiskLockTimeoutError as exc:
                return 409, {"error": str(exc)}
        if act == "clear_manual":
            try:
                with cross_process_risk_lock():
                    with self.lock:
                        archived_n = 0
                        kept_n = 0
                        arch_path = (
                            S1_ARCHIVE_FILE
                            if S1_ARCHIVE_FILE.parent == S1_TRADES_FILE.parent
                            else S1_TRADES_FILE.with_name(f"{S1_TRADES_FILE.stem}_archive.csv")
                        )
                        if S1_TRADES_FILE.exists():
                            t = ScalpPaper.trades(strict=True)
                            v_col = pd.to_numeric(t["valid"], errors="coerce").fillna(1).astype(int)
                            invalid_manual = (t["kind"] == "manual") & (v_col == 0)
                            to_archive = t[invalid_manual].copy()
                            kept = t[~invalid_manual].copy()
                            archived_n = int(len(to_archive))
                            kept_n = int(len(kept))
                            if archived_n > 0:
                                to_archive["archived_at"] = now.isoformat(timespec="seconds")
                                if arch_path.exists():
                                    prev_arch = pd.read_csv(arch_path)
                                    arch_df = pd.concat([prev_arch, to_archive], ignore_index=True)
                                else:
                                    arch_df = to_archive
                                _atomic_write_csv(arch_df, arch_path)
                                _atomic_write_csv(kept, S1_TRADES_FILE)
                        open_untouched = self.paper.pos is not None
                        self.invalidate_today()
                    db = ExecDB(DB_FILE)
                    try:
                        db.event(
                            "-",
                            "ARCHIVE_INVALID_MANUAL_TRADES",
                            json.dumps({
                                "archived_rows": archived_n,
                                "kept_rows": kept_n,
                                "archive_file": str(arch_path),
                                "open_position_untouched": open_untouched,
                            }),
                        )
                    finally:
                        db.con.close()
                    return 200, {
                        "ok": True,
                        "archived_rows": archived_n,
                        "kept_rows": kept_n,
                        "open_position_untouched": open_untouched,
                    }
            except RiskLockTimeoutError as exc:
                return 409, {"error": str(exc)}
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
            if act == "close":
                target_book = str(req.get("book") or "paper")
                book = self.practice if target_book == "practice" else self.paper
                if book.pos is None:
                    return 409, {"error": "no open scalp position"}
                px = self.last_px or book.pos["entry"]
                oc_pub = self.chain.public() if self.chain is not None else None
                row = book.close_now(float(px), now, "manual flatten", self._live_delta(book.pos["side"]), chain_pub=oc_pub)
                self.invalidate_today()
                return 200, {"ok": True, "closed": row}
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
        with self.lock:
            if self.paper.pos and self.last_px:
                oc_step = self.chain.public() if self.chain is not None else None
                fl_step = self.flow.public() if self.flow is not None else None
                vw_step = (self.live_R or self.conf_R or {}).get("vwap")
                if self.paper.on_tick(self.last_px, now, (M or {}).get("delta", 0.5),
                                      chain_pub=oc_step, flow_pub=fl_step, vwap=vw_step):
                    self.invalidate_today()
            if self.practice.pos and self.last_px:
                if self.practice.on_tick(self.last_px, now, (M or {}).get("delta", 0.5)):
                    self.invalidate_today()
        if not M or not M.get("ok") or not is_open:
            if M and M.get("ok") and not self.bars_1m:
                self._seed_closed_snapshot(now)
            return self.state(now)
        c, src = self.cost()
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
                                           drift_monitor=self.drift)
                        R = self._apply_live_gates(R_raw, now, log_blocks=True)
                        self.last_conf, self.conf_R = minute, R
                        s1_log(R, s1_config_fingerprint(M))
                        oc_pub = self.chain.public() if self.chain is not None else None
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
                                with self.lock:
                                    if self.paper.open(R, now, prem, chain_pub=oc_pub, config_id=R.get("config_id", "")):
                                        self.invalidate_today()
                        except RiskLockTimeoutError as exc_lock:
                            log.warning("Scalper signal skipped due to risk lock timeout: %s", exc_lock)
                            R["signal"] = "WAIT"
                        with self.lock:
                            if S1_PRACTICE["on"]:
                                self.try_practice(R, now, self.chain.last if self.chain is not None else None)
            fr_live = self._fast_forming_frames(now, n_tail)
            d_live = fr_live["nifty"]
            if d_live is not None and len(d_live) and d_live.index[-1].date() == now.date():
                R_l = s1_reading(M, d_live.tail(n_tail), fr_live["bank"], fr_live["vix"], now, c, False, src)
                self.live_R = self._apply_live_gates(R_l, now, log_blocks=False)
                self._update_chart_bars(d_live, now)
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
            if self.practice.open(R, now, prem, kind="practice", side=chk["side"]):
                self.practice_last = now
                self.invalidate_today()
        return chk

    def state(self, now: datetime | None = None) -> dict:
        now = now or self.clock_fn()
        oc = self.chain.public() if self.chain is not None else None
        fl = self.flow.public() if self.flow is not None else None
        need_chain = bool(self.chain is not None or self.enforce_prod)
        feed_g = s1_feed_gate(now, self.last_tick_ts or None, self.last_tick_src, oc, fl, enforce_chain=need_chain)
        cooldown_left = max(0, int(math.ceil(PROD_SCALP_CONFIG["manual_cooldown_s"] - (now.timestamp() - self.last_manual_ts)))) \
            if self.last_manual_ts > 0 else 0
        port_exp = portfolio_exposure(self, day=now.date())
        ticket_gates = self.build_ticket_gates(now, feed_g=feed_g, port_exp=port_exp, oc_pub=oc)
        return {"status": self.status, "model": s1_public(self.M), "signal": self.conf_R, "live": self.live_R,
                "position": self.paper.status(self.last_px, (self.M or {}).get("delta", 0.5), now, oc),
                "trail": self.paper.trail, "manual_cooldown_s": cooldown_left,
                "feed_gate": feed_g, "drift": self.drift.last_eval,
                "context": self.context_filter.current(now_ts=now.timestamp()),
                "context_audit": context_ab_summary(),
                "portfolio": port_exp,
                "ticket_gates": ticket_gates,
                "config_id": s1_config_fingerprint(self.M),
                "sent_ms": round(time.time() * 1000.0, 2),
                "today": self._today_cached(day=now.date()), "skipped": self.paper.last_skip, "chain": oc,
                "history_days": s1_days(), "bars_1m": self.bars_1m, "bars_1m_date": self.bars_1m_date,
                "tape": list(self.tape),
                "flow": fl,
                "practice": {"on": S1_PRACTICE["on"], "research_only": True,
                             "check": self.practice_check, "mode": S1_PRACTICE["mode"],
                             "tested": S1_PRACTICE["tested"].get(S1_PRACTICE["mode"], ""),
                             "position": self.practice.status(self.last_px, (self.M or {}).get("delta", 0.5)),
                             "skipped": self.practice.last_skip},
                "open": is_nse_trading_session(now)}


__all__ = [_k for _k in list(globals()) if not _k.startswith("__")]
