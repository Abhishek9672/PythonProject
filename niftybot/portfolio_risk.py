"""Unified cross-book SharedRiskBudget, strategy kill rules, blocked-trade audit log,
and daily expected-vs-realized reconciliation engine."""
from __future__ import annotations

import contextlib
import json
import threading
from collections import deque
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd

from .advisor import M5_OPTION_RULES, M5_POS_FILE, M5_TRADES_FILE
from .config import (
    BASE_DIR,
    CFG,
    IST,
    KILL_FILE,
    NIFTY50_SECTORS,
    RISK_LOCK_FILE,
    TRADE_LOG,
    today_ist,
)
from .governance import (
    BLOCKED_COLS,
    PROD_SCALP_CONFIG,
    S1_BLOCKED_FILE,
    RiskLockTimeoutError,
    active_risk_reservations,
    cross_process_risk_lock,
    is_regular_session_timestamp,
    s1_read_open_pos,
)
from .logs import log
from .optionchain import OC_DIR, oc_read
from .scalp_v4 import scalp_trade_breakdown
from .sizing import nifty_lot_size
from .state import State


# ---------------------------------------------------------------------------
# 8. UNIFIED SHARED PORTFOLIO RISK BUDGET (SWING + OPTIONS + SCALPER + 5M)
# ---------------------------------------------------------------------------
class SharedRiskBudget:
    """Single shared risk-budget authority read and written by BOTH RiskManager.approve()
    (swing stocks & swing options) AND portfolio_risk_check() (1m scalper & 30m advisor)."""

    def __init__(self):
        self._lock = threading.RLock()
        self._decisions: deque = deque(maxlen=256)

    def record_decision(self, book: str, symbol: str, ok: bool, risk_rs: float, value_rs: float):
        with self._lock:
            self._decisions.append({
                "ts": datetime.now(IST).isoformat(timespec="seconds"),
                "book": book, "symbol": symbol, "ok": bool(ok),
                "risk_rs": round(float(risk_rs), 2), "value_rs": round(float(value_rs), 2),
            })

    def non_swing_net_today_rs(self, scalp_engine=None, day: date | None = None) -> float:
        """Realised + open net P&L today from scalper execution books (signal + manual) and 30m advisor."""
        exp = self.exposure(scalp_engine=scalp_engine, state=State(), day=day, include_swing=False)
        return float(exp["net_today_rs"])

    def non_swing_open_pnl_rs(self, scalp_engine=None, day: date | None = None) -> float:
        exp = self.exposure(scalp_engine=scalp_engine, state=State(), day=day, include_swing=False)
        return float(exp["unrealised_rs"])

    def exposure(self, scalp_engine=None, day: date | None = None, state: "State | None" = None,
                 swing_unrealized: float | None = None, swing_stock_unrealized: float | None = None,
                 swing_option_unrealized: float | None = None,
                 pending_val: float = 0.0, pending_risk: float = 0.0, include_swing: bool = True,
                 exclude_reservation_ids: set[str] | None = None) -> dict:
        with self._lock:
            day = day or today_ist()
            cap = float(CFG.risk.capital)
            lot = int(nifty_lot_size())
            books: dict[str, dict] = {}
            ledger_errors: list[str] = []
            sector_counts: dict[str, int] = {}
            sector_used_rs: dict[str, float] = {}
            all_time_realised_rs = 0.0
            net_beta_rs = 0.0
            # Live Nifty reference for exposure maths when a position lacks its own entry spot (no hardcoded level)
            spot_live = float(getattr(scalp_engine, "last_px", 0.0) or 0.0)

            # Read closed swing TRADE_LOG to split swing_stocks vs swing_options P&L accurately
            stk_closed_today = 0.0
            opt_closed_today = 0.0
            sw_all_time = 0.0
            if TRADE_LOG.exists():
                try:
                    tlog = pd.read_csv(TRADE_LOG)
                    if len(tlog):
                        tlog_pnl = pd.to_numeric(tlog["pnl"], errors="coerce")
                        if tlog_pnl.isna().all():
                            raise ValueError("TRADE_LOG pnl column non-numeric")
                        sw_all_time = float(tlog_pnl.fillna(0.0).sum())
                        et_str = tlog["exit_time"].astype(str).str[:10]
                        td_sw = tlog[et_str == str(day)]
                        if len(td_sw):
                            is_opt = td_sw.get("asset", pd.Series([""] * len(td_sw))).astype(str).eq("option") | \
                                td_sw["symbol"].astype(str).str.startswith("NIFTY ")
                            opt_closed_today = float(pd.to_numeric(td_sw.loc[is_opt, "pnl"], errors="coerce").fillna(0.0).sum())
                            stk_closed_today = float(pd.to_numeric(td_sw.loc[~is_opt, "pnl"], errors="coerce").fillna(0.0).sum())
                except Exception as e:
                    log.error("TRADE_LOG unreadable in SharedRiskBudget: %s", e)
                    ledger_errors.append(f"TRADE_LOG unreadable ({e})")

            if include_swing:
                try:
                    st = state if state is not None else State()
                    sw_risk = float(pending_risk) + sum(max(0.0, p.entry - p.stop_loss) * p.qty for p in st.positions.values())
                    opt_risk = sum(max(0.0, o.entry - o.stop_loss) * o.qty for o in st.options.values())
                    sw_used = float(pending_val) + sum(p.entry * p.qty for p in st.positions.values())
                    opt_used = sum(o.entry * o.qty for o in st.options.values())
                    opt_dirs = [("CALL" if o.kind == "CE" else "PUT") for o in st.options.values()]
                    for p in st.positions.values():
                        sec = NIFTY50_SECTORS.get(p.symbol, "Other")
                        sector_counts[sec] = sector_counts.get(sec, 0) + 1
                        sector_used_rs[sec] = sector_used_rs.get(sec, 0.0) + p.entry * p.qty
                        net_beta_rs += p.entry * p.qty
                    for o in st.options.values():
                        spot_ref = float(o.entry_spot or spot_live)
                        delta_eq = 0.30 if getattr(o, "short_strike", None) else 0.50
                        net_beta_rs += (1.0 if o.kind == "CE" else -1.0) * delta_eq * spot_ref * o.qty

                    # Fall back to in-memory st.realised_today only when TRADE_LOG has no entries for today
                    if stk_closed_today == 0.0 and opt_closed_today == 0.0 and day == today_ist():
                        stk_real_today = float(st.realised_today)
                    else:
                        stk_real_today = stk_closed_today
                    opt_real_today = opt_closed_today
                    all_time_realised_rs += max(sw_all_time, float(st.realised_total)) if sw_all_time == 0.0 else sw_all_time

                    if swing_stock_unrealized is not None or swing_option_unrealized is not None:
                        stk_unr = float(swing_stock_unrealized or 0.0)
                        opt_unr = float(swing_option_unrealized or 0.0)
                    else:
                        stk_unr = float(swing_unrealized or 0.0)
                        opt_unr = 0.0

                    books["swing_stocks"] = {
                        "execution": True, "open_count": len(st.positions),
                        "open_risk_rs": round(sw_risk, 0), "used_rs": round(sw_used, 0),
                        "realised_today_rs": round(stk_real_today, 0),
                        "unrealised_rs": round(stk_unr, 0),
                    }
                    books["swing_options"] = {
                        "execution": True, "open_count": len(st.options),
                        "open_risk_rs": round(opt_risk, 0), "used_rs": round(opt_used, 0),
                        "option_prem_rs": round(opt_used, 0),
                        "directions": opt_dirs,
                        "realised_today_rs": round(opt_real_today, 0),
                        "unrealised_rs": round(opt_unr, 0),
                    }
                except Exception as e:
                    log.error("Swing state exposure read failed: %s", e)
                    ledger_errors.append(f"bot_state unreadable ({e})")
                    books["swing_stocks"] = {"execution": True, "open_count": 0, "open_risk_rs": 0.0,
                                             "used_rs": 0.0, "realised_today_rs": 0.0, "unrealised_rs": 0.0}
                    books["swing_options"] = {"execution": True, "open_count": 0, "open_risk_rs": 0.0,
                                              "used_rs": 0.0, "option_prem_rs": 0.0, "directions": [],
                                              "realised_today_rs": 0.0, "unrealised_rs": 0.0}

            # 2) 30-Minute Option Advisor paper book (uses write-time `valid == 1` & net `rs` after charges * lots)
            m5p = None
            if M5_POS_FILE.exists():
                try:
                    m5p = json.loads(M5_POS_FILE.read_text())
                    if isinstance(m5p, dict) and int(m5p.get("valid", 1)) == 0:
                        m5p = None
                except Exception as e:
                    log.error("M5_POS_FILE unreadable: %s", e)
                    ledger_errors.append(f"m5_position unreadable ({e})")
            m5_real = 0.0
            if M5_TRADES_FILE.exists():
                try:
                    mt = pd.read_csv(M5_TRADES_FILE)
                    if len(mt):
                        if "valid" in mt.columns:
                            mt = mt[pd.to_numeric(mt["valid"], errors="coerce").fillna(1).astype(int) == 1]
                        elif "opened" in mt.columns:
                            mt = mt[mt["opened"].map(is_regular_session_timestamp)]
                        if len(mt):
                            if "rs" in mt.columns and mt["rs"].notna().any():
                                mt_rs_col = pd.to_numeric(mt["rs"], errors="coerce").fillna(0.0)
                            else:
                                mt_lots = pd.to_numeric(mt["lots"], errors="coerce").fillna(1.0) if "lots" in mt.columns else 1.0
                                mt_rs_col = pd.to_numeric(mt["est_option_pts"], errors="coerce").fillna(0.0) * mt_lots * lot
                            all_time_realised_rs += float(mt_rs_col.sum())
                            ts_col = "closed" if "closed" in mt.columns else "exit_time"
                            mask_d = mt[ts_col].astype(str).str[:10] == str(day)
                            m5_real = float(mt_rs_col[mask_d].sum())
                except Exception as e:
                    log.error("M5_TRADES_FILE unreadable for risk budget: %s", e)
                    ledger_errors.append(f"m5_paper_trades unreadable ({e})")
            m5_lots_open = int(m5p.get("lots", 1)) if m5p else 0
            m5_prem_unit = float(m5p.get("premium", M5_OPTION_RULES["premium"])) if m5p else 0.0
            m5_prem = m5_prem_unit * lot * m5_lots_open if m5p else 0.0
            m5_risk = (0.5 * float(m5p.get("stop_pts", 25.0)) + 2.5) * lot * m5_lots_open if m5p else 0.0
            if m5p:
                spot_m5 = float(m5p.get("entry") or spot_live)
                net_beta_rs += (1.0 if m5p.get("side") == "CALL" else -1.0) * 0.5 * spot_m5 * lot * m5_lots_open
            books["m5_advisor"] = {
                "execution": True,
                "open_count": 1 if m5p else 0,
                "open_risk_rs": round(m5_risk, 0),
                "used_rs": round(m5_prem, 0),
                "option_prem_rs": round(m5_prem, 0),
                "directions": [m5p["side"]] if m5p and m5p.get("side") else [],
                "realised_today_rs": round(m5_real, 0),
                "unrealised_rs": 0.0,
            }

            # 3) Scalper books strictly from SQLite ExecDB (Point 20: signal & manual | practice & shadow)
            from .scalp_engine import ScalpPaper
            t_df = pd.DataFrame(columns=ScalpPaper.COLS)
            try:
                t_df = ScalpPaper.trades(strict=True)
            except Exception as e:
                log.error("SQLite scalp_trades unreadable for risk budget: %s", e)
                ledger_errors.append(f"scalp_trades unreadable ({e})")
            paper_lab_all_time_rs = 0.0
            if len(t_df):
                valid_mask = pd.to_numeric(t_df.get("valid", 1), errors="coerce").fillna(1).astype(int) == 1
                exec_all = t_df[t_df["kind"].isin(["signal", "manual"]) & valid_mask]
                if len(exec_all):
                    all_time_realised_rs += float(pd.to_numeric(exec_all["rs"], errors="coerce").fillna(0.0).sum())
                prac_all = t_df[t_df["kind"].isin(["practice", "shadow"]) & valid_mask]
                if len(prac_all):
                    paper_lab_all_time_rs = float(pd.to_numeric(prac_all["rs"], errors="coerce").fillna(0.0).sum())
            td_df = t_df[t_df["entry_time"].astype(str).str[:10] == str(day)] if len(t_df) else t_df

            disk_open, disk_unreal = (None, 0.0)
            stale_open_scalp = False
            if scalp_engine and scalp_engine.paper:
                p_open = scalp_engine.paper.pos
            else:
                try:
                    disk_open, disk_unreal = s1_read_open_pos(day=day, strict=True)
                    stale_open_scalp = bool(disk_open and disk_open.get("stale_open_pos"))
                except Exception as e:
                    log.error("SQLite scalp_open_pos unreadable: %s", e)
                    ledger_errors.append(f"scalp_open_pos unreadable ({e})")
                p_open = disk_open
            if p_open and int(p_open.get("valid", 1)) == 0:
                p_open = None
            pr_open = scalp_engine.practice.pos if scalp_engine and scalp_engine.practice else None

            for k, is_exec in (("signal", True), ("manual", True), ("practice", False), ("shadow", False)):
                sub = td_df[td_df["kind"] == k] if len(td_df) else td_df
                if is_exec and len(sub):
                    sub = sub[pd.to_numeric(sub.get("valid", 1), errors="coerce").fillna(1).astype(int) == 1]
                real_rs = float(pd.to_numeric(sub["rs"], errors="coerce").fillna(0).sum()) if len(sub) else 0.0
                active = p_open if (is_exec and p_open and p_open.get("kind") == k) else (
                    pr_open if k == "practice" and pr_open else (
                        p_open if k == "shadow" and p_open and p_open.get("kind") == "shadow" else None
                    )
                )
                prem_rs = round(float(active.get("used", 0.0)), 0) if active else 0.0
                if is_exec and active:
                    spot_sc = float(active.get("entry") or spot_live)
                    lots_sc = int(active.get("lots") or 1)
                    d_sc = float(active.get("delta") or 0.5)
                    net_beta_rs += (1.0 if active.get("side") == "CALL" else -1.0) * d_sc * spot_sc * lot * lots_sc
                    if scalp_engine and "entry" in active:
                        unreal_k = round(float((scalp_engine.paper.status(scalp_engine.last_px) or {}).get("rs", 0.0)), 0)
                    elif disk_open is active:
                        unreal_k = round(float(disk_unreal), 0)
                    else:
                        unreal_k = 0.0
                elif k == "practice" and active and scalp_engine and "entry" in active and scalp_engine.last_px:
                    unreal_k = round(float((scalp_engine.practice.status(scalp_engine.last_px) or {}).get("rs", 0.0)), 0)
                elif k == "shadow" and active and scalp_engine and "entry" in active and scalp_engine.last_px:
                    unreal_k = round(float((scalp_engine.paper.status(scalp_engine.last_px) or {}).get("rs", 0.0)), 0)
                else:
                    unreal_k = 0.0
                books[f"scalp_{k}"] = {
                    "execution": is_exec,
                    "research_only": not is_exec,
                    "trades_today": int(len(sub)),
                    "open_count": 1 if active else 0,
                    "open_risk_rs": round(float(active.get("risk_rs", 0.0)), 0) if active else 0.0,
                    "used_rs": prem_rs,
                    "option_prem_rs": prem_rs,
                    "directions": [active["side"]] if active and active.get("side") else [],
                    "realised_today_rs": round(real_rs, 0),
                    "unrealised_rs": unreal_k,
                    "stale_open_pos": bool(is_exec and active and active.get("stale_open_pos")),
                }

            # 4) Pending cross-process risk reservations (in-flight approved orders not yet filled/settled)
            reservations: list[dict] = []
            try:
                reservations = active_risk_reservations(exclude_ids=exclude_reservation_ids)
            except Exception as e:
                log.error("RISK_RESERVATIONS_FILE unreadable: %s", e)
                ledger_errors.append(f"risk_reservations unreadable ({e})")

            res_risk = sum(float(r.get("risk_rs") or 0.0) for r in reservations)
            res_val = sum(float(r.get("value_rs") or 0.0) for r in reservations)
            res_opt_prem = sum(float(r.get("value_rs") or 0.0) for r in reservations if r.get("asset") == "option")
            res_dirs = [str(r["direction"]) for r in reservations if r.get("direction") in ("CALL", "PUT")]
            for r in reservations:
                if r.get("asset") == "stock":
                    sec = NIFTY50_SECTORS.get(str(r.get("symbol") or ""), "Other")
                    sector_counts[sec] = sector_counts.get(sec, 0) + 1
                    sector_used_rs[sec] = sector_used_rs.get(sec, 0.0) + float(r.get("value_rs") or 0.0)
                    net_beta_rs += float(r.get("value_rs") or 0.0)

            exec_books = [v for v in books.values() if v.get("execution")]
            realised_exec = sum(v.get("realised_today_rs", 0.0) for v in exec_books)
            unreal_exec = sum(v.get("unrealised_rs", 0.0) for v in exec_books)
            open_risk_exec = sum(v.get("open_risk_rs", 0.0) for v in exec_books) + res_risk
            opt_prem_exec = sum(v.get("option_prem_rs", 0.0) for v in exec_books) + res_opt_prem
            used_exec = sum(v.get("used_rs", v.get("option_prem_rs", 0.0)) for v in exec_books) + res_val
            dirs = [d for v in exec_books for d in v.get("directions", ())] + res_dirs

            daily_pct_lim = min(float(PROD_SCALP_CONFIG["portfolio_daily_loss_pct"]), float(CFG.risk.daily_loss_limit_pct))
            open_pct_lim = min(float(PROD_SCALP_CONFIG["portfolio_max_open_risk_pct"]), float(CFG.risk.max_open_risk_pct))
            opt_pct_lim = float(PROD_SCALP_CONFIG["portfolio_max_option_prem_pct"])

            prac_bk = books.get("scalp_practice") or {}
            shad_bk = books.get("scalp_shadow") or {}
            return {
                "capital": cap,
                "lot_size": lot,
                "limits": {
                    "daily_loss_pct": daily_pct_lim,
                    "daily_loss_cap_rs": round(cap * daily_pct_lim / 100.0, 0),
                    "max_open_risk_pct": open_pct_lim,
                    "max_open_risk_rs": round(cap * open_pct_lim / 100.0, 0),
                    "max_option_prem_pct": opt_pct_lim,
                    "max_option_prem_rs": round(cap * opt_pct_lim / 100.0, 0),
                },
                "ledger_ok": len(ledger_errors) == 0,
                "ledger_errors": ledger_errors,
                "stale_open_scalp": stale_open_scalp,
                "reservations_count": len(reservations),
                "reserved_risk_rs": round(res_risk, 0),
                "reserved_value_rs": round(res_val, 0),
                "all_time_realised_rs": round(all_time_realised_rs, 0),
                "portfolio_equity_rs": round(cap + all_time_realised_rs + unreal_exec, 0),
                "change_vs_capital_rs": round(all_time_realised_rs + unreal_exec, 0),
                "change_vs_day_open_rs": round(realised_exec + unreal_exec, 0),
                "realised_today_rs": round(realised_exec, 0),
                "unrealised_rs": round(unreal_exec, 0),
                "net_today_rs": round(realised_exec + min(0.0, unreal_exec), 0),
                "paper_lab_all_time_rs": round(paper_lab_all_time_rs, 0),
                "paper_lab_today_rs": round(float(prac_bk.get("realised_today_rs") or 0.0) + float(shad_bk.get("realised_today_rs") or 0.0), 0),
                "paper_lab_unrealised_rs": round(float(prac_bk.get("unrealised_rs") or 0.0) + float(shad_bk.get("unrealised_rs") or 0.0), 0),
                "paper_lab_open_risk_rs": round(float(prac_bk.get("open_risk_rs") or 0.0) + float(shad_bk.get("open_risk_rs") or 0.0), 0),
                "paper_lab_option_prem_rs": round(float(prac_bk.get("option_prem_rs") or 0.0) + float(shad_bk.get("option_prem_rs") or 0.0), 0),
                "open_risk_rs": round(open_risk_exec, 0),
                "used_rs": round(used_exec, 0),
                "option_prem_rs": round(opt_prem_exec, 0),
                "net_beta_rs": round(net_beta_rs, 0),
                "net_beta_pct": round(net_beta_rs / max(cap, 1.0) * 100.0, 1),
                "sector_counts": sector_counts,
                "sector_used_rs": {k: round(v, 0) for k, v in sector_used_rs.items()},
                "call_exposure_count": dirs.count("CALL"),
                "put_exposure_count": dirs.count("PUT"),
                "books": books,
            }

    def check_entry(self, side: str, add_risk_rs: float, add_prem_rs: float,
                    scalp_engine=None, cfg=None, day: date | None = None,
                    book: str = "scalp", acquire_lock: bool = True) -> dict:
        try:
            lock_ctx = cross_process_risk_lock() if acquire_lock else contextlib.nullcontext()
        except RiskLockTimeoutError as e:
            return {"ok": False, "reasons": [str(e)], "exposure": {}}
        try:
            with lock_ctx, self._lock:
                cfg = cfg or PROD_SCALP_CONFIG
                exp = self.exposure(scalp_engine=scalp_engine, day=day)
                cap = exp["capital"]
                reasons = []

                if not exp.get("ledger_ok", True):
                    reasons.append("cross-book P&L ledger unreadable: " + "; ".join(exp.get("ledger_errors") or []))
                if KILL_FILE.exists():
                    reasons.append("global KILL SWITCH is active")
                if RISK_LOCK_FILE.exists():
                    reasons.append("global RISK LOCK is active")

                kill_chk = evaluate_book_kill_rules(book, M=(scalp_engine.M if scalp_engine else None))
                if kill_chk.get("killed"):
                    reasons.extend(kill_chk.get("reasons") or [])

                daily_pct = min(float(cfg["portfolio_daily_loss_pct"]), float(CFG.risk.daily_loss_limit_pct))
                max_daily_loss = -cap * daily_pct / 100.0
                if exp["net_today_rs"] <= max_daily_loss:
                    reasons.append(f"portfolio daily loss ₹{abs(exp['net_today_rs']):,.0f} breached ₹{abs(max_daily_loss):,.0f} ({daily_pct}%) limit")

                open_pct = min(float(cfg["portfolio_max_open_risk_pct"]), float(CFG.risk.max_open_risk_pct))
                max_open_risk = cap * open_pct / 100.0
                if exp["open_risk_rs"] + add_risk_rs > max_open_risk:
                    reasons.append(f"portfolio open risk ₹{exp['open_risk_rs'] + add_risk_rs:,.0f} > ₹{max_open_risk:,.0f} cap")

                max_opt_prem = cap * float(cfg["portfolio_max_option_prem_pct"]) / 100.0
                if exp["option_prem_rs"] + add_prem_rs > max_opt_prem:
                    reasons.append(f"option premium outlay ₹{exp['option_prem_rs'] + add_prem_rs:,.0f} > ₹{max_opt_prem:,.0f} cap")

                dir_cnt = exp["call_exposure_count"] if side == "CALL" else exp["put_exposure_count"]
                if side in ("CALL", "PUT") and dir_cnt >= int(cfg["max_directional_positions"]):
                    reasons.append(f"directional concentration: already holding {dir_cnt} {side} position(s) across books")

                ok = len(reasons) == 0
                if acquire_lock:
                    self.record_decision(book, side, ok, add_risk_rs, add_prem_rs)
                return {"ok": ok, "reasons": reasons, "exposure": exp}
        except RiskLockTimeoutError as e:
            return {"ok": False, "reasons": [str(e)], "exposure": {}}


RISK_BUDGET = SharedRiskBudget()


def portfolio_exposure(scalp_engine=None, day: date | None = None) -> dict:
    """Aggregate realised P&L, open risk-at-stop, option premium outlay, and directional concentration
    across ALL execution books via the shared RISK_BUDGET."""
    return RISK_BUDGET.exposure(scalp_engine=scalp_engine, day=day)


def portfolio_risk_check(side: str, add_risk_rs: float, add_prem_rs: float,
                         scalp_engine=None, cfg=None, day: date | None = None,
                         book: str = "scalp", acquire_lock: bool = True) -> dict:
    """Enforce portfolio-level loss, open-risk, option-premium, and directional concentration limits."""
    return RISK_BUDGET.check_entry(side, add_risk_rs, add_prem_rs, scalp_engine=scalp_engine,
                                   cfg=cfg, day=day, book=book, acquire_lock=acquire_lock)


# ---------------------------------------------------------------------------
# 9. BLOCKED-TRADE AUDIT LOG & DAILY RECONCILIATION ENGINE
# ---------------------------------------------------------------------------
def evaluate_strategy_kill_rules(M: dict | None, trades_df: pd.DataFrame | None = None,
                                 min_trades: int = 40, min_pf: float = 1.0,
                                 max_dd_mult: float = 1.5) -> dict:
    """Pre-set strategy kill rules: pause auto-signal execution if live/paper profit factor < 1.0
    after >= 40 trades, or if cumulative option-point drawdown exceeds 1.5x backtest holdout max DD."""
    if trades_df is None or trades_df.empty or "kind" not in trades_df.columns:
        return {"ok": True, "killed": False, "reasons": []}
    valid_m = pd.to_numeric(trades_df.get("valid", 1), errors="coerce").fillna(1).astype(int) == 1
    sig = trades_df[(trades_df["kind"] == "signal") & valid_m]
    if not len(sig):
        return {"ok": True, "killed": False, "reasons": []}
    pts = pd.to_numeric(sig["option_pts"], errors="coerce").dropna()
    reasons: list[str] = []
    if len(pts) >= min_trades:
        gains = float(pts[pts > 0].sum())
        losses = float(abs(pts[pts <= 0].sum()))
        pf = gains / losses if losses > 0 else (99.0 if gains > 0 else 0.0)
        if pf < min_pf:
            reasons.append(f"kill rule: profit factor {pf:.2f} < {min_pf:.2f} after {len(pts)} signal trades")
    bt_dd = abs(float(((M or {}).get("report") or {}).get("holdout", {}).get("max_dd_pts") or 0.0))
    if bt_dd > 5.0 and len(pts) >= 5:
        eq = np.cumsum(pts.to_numpy(float))
        live_dd = abs(float((eq - np.maximum.accumulate(np.r_[0.0, eq])[1:]).min()))
        if live_dd > max_dd_mult * bt_dd:
            reasons.append(f"kill rule: live drawdown -{live_dd:.1f}p > {max_dd_mult:.1f}x backtest max DD (-{bt_dd:.1f}p)")
    return {"ok": len(reasons) == 0, "killed": len(reasons) > 0, "reasons": reasons}


def _pnl_series_kill_eval(book_label: str, pnl_series: pd.Series, min_trades: int = 40,
                          min_pf: float = 1.0, max_dd_rs: float | None = None) -> dict:
    """Evaluate profit-factor and drawdown kill rules on a rupee P&L series for any execution book."""
    vals = pd.to_numeric(pnl_series, errors="coerce").dropna()
    if not len(vals):
        return {"ok": True, "killed": False, "reasons": [], "trades": 0}
    reasons: list[str] = []
    if len(vals) >= min_trades:
        gains = float(vals[vals > 0].sum())
        losses = float(abs(vals[vals <= 0].sum()))
        pf = gains / losses if losses > 0 else (99.0 if gains > 0 else 0.0)
        if pf < min_pf:
            reasons.append(f"kill rule ({book_label}): profit factor {pf:.2f} < {min_pf:.2f} after {len(vals)} trades")
    dd_cap = max_dd_rs if max_dd_rs is not None else (float(CFG.risk.capital) * float(CFG.risk.max_drawdown_pct) / 100.0 * 1.5)
    if dd_cap > 0 and len(vals) >= 5:
        eq = np.cumsum(vals.to_numpy(float))
        live_dd = abs(float((eq - np.maximum.accumulate(np.r_[0.0, eq])[1:]).min()))
        if live_dd > dd_cap:
            reasons.append(f"kill rule ({book_label}): cumulative drawdown ₹{live_dd:,.0f} > ₹{dd_cap:,.0f} limit")
    return {"ok": len(reasons) == 0, "killed": len(reasons) > 0, "reasons": reasons, "trades": int(len(vals))}


def evaluate_book_kill_rules(book: str, M: dict | None = None, min_trades: int = 40,
                             min_pf: float = 1.0, max_dd_mult: float = 1.5) -> dict:
    """Evaluate pre-set strategy kill rules across ANY execution book:
    `scalp` / `scalp_signal`, `swing_stocks`, `swing_options`, or `m5_advisor`."""
    from .scalp_engine import ScalpPaper
    b_norm = str(book or "scalp").lower()
    if b_norm in ("scalp", "scalp_signal", "signal"):
        return evaluate_strategy_kill_rules(M, ScalpPaper.trades(), min_trades=min_trades,
                                            min_pf=min_pf, max_dd_mult=max_dd_mult)
    if b_norm in ("swing_stocks", "swing_options"):
        if not TRADE_LOG.exists():
            return {"ok": True, "killed": False, "reasons": [], "trades": 0}
        try:
            tlog = pd.read_csv(TRADE_LOG)
            if tlog.empty:
                return {"ok": True, "killed": False, "reasons": [], "trades": 0}
            is_opt = tlog.get("asset", pd.Series([""] * len(tlog))).astype(str).eq("option") | \
                tlog["symbol"].astype(str).str.startswith("NIFTY ")
            sub = tlog[is_opt] if b_norm == "swing_options" else tlog[~is_opt]
            return _pnl_series_kill_eval(b_norm, sub["pnl"], min_trades=min_trades, min_pf=min_pf)
        except Exception as e:
            log.warning("Could not evaluate kill rules for %s: %s", b_norm, e)
            return {"ok": True, "killed": False, "reasons": [], "trades": 0}
    if b_norm in ("m5", "m5_advisor", "advisor"):
        if not M5_TRADES_FILE.exists():
            return {"ok": True, "killed": False, "reasons": [], "trades": 0}
        try:
            mdf = pd.read_csv(M5_TRADES_FILE)
            if mdf.empty:
                return {"ok": True, "killed": False, "reasons": [], "trades": 0}
            vmask = pd.to_numeric(mdf.get("valid", 1), errors="coerce").fillna(1).astype(int) == 1
            sub = mdf[vmask]
            if "rs" in sub.columns:
                pnl_s = pd.to_numeric(sub["rs"], errors="coerce")
            else:
                pnl_s = pd.to_numeric(sub["est_option_pts"], errors="coerce") * nifty_lot_size()
            return _pnl_series_kill_eval("m5_advisor", pnl_s, min_trades=min_trades, min_pf=min_pf)
        except Exception as e:
            log.warning("Could not evaluate kill rules for m5_advisor: %s", e)
            return {"ok": True, "killed": False, "reasons": [], "trades": 0}
    return {"ok": True, "killed": False, "reasons": [], "trades": 0}
def s1_log_blocked(row: dict):
    """Record every candidate scalp that had positive raw/model intent or manual attempt but was blocked."""
    try:
        BASE_DIR.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([row]).reindex(columns=BLOCKED_COLS).to_csv(
            S1_BLOCKED_FILE, mode="a", header=not S1_BLOCKED_FILE.exists(), index=False
        )
    except Exception as e:
        log.info("Blocked scalp log write failed: %s", e)


def s1_reconcile(day: date | None = None) -> dict:
    """Daily reconciliation report:
    1) Expected EV vs Realized paper P&L & slippage
    2) Predicted 1-minute direction vs Observed Nifty 1-minute movement
    3) Modelled option cost vs Actual recorded NSE option-chain spreads
    4) Blocked-trade reason breakdown."""
    from . import scalp as _sc
    from .context_filter import context_ab_summary
    from .scalp_engine import ScalpPaper
    day = day or today_ist()
    day_str = str(day)
    out: dict = {"date": day_str, "generated_at": datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S")}
    out["context_filter_ab"] = context_ab_summary()

    # 1) Expected vs Realized Paper P&L (Execution books: signal + manual)
    t_all = ScalpPaper.trades()
    t_day = t_all[t_all["entry_time"].astype(str).str[:10] == day_str] if len(t_all) else pd.DataFrame()
    exec_t = t_day[t_day["kind"].isin(["signal", "manual"])] if len(t_day) else pd.DataFrame()
    if len(exec_t):
        exp_ev = pd.to_numeric(exec_t["ev"], errors="coerce").fillna(0.0)
        real_pts = pd.to_numeric(exec_t["option_pts"], errors="coerce").fillna(0.0)
        real_rs = pd.to_numeric(exec_t["rs"], errors="coerce").fillna(0.0)
        slip = pd.to_numeric(exec_t.get("slippage_pts", pd.Series(dtype=float)), errors="coerce").dropna()
        out["pnl_reconcile"] = {
            "trades": int(len(exec_t)),
            "expected_pts_sum": round(float(exp_ev.sum()), 2),
            "realized_pts_sum": round(float(real_pts.sum()), 2),
            "ev_slippage_gap_pts": round(float((real_pts - exp_ev).mean()), 2),
            "realized_rs_sum": round(float(real_rs.sum()), 0),
            "avg_slippage_pts": round(float(slip.mean()), 2) if len(slip) else None,
        }
    else:
        out["pnl_reconcile"] = {"trades": 0, "expected_pts_sum": 0.0, "realized_pts_sum": 0.0,
                                "ev_slippage_gap_pts": None, "realized_rs_sum": 0.0, "avg_slippage_pts": None}

    # 2) Predicted vs Observed Nifty Movement (from scalp_log.csv joined with 1m history)
    pred_vs_obs: dict[str, Any] = {"logged_bars": 0, "matched_bars": 0, "dir_hit_pct": None, "mean_pred_prob_up": None}
    if _sc.S1_LOG_FILE.exists():
        try:
            lg = pd.read_csv(_sc.S1_LOG_FILE)
            lg_d = lg[lg["time"].astype(str).str[:10] == day_str]
            pred_vs_obs["logged_bars"] = int(len(lg_d))
            h1 = _sc.s1_history(_sc.S1_SYMS["nifty"])
            if len(lg_d) and h1 is not None and len(h1):
                h_day = h1[h1.index.astype(str).str[:10] == day_str]
                if len(h_day) >= 2:
                    px_map = {ts.strftime("%H:%M"): float(r.Close) for ts, r in h_day.iterrows()}
                    times = list(px_map.keys())
                    nxt_map = {times[i]: px_map[times[i + 1]] - px_map[times[i]] for i in range(len(times) - 1)}
                    hits = []
                    probs = []
                    for _, r in lg_d.iterrows():
                        hhmm = str(r.get("time", ""))[-5:]
                        if hhmm in nxt_map and nxt_map[hhmm] != 0:
                            p_up = float(r.get("p_up_1m", 0.5))
                            probs.append(p_up)
                            hits.append((p_up >= 0.5) == (nxt_map[hhmm] > 0))
                    if hits:
                        pred_vs_obs.update(matched_bars=len(hits),
                                           dir_hit_pct=round(100.0 * sum(hits) / len(hits), 1),
                                           mean_pred_prob_up=round(float(np.mean(probs)), 3))
        except Exception as e:
            log.warning("Movement reconciliation failed: %s", e)
    out["movement_reconcile"] = pred_vs_obs

    # 3) Option-Cost Estimate vs Actual Recorded NSE Quotes
    oc_file = OC_DIR / f"{day_str}.csv"
    model_cost = round(float(_sc.s1_cost_pts()), 2)
    if oc_file.exists():
        try:
            ocd = oc_read(oc_file)
            q_costs = pd.to_numeric(ocd["cost_pts"], errors="coerce").dropna()
            q_spreads = pd.to_numeric(ocd["spread_pts"], errors="coerce").dropna()
            out["cost_reconcile"] = {
                "quotes_recorded": int(len(q_costs)),
                "modelled_cost_pts": model_cost,
                "quoted_median_cost_pts": round(float(q_costs.median()), 2) if len(q_costs) else None,
                "quoted_p95_cost_pts": round(float(np.percentile(q_costs, 95)), 2) if len(q_costs) else None,
                "quoted_median_spread_pts": round(float(q_spreads.median()), 2) if len(q_spreads) else None,
                "cost_error_pts": round(float(q_costs.median()) - model_cost, 2) if len(q_costs) else None,
            }
        except Exception as e:
            log.warning("Cost reconciliation failed for %s: %s", oc_file, e)
            out["cost_reconcile"] = {"quotes_recorded": 0, "modelled_cost_pts": model_cost}
    else:
        out["cost_reconcile"] = {"quotes_recorded": 0, "modelled_cost_pts": model_cost}

    # 4) Blocked-Trade Reasons Breakdown (today + all-time so after-hours/weekend views aren't blank)
    blocked_summary: dict[str, int] = {}
    all_blocked_summary: dict[str, int] = {}
    total_blocked = 0
    all_blocked_total = 0
    if S1_BLOCKED_FILE.exists():
        try:
            bl = pd.read_csv(S1_BLOCKED_FILE)
            all_blocked_total = int(len(bl))
            if all_blocked_total and "primary_reason" in bl.columns:
                vc_all = bl["primary_reason"].astype(str).value_counts().head(5)
                all_blocked_summary = {str(k): int(v) for k, v in vc_all.items()}
            bl_d = bl[bl["time"].astype(str).str[:10] == day_str]
            total_blocked = int(len(bl_d))
            if total_blocked:
                vc = bl_d["primary_reason"].astype(str).value_counts()
                blocked_summary = {str(k): int(v) for k, v in vc.items()}
        except Exception as e:
            log.warning("Blocked-trade reconciliation failed: %s", e)
    out["blocked_trades"] = {
        "total": total_blocked,
        "by_reason": blocked_summary,
        "all_time_total": all_blocked_total,
        "all_time_by_reason": all_blocked_summary,
    }

    # 5) Paper vs Backtest Holdout Comparison (all-time valid execution scalps + shadow/practice fallback)
    M_saved = _sc.s1_load_saved() or {}
    bt_hold = ((M_saved.get("report") or {}).get("holdout")) or {}
    valid_exec = pd.DataFrame()
    shadow_prac = pd.DataFrame()
    if len(t_all):
        vmask = pd.to_numeric(t_all.get("valid", pd.Series(1, index=t_all.index)), errors="coerce").fillna(1).astype(int) == 1
        valid_exec = t_all[t_all["kind"].isin(["signal", "manual"]) & vmask]
        shadow_prac = t_all[t_all["kind"].isin(["shadow", "practice"]) & vmask]
    if len(valid_exec):
        p_pts = pd.to_numeric(valid_exec["option_pts"], errors="coerce").fillna(0.0)
        p_wins = p_pts[p_pts > 0]
        p_loss = p_pts[p_pts <= 0]
        p_days = max(1, len(set(valid_exec["entry_time"].astype(str).str[:10])))
        paper_stats: dict[str, Any] = {
            "trades": int(len(p_pts)),
            "win_pct": round(float((p_pts > 0).mean() * 100.0), 1),
            "avg_win_pts": round(float(p_wins.mean()), 2) if len(p_wins) else 0.0,
            "avg_loss_pts": round(float(p_loss.mean()), 2) if len(p_loss) else 0.0,
            "trades_per_day": round(len(p_pts) / p_days, 2),
        }
    else:
        paper_stats = {"trades": 0, "win_pct": None, "avg_win_pts": None, "avg_loss_pts": None, "trades_per_day": 0.0}
    sp_pts = pd.to_numeric(shadow_prac["option_pts"], errors="coerce").fillna(0.0) if len(shadow_prac) else pd.Series(dtype=float)
    out["paper_vs_backtest"] = {
        "paper": paper_stats,
        "shadow_practice": {
            "trades": int(len(sp_pts)),
            "win_pct": round(float((sp_pts > 0).mean() * 100.0), 1) if len(sp_pts) else None,
        },
        "paper_breakdown": scalp_trade_breakdown(valid_exec),
        "backtest_holdout": {
            "trades": int(bt_hold.get("trades") or 0),
            "win_pct": bt_hold.get("win_pct"),
            "avg_pts": bt_hold.get("avg_pts"),
            "trades_per_day": bt_hold.get("per_day"),
            "profit_factor": bt_hold.get("profit_factor"),
        },
    }
    # 6) Point 9 & Point 13: Live India VIX Jump vs Chain Put IV Parity + Profit-Capture % Audit
    iv_proxy: dict[str, Any] = {"bars_with_both": 0, "corr": None, "spike_agreement_pct": None, "latest_vix_jump_pct": None, "latest_put_iv_jump": None}
    if _sc.S1_LOG_FILE.exists():
        try:
            lg_iv = pd.read_csv(_sc.S1_LOG_FILE)
            if "vix_jump_30m_pct" in lg_iv.columns and "put_iv_jump_30m" in lg_iv.columns:
                vj_s = pd.to_numeric(lg_iv["vix_jump_30m_pct"], errors="coerce")
                pj_s = pd.to_numeric(lg_iv["put_iv_jump_30m"], errors="coerce")
                both_m = vj_s.notna() & pj_s.notna()
                if both_m.any():
                    vj_v = vj_s[both_m].to_numpy(float)
                    pj_v = pj_s[both_m].to_numpy(float)
                    corr_v = round(float(np.corrcoef(vj_v, pj_v)[0, 1]), 3) if len(vj_v) >= 3 and np.std(vj_v) > 0 and np.std(pj_v) > 0 else None
                    spk_agree = round(float(np.mean((vj_v >= 1.0) == (pj_v >= 0.6)) * 100.0), 1)
                    iv_proxy.update(
                        bars_with_both=int(len(vj_v)),
                        corr=corr_v,
                        spike_agreement_pct=spk_agree,
                        latest_vix_jump_pct=round(float(vj_v[-1]), 2),
                        latest_put_iv_jump=round(float(pj_v[-1]), 2),
                    )
        except Exception as e:
            log.debug("VIX vs Put IV proxy audit skipped: %s", e)
    out["iv_proxy_reconcile"] = iv_proxy

    cap_summary: dict[str, Any] = {
        "measured_trades": 0,
        "capture_pct": None,
        "realised_pos_rs": 0.0,
        "peak_available_rs": 0.0,
        "scope": "execution",
    }
    cap_source_df = valid_exec
    if not (len(valid_exec) and "peak_rs" in valid_exec.columns and pd.to_numeric(valid_exec["peak_rs"], errors="coerce").notna().any()):
        if len(shadow_prac) and "peak_rs" in shadow_prac.columns and pd.to_numeric(shadow_prac["peak_rs"], errors="coerce").notna().any():
            cap_source_df = shadow_prac
            cap_summary["scope"] = "shadow_practice"
    if len(cap_source_df) and "peak_rs" in cap_source_df.columns:
        pk_c = pd.to_numeric(cap_source_df["peak_rs"], errors="coerce")
        rs_c = pd.to_numeric(cap_source_df["rs"], errors="coerce").fillna(0.0)
        m_pk = pk_c.notna()
        if m_pk.any():
            pos_real = float(rs_c[m_pk & (rs_c > 0)].sum())
            pk_tot = float(np.maximum(pk_c[m_pk].clip(lower=0.0), rs_c[m_pk].clip(lower=0.0)).sum())
            cap_summary.update(
                measured_trades=int(m_pk.sum()),
                realised_pos_rs=round(pos_real, 0),
                peak_available_rs=round(pk_tot, 0),
                capture_pct=round(100.0 * pos_real / pk_tot, 1) if pk_tot > 0 else 0.0,
            )
    out["profit_capture"] = cap_summary
    return out


def s1_reconcile_text(R: dict) -> str:
    """Human-readable CLI reconciliation report."""
    P = R["pnl_reconcile"]
    M = R["movement_reconcile"]
    C = R["cost_reconcile"]
    B = R["blocked_trades"]
    IV = R.get("iv_proxy_reconcile") or {}
    CP = R.get("profit_capture") or {}
    hit_s = f"{M['dir_hit_pct']}%" if M["dir_hit_pct"] is not None else "n/a"
    gap_s = f"{P['ev_slippage_gap_pts']:+.2f}" if P["ev_slippage_gap_pts"] is not None else "n/a"
    cap_s = f"{CP['capture_pct']}% ({CP['measured_trades']} trades)" if CP.get("capture_pct") is not None else "n/a (0 measured)"
    iv_s = (
        f"{IV['bars_with_both']} bars (spike match {IV['spike_agreement_pct']}%, corr {IV['corr']})"
        if IV.get("bars_with_both")
        else "0 live bars logged yet"
    )
    lines = [
        f"DAILY RECONCILIATION REPORT  ({R['date']}, generated {R['generated_at']})",
        f"  1. Paper P&L vs EV   : {P['trades']} execution trades | expected {P['expected_pts_sum']:+.2f}p vs "
        f"realized {P['realized_pts_sum']:+.2f}p (gap {gap_s}p, net Rs {P['realized_rs_sum']:+,.0f})",
        f"  2. Move Forecast     : {M['logged_bars']} logged bars, {M['matched_bars']} matched 1m outcomes | "
        f"1m hit rate {hit_s}",
        f"  3. Option Cost Audit : modelled {C['modelled_cost_pts']}p vs quoted median "
        f"{C.get('quoted_median_cost_pts', 'n/a')}p (p95 {C.get('quoted_p95_cost_pts', 'n/a')}p across {C['quotes_recorded']} snapshots)",
        f"  4. Blocked Candidates: {B['total']} blocked"
        + (" -> " + ", ".join(f"{k}: {v}" for k, v in B["by_reason"].items()) if B["by_reason"] else ""),
        f"  5. Profit Capture %  : {cap_s} (realised Rs {CP.get('realised_pos_rs', 0):,.0f} vs peak Rs {CP.get('peak_available_rs', 0):,.0f})",
        f"  6. VIX vs Put-IV Log : {iv_s}",
    ]
    return "\n".join(lines)
