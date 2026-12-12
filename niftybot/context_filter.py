"""Scalp tick management (exits, trails, reversal/dead-money rules), server ticket gates, live gate stack, live
close settlement and trade persistence. The LLM context analyst lives in `context_analyst.py` (re-exported here).

Tick exits remain 100% deterministic in sub-millisecond Python."""
from __future__ import annotations

import logging
import math
import os
import time
from datetime import datetime
from datetime import time as dtime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, cast

import pandas as pd

from . import config as _cfg

# The LLM context analyst moved to context_analyst.py; these names are re-exported for older imports.
from .context_analyst import (
    _EVENTS_MEM_CACHE,  # noqa: F401
    ANALYST_SYSTEM_PROMPT,  # noqa: F401
    CLAUDE_CLI_SEARCH_PATHS,  # noqa: F401
    DEFAULT_ANTHROPIC_MODEL,  # noqa: F401
    HEAVYWEIGHTS,  # noqa: F401
    S1_CONTEXT_AUDIT_FILE,  # noqa: F401
    AsyncContextFilter,  # noqa: F401
    ContextVerdictModel,  # noqa: F401
    _extract_json_object,  # noqa: F401
    build_context_inputs,  # noqa: F401
    call_anthropic_analyst,  # noqa: F401
    call_claude_code_analyst,  # noqa: F401
    context_ab_summary,  # noqa: F401
    deterministic_context_analyst,  # noqa: F401
    enforce_context_hard_rules,  # noqa: F401
    evaluate_microstructure_gates,  # noqa: F401
    extract_engine_context_inputs,  # noqa: F401
    record_context_audit,  # noqa: F401
    resolve_claude_cli_bin,  # noqa: F401
    resolve_context_filter_mode,  # noqa: F401
    resolve_llm_backend,  # noqa: F401
    upcoming_event_within,  # noqa: F401
)
from .governance import (
    PROD_SCALP_CONFIG,
    is_nse_trading_session,
    s1_config_fingerprint,
    s1_feed_gate,
    s1_quote_gate,
    s1_sim_option_pnl,
)
from .portfolio_risk import evaluate_book_kill_rules, portfolio_exposure, portfolio_risk_check
from .scalp import s1_cost_pts
from .sizing import nifty_lot_size

log = logging.getLogger("nifty50_bot")



def estimate_reversal_risk(
    pos: Dict[str, Any],
    price: float,
    flow_pub: Optional[Dict[str, Any]] = None,
    vwap: Optional[float] = None,
) -> Dict[str, Any]:
    """Point 10 & 11: EWMA-smoothed microstructure & MFE-path reversal probability estimator.
    Smooths noisy single-tick OBI (`_obi_ewma`), uses timeframe-matched cash flow (`5m` on >=5m bars),
    scales VWAP tolerance by ATR, and estimates reversal probability `prob` in `[0, 1]`."""
    sg = int(pos.get("sg", 1))
    pos_tf_m = int(pos.get("tf_min") or 1)
    atr_pts = max(4.0, float(pos.get("atr_pts") or 10.0))
    fl = flow_pub or {}
    flips: List[str] = []

    raw_obi = fl.get("obi")
    obi_eff: Optional[float] = None
    if raw_obi is not None:
        raw_v = float(raw_obi)
        prev_ewma = pos.get("_obi_ewma")
        obi_eff = raw_v if prev_ewma is None else (0.45 * raw_v + 0.55 * float(prev_ewma))
        pos["_obi_ewma"] = round(obi_eff, 4)
        if (sg > 0 and obi_eff <= -0.18) or (sg < 0 and obi_eff >= 0.18):
            flips.append(f"futures depth flipped ({obi_eff:+.2f})")

    win_key = "5m" if pos_tf_m >= 5 else "1m"
    w_flow = ((fl.get("windows") or {}).get(win_key) or (fl.get("windows") or {}).get("1m") or {})
    b_sh = w_flow.get("buy_share")
    if b_sh is not None:
        if (sg > 0 and float(b_sh) <= 0.35) or (sg < 0 and float(b_sh) >= 0.65):
            flips.append(f"{win_key} cash flow dried up ({float(b_sh)*100:.0f}% buy)")

    use_vwap = vwap if vwap is not None else pos.get("entry_vwap")
    vwap_tol = max(2.5, 0.25 * atr_pts) if pos_tf_m >= 5 else 2.5
    vwap_gap = sg * (price - float(use_vwap)) if use_vwap is not None else None
    if use_vwap and pos.get("entry_on_vwap_side") and vwap_gap is not None and vwap_gap <= -vwap_tol:
        flips.append("lost session VWAP")

    # Continuous logistic giveback-hazard model over smoothed OBI, flow share, VWAP loss, and MFE pullback
    logit = -1.35
    if obi_eff is not None:
        adv_obi = -sg * obi_eff
        logit += float(max(-0.8, min(1.8, adv_obi * 4.2)))
    if b_sh is not None:
        dir_buy = float(b_sh) if sg > 0 else (1.0 - float(b_sh))
        logit += float(max(-0.8, min(1.8, (0.50 - dir_buy) * 5.5)))
    if use_vwap and pos.get("entry_on_vwap_side") and vwap_gap is not None:
        logit += float(max(-0.5, min(1.4, (-vwap_gap / max(vwap_tol, 1.0)) * 0.85)))
    pts_now = sg * (price - float(pos.get("entry", price)))
    mfe_now = max(0.0, float(pos.get("mfe_pts", 0.0)), pts_now)
    if mfe_now >= 0.5 * atr_pts:
        giveback_ratio = max(0.0, mfe_now - pts_now) / max(mfe_now, atr_pts)
        logit += float(min(1.2, giveback_ratio * 1.6))
    prob = 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, logit))))
    pos["reversal_prob"] = round(prob, 3)
    return {"flips": flips, "prob": round(prob, 3), "obi_ewma": obi_eff, "vwap_tol": round(vwap_tol, 2)}


def detect_tick_reversal(
    pos: Dict[str, Any],
    price: float,
    flow_pub: Optional[Dict[str, Any]] = None,
    vwap: Optional[float] = None,
    in_good_profit: bool = False,
) -> Tuple[bool, List[str]]:
    """Deterministic microstructure reversal detector (runs in <0.05 ms on ticks, zero LLM).
    Uses EWMA-smoothed OBI, timeframe-scaled cash flow (`5m` on >=5m bars), and ATR-scaled VWAP tolerance."""
    if not flow_pub and vwap is None:
        return False, []
    est = estimate_reversal_risk(pos, price, flow_pub=flow_pub, vwap=vwap)
    flips = est["flips"]
    needed = 1 if in_good_profit else 2
    return (len(flips) >= needed or est["prob"] >= (0.68 if in_good_profit else 0.78)), flips


def _momentum_supports_runner(pos: Dict[str, Any], flow_pub: Optional[Dict[str, Any]]) -> bool:
    """True when order-book imbalance, 1m/5m buyer flow, or minute re-score still strongly favours holding past target."""
    if pos.get("let_winner_run"):
        return True
    if not flow_pub:
        return False
    sg = int(pos.get("sg", 1))
    obi = pos.get("_obi_ewma") if pos.get("_obi_ewma") is not None else flow_pub.get("obi")
    if obi is not None and sg * float(obi) >= 0.12:
        return True
    win_k = "5m" if int(pos.get("tf_min") or 1) >= 5 else "1m"
    b_sh = ((flow_pub.get("windows") or {}).get(win_k) or (flow_pub.get("windows") or {}).get("1m") or {}).get("buy_share")
    if b_sh is not None and ((sg > 0 and float(b_sh) >= 0.58) or (sg < 0 and float(b_sh) <= 0.42)):
        return True
    return False


def manage_scalp_tick(
    pos: Dict[str, Any],
    price: float,
    now: datetime,
    delta: float = 0.5,
    trail: bool = True,
    realistic: bool = False,
    chain_pub: Optional[Dict[str, Any]] = None,
    flow_pub: Optional[Dict[str, Any]] = None,
    vwap: Optional[float] = None,
) -> Tuple[Optional[str], float, float]:
    """Deterministic tick-by-tick position manager (Items #7-#10, #12-#13, #16-#17):
    1. Primary ATR/trailed price stop (`stop` / `trail_stop`) + aligned rupee hard backstop (`rupee_stop`).
    2. `target` checked BEFORE `exit_reversal` (#16), converting into a `20%`-giveback runner when momentum agrees (#9).
    3. 1R breakeven+costs lock & 1.2xATR Chandelier stop (#8) + 1xATR scaled tiered profit trail (40%->30%->20%) (#7).
    4. Profit-dependent reversal exit (1-of-3 when in good profit, 2-of-3 near breakeven) (#12).
    5. 180s dead-money scratch & profitable-runner time extension (#10)."""
    sg = int(pos["sg"])
    pos["last_spot_px"] = float(price)
    # A fresh broker LTP for the HELD contract beats the chain's ATM quote (ATM may no longer be our strike).
    broker_quote_fresh = 0.0 <= time.time() - float(pos.get("live_opt_ltp_wall") or 0.0) <= 5.0
    if chain_pub and not chain_pub.get("cached") and not broker_quote_fresh:
        raw_bid = chain_pub.get("ce_bid" if pos.get("side") == "CALL" else "pe_bid") or chain_pub.get(
            "ce" if pos.get("side") == "CALL" else "pe"
        )
        if raw_bid and float(raw_bid) > 0:
            pos["live_opt_bid"] = round(float(raw_bid), 2)
    pts = sg * (price - float(pos["entry"]))
    pos["mfe_pts"] = max(float(pos.get("mfe_pts", 0.0)), pts)
    pos["mae_pts"] = min(float(pos.get("mae_pts", 0.0)), pts)

    if realistic:
        sim = s1_sim_option_pnl(pos, float(price), now, None, chain_pub)
        opt_pts = float(sim["option_pts"])
    else:
        use_d = float(pos.get("delta", delta))
        opt_pts = use_d * pts - float(pos["cost"])
        if chain_pub and not chain_pub.get("cached") and pos.get("live_opt_bid") and pos.get("premium"):
            opt_pts = round(float(pos["live_opt_bid"]) - float(pos["premium"]) - float(pos["cost"]), 2)

    lot = int(nifty_lot_size())
    net_rs = round(opt_pts * lot * int(pos["lots"]), 0)
    peak_rs = max(float(pos.get("peak_net_rs", -1e9)), net_rs)
    pos["peak_net_rs"] = peak_rs
    peak_opt = max(float(pos.get("peak_opt_pts", -1e9)), opt_pts)
    pos["peak_opt_pts"] = peak_opt

    from . import simple_exit

    if simple_exit.applies(pos):
        # Real-money scalp on the simple exit: fixed stop, trail and time limit only (see simple_exit.py).
        why_s = simple_exit.tick(pos, float(price), now)
        backstop_rs = 1.5 * max(float(pos.get("risk_rs") or 0.0), 1.0)
        if why_s is None and float(pos.get("risk_rs") or 0.0) > 0 and net_rs <= -backstop_rs:
            why_s = "rupee_stop"
        return why_s, net_rs, opt_pts

    max_loss_rs = float(PROD_SCALP_CONFIG["max_position_loss_rs"])
    # Item #17: ATR stop is primary; rupee backstop scales cleanly with planned `risk_rs` when multi-lot,
    # and caps tighter on 1-lot Angel One real trades so IV spikes cannot turn a 1-lot scalp into a Rs 2,000 wipeout.
    planned_risk_rs = float(pos.get("risk_rs") or 0.0)
    pos_lots_n = max(1, int(pos.get("lots") or 1))
    is_live_pos = bool(pos.get("live_opened"))
    if is_live_pos and pos_lots_n == 1 and planned_risk_rs > 0:
        hard_loss_cap_rs = min(max_loss_rs, max(1100.0, round(planned_risk_rs * 1.25, 0)))
    elif is_live_pos and pos_lots_n > 1:
        hard_loss_cap_rs = max(max_loss_rs * pos_lots_n, round(planned_risk_rs * 1.15, 0)) if planned_risk_rs > 0 else (max_loss_rs * pos_lots_n)
    else:
        hard_loss_cap_rs = max(max_loss_rs, round(planned_risk_rs * 1.15, 0)) if planned_risk_rs > 0 else max_loss_rs
    atr_pts = float(pos.get("atr_pts") or 0.0)
    use_d_eff = float(pos.get("delta", delta))
    be_buf = float(pos["cost"]) / max(use_d_eff, 0.25) + 0.5
    is_5m_pos = int(pos.get("tf_min") or 1) == 5
    lot_rs_scale = max(1.0, pos_lots_n / 2.0) if (is_5m_pos and atr_pts > 0 and pos_lots_n > 2) else 1.0
    trail_arm_rs = float(PROD_SCALP_CONFIG["trail_arm_net_rs"]) * lot_rs_scale
    trail_step_rs = float(PROD_SCALP_CONFIG["trail_step_rs"]) * lot_rs_scale

    if trail and peak_rs >= trail_arm_rs:
        pos["trailed"] = True
        pos["rupee_trailed"] = True

    # 4-Tier Option Profit-Lock Shield (Live + Practice playbooks):
    # - Tier 0 (+4.0 net opt pts, ~Rs 260/lot): stop to breakeven + costs (10-Dec: 10 of 86 practice trades peaked
    #   Rs 200-700/lot and still closed red; this alone turns them into scratches)
    #   Tier 0b (11-Dec): from +4.5 net opt pts lock +1.0 pt instead of breakeven (a 10:24 PUT peaked ~+4.9 pts =
    #   Rs 1,600 on 5L and still closed -Rs 162 on the breakeven stop)
    # - Tier 1 (+6.0 net opt pts, ~+Rs 1,950 on 5L): lock +1.25 net opt pts so green scalps never turn red
    # - Tier 2 (+8.5 net opt pts): lock max(2.5, 42% of peak_opt)
    # - Tier 3 (+14.0 net opt pts): lock max(2.5, 58% of peak_opt)
    live_1lot_opt_floor: Optional[float] = None
    is_shield_book = is_live_pos or str(pos.get("kind") or "") == "practice"
    if trail and is_shield_book and peak_opt >= 4.0:
        pos["trailed"] = True
        pos["one_lot_shield_armed"] = True
        if peak_opt < 4.5:
            live_1lot_opt_floor = 0.0          # Tier 0: breakeven after costs
        elif peak_opt < 6.0:
            live_1lot_opt_floor = 1.0          # Tier 0b: bank a small profit once +4.5 pts has been seen
        elif peak_opt >= 14.0:
            live_1lot_opt_floor = round(max(2.5, 0.58 * peak_opt), 2)
        elif peak_opt >= 8.5:
            live_1lot_opt_floor = round(max(2.5, 0.42 * peak_opt), 2)
        else:
            live_1lot_opt_floor = 1.25
        shield_spot = round(float(pos["entry"]) + sg * (be_buf + live_1lot_opt_floor / max(use_d_eff, 0.30)), 2)
        if sg * (shield_spot - float(pos["stop"])) > 0:
            pos["stop"] = shield_spot
            pos["stop_from_profit_trail"] = True

    # Item #8 & Point 7: Move to breakeven + costs at 1R (`stop_pts`, or 0.75*ATR early shield on 5m) and ratchet `pos['stop']` along
    # the tiered ATR giveback trail so broker SL-L tracks `pos['stop']` continuously
    if trail and pos.get("target_pts", 0) > 0:
        tgt_pts = float(pos["target_pts"])
        stop_r = abs(float(pos.get("stop_pts") or (float(pos["entry"]) - float(pos.get("init_stop", pos["stop"])))))
        eff_atr = atr_pts if atr_pts > 0 else (max(4.0, stop_r / 1.5) if stop_r > 0 else 0.0)
        if eff_atr > 0 and stop_r > 0:
            be_arm_spot = (
                min(max(stop_r, be_buf), min(max(0.55 * eff_atr, be_buf + 2.0), be_buf + 13.5))
                if is_5m_pos
                else max(stop_r, be_buf)
            )
            early_5m_opt_be = is_5m_pos and peak_opt >= 8.0 and float(pos["mfe_pts"]) >= be_buf + 2.0
            if pos["mfe_pts"] >= be_arm_spot or early_5m_opt_be:
                base_lock = (be_buf + 2.0) if is_5m_pos else be_buf
                lock_pts = (
                    max(base_lock, pos["mfe_pts"] - (0.85 if is_5m_pos else 1.2) * eff_atr)
                    if pos["mfe_pts"] >= max((1.1 if is_5m_pos else 1.5) * stop_r, base_lock + (0.85 if is_5m_pos else 1.2) * eff_atr)
                    else base_lock
                )
                new_stop = round(float(pos["entry"]) + sg * lock_pts, 2)
                if sg * (new_stop - float(pos["stop"])) > 0:
                    pos["stop"] = new_stop
                    pos["stop_from_profit_trail"] = bool(is_5m_pos and lock_pts > be_buf + 1.0)
                    pos["trailed"] = True
        elif pos["mfe_pts"] >= 0.65 * tgt_pts:
            lock_pts = max(be_buf, pos["mfe_pts"] - 0.45 * tgt_pts) if pos["mfe_pts"] >= 0.75 * tgt_pts else be_buf
            new_stop = round(float(pos["entry"]) + sg * lock_pts, 2)
            if sg * (new_stop - float(pos["stop"])) > 0:
                pos["stop"] = new_stop
                pos["stop_from_profit_trail"] = False
                pos["trailed"] = True

    # Item #7 & #12: Scaled ATR profit trail with tiered giveback (35%->25%->20% on 5m; 40%->30%->20% on 1m), incorporating live-bid peak_opt
    atr_opt = max(0.5, use_d_eff * atr_pts) if atr_pts > 0 else 0.0
    if trail and atr_pts > 0:
        trail_arm_spot = (
            min(max(0.75 * atr_pts, be_buf + 0.30 * atr_pts), be_buf + 18.0)
            if is_5m_pos
            else max(1.0 * atr_pts, be_buf + 0.4 * atr_pts)
        )
        eff_mfe_spot = max(float(pos["mfe_pts"]), (peak_opt + float(pos["cost"])) / max(use_d_eff, 0.25)) if peak_opt > 0 else float(pos["mfe_pts"])
        min_peak_opt = min(11.0, max(0.60, 0.28 * atr_opt)) if is_5m_pos else max(0.75, 0.35 * atr_opt)
        if eff_mfe_spot >= trail_arm_spot and peak_opt >= min_peak_opt:
            pos["scaled_trailed"] = True
            pos["trailed"] = True
            gb_spot = (
                0.20
                if (pos.get("target_trailed") or pos.get("time_extended") or pos.get("rev_tightened") or eff_mfe_spot >= (2.5 if is_5m_pos else 3.5) * atr_pts)
                else ((0.25 if is_5m_pos else 0.30) if eff_mfe_spot >= (1.5 if is_5m_pos else 2.0) * atr_pts else (0.35 if is_5m_pos else 0.40))
            )
            cost_spot = float(pos["cost"]) / max(use_d_eff, 0.25)
            trail_floor_spot = round(
                float(pos["entry"]) + sg * max(be_buf, float(pos["mfe_pts"]) * (1.0 - gb_spot) + gb_spot * cost_spot), 2
            )
            if sg * (trail_floor_spot - float(pos["stop"])) > 0:
                pos["stop"] = trail_floor_spot
                pos["stop_from_profit_trail"] = True

    # Item #16 & #9: Check primary stops & full target BEFORE intermediate staged partial or reversal/dead-money
    # so an instant full-target fill closes cleanly in one order rather than splitting into two same-tick orders!
    if sg * (price - float(pos["stop"])) <= 0:
        if pos.get("stop_from_profit_trail") and pts > 0:
            return "profit_trail", net_rs, opt_pts
        return ("trail_stop" if pos.get("trailed") and pts > 0 else "stop"), net_rs, opt_pts
    if live_1lot_opt_floor is not None and opt_pts <= live_1lot_opt_floor:
        return ("breakeven_lock" if live_1lot_opt_floor <= 0.0 else "profit_trail"), net_rs, opt_pts
    if net_rs <= -hard_loss_cap_rs:
        return "rupee_stop", net_rs, opt_pts

    if sg * (price - float(pos["target"])) >= 0 and not pos.get("target_trailed"):
        if trail and atr_pts > 0 and _momentum_supports_runner(pos, flow_pub):
            pos["target_trailed"] = True
            pos["scaled_trailed"] = True
            pos["trailed"] = True
            tgt_lock = round(float(pos["entry"]) + sg * (0.75 * float(pos["target_pts"])), 2)
            if sg * (tgt_lock - float(pos["stop"])) > 0:
                pos["stop"] = tgt_lock
                pos["stop_from_profit_trail"] = False
        else:
            return "target", net_rs, opt_pts

    # Point 8: Automatic staged profit booking (`50%` at `max(1.5*ATR, 1.15*stop)`, remainder trails with breakeven+cost lock)
    stop_r_part = abs(float(pos.get("stop_pts") or (float(pos["entry"]) - float(pos.get("init_stop", pos["stop"])))))
    if trail and not pos.get("auto_partial_done") and atr_pts > 0 and stop_r_part > 0:
        partial_trig_pts = max(1.5 * atr_pts, 1.15 * stop_r_part)
        if pos["mfe_pts"] >= partial_trig_pts and pts > 0:
            from .scalp_v4 import apply_open_position_action

            partial_row, _ = apply_open_position_action(
                "auto_book_50pct", pos, float(price), now, lot, opt_pts, 0.0
            )
            if partial_row is not None:
                pos.setdefault("_pending_partial_rows", []).append(partial_row)
            opt_pts = float(s1_sim_option_pnl(pos, float(price), now, None, chain_pub)["option_pts"]) if realistic else (
                float(pos.get("delta", delta)) * pts - float(pos["cost"])
            )
            net_rs = round(opt_pts * lot * int(pos["lots"]), 0)

    if trail and pos.get("scaled_trailed") and atr_opt > 0 and peak_opt > 0:
        giveback = (
            0.20
            if (pos.get("target_trailed") or pos.get("time_extended") or pos.get("rev_tightened") or peak_opt >= (2.5 if is_5m_pos else 3.5) * atr_opt)
            else ((0.25 if is_5m_pos else 0.30) if peak_opt >= (1.5 if is_5m_pos else 2.0) * atr_opt else (0.35 if is_5m_pos else 0.40))
        )
        if opt_pts <= max(0.15, peak_opt * (1.0 - giveback)):
            return "profit_trail", net_rs, opt_pts
    elif trail and peak_rs >= trail_arm_rs and net_rs <= (peak_rs - trail_step_rs):
        return "rupee_trail", net_rs, opt_pts

    held_sec = 0.0
    try:
        et = datetime.strptime(str(pos["entry_time"]), "%Y-%m-%d %H:%M:%S").replace(tzinfo=_cfg.IST)
        held_sec = max(0.0, (now - et).total_seconds())
    except Exception:
        held_sec = 0.0

    # Points 10 & 11: Per-timeframe reversal start, persistence window, giveback-tightening on initial spike, & 2-bar dead-money
    pos_tf_m = int(pos.get("tf_min") or 1)
    rev_min_sec = 900.0 if pos_tf_m >= 15 else (60.0 if pos_tf_m >= 5 else 20.0)
    rev_persist_sec = 30.0 if pos_tf_m >= 15 else (15.0 if pos_tf_m >= 5 else 8.0)
    dead_min_sec = float(2 * pos_tf_m * 60) if pos_tf_m >= 5 else float(PROD_SCALP_CONFIG["dead_money_sec"])

    if held_sec >= rev_min_sec and (flow_pub is not None or vwap is not None):
        gp_rs_thr = 600.0 * max(1, pos_lots_n) if pos_lots_n > 2 else 600.0
        good_profit = bool((atr_pts > 0 and opt_pts >= max(1.5, 0.5 * atr_opt)) or net_rs >= gp_rs_thr)
        rev_hit, rev_flips = detect_tick_reversal(pos, price, flow_pub=flow_pub, vwap=vwap, in_good_profit=good_profit)
        now_ep_t = now.timestamp()
        if rev_hit:
            since_t = pos.get("_rev_since_ts")
            if since_t is None:
                pos["_rev_since_ts"] = now_ep_t
                since_t = now_ep_t
            persisted_s = max(0.0, now_ep_t - float(since_t))
            if good_profit and persisted_s < rev_persist_sec:
                # Point 10: On a noisy spike while in good profit, tighten giveback to 20% instead of panic-closing!
                if trail:
                    pos["rev_tightened"] = True
                    pos["scaled_trailed"] = True
                    pos["trailed"] = True
                    cost_sp_t = float(pos["cost"]) / max(use_d_eff, 0.25)
                    tight_stop = round(
                        float(pos["entry"]) + sg * max(be_buf, float(pos["mfe_pts"]) * 0.80 + 0.20 * cost_sp_t), 2
                    )
                    if sg * (price - tight_stop) < 1.5:
                        tight_stop = round(price - sg * 1.5, 2)
                    if sg * (tight_stop - float(pos["stop"])) > 0:
                        pos["stop"] = tight_stop
                        pos["stop_from_profit_trail"] = True
                elif len(rev_flips) >= 2:
                    return "exit_reversal", net_rs, opt_pts
            elif not good_profit and pos_tf_m >= 5 and persisted_s < 8.0 and len(rev_flips) < 3:
                pass
            else:
                return "exit_reversal", net_rs, opt_pts
        elif float(pos.get("reversal_prob", 0.0)) < 0.45:
            pos["_rev_since_ts"] = None

    # Failed-impulse fast scratch on 5m+: a trade that never went our way and is already well against us is cut early.
    # From half a bar (>= 2 min) a stricter 0.40x ATR adverse move is required; from one full bar the 0.32x ATR rule.
    # (Previously checked only after the full bar: 9-Dec 15:00 PUT was already -14.65 pts when it was cut.)
    fi_full_sec = float(pos_tf_m * 60)
    fi_early_sec = max(120.0, 0.5 * fi_full_sec)
    if realistic and pos_tf_m >= 5 and atr_pts > 0 and held_sec >= fi_early_sec:
        fi_adverse = 0.32 if held_sec >= fi_full_sec else 0.40
        if (
            pts <= -fi_adverse * atr_pts
            and float(pos.get("mfe_pts", 0.0)) < 0.22 * atr_pts
            and float(pos.get("peak_opt_pts", 0.0)) <= 1.8
            and net_rs < 0
        ):
            return "failed_impulse_scratch", net_rs, opt_pts

    if realistic and atr_pts > 0 and held_sec >= dead_min_sec:
        if pos["mfe_pts"] < float(PROD_SCALP_CONFIG["dead_money_min_atr_frac"]) * atr_pts and net_rs < 0:
            return "dead_money_scratch", net_rs, opt_pts

    if now.time() >= dtime(15, 25) and str(pos.get("entry_time", ""))[11:19] < "15:25:00":
        return "market closing", net_rs, opt_pts

    # Point 8: At `exit_by`, if net P&L > 0 and continuation EV >= 0, lock stop to breakeven + costs and extend time!
    now_s = now.strftime("%Y-%m-%d %H:%M:%S")
    if now_s >= str(pos["exit_by"]):
        hard_by = str(pos.get("hard_exit_by") or "")
        cont_ev_ok = float(pos.get("live_cont_ev", pos.get("cont_ev", 0.0))) >= 0.0
        if trail and net_rs > 0 and pts > be_buf and cont_ev_ok and hard_by and now_s < hard_by:
            be_lock_stop = round(float(pos["entry"]) + sg * be_buf, 2)
            if sg * (price - be_lock_stop) >= 1.0 and sg * (be_lock_stop - float(pos["stop"])) > 0:
                pos["stop"] = be_lock_stop
            pos["trailed"] = True
            pos["time_extended"] = True
        else:
            return "time", net_rs, opt_pts
    return None, net_rs, opt_pts


S1_LOG_MAX_BYTES = 5 * 1024 * 1024  # 5 MB cap before rotating scalp_log.csv to scalp_log_YYYY-MM.csv


def rotate_csv_if_oversized(path: Path, now: datetime, max_bytes: int = S1_LOG_MAX_BYTES) -> Optional[Path]:
    """Rotate `scalp_log.csv` atomically when it exceeds `max_bytes` so bar logging stays bounded."""
    try:
        if not path.exists() or path.stat().st_size < max_bytes:
            return None
        archive = path.with_name(f"{path.stem}_{now.strftime('%Y-%m')}.csv")
        if archive.exists():
            old_df = pd.read_csv(archive)
            cur_df = pd.read_csv(path)
            merged = pd.concat([old_df, cur_df], ignore_index=True)
            tmp = archive.with_name(f".{archive.name}.{os.getpid()}.tmp")
            merged.to_csv(tmp, index=False)
            os.replace(tmp, archive)
            path.unlink(missing_ok=True)
        else:
            os.replace(path, archive)
        return archive
    except Exception as exc:
        log.debug("CSV log rotation skipped for %s: %s", path, exc)
        return None


def persist_closed_scalp(
    row: Dict[str, Any],
    closed_pos: Dict[str, Any],
    cols: List[str],
    db_file: Optional[Path] = None,
    audit_file: Optional[Path] = None,
) -> None:
    """Point 20: Persist a closed scalp trade row strictly into SQLite `ExecDB` (zero CSV writes)."""
    from .execdb import ExecDB

    target_db = db_file or _cfg.DB_FILE
    target_db.parent.mkdir(parents=True, exist_ok=True)
    with ExecDB(target_db) as db:
        db.insert_scalp_trade(row, cols)
    if (
        int(row.get("valid", 0)) == 1
        and closed_pos.get("kind") in ("signal", "shadow", "manual")
        and closed_pos.get("context_source") != "uninitialized"
    ):
        exp_dec = "BUY_CE" if closed_pos["side"] == "CALL" else "BUY_PE"
        try:
            record_context_audit(
                {
                    "exit_time": row["exit_time"],
                    "kind": closed_pos["kind"],
                    "side": closed_pos["side"],
                    "context_source": closed_pos.get("context_source", ""),
                    "context_decision": closed_pos.get("context_decision", "NO_TRADE"),
                    "context_confidence": closed_pos.get("context_confidence", 0),
                    "inputs_hash": closed_pos.get("context_hash", ""),
                    "filter_agreed": closed_pos.get("context_decision") == exp_dec,
                    "net_rs": row["rs"],
                    "reason": row["reason"],
                },
                path=audit_file,
            )
        except Exception as exc_aud:
            log.debug("Context audit log skipped: %s", exc_aud)


def evaluate_ticket_gates(
    engine: Any,
    now: datetime,
    feed_g: Optional[Dict[str, Any]] = None,
    port_exp: Optional[Dict[str, Any]] = None,
    oc_pub: Optional[Dict[str, Any]] = None,
    kill_file: Optional[Path] = None,
    risk_lock_file: Optional[Path] = None,
    size_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Authoritative server-evaluated gate checklist for the UI order ticket."""
    import math as _math

    need_chain = bool(engine.chain is not None or engine.enforce_prod)
    oc = oc_pub if oc_pub is not None else (engine.chain.public() if engine.chain is not None else None)
    fl = engine.flow.public() if engine.flow is not None else None
    fg = feed_g if feed_g is not None else s1_feed_gate(
        now, engine.last_tick_ts or None, engine.last_tick_src, oc, fl, enforce_chain=need_chain
    )
    exp = port_exp if port_exp is not None else portfolio_exposure(engine, day=now.date())
    R = engine.live_R or engine.conf_R
    px = engine.last_px or (R and R.get("price"))
    now_ep = now.timestamp()

    session_ok = bool(is_nse_trading_session(now, _cfg.SCALP_ENTRY_START, _cfg.SCALP_ENTRY_END))
    session_reason = (
        "09:20–15:10 IST unified trading session active"
        if session_ok
        else "Outside 09:20–15:10 IST, weekend, or NSE holiday"
    )

    spot_stale = bool(
        need_chain and engine.last_tick_ts and (now_ep - engine.last_tick_ts) > PROD_SCALP_CONFIG["max_spot_age_s"]
    )
    feed_ok = bool(px) and bool(fg.get("ok")) and not spot_stale
    if not px:
        feed_reason = "Waiting for live Nifty spot tick"
    elif not fg.get("ok"):
        feed_reason = "; ".join(fg.get("reasons") or ["Feed stale"])
    elif spot_stale:
        feed_reason = f"Spot tick stale ({now_ep - engine.last_tick_ts:.1f}s > {PROD_SCALP_CONFIG['max_spot_age_s']}s)"
    else:
        feed_reason = "Spot, option chain & money flow fresh"

    model_cost = float((engine.M or {}).get("cost_pts") or (R or {}).get("cost_pts") or s1_cost_pts())
    pref_side = str((R or {}).get("best") or "CALL")
    q_pref = s1_quote_gate(oc, pref_side, model_cost, now) if need_chain else {"ok": True, "reason": "Quote check ok"}
    quote_ok = bool(q_pref.get("ok"))
    quote_reason = (
        f"ATM {q_pref.get('strike', '')} {q_pref.get('leg', pref_side)} spread {q_pref.get('spread_pts', 0)}p ok".strip()
        if quote_ok
        else str(q_pref.get("reason") or "Option quote unavailable or spread too wide")
    )

    kill_chk = evaluate_book_kill_rules("scalp", M=engine.M)
    kill_reasons: List[str] = []
    if (kill_file or _cfg.KILL_FILE).exists():
        kill_reasons.append("Global KILL SWITCH active")
    if (risk_lock_file or _cfg.RISK_LOCK_FILE).exists():
        kill_reasons.append("Global RISK LOCK active")
    if kill_chk.get("killed"):
        kill_reasons.extend(kill_chk.get("reasons") or [])
    kill_ok = len(kill_reasons) == 0
    kill_reason = "No kill switch, risk lock, or book kill rule triggered" if kill_ok else "; ".join(kill_reasons)

    guard_err = engine.paper.entry_guard(now)
    stop_pts = float(((R or {}).get("setup") or {}).get("stop_pts", 18.0))
    live_cost = float(cast(Any, (q_pref or {}).get("live_cost_pts") or (R or {}).get("live_cost_pts") or model_cost))
    prem_est = (q_pref or {}).get("ask") or (
        (oc or {}).get("ce" if pref_side == "CALL" else "pe") if oc and not oc.get("cached") else None
    )
    assert size_fn is not None
    ticket_tf_min = int((R or {}).get("tf_min") or (engine.M or {}).get("tf_min") or 1)
    sz_est = size_fn(stop_pts, live_cost, prem_est, delta=engine._live_delta(pref_side), tf_min=ticket_tf_min)
    port_chk = portfolio_risk_check(
        pref_side, sz_est["risk_rs"], sz_est["used"], engine, day=now.date(), acquire_lock=False
    )
    risk_reasons: List[str] = []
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
        max(0, int(_math.ceil(PROD_SCALP_CONFIG["manual_cooldown_s"] - (now_ep - engine.last_manual_ts))))
        if engine.last_manual_ts > 0
        else 0
    )
    pos_open = engine.paper.pos is not None
    cd_ok = cd_left <= 0 and not pos_open
    if pos_open:
        cd_reason = "Scalp position already open — flatten first"
    elif cd_left > 0:
        cd_reason = f"Manual cooldown active ({cd_left}s left)"
    else:
        cd_reason = "No manual cooldown & flat book"

    thr = float((R or {}).get("thr", (engine.M or {}).get("thr", 0.0)))
    ev_live = float((R or {}).get("ev_live", (R or {}).get("ev_best", -99.0))) if R else None
    qual = (R or {}).get("quality") or {}
    pg = (R or {}).get("profit_gate") or {}
    edge_ok = bool(R is not None and pg.get("ok"))
    if R is None:
        edge_reason = "Waiting for model bar reading"
    else:
        q_txt = (
            f", Quality {qual.get('score', '—')}/{qual.get('min_score', PROD_SCALP_CONFIG['min_quality_score'])}"
            if qual
            else ""
        )
        evs = pg.get("ev_live_by_side") or {}
        side_txt = " · ".join(f"{k} {v:+.2f}p" for k, v in evs.items())
        edge_reason = f"Profit side {pg.get('side', pref_side)}: live EV {ev_live:+.2f}p vs {thr:+.2f}p hurdle{q_txt}"
        if side_txt:
            edge_reason += f" ({side_txt})"
        if not edge_ok and pg.get("reasons"):
            edge_reason += " — " + "; ".join(pg["reasons"][:2])

    drift_eval = engine.drift.last_eval or (R or {}).get("drift") or {}
    drift_ok = not bool(drift_eval.get("shadow_active"))
    drift_reason = (
        "Feature, cost & EV distributions within bounds"
        if drift_ok
        else "; ".join(drift_eval.get("reasons") or ["Drift shadow active"])
    )

    can_call, call_err, _ = engine._manual_precheck("CALL", now, acquire_lock=False)
    can_put, put_err, _ = engine._manual_precheck("PUT", now, acquire_lock=False)
    t_sides = (engine.M or {}).get("tradable_sides") or {"CALL": True, "PUT": True}
    if engine.M and engine.M.get("ok"):
        if not bool(t_sides.get("CALL", True)):
            can_call = False
            call_err = "CALL disabled – no proven edge"
        if not bool(t_sides.get("PUT", True)):
            can_put = False
            put_err = "PUT disabled – no proven edge"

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
        {"id": "edge_quality", "label": "Profit Side & Edge", "ok": edge_ok,
         "blocks_manual": bool(PROD_SCALP_CONFIG.get("manual_requires_profit_side", True)), "reason": edge_reason},
        {"id": "drift", "label": "Drift Monitor", "ok": drift_ok,
         "blocks_manual": bool(PROD_SCALP_CONFIG.get("manual_requires_profit_side", True)), "reason": drift_reason},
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


def s1_text(M: Dict[str, Any], R: Optional[Dict[str, Any]] = None) -> str:
    """Plain-text report for the command line."""
    tf_lbl = str(M.get("tf", "15m")).upper()
    if not M.get("ok"):
        return f"SCALP {tf_lbl}: " + str(M.get("reason", "not ready"))
    rp, st = M["report"], M["setup"]
    val = M.get("validation") or {}
    bias = rp.get("bias_audit") or {}
    sbs = M.get("setups_by_side") or {}
    ths = M.get("thr_sides") or {}
    hold_disp = f"{st['hold']} bars ({st.get('hold_min', st['hold'])} min)" if M.get("tf_min", 1) > 1 else f"{st['hold']} min"
    lines = [
        f"SCALP {tf_lbl}  ({M['days']} days of history, {M['first']} .. {M['last']}, trained {M['trained']} in {M.get('secs', '?')}s)",
        f"setup     target {st['tx']} x ATR, stop {st['ts']} x ATR, max hold {hold_disp}, "
        f"trade when expected >= {M['thr']:+.2f} option pts after costs ({M['cost_pts']} pts)",
    ]
    if sbs:
        t_map = M.get("tradable_sides") or {"CALL": True, "PUT": True}
        sc = sbs.get("CALL") or st
        sp = sbs.get("PUT") or st
        u_lbl = "bars" if int(M.get("tf_min", 1)) > 1 else "m"
        c_desc = (
            f"CALL {sc['tx']}x/{sc['ts']}x/{sc['hold']}{u_lbl} (thr {ths.get('CALL', M['thr']):+.2f}p)"
            if t_map.get("CALL", True)
            else "CALL disabled – no proven edge"
        )
        p_desc = (
            f"PUT {sp['tx']}x/{sp['ts']}x/{sp['hold']}{u_lbl} (thr {ths.get('PUT', M['thr']):+.2f}p)"
            if t_map.get("PUT", True)
            else "PUT disabled – no proven edge"
        )
        lines.append(f"per-side  {c_desc} | {p_desc}")
    lines.append(
        f"purged WF purge {val.get('purge_bars', 30)} bars, embargo {val.get('embargo_days', 0)} session(s), "
        f"{val.get('folds', '?')} folds | config {s1_config_fingerprint(M)}"
    )
    for name, k in (("selection", "selection"), ("untouched", "holdout")):
        s = rp[k]
        if s.get("trades"):
            pf = f", PF {s['profit_factor']}" if "profit_factor" in s else ""
            side_mix = f" [{s.get('calls', 0)} CALL / {s.get('puts', 0)} PUT]" if ("calls" in s or "puts" in s) else ""
            lines.append(
                f"{name:<10}{s['days']} days: {s['trades']} trades{side_mix} ({s['per_day']}/day), win {s['win_pct']}%, "
                f"{s['avg_pts']:+.2f} pts/trade{pf}, Rs {s['rs_per_day']:+,.0f}/day per lot"
            )
        else:
            lines.append(f"{name:<10}{s.get('days', 0)} days: no trades")
    if bias:
        ci = bias.get("holdout_ci95_pts", [0, 0])
        lines.append(
            f"bias-audit {bias.get('n_trials', 48)} trials: DSR {bias.get('dsr_prob', 0):.3f}, "
            f"PBO {bias.get('pbo_pct', 'n/a')}%, holdout 95% CI [{ci[0]:+.2f}, {ci[1]:+.2f}] pts/tr "
            f"(P>0 = {bias.get('boot_prob_pos', 0):.2f})"
        )
    fo = rp.get("forced") or {}
    if fo.get("trades"):
        lines.append(
            f"anyway    trading the better side every time on untouched days: {fo['trades']} trades, "
            f"win {fo['win_pct']}%, {fo['avg_pts']:+.2f} pts/trade, Rs {fo['rs_per_day']:+,.0f}/day per lot"
        )
    dr = rp["direction"]
    if dr.get("acc") is not None:
        lines.append(f"next 1 min right {dr['acc']}% (always-guess {dr['acc_base']}%), skill {dr['skill_pct']:+.2f}%")
    lines.append(
        ("by regime " if rp.get("regime_basis") != "anyway" else "anyway by regime ")
        + " | ".join(f"{r} {v.get('trades', 0)} tr {v.get('avg_pts', 0):+.2f}" for r, v in rp["by_regime"].items())
    )
    pdiag = rp.get("put_diagnostics") or {}
    if pdiag.get("total_puts"):
        dn_d = pdiag.get("down_regime_puts") or {}
        lines.append(
            f"put-diag  {pdiag['total_puts']} PUTs (DOWN: {dn_d.get('trades', 0)} tr {dn_d.get('avg_pts', 0.0):+.2f}p — UNPROVEN until forward trades) | "
            f"d_vwap {pdiag.get('avg_vwap_dist_atr', 0.0):+.2f}xATR, IV {pdiag.get('avg_entry_iv', 0.0):.1f} "
            f"(30m Δ{pdiag.get('avg_iv_chg_30m', 0.0):+.2f}%), exits {pdiag.get('exit_reasons', {})}"
        )
    ev_c = rp.get("ev_threshold_curve") or []
    if ev_c:
        max_ev_tr = max((int(row.get("trades") or 0) for row in ev_c), default=0)
        anec_tag = " [anecdotal <50 tr]" if max_ev_tr < 50 else ""
        ev_parts = [
            f"{row['thr']:+.2f}p:{row['trades']}tr({row['avg_pts']:+.2f}p,PF {row.get('profit_factor', 0)})"
            if row.get("trades")
            else f"{row['thr']:+.2f}p:0tr"
            for row in ev_c
            if row.get("thr") in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
        ]
        lines.append(f"ev-curve{anec_tag} " + " | ".join(ev_parts))
    lines.append("VERDICT   " + ("EDGE PROVEN - " if M["gate"]["ok"] else "NO TRADE - ") + str(M["gate"]["why"]))
    if R:
        lines.append(
            f"NOW {R['bar']}  {R['signal']}  ({R['best']} expected {R['ev_best']:+.2f} pts, conviction {R.get('conviction', 50)}%, "
            f"next 1 min up {R['next1']['p_up'] * 100:.0f}%, regime {R['regime']}, {R.get('latency_ms', 0)} ms)"
        )
    return "\n".join(lines)


def seed_scalp_trades_db(rows: Any, cols: List[str], db_file: Optional[Path] = None) -> None:
    """Replace SQLite `scalp_trades` rows atomically."""
    from .execdb import ExecDB
    from .governance import is_regular_session_timestamp

    target_db = db_file or _cfg.DB_FILE
    df = rows.copy() if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    if not len(df):
        if target_db.exists():
            with ExecDB(target_db) as db:
                db.replace_scalp_trades([], cols)
        return
    if "valid" not in df.columns and "entry_time" in df.columns:
        df["valid"] = df["entry_time"].map(is_regular_session_timestamp).astype(int)
    norm = df.reindex(columns=cols)
    recs = norm.where(pd.notna(norm), None).to_dict("records")
    target_db.parent.mkdir(parents=True, exist_ok=True)
    with ExecDB(target_db) as db:
        db.replace_scalp_trades(recs, cols)


def fetch_archived_scalp_trades_db(cols: List[str], db_file: Optional[Path] = None) -> pd.DataFrame:
    """Fetch archived off-hours invalid manual trades from SQLite `scalp_trades_archive`."""
    from .execdb import ExecDB

    target_db = db_file or _cfg.DB_FILE
    arch_cols = [*cols, "archived_at"]
    if not target_db.exists():
        return pd.DataFrame(columns=arch_cols)
    with ExecDB(target_db) as db:
        rows = db.fetch_archived_scalp_trades(cols)
    return pd.DataFrame(rows, columns=arch_cols) if rows else pd.DataFrame(columns=arch_cols)


def settle_live_scalp_close(live_adapter: Any, row: Dict[str, Any], closed_pos: Dict[str, Any], lot_sz: int) -> Optional[Dict[str, Any]]:
    """Execute SELL-first -> confirm fill -> cancel SL-L via `live_adapter.on_close`, updating `row` P&L from actual broker fill."""
    kind_ok = (
        closed_pos.get("kind") in ("signal", "manual")
        or bool(closed_pos.get("live_opened"))
        or (closed_pos.get("kind") == "practice" and bool(getattr(live_adapter, "mirror_practice", False)))
    )
    if not (
        live_adapter
        and kind_ok
        and (
            closed_pos.get("live_opened")
            or closed_pos.get("live_entry_unknown")
            or closed_pos.get("sl_order_id")
            or closed_pos.get("reconciled_from_broker")
            or closed_pos.get("sl_filled_at_broker")
            or closed_pos.get("sl_skipped_market_filled")
        )
    ):
        return None
    import inspect as _insp

    on_close_fn = live_adapter.on_close
    if "reason" in _insp.signature(on_close_fn).parameters:
        close_res = on_close_fn(closed_pos, reason=str(row.get("reason") or "exit"))
    else:
        close_res = on_close_fn(closed_pos)
    if not isinstance(close_res, dict):
        return None
    if close_res.get("ok") is False:
        return {**row, "live_exit_pending": True, "error": close_res.get("error")}
    avg_fill = close_res.get("avg_price")
    if avg_fill is not None and float(avg_fill) > 0:
        live_lots_c = int(closed_pos.get("live_lots") or 0)
        lots_c = max(1, live_lots_c or int(closed_pos.get("lots") or 1))
        qty_c = lots_c * max(1, int(lot_sz))
        paper_qty_c = max(1, int(closed_pos.get("lots") or 1)) * max(1, int(lot_sz)) if live_lots_c else qty_c
        ent_p = float(closed_pos.get("premium") or avg_fill)
        rt_cost_pts = _cfg.trade_costs("option", ent_p * qty_c, float(avg_fill) * qty_c) / max(1, qty_c)
        real_opt = round(float(avg_fill) - ent_p - rt_cost_pts, 2)
        real_rs = round(real_opt * qty_c, 0)
        pk_opt = round(max(float(real_opt), float(closed_pos.get("peak_opt_pts", real_opt))), 2)
        pk_rs = round(max(float(real_rs), float(closed_pos.get("peak_net_rs", real_rs)), pk_opt * qty_c), 0)
        row["option_pts"] = real_opt
        row["rs_lot"] = round(real_opt * lot_sz, 0)
        # Mirrored practice: the paper row keeps its own lots, priced at Angel's real fills (real_opt per unit).
        row["rs"] = real_rs if paper_qty_c == qty_c else round(real_opt * paper_qty_c, 0)
        row["peak_opt_pts"] = pk_opt
        row["peak_rs"] = pk_rs if paper_qty_c == qty_c else round(max(float(row["rs"]), pk_opt * paper_qty_c), 0)
        rs_r, pk_r = float(row["rs"]), float(row["peak_rs"])
        row["capture_pct"] = round(max(0.0, min(100.0, rs_r / pk_r * 100.0)), 1) if pk_r > 0 and rs_r > 0 else 0.0
    return None


def manual_ticket_precheck(
    engine: Any, side: str, now: datetime, acquire_lock: bool, size_fn: Callable[..., Dict[str, Any]], cost_fn: Callable[[], float]
) -> Tuple[bool, str, Dict[str, Any]]:
    """Enforce every safety gate on manual scalp ticket: fresh data, valid ATM quote & max spread,
    cooldown spacing, account sizing, entry circuit-breaker, and cross-book portfolio limits."""
    from .governance import PROD_SCALP_CONFIG, is_nse_trading_session, s1_feed_gate, s1_quote_gate
    from .portfolio_risk import portfolio_risk_check
    from .scalp_pipeline import check_scalp_event_gate
    from .scalp_v4 import s1_manual_profit_check

    if side not in ("CALL", "PUT"):
        return False, "side must be CALL or PUT", {}
    if engine.paper.pos is not None:
        return False, "a scalp position is already open - flatten it first", {"reason_code": "open_position"}
    R = engine.live_R or engine.conf_R
    px = engine.last_px or (R and R.get("price"))
    if not px:
        return False, "waiting for live Nifty price", {"reason_code": "no_price"}

    need_chain = bool(engine.chain is not None or engine.enforce_prod)
    oc_pub = engine.chain.public() if engine.chain is not None else None
    fl_pub = engine.flow.public() if engine.flow is not None else None
    now_ep = now.timestamp()

    if not is_nse_trading_session(now, _cfg.SCALP_ENTRY_START, _cfg.SCALP_ENTRY_END):
        return False, "market closed, holiday, or outside 09:20-15:10 IST unified trading window", {"reason_code": "session_closed"}
    ev_g = check_scalp_event_gate(now, chain_pub=oc_pub)
    if not ev_g["ok"]:
        return False, "blocked by event/expiry gate: " + "; ".join(ev_g["reasons"]), {"reason_code": "event_gate"}
    feed_g = s1_feed_gate(now, engine.last_tick_ts or None, engine.last_tick_src, oc_pub, fl_pub, enforce_chain=need_chain)
    if not feed_g["ok"]:
        return False, "blocked by stale feed: " + "; ".join(feed_g["reasons"]), {"reason_code": "stale_feed"}
    if engine.last_tick_ts and (now_ep - engine.last_tick_ts) > PROD_SCALP_CONFIG["max_spot_age_s"] and need_chain:
        return False, f"spot price is stale ({now_ep - engine.last_tick_ts:.1f}s old)", {"reason_code": "stale_feed"}

    cooldown_left = PROD_SCALP_CONFIG["manual_cooldown_s"] - (now_ep - engine.last_manual_ts)
    if engine.last_manual_ts > 0 and cooldown_left > 0:
        return False, f"manual cooldown active - wait {int(cooldown_left + 0.999999)}s", {"reason_code": "cooldown"}
    guard_err = engine.paper.entry_guard(now)
    if guard_err:
        return False, guard_err, {"reason_code": "circuit_breaker"}
    if PROD_SCALP_CONFIG.get("manual_requires_profit_side", True):
        ps_err = s1_manual_profit_check(R, side)
        if ps_err:
            return False, ps_err[1], {"reason_code": ps_err[0]}

    delta = engine._live_delta(side)
    model_cost = (engine.M or {}).get("cost_pts") or cost_fn()
    quote_g = s1_quote_gate(oc_pub, side, float(model_cost), now) if need_chain else None
    if quote_g is not None and not quote_g["ok"]:
        return False, "option quote rejected: " + quote_g["reason"], {"reason_code": "quote_invalid"}

    base_R = dict(R) if R else {
        "signal": f"BUY {side}", "best": side, "price": float(px), "cost_pts": model_cost,
        "regime": "MANUAL", "ev_best": 0.0, "delta": delta, "setup": {"hold": 15, "target_pts": 35.0, "stop_pts": 18.0},
    }
    base_R["price"], base_R["delta"] = float(px), delta
    if quote_g and quote_g.get("live_cost_pts"):
        base_R["cost_pts"] = quote_g["live_cost_pts"]
    prem = (quote_g or {}).get("ask") or (
        (oc_pub or {}).get("ce" if side == "CALL" else "pe") if oc_pub and not oc_pub.get("cached") else None
    )
    man_tf_min = int(base_R.get("tf_min") or (engine.M or {}).get("tf_min") or 1)
    sz = size_fn(base_R["setup"]["stop_pts"], base_R["cost_pts"], prem, delta=delta, tf_min=man_tf_min)
    if not sz["lots"]:
        return False, sz["skip"] or "position size 0 lots under risk cap", {"reason_code": "sizing"}
    port_g = portfolio_risk_check(side, sz["risk_rs"], sz["used"], engine, day=now.date(), acquire_lock=acquire_lock)
    if not port_g["ok"]:
        return False, "; ".join(port_g["reasons"]), {"reason_code": "portfolio_risk"}
    return True, "", {"base_R": base_R, "prem": prem, "sz": sz, "quote": quote_g, "oc_pub": oc_pub}


def apply_live_scalp_gates(
    engine: Any,
    R: Dict[str, Any],
    now: datetime,
    log_blocks: bool,
    size_fn: Callable[..., Dict[str, Any]],
) -> Dict[str, Any]:
    """Apply stale-feed, executable-quote, drift-shadow, quality-score, and cross-book portfolio risk gates."""
    from .governance import s1_quality_score
    from .portfolio_risk import evaluate_strategy_kill_rules, s1_log_blocked
    from .scalp import S1_RULES
    from .scalp_pipeline import check_room_to_target, check_scalp_event_gate, check_session_and_expiry_window
    from .scalp_v4 import s1_profit_side_select

    oc_pub = engine.chain.public() if engine.chain is not None else None
    fl_pub = engine.flow.public() if engine.flow is not None else None
    need_chain = bool(engine.chain is not None or engine.enforce_prod)
    cfg_id = s1_config_fingerprint(engine.M)
    R["config_id"] = cfg_id

    trades_df = engine.paper.trades()
    feed_g = s1_feed_gate(now, engine.last_tick_ts or None, engine.last_tick_src, oc_pub, fl_pub, enforce_chain=need_chain)
    drift_g = engine.drift.evaluate(engine.M, trades_df)

    M_ = engine.M or {}
    quotes = {
        s_: s1_quote_gate(
            oc_pub, s_, float(M_.get("cost_pts", R["cost_pts"])), now,
            float(R.get("latency_ms", 15.0)), float(R.get("atr_pts", 10.0)),
        )
        for s_ in ("CALL", "PUT")
    } if need_chain else {}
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
    R["why"] = [w for w in R["why"] if not (str(w).startswith("expected ") or str(w).startswith("side margin "))]
    R["signal"] = ("BUY " + R["best"]) if (profit["ok"] and not R["why"]) else "WAIT"
    R["shadow"] = bool(profit["ok"] and gate_why and R["why"] == [gate_why])

    quote_g = quotes.get(R["best"]) if need_chain else None
    R["live_cost_pts"] = live_cost_by_side.get(R["best"]) or R["cost_pts"]
    ev_live = float(R["ev_live"])
    R["ev_rs_lot"] = round(ev_live * nifty_lot_size(), 0)

    try:
        v30 = engine.view30()
    except Exception as e:
        log.debug("ScalpEngine view30 callback failed: %s", e)
        v30 = None
    qual_g = s1_quality_score(R, quote_g, feed_g, v30, fl_pub)
    kill_g = evaluate_strategy_kill_rules(engine.M, trades_df)
    prem_est = (quote_g or {}).get("ask") or (oc_pub or {}).get("ce" if R["best"] == "CALL" else "pe")
    gate_tf_min = int(R.get("tf_min") or M_.get("tf_min") or 1)
    sz_est = size_fn(R["setup"]["stop_pts"], R["live_cost_pts"], prem_est, delta=R["delta"], tf_min=gate_tf_min)
    port_g = portfolio_risk_check(R["best"], sz_est["risk_rs"], sz_est["used"], engine, day=now.date())

    R["quality"] = qual_g
    R["quote"] = quote_g
    R["feed_gate"] = feed_g
    R["drift"] = drift_g
    R["kill_rules"] = kill_g

    ctx_in = extract_engine_context_inputs(engine, R, now, oc_pub, fl_pub)
    cur_ctx = engine.context_filter.current(now_ts=now.timestamp())
    if cur_ctx.get("source") in ("uninitialized", None) or cur_ctx.get("expired"):
        det_v, det_ov = deterministic_context_analyst(ctx_in, max_spread_pts=engine.context_filter.max_spread_pts)
        ctx_verdict = det_v.model_dump() | {"source": "deterministic_engine", "expired": False, "hard_rule_overrides": det_ov}
    else:
        ctx_verdict = cur_ctx
    micro_g = evaluate_microstructure_gates(R["best"], ctx_in, iv_change_pts=(oc_pub or {}).get("iv_chg"))
    event_g = check_scalp_event_gate(now, chain_pub=oc_pub)
    room_g = check_room_to_target(
        R["best"], float(R["price"]), float(R["setup"]["stop_pts"]),
        reading=R, bars_1m=engine.bars_1m, chain_pub=oc_pub, prev_day_hl=engine.prev_day_hl,
        target_pts=float(R["setup"].get("target_pts") or 0.0),
    )
    use_tf_m = int(R.get("tf_min") or M_.get("tf_min") or 1)
    time_g = check_session_and_expiry_window(now, int(R["setup"]["hold"]), chain_pub=oc_pub, tf_min=use_tf_m)
    R["context"] = ctx_verdict
    R["micro_gate"] = micro_g
    R["event_gate"] = event_g
    R["room_gate"] = room_g
    R["time_gate"] = time_g
    engine.last_gates = {
        "feed": feed_g, "quote": quote_g, "drift": drift_g, "quality": qual_g, "portfolio": port_g,
        "kill_rules": kill_g, "micro": micro_g, "context": ctx_verdict, "event": event_g, "room": room_g, "time": time_g,
    }

    raw_intent = R["signal"].startswith("BUY")
    had_candidate = bool(raw_intent or R.get("shadow"))
    block_reasons: List[Tuple[str, str]] = []
    if not profit["ok"]:
        block_reasons.append(("no_profit_side", "PROFIT SIDE: " + "; ".join(profit["reasons"])))
    if kill_g["killed"]:
        msg = "STRATEGY KILLED: " + "; ".join(kill_g["reasons"])
        block_reasons.append(("strategy_killed", msg))
        if R["signal"].startswith("BUY"):
            R["signal"], R["shadow"] = "WAIT", True
    if drift_g["shadow_active"]:
        msg = "DRIFT SHADOW: " + "; ".join(drift_g["reasons"])
        block_reasons.append(("drift_shadow", msg))
        if R["signal"].startswith("BUY"):
            R["signal"], R["shadow"], R["drift_shadow"] = "WAIT", True, True
    keep_demoted_shadow = bool(kill_g["killed"] or drift_g["shadow_active"])
    if not feed_g["ok"]:
        block_reasons.append(("stale_feed", "FEED STALE: " + "; ".join(feed_g["reasons"])))
        R["signal"], R["shadow"] = "WAIT", keep_demoted_shadow and bool(R.get("shadow"))
    if quote_g is not None and not quote_g["ok"]:
        block_reasons.append(("quote_invalid", "QUOTE REJECTED: " + quote_g["reason"]))
        R["signal"], R["shadow"] = "WAIT", keep_demoted_shadow and bool(R.get("shadow"))
    if need_chain and not qual_g["ok"]:
        block_reasons.append(("low_quality", f"quality score {qual_g['score']} < {qual_g['min_score']} min"))
        R["signal"], R["shadow"] = "WAIT", keep_demoted_shadow and bool(R.get("shadow"))
    if not port_g["ok"]:
        block_reasons.append(("portfolio_risk", "PORTFOLIO LIMIT: " + "; ".join(port_g["reasons"])))
        R["signal"], R["shadow"] = "WAIT", keep_demoted_shadow and bool(R.get("shadow"))
    if need_chain and not micro_g["ok"]:
        block_reasons.append(("microstructure", "MICROSTRUCTURE GATE: " + "; ".join(micro_g["reasons"])))
        R["signal"], R["shadow"] = "WAIT", keep_demoted_shadow and bool(R.get("shadow"))
    if not event_g["ok"] and not force_thr_test:
        block_reasons.append(("event_gate", "EVENT GATE: " + "; ".join(event_g["reasons"])))
        R["signal"], R["shadow"] = "WAIT", keep_demoted_shadow and bool(R.get("shadow"))
    if need_chain and not room_g["ok"] and not force_thr_test:
        block_reasons.append(("room_to_target", "ROOM TO TARGET: " + str(room_g["detail"])))
        R["signal"], R["shadow"] = "WAIT", keep_demoted_shadow and bool(R.get("shadow"))
    if not time_g["ok"] and not force_thr_test:
        block_reasons.append(("time_window", "SESSION/EXPIRY WINDOW: " + "; ".join(time_g["reasons"])))
        R["signal"], R["shadow"] = "WAIT", keep_demoted_shadow and bool(R.get("shadow"))
    enforce_ctx, ctx_mode = resolve_context_filter_mode(context_ab_summary())
    ctx_verdict["mode"] = ctx_mode
    if enforce_ctx and ctx_verdict.get("decision") != ("BUY_CE" if R["best"] == "CALL" else "BUY_PE"):
        msg = f"CONTEXT FILTER ({ctx_verdict.get('source')}): {ctx_verdict.get('decision')} (conf {ctx_verdict.get('confidence')}%)"
        block_reasons.append(("context_filter", msg))
        R["signal"], R["shadow"] = "WAIT", keep_demoted_shadow and bool(R.get("shadow"))

    for _, txt in block_reasons:
        if txt not in R["why"]:
            R["why"].append(txt)
    pg_reasons = [w for w in R["why"] if w != gate_why]
    R["profit_gate"] = {
        "side": R["best"], "ok": bool(profit["ok"] and not pg_reasons),
        "reasons": pg_reasons, "ev_live": ev_live, "ev_live_by_side": profit.get("ev_live_by_side", {}),
    }
    if log_blocks and had_candidate and block_reasons and engine._last_block_bar != R["bar"]:
        engine._last_block_bar = R["bar"]
        s1_log_blocked({
            "time": now.strftime("%Y-%m-%d %H:%M:%S"), "bar": R["bar"], "source": "auto_signal",
            "side": R["best"], "spot": R["price"], "model_ev": R["ev_best"], "live_ev": ev_live,
            "model_cost": R["cost_pts"], "live_cost": R["live_cost_pts"],
            "spread_pts": (quote_g or {}).get("spread_pts"), "quality_score": qual_g["score"],
            "primary_reason": block_reasons[0][0], "all_reasons": " | ".join(x[1] for x in block_reasons), "config_id": cfg_id,
        })
    return R


def enrich_scalp_today_recent(rep: Dict[str, Any], t_df: pd.DataFrame, A: Dict[str, Any], day: Any) -> Dict[str, Any]:
    """Attach full recent trade rows and extended per-kind intraday curves to `ScalpPaper.today()`."""
    if not len(t_df):
        return rep
    t_sorted = t_df.sort_values("entry_time")
    for kind in ("signal", "manual", "practice", "shadow"):
        if kind not in rep or int(rep[kind].get("trades") or 0) <= 15:
            continue
        allk = t_sorted[t_sorted["kind"] == kind]
        if kind in ("signal", "manual") and len(allk):
            allk = allk[pd.to_numeric(allk["valid"], errors="coerce").fillna(1).astype(int) == 1]
        k = allk[allk["entry_time"].astype(str).str[:10] == str(day)]
        if not len(k):
            continue
        start_bal = float(rep[kind].get("start") or A["capital"])
        bal = start_bal + pd.to_numeric(k["rs"], errors="coerce").fillna(0.0).cumsum()
        rows = k.assign(
            balance=bal.round(0),
            entry_time=k["entry_time"].astype(str).str[11:16],
            exit_time=k["exit_time"].astype(str).str[11:16],
        )
        last_cols = ["side", "entry_time", "exit_time", "reason", "lots", "option_pts", "rs", "balance"]
        if "trigger" in rows.columns:
            rows = rows.assign(trigger=rows["trigger"].fillna("").astype(str))
            last_cols.append("trigger")
        rep[kind]["last"] = rows.iloc[::-1][last_cols].head(200).to_dict("records")
    if len(t_sorted) > 14:
        work = t_sorted.tail(100).iloc[::-1]
        full_recent: List[Dict[str, Any]] = []
        for _, r in work.iterrows():
            et = str(r.get("entry_time") or "")
            xt = str(r.get("exit_time") or "")
            rs_v = pd.to_numeric(r.get("rs"), errors="coerce")
            opt_v = pd.to_numeric(r.get("option_pts"), errors="coerce")
            lots_v = pd.to_numeric(r.get("lots"), errors="coerce")
            pk_v = pd.to_numeric(r.get("peak_rs"), errors="coerce")
            cp_v = pd.to_numeric(r.get("capture_pct"), errors="coerce")
            vw_v = pd.to_numeric(r.get("vwap_dist_atr"), errors="coerce")
            iv_v = pd.to_numeric(r.get("entry_iv"), errors="coerce")
            ivc_v = pd.to_numeric(r.get("iv_chg"), errors="coerce")
            en_v = pd.to_numeric(r.get("entry"), errors="coerce")
            ex_v = pd.to_numeric(r.get("exit"), errors="coerce")
            prem_v = pd.to_numeric(r.get("premium"), errors="coerce")
            buy_p = round(float(prem_v), 2) if pd.notna(prem_v) and float(prem_v) > 0 else None
            sell_p = round(buy_p + float(opt_v), 2) if buy_p is not None and pd.notna(opt_v) else None
            strike_v = int(round(float(en_v) / 50.0) * 50) if pd.notna(en_v) and float(en_v) > 0 else None
            full_recent.append({
                "kind": str(r.get("kind") or "signal"), "side": str(r.get("side") or "CALL"),
                "date": et[:10], "entry_time": et[11:16] if len(et) >= 16 else et,
                "exit_time": xt[11:16] if len(xt) >= 16 else xt,
                "entry": round(float(en_v), 2) if pd.notna(en_v) else None,
                "exit": round(float(ex_v), 2) if pd.notna(ex_v) else None,
                "strike": strike_v, "premium": buy_p, "sell_premium": sell_p,
                "reason": str(r.get("reason") or "exit"), "lots": max(1, int(lots_v)) if pd.notna(lots_v) else 1,
                "option_pts": round(float(opt_v), 1) if pd.notna(opt_v) else 0.0,
                "rs": round(float(rs_v), 0) if pd.notna(rs_v) else 0.0,
                "vwap_dist_atr": round(float(vw_v), 2) if pd.notna(vw_v) else None,
                "entry_iv": round(float(iv_v), 2) if pd.notna(iv_v) else None,
                "iv_chg": round(float(ivc_v), 2) if pd.notna(ivc_v) else None,
                "peak_rs": round(float(pk_v), 0) if pd.notna(pk_v) else None,
                "capture_pct": round(float(cp_v), 1) if pd.notna(cp_v) else None,
                "trigger": str(r.get("trigger") or "") if pd.notna(r.get("trigger")) else "",
            })
        rep["recent_all"] = full_recent
    return rep
