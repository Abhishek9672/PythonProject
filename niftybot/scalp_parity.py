"""Walk-forward fold parity packaging, live scalp candle inference (`s1_reading`),
public model summary (`s1_public`), and interactive desk action handler (`execute_scalp_desk_action`)."""
from __future__ import annotations

import json
import time
import uuid
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import IST
from .execdb import ExecDB
from .governance import (
    LATENCY,
    PROD_SCALP_CONFIG,
    RiskLockTimeoutError,
    cross_process_risk_lock,
    s1_config_fingerprint,
    s1_sim_option_pnl,
)
from .intraday_model import LogitModel, m5_apply_cal
from .scalp_v4 import (
    FastHistGBDT,
    apply_open_position_action,
    archive_invalid_manual_rows,
    evaluate_live_entry_structure,
    s1_option_ev,
    wrong_way_reason,
)
from .sizing import nifty_lot_size


def build_fold_parity_payload(
    out_model: Dict[str, Any],
    last_fold_snap: Dict[str, Any],
    k_list: List[Tuple[int, int]],
    L: Tuple[int, int],
    S: Tuple[int, int],
    m_k: int,
    live: Dict[str, Any],
    oos_pts: Dict[Tuple[int, int], np.ndarray],
    oos_win: Dict[Tuple[int, int], np.ndarray],
    oos_dir: np.ndarray,
    ev: Dict[Tuple[int, int], np.ndarray],
    cal_pts: Dict[Tuple[int, int], Tuple[List[float], List[float]]],
    cal_win: Dict[Tuple[int, int], Tuple[float, float]],
) -> Dict[str, Any]:
    """Point 15: Package exact walk-forward fold weights + OOS fold predictions so parity tests verify
    `s1_reading` directly against the walk-forward training fold loop."""
    idx_l = k_list.index(L)
    idx_s = k_list.index(S)
    c_pos_l = [i for i, k in enumerate(k_list) if k[1] > 0].index(idx_l)
    p_pos_s = [i for i, k in enumerate(k_list) if k[1] < 0].index(idx_s)
    n_c = len([k for k in k_list if k[1] > 0])
    n_p = len([k for k in k_list if k[1] < 0])
    mu_f, sd_f, ym_f, W_f = last_fold_snap["base"]
    mu_fc, sd_fc, ym_fc, W_fc = last_fold_snap["call"]
    mu_fp, sd_fp, ym_fp, W_fp = last_fold_snap["put"]
    fold_reg_models: Dict[str, Any] = {}
    cols_5 = [idx_l, idx_s, m_k + idx_l, m_k + idx_s, 2 * m_k]
    for rg, (mr, sr, yr, Wr) in last_fold_snap["regimes"].items():
        fold_reg_models[rg] = {
            "mu": mr.tolist(),
            "sd": sr.tolist(),
            "ym": [float(yr[j]) for j in cols_5],
            "w": Wr[:, cols_5].tolist(),
        }
    fold_live = {
        "long": {
            **live["long"],
            "mu": mu_fc.tolist(),
            "sd": sd_fc.tolist(),
            "ym": float(ym_fc[c_pos_l]),
            "w": W_fc[:, c_pos_l].tolist(),
            "ym_win": float(ym_fc[n_c + c_pos_l]),
            "w_win": W_fc[:, n_c + c_pos_l].tolist(),
        },
        "short": {
            **live["short"],
            "mu": mu_fp.tolist(),
            "sd": sd_fp.tolist(),
            "ym": float(ym_fp[p_pos_s]),
            "w": W_fp[:, p_pos_s].tolist(),
            "ym_win": float(ym_fp[n_p + p_pos_s]),
            "w_win": W_fp[:, n_p + p_pos_s].tolist(),
        },
        "dir": {
            **live["dir"],
            "mu": mu_f.tolist(),
            "sd": sd_f.tolist(),
            "ym": float(ym_f[-1]),
            "w": W_f[:, -1].tolist(),
        },
    }
    te_rows = last_fold_snap["test_rows"]
    return {
        "fold_idx": int(last_fold_snap["fold_idx"]),
        "test_rows": [int(i) for i in te_rows],
        "fold_model": {
            **{k: v for k, v in out_model.items() if k != "_fold_parity"},
            "models": fold_live,
            "regime_models": fold_reg_models,
            "gbdt": last_fold_snap["gbdt"],
        },
        "call_exp_nifty": np.interp(oos_pts[L][te_rows], *cal_pts[L]).tolist(),
        "put_exp_nifty": np.interp(oos_pts[S][te_rows], *cal_pts[S]).tolist(),
        "call_ev": ev[L][te_rows].tolist(),
        "put_ev": ev[S][te_rows].tolist(),
        "call_p_win": [m5_apply_cal(float(v), cal_win[L]) for v in oos_win[L][te_rows]],
        "put_p_win": [m5_apply_cal(float(v), cal_win[S]) for v in oos_win[S][te_rows]],
        "dir_p_up": [m5_apply_cal(float(v), _cal2(live["dir"]["cal"])) for v in oos_dir[te_rows]],
    }


def fit_live_scalp_heads(
    X: np.ndarray,
    rv: np.ndarray,
    Ylive: np.ndarray,
    allow_call: np.ndarray,
    allow_put: np.ndarray,
    reg_at: np.ndarray,
    outs: Dict[Tuple[int, int], Any],
    active_setups: Sequence[Tuple[int, float, float]],
    si_mid: int,
    tx_mid: float,
    L: Tuple[int, int],
    S: Tuple[int, int],
    d: pd.DataFrame,
    atr_pts: np.ndarray,
    dir_rep: Dict[str, Any],
    l2: float,
    l2_reg: float,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Fit live global, side-conditioned, per-regime Ridge, and residual Histogram GBDT heads."""
    from .scalp import S1_REGIMES, _daycode, _ridge_multi_fit, _shift

    mu_l, sd_l, ym_l, W_l = _ridge_multi_fit(X[rv], Ylive, l2)
    Plive_tr = ym_l + ((X[rv] - mu_l) / sd_l) @ W_l
    c_rv, p_rv = allow_call[rv], allow_put[rv]
    mu_lc, sd_lc, ym_lc, W_lc = (
        _ridge_multi_fit(X[rv[c_rv]], Ylive[c_rv][:, [0, 2]], l2) if c_rv.sum() >= 200 else (mu_l, sd_l, ym_l[[0, 2]], W_l[:, [0, 2]])
    )
    mu_lp, sd_lp, ym_lp, W_lp = (
        _ridge_multi_fit(X[rv[p_rv]], Ylive[p_rv][:, [1, 3]], l2) if p_rv.sum() >= 200 else (mu_l, sd_l, ym_l[[1, 3]], W_l[:, [1, 3]])
    )
    Plive_tr[:, [0, 2]] = ym_lc + ((X[rv] - mu_lc) / sd_lc) @ W_lc
    Plive_tr[:, [1, 3]] = ym_lp + ((X[rv] - mu_lp) / sd_lp) @ W_lp

    regime_models: Dict[str, Any] = {}
    reg_rv = reg_at[rv]
    for rg in S1_REGIMES:
        m_rg = reg_rv == rg
        if m_rg.sum() >= 160:
            mu_r, sd_r, ym_r, W_r = _ridge_multi_fit(X[rv[m_rg]], Ylive[m_rg], l2_reg)
            Plive_tr[m_rg] = 0.25 * Plive_tr[m_rg] + 0.75 * (ym_r + ((X[rv[m_rg]] - mu_r) / sd_r) @ W_r)
            regime_models[rg] = {"mu": mu_r.tolist(), "sd": sd_r.tolist(), "ym": [float(v) for v in ym_r], "w": W_r.tolist()}

    rv_m = rv[np.isfinite(outs[(si_mid, 1)][3][rv]) & np.isfinite(outs[(si_mid, -1)][3][rv])]
    if len(rv_m) < 40:
        rv_m = rv
    ymid = np.nan_to_num(np.column_stack([outs[(si_mid, 1)][3][rv_m], outs[(si_mid, -1)][3][rv_m]]), nan=0.0)
    c_rvm, p_rvm, reg_rvm = allow_call[rv_m], allow_put[rv_m], reg_at[rv_m]
    mu_m, sd_m, ym_m, W_m = _ridge_multi_fit(X[rv_m], ymid, l2)
    Pmid_tr = ym_m + ((X[rv_m] - mu_m) / sd_m) @ W_m
    if c_rvm.sum() >= 200:
        mu_mc, sd_mc, ym_mc, W_mc = _ridge_multi_fit(X[rv_m[c_rvm]], ymid[c_rvm, 0:1], l2)
        Pmid_tr[:, 0:1] = ym_mc + ((X[rv_m] - mu_mc) / sd_mc) @ W_mc
    if p_rvm.sum() >= 200:
        mu_mp, sd_mp, ym_mp, W_mp = _ridge_multi_fit(X[rv_m[p_rvm]], ymid[p_rvm, 1:2], l2)
        Pmid_tr[:, 1:2] = ym_mp + ((X[rv_m] - mu_mp) / sd_mp) @ W_mp
    for rg in S1_REGIMES:
        m_rg = reg_rvm == rg
        if m_rg.sum() >= 160:
            mu_mr, sd_mr, ym_mr, W_mr = _ridge_multi_fit(X[rv_m[m_rg]], ymid[m_rg], l2_reg)
            Pmid_tr[m_rg] = 0.25 * Pmid_tr[m_rg] + 0.75 * (ym_mr + ((X[rv_m[m_rg]] - mu_mr) / sd_mr) @ W_mr)
    rv_gb_l = rv_m[c_rvm] if c_rvm.sum() >= 200 else rv_m
    res_l = (ymid[c_rvm, 0] - Pmid_tr[c_rvm, 0]) if c_rvm.sum() >= 200 else (ymid[:, 0] - Pmid_tr[:, 0])
    rv_gb_s = rv_m[p_rvm] if p_rvm.sum() >= 200 else rv_m
    res_s = (ymid[p_rvm, 1] - Pmid_tr[p_rvm, 1]) if p_rvm.sum() >= 200 else (ymid[:, 1] - Pmid_tr[:, 1])
    gbdt_live = {
        "long": FastHistGBDT(n_trees=12, lr=0.10, min_leaf=60, l2_leaf=35.0).fit(X[rv_gb_l], res_l).to_dict(),
        "short": FastHistGBDT(n_trees=12, lr=0.10, min_leaf=60, l2_leaf=35.0).fit(X[rv_gb_s], res_s).to_dict(),
        "dir": FastHistGBDT(n_trees=10, lr=0.08, min_leaf=90, l2_leaf=50.0).fit(X[rv], Ylive[:, 4] - Plive_tr[:, 4]).to_dict(),
    }
    live: Dict[str, Any] = {"_side_fits": ((mu_lc, sd_lc, ym_lc, W_lc), (mu_lp, sd_lp, ym_lp, W_lp))}
    mv = np.abs(_shift(d["Close"].to_numpy(float), _daycode(d.index), -1) - d["Close"].to_numpy(float)) / atr_pts
    live["dir"] = {
        "mu": mu_l.tolist(), "sd": sd_l.tolist(),
        "ym": float(ym_l[4]), "w": W_l[:, 4].tolist(),
        "cal": dir_rep.get("cal", [0.0, 1.0]), "move_x_atr": float(np.nanmean(mv[rv])) if len(rv) else float(np.nanmean(mv)),
    }
    return live, regime_models, gbdt_live


def ridge_pred_one(mm: Dict[str, Any], x_row: np.ndarray, ym_key: str = "ym", w_key: str = "w") -> Tuple[float, np.ndarray]:
    mu = np.asarray(mm["mu"], float)
    sd = np.asarray(mm["sd"], float)
    w = np.asarray(mm[w_key], float)
    z = (x_row - mu) / sd
    contrib = z * w
    return float(mm[ym_key] + contrib.sum()), contrib


def _cal2(seq: Any) -> Tuple[float, float]:
    return (float(seq[0]), float(seq[1]))


def s1_reading(
    M: Dict[str, Any],
    d: pd.DataFrame,
    bank: Optional[pd.DataFrame] = None,
    vix: Optional[pd.DataFrame] = None,
    now: Optional[datetime] = None,
    cost: Optional[float] = None,
    confirmed: bool = False,
    cost_src: str = "estimate",
    delta_override: Optional[float] = None,
    drift_monitor: Any = None,
    related: Optional[Dict[str, Any]] = None,
    greeks_by_side: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """CALL / PUT / WAIT for a scalp entered at the last candle's price, using per-regime + GBDT models,
    wrong-way trend blocks, per-side setups/thresholds, live option-chain Greeks, and calibrated conviction."""
    from .scalp import S1_FEATURES, S1_RULES, _infer_bar_minutes, s1_features

    t_start = time.perf_counter()
    now = now or datetime.now(IST)
    tf_min = int(M.get("tf_min") or _infer_bar_minutes(d))
    F, ex = s1_features(d, bank, vix, last_only=True, related=related)
    feat_names = M["features"]
    for fn in feat_names:
        if fn not in F.columns:
            F[fn] = 0.0
    x = F[feat_names].to_numpy(float)[-1]
    last_ex = ex.iloc[-1]
    px = float(last_ex["close"])
    atr_pts = float(last_ex["atr"])
    regime = str(last_ex["regime"])
    vwap_px = float(last_ex["avg"])
    e20_px = float(last_ex["e20"])
    e50_px = float(last_ex["e50"])
    tmin = int(last_ex["tmin"])
    cost_v = float(M["cost_pts"]) if cost is None else float(cost)
    if drift_monitor is not None:
        drift_monitor.observe(x, regime, cost_v if cost_src == "live option chain" else None)
    delta = float(delta_override) if delta_override and 0.15 <= delta_override <= 0.85 else float(M["delta"])

    reg_spec = (M.get("regime_models") or {}).get(regime)
    gbdt_spec = M.get("gbdt") or {}
    reg_pred: Optional[np.ndarray] = None
    reg_z_w: Optional[Tuple[np.ndarray, np.ndarray]] = None
    if reg_spec and len(reg_spec.get("mu", ())) == len(x):
        mu_r = np.asarray(reg_spec["mu"], float)
        sd_r = np.asarray(reg_spec["sd"], float)
        W_r = np.asarray(reg_spec["w"], float)
        ym_r = np.asarray(reg_spec["ym"], float)
        z_r = (x - mu_r) / sd_r
        reg_pred = ym_r + z_r @ W_r
        reg_z_w = (z_r, W_r)

    md = M["models"]["dir"]
    if "ym" in md:
        raw_dir, _ = ridge_pred_one(md, x)
        if reg_pred is not None:
            raw_dir = 0.25 * raw_dir + 0.75 * float(reg_pred[4])
        if "dir" in gbdt_spec:
            gb_d_val, _ = FastHistGBDT.predict_one_from_dict(gbdt_spec["dir"], x)
            raw_dir += gb_d_val
        p_up = m5_apply_cal(float(np.clip(raw_dir, 0.01, 0.99)), _cal2(md["cal"]))
    else:
        L_mod: Any = LogitModel()
        L_mod.mu, L_mod.sd, L_mod.w = np.array(md["mu"]), np.array(md["sd"]), np.array(md["w"])
        p_up = m5_apply_cal(float(L_mod.predict(x.reshape(1, -1))[0]), _cal2(md["cal"]))

    is_exp_bar = float(F["is_exp"].iloc[-1]) if "is_exp" in F.columns else float(F["expiry"].iloc[-1]) if "expiry" in F.columns else 0.0
    iv_chg_bar = float((related or {}).get("oc_iv_chg", F["oc_iv_chg"].iloc[-1] if "oc_iv_chg" in F.columns else 0.0))
    iv_jump_30m_bar = float(
        (related or {}).get(
            "put_iv_jump_30m",
            (related or {}).get("iv_jump_30m", iv_chg_bar),
        )
    )
    f_last_row = F.iloc[-1]
    enforce_struct = bool(M.get("enforce_entry_structure", str(M.get("version", "")) >= "s1-v7"))
    setup_overridden = ("_init_setup" in M) and (M["setup"] != M["_init_setup"])
    st_map = {} if setup_overridden else (M.get("setups_by_side") or {})
    sides: Dict[str, Any] = {}
    contribs: Dict[str, np.ndarray] = {}
    wrong_way: Dict[str, Optional[str]] = {}
    struct_eval: Dict[str, Dict[str, Any]] = {}
    for idx_s, (name, key) in enumerate((("CALL", "long"), ("PUT", "short"))):
        mm = M["models"][key]
        st_side = st_map.get(name) or M["setup"]
        h_s = int(st_side["hold"])
        hold_eff_s = float(st_side.get("eff_hold_min") or (h_s if tf_min <= 1 else min(90.0, round(0.55 * h_s * tf_min, 1))))
        g_side = (greeks_by_side or {}).get(name) if greeks_by_side else None
        d_side = float(g_side["delta"]) if (g_side and g_side.get("delta") and not delta_override) else delta
        if "kx" in mm:
            raw_pts, cb = ridge_pred_one(mm, x, "ym", "w")
            raw_win, _ = ridge_pred_one(mm, x, "ym_win", "w_win")
            if reg_pred is not None and reg_z_w is not None:
                raw_pts = 0.25 * raw_pts + 0.75 * float(reg_pred[idx_s])
                raw_win = 0.25 * raw_win + 0.75 * float(reg_pred[2 + idx_s])
                cb = 0.25 * cb + 0.75 * (reg_z_w[0] * reg_z_w[1][:, idx_s])
            if key in gbdt_spec:
                g_scale = float(mm.get("gbdt_scale", 1.0))
                gb_v, gb_cb = FastHistGBDT.predict_one_from_dict(gbdt_spec[key], x)
                raw_pts += g_scale * gb_v
                cb = cb + g_scale * gb_cb
            exp_nifty_pts = float(np.interp(raw_pts, mm["kx"], mm["ky"]))
            p = m5_apply_cal(float(np.clip(raw_win, 0.01, 0.99)), _cal2(mm["cal_win"]))
            ev = float(s1_option_ev(
                exp_nifty_pts, atr_pts, hold_eff_s, cost_v, delta=d_side, is_expiry=is_exp_bar, iv_chg=iv_chg_bar,
                gamma=(g_side or {}).get("gamma"), theta_hr=(g_side or {}).get("theta_hr"), vega=(g_side or {}).get("vega"),
            ))
            contribs[name] = cb
        else:
            L_s: Any = LogitModel()
            L_s.mu, L_s.sd, L_s.w = np.array(mm["mu"]), np.array(mm["sd"]), np.array(mm["w"])
            p = m5_apply_cal(float(L_s.predict(x.reshape(1, -1))[0]), _cal2(mm["cal"]))
            exp_nifty_pts = float(p * mm["win_pts"] + (1 - p) * mm["loss_pts"])
            ev = float(s1_option_ev(
                exp_nifty_pts, atr_pts, hold_eff_s, cost_v, delta=d_side, is_expiry=is_exp_bar, iv_chg=iv_chg_bar,
                gamma=(g_side or {}).get("gamma"), theta_hr=(g_side or {}).get("theta_hr"), vega=(g_side or {}).get("vega"),
            ))
            contribs[name] = np.zeros(len(feat_names))
        ww = wrong_way_reason(name, regime, px, vwap_px, e20_px, e50_px)
        wrong_way[name] = ww
        se = evaluate_live_entry_structure(
            name, f_last_row, last_ex, iv_jump_30m=iv_jump_30m_bar if name == "PUT" else 0.0
        )
        struct_eval[name] = se
        blk_struct = bool(enforce_struct and not se["ok"])
        sides[name] = {
            "p_win": round(p, 3),
            "ev": round(ev, 2),
            "exp_nifty_pts": round(exp_nifty_pts, 1),
            "blocked_wrong_way": bool(ww),
            "blocked_structure": blk_struct,
            "structure_reason": se["reason"] if blk_struct else "",
            "trigger": se["trigger"],
            "iv_cushion_pts": round(float(se["iv_cushion_pts"]), 2) if enforce_struct else 0.0,
            "greeks_src": "live_option_chain" if g_side else "analytical_fallback",
        }

    thr_overridden = ("_init_thr" in M) and (float(M["thr"]) != float(M["_init_thr"]))
    force_thr_override = thr_overridden and float(M["thr"]) <= -50.0
    tradable_map = M.get("tradable_sides") or {"CALL": True, "PUT": True}
    raw_thr_map = M.get("thr_sides") or {}
    thr_sides = {
        s: (float(M["thr"]) if thr_overridden or s not in raw_thr_map else float(raw_thr_map[s]))
        for s in ("CALL", "PUT")
    }
    for s in ("CALL", "PUT"):
        sides[s]["tradable"] = bool(tradable_map.get(s, True) or force_thr_override)

    allowed_sides = [
        s for s in ("CALL", "PUT")
        if not wrong_way[s]
        and not (sides[s].get("blocked_structure") and not force_thr_override)
        and (bool(tradable_map.get(s, True)) or force_thr_override)
    ]
    no_tradable = not any(bool(tradable_map.get(s, True)) for s in ("CALL", "PUT")) and not force_thr_override
    both_blocked = (len(allowed_sides) == 0) and not force_thr_override
    if allowed_sides:
        best = max(allowed_sides, key=lambda k: sides[k]["ev"])
    elif force_thr_override:
        best = max(sides, key=lambda k: sides[k]["ev"])
    elif regime == "UP":
        best = "CALL"
    elif regime == "DOWN":
        best = "PUT"
    else:
        best = max(sides, key=lambda k: sides[k]["ev"])
    other_side = "PUT" if best == "CALL" else "CALL"

    st = st_map.get(best) or M["setup"]
    g_best = (greeks_by_side or {}).get(best) if greeks_by_side else None
    if g_best and g_best.get("delta") and not delta_override:
        delta = float(g_best["delta"])
    T, S_pts = st["tx"] * atr_pts, st["ts"] * atr_pts
    hold_bars = int(st["hold"])
    hold_min = int(st.get("hold_min") or min(350, hold_bars * tf_min))
    iv_cush_best = 0.0 if force_thr_override else float(sides[best].get("iv_cushion_pts") or 0.0)
    thr_best = round(thr_sides[best] + iv_cush_best, 2)

    lot = nifty_lot_size()
    cb_best = contribs[best]
    top_idx = np.argsort(-np.abs(cb_best))[:5]
    drivers = [
        {
            "key": feat_names[i],
            "name": S1_FEATURES.get(feat_names[i], feat_names[i]),
            "impact": round(float(cb_best[i] * delta), 2),
            "val": round(float(x[i]), 2),
        }
        for i in top_idx
        if abs(cb_best[i]) > 1e-4
    ]

    ev_best = float(sides[best]["ev"])
    ev_margin = round(ev_best - float(sides[other_side]["ev"]), 2)
    req_margin = 0.0 if thr_overridden else float(M.get("side_margin", S1_RULES["side_margin"]))
    conviction = int(round(np.clip(float(sides[best]["p_win"]) * 100.0, 1.0, 99.0)))

    why: List[str] = []
    req_close_buf = max(15, 2 * tf_min) if tf_min > 1 else hold_bars
    in_time = S1_RULES["first_min"] <= tmin <= min(S1_RULES["last_min"], 375 - req_close_buf) and now.weekday() < 5
    if not in_time:
        why.append("entries only 9:20 - 3:10 PM")
    if no_tradable:
        why.append("CALL & PUT disabled – no proven edge")
    elif not bool(tradable_map.get(best, True)) and not force_thr_override:
        why.append(f"{best} disabled – no proven edge")
    elif both_blocked:
        st_reasons = [str(sides[s].get("structure_reason")) for s in ("CALL", "PUT") if sides[s].get("structure_reason")]
        why.append(st_reasons[0] if st_reasons else "both CALL & PUT blocked (regime/extension/trigger check) - WAIT")
    elif wrong_way[best] and not force_thr_override:
        why.append(str(wrong_way[best]))
    elif sides[best].get("blocked_structure") and not force_thr_override:
        why.append(str(sides[best].get("structure_reason") or f"{best} lacks structural trigger"))
    if ev_best < thr_best and not no_tradable:
        why.append(f"expected {ev_best:+.2f} pts after costs (needs {thr_best:+.2f} for {best})")
    if ev_margin < req_margin and not force_thr_override:
        why.append(f"side margin {ev_margin:+.2f} pts < {req_margin:+.2f} pts over {other_side}")
    if not M["gate"]["ok"]:
        why.append(M["gate"]["why"])

    latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    LATENCY.record("inference", latency_ms)
    return {
        "time": now.strftime("%H:%M:%S"),
        "bar": d.index[-1].strftime("%H:%M"),
        "confirmed": bool(confirmed),
        "tf": M.get("tf", f"{tf_min}m"),
        "tf_min": tf_min,
        "price": round(px, 2),
        "regime": regime,
        "atr_pts": round(atr_pts, 1),
        "delta": round(delta, 3),
        "vwap": round(vwap_px, 1),
        "vwap_dist_atr": round(float(f_last_row.get("d_avg", 0.0)), 2),
        "vix_lvl": round((float(f_last_row.get("v_lvl", 0.0)) + 1.0) * 15.0, 2),
        "vix_jump_30m_pct": round(float(last_ex.get("vix_jump_30m", 0.0)), 2),
        "atm_iv": (related or {}).get("atm_iv"),
        "pe_iv": (related or {}).get("pe_iv"),
        "put_iv_jump_30m": round(iv_jump_30m_bar, 2) if related is not None else None,
        "trigger": sides[best].get("trigger"),
        "ema20": round(e20_px, 1),
        "ema50": round(e50_px, 1),
        "orh": None if np.isnan(last_ex["orh"]) else round(float(last_ex["orh"]), 1),
        "orl": None if np.isnan(last_ex["orl"]) else round(float(last_ex["orl"]), 1),
        "cost_pts": round(cost_v, 2),
        "cost_src": cost_src,
        "latency_ms": latency_ms,
        "thr": thr_best,
        "thr_sides": thr_sides,
        "both_blocked": both_blocked,
        "ev_margin": ev_margin,
        "next1": {"p_up": round(p_up, 3), "move_pts": round(md["move_x_atr"] * atr_pts, 1)},
        "setup": {
            "hold": hold_bars,
            "hold_min": hold_min,
            "target_pts": round(T, 1),
            "stop_pts": round(S_pts, 1),
            "target_opt": round(delta * T, 1),
            "stop_opt": round(delta * S_pts, 1),
            "rr": round(st["tx"] / max(st["ts"], 0.1), 2),
        },
        "sides": sides,
        "best": best,
        "ev_best": ev_best,
        "ev_live": ev_best,
        "ev_rs_lot": round(ev_best * lot, 0),
        "conviction": conviction,
        "drivers": drivers,
        "signal": ("BUY " + best) if not why else "WAIT",
        "shadow": bool(
            in_time and not both_blocked and not wrong_way[best] and ev_best >= thr_best and ev_margin >= req_margin and not M["gate"]["ok"]
        ),
        "why": why,
    }


def s1_public(M: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """What the page needs about the model (no weights)."""
    from .scalp import S1_DEFAULT_TF, S1_DEFAULT_TF_MIN, S1_VERSION, s1_spec_hash

    if not M or not M.get("ok"):
        return {
            "ok": False,
            "reason": (M or {}).get("reason", "training..."),
            "days": (M or {}).get("days", 0),
            "tf": (M or {}).get("tf", S1_DEFAULT_TF),
            "tf_min": (M or {}).get("tf_min", S1_DEFAULT_TF_MIN),
        }
    use_tf = str(M.get("tf", S1_DEFAULT_TF))
    return {
        "ok": True,
        "version": M.get("version", S1_VERSION),
        "tf": use_tf,
        "tf_min": int(M.get("tf_min", int(use_tf.rstrip("m") or 15))),
        "spec_id": M.get("spec_id") or s1_spec_hash(use_tf),
        "days": M["days"],
        "first": M["first"],
        "last": M["last"],
        "setup": M["setup"],
        "setups_by_side": M.get("setups_by_side"),
        "tradable_sides": M.get("tradable_sides", {"CALL": True, "PUT": True}),
        "no_tradable_setup": bool(M.get("no_tradable_setup", False)),
        "thr_sides": M.get("thr_sides"),
        "thr": M["thr"],
        "gate": M["gate"],
        "report": M["report"],
        "cost_pts": M["cost_pts"],
        "validation": M.get("validation"),
        "config_id": s1_config_fingerprint(M),
        "trained": M["trained"],
        "secs": M.get("secs"),
        "inputs": len(M["features"]),
    }


def execute_scalp_desk_action(
    eng: Any,
    req: Dict[str, Any],
    now: datetime,
    account_fn: Callable[[], Dict[str, Any]],
    practice_cfg: Dict[str, Any],
) -> Tuple[int, Dict[str, Any]]:
    """Interactive scalper desk actions with strict 2-step manual confirmation & full risk enforcement.
    Never nests `cross_process_risk_lock` inside `eng.lock` so tick exits can never stall."""
    from . import config as _c
    from .context_filter import persist_closed_scalp
    from .portfolio_risk import s1_log_blocked

    act = str(req.get("action") or "")
    if act == "open":
        side = str(req.get("side") or "").upper()
        tok = str(req.get("confirm_token") or "")
        with eng.lock:
            arm = eng._manual_arm
            if not arm or not tok or arm.get("token") != tok or arm.get("side") != side or time.time() > arm.get("exp", 0):
                return 428, {"error": "confirmation required or expired - click ARM first, then CONFIRM within 15s"}
            eng._manual_arm = None
        try:
            with cross_process_risk_lock():
                with eng.lock:
                    ok, err, ctx = eng._manual_precheck(side, now)
                    if not ok:
                        return 409, {"error": err}
                    cfg_id = s1_config_fingerprint(eng.M)
                    pos = eng.paper.open(
                        ctx["base_R"], now, ctx["prem"], kind="manual", side=side,
                        bypass_guard=False, chain_pub=ctx["oc_pub"], config_id=cfg_id,
                        defer_side_effects=True,
                    )
                    if not pos:
                        return 409, {"error": (eng.paper.last_skip or {}).get("why", "order rejected")}
                    eng.last_manual_ts = now.timestamp()
                    eng.invalidate_today()
                    st_now = eng.paper.status(
                        ctx["base_R"]["price"], ctx["base_R"]["delta"], now, ctx["oc_pub"], persist_disk=False,
                    )
                eng.paper._flush_open_side_effects(pos)
                if pos.get("live_entry_rejected"):
                    return 409, {"error": str(pos.get("live_entry_error") or "live NFO BUY order rejected")}
                eng._notify_scalp_event(f"MANUAL SCALP {side} x{pos['lots']}L @ {pos['entry']}", "INFO")
                return 200, {"ok": True, "position": st_now}
        except RiskLockTimeoutError as exc:
            return 409, {"error": str(exc)}

    if act == "clear_manual":
        try:
            with cross_process_risk_lock():
                with eng.lock:
                    archived_n, kept_n = archive_invalid_manual_rows(_c.DB_FILE, eng.paper.COLS, now)
                    open_untouched = eng.paper.pos is not None
                    eng.invalidate_today()
                with ExecDB(_c.DB_FILE) as db:
                    db.event("-", "ARCHIVE_INVALID_MANUAL_TRADES", json.dumps({
                        "archived_rows": archived_n,
                        "kept_rows": kept_n,
                        "store": "sqlite:scalp_trades_archive",
                        "open_position_untouched": open_untouched,
                    }))
                return 200, {
                    "ok": True,
                    "archived_rows": archived_n,
                    "kept_rows": kept_n,
                    "open_position_untouched": open_untouched,
                }
        except RiskLockTimeoutError as exc:
            return 409, {"error": str(exc)}

    if act in ("book_half", "tighten_trail"):
        partial_row = None
        pos_ref = None
        resp: Dict[str, Any] = {}
        with eng.lock:
            if eng.paper.pos is None:
                return 409, {"error": "no open scalp position"}
            px = float(eng.last_px or eng.paper.pos["entry"])
            oc_pub = eng.chain.public() if eng.chain is not None else None
            d_val = eng._live_delta(eng.paper.pos["side"])
            if eng.paper.realistic:
                sim = s1_sim_option_pnl(eng.paper.pos, px, now, "book_50pct" if act == "book_half" else None, oc_pub)
                opt_p, slip_p = float(sim["option_pts"]), float(sim["slippage_pts"])
            else:
                opt_p = d_val * eng.paper.pos["sg"] * (px - eng.paper.pos["entry"]) - eng.paper.pos["cost"]
                slip_p = 0.0
            partial_row, resp = apply_open_position_action(
                act, eng.paper.pos, px, now, account_fn()["lot"], opt_p, slip_p
            )
            pos_ref = eng.paper.pos
            eng.invalidate_today()
        if partial_row is not None:
            if eng.paper.live_adapter is not None and (pos_ref or {}).get("live_opened"):
                if hasattr(eng.paper.live_adapter, "on_partial_close"):
                    eng.paper.live_adapter.on_partial_close(pos_ref or {}, int(partial_row.get("lots") or 0))
            with eng.paper._io_lock:
                persist_closed_scalp(partial_row, pos_ref or {}, eng.paper.COLS, db_file=_c.DB_FILE)
        if pos_ref is not None:
            if eng.paper.live_adapter is not None:
                eng.paper.live_adapter.sync_live_protection(pos_ref)
            eng.paper._sync_open_disk(0.0, force=True)
        return 200, resp

    if act == "close":
        target_book = str(req.get("book") or "paper")
        close_tr = None
        with eng.lock:
            book = eng.practice if target_book == "practice" else eng.paper
            if book.pos is None:
                return 409, {"error": "no open scalp position"}
            px = eng.last_px or book.pos["entry"]
            oc_pub = eng.chain.public() if eng.chain is not None else None
            close_tr = book._pop_close_transition(
                float(px), now, "manual flatten", eng._live_delta(book.pos["side"]), chain_pub=oc_pub,
            )
            eng.invalidate_today()
        row = book._flush_close_transition(*close_tr) if close_tr is not None else None
        return 200, {"ok": True, "closed": row}

    with eng.lock:
        if act == "arm_manual":
            side = str(req.get("side") or "").upper()
            ok, err, ctx = eng._manual_precheck(side, now)
            if not ok:
                s1_log_blocked({
                    "time": now.strftime("%Y-%m-%d %H:%M:%S"),
                    "bar": now.strftime("%H:%M"),
                    "source": "manual_arm",
                    "side": side,
                    "spot": eng.last_px,
                    "primary_reason": ctx.get("reason_code", "manual_blocked"),
                    "all_reasons": err,
                    "config_id": s1_config_fingerprint(eng.M),
                })
                return 409, {"error": err}
            tok = uuid.uuid4().hex[:12]
            qg = ctx.get("quote") or {}
            sz = ctx["sz"]
            bR = ctx["base_R"]
            ttl = float(PROD_SCALP_CONFIG["manual_confirm_ttl_s"])
            eng._manual_arm = {"token": tok, "side": side, "exp": time.time() + ttl}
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
                },
            }
        if act == "cancel_arm":
            eng._manual_arm = None
            return 200, {"ok": True}
        if act == "toggle_trail":
            on = not eng.paper.trail
            eng.paper.trail = eng.practice.trail = on
            return 200, {"ok": True, "trail": on}
        if act == "practice_mode":
            mode = str(req.get("mode") or "")
            if mode == "off":
                practice_cfg["on"] = False
            elif mode in ("trend", "model", "sniper"):
                practice_cfg["on"] = True
                practice_cfg["mode"] = mode
            else:
                return 400, {"error": "unknown practice mode"}
            return 200, {"ok": True, "on": practice_cfg["on"], "mode": practice_cfg["mode"], "research_only": True}
    return 400, {"error": "unknown scalp action"}


def compute_ev_threshold_curve(
    run_port_fn: Callable[[np.ndarray, float, float, np.ndarray, np.ndarray, float], np.ndarray],
    stats_fn: Callable[[np.ndarray, int], Dict[str, Any]],
    mask_sel: np.ndarray,
    sel_days: int,
    allow_call: np.ndarray,
    allow_put: np.ndarray,
    side_margin: float,
    thresholds: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0),
) -> List[Dict[str, Any]]:
    """Point 8: Evaluate selection performance across EV thresholds 0.0..2.0 pts so the chosen threshold
    can be checked for smoothness rather than a single lucky cut-off."""
    curve: List[Dict[str, Any]] = []
    for thr_v in thresholds:
        tv = float(thr_v)
        tr_c = run_port_fn(mask_sel, tv, tv, allow_call, allow_put, side_margin)
        st = stats_fn(tr_c, sel_days)
        n_tr_c = int(st.get("trades", 0))
        curve.append({
            "thr": round(tv, 2),
            "trades": n_tr_c,
            "calls": int(st.get("calls", 0)),
            "puts": int(st.get("puts", 0)),
            "win_pct": st.get("win_pct"),
            "avg_pts": st.get("avg_pts"),
            "profit_factor": st.get("profit_factor"),
            "anecdotal": n_tr_c < 50,
        })
    return curve


def verify_retrain_stability(
    d: pd.DataFrame,
    bank: Optional[pd.DataFrame] = None,
    vix: Optional[pd.DataFrame] = None,
    cost: Optional[float] = None,
    rules: Optional[Dict[str, Any]] = None,
    related: Optional[pd.DataFrame] = None,
    runs: int = 3,
    save_path: Optional[Any] = None,
) -> Dict[str, Any]:
    """Points 8, 10 & 16: Train `runs` times on the same dataset and verify deterministic CALL/PUT qualification,
    side mix, setups, regime breakdown, and trade counts — optionally saving next to the spec freeze."""
    import os as _os
    from pathlib import Path as _Path

    from .scalp import S1_VERSION, _infer_bar_minutes, s1_cost_pts, s1_spec_hash, s1_train

    use_cost = float(s1_cost_pts() if cost is None else cost)
    tf_m = int((rules or {}).get("tf_min") or _infer_bar_minutes(d))
    base_r = {**(rules or {}), "tf_min": tf_m, "extra_trials": 0}
    n_runs = max(2, int(runs))
    models = [s1_train(d, bank, vix, cost=use_cost, rules=base_r, related=related) for _ in range(n_runs)]
    if not all(m.get("ok") for m in models):
        return {"ok": False, "stable": False, "reason": models[0].get("reason", "train failed"), "runs": []}

    run_summaries: List[Dict[str, Any]] = []
    for idx_m, m in enumerate(models):
        sel = m["report"]["selection"]
        hold = m["report"]["holdout"]
        by_reg = {
            rk: {"trades": int(rv.get("trades", 0)), "avg_pts": float(rv.get("avg_pts", 0.0))}
            for rk, rv in (m["report"].get("by_regime") or {}).items()
        }
        run_summaries.append({
            "run": idx_m + 1,
            "tradable_sides": dict(m.get("tradable_sides") or {}),
            "sel_trades": int(sel.get("trades", 0)),
            "sel_calls": int(sel.get("calls", 0)),
            "sel_puts": int(sel.get("puts", 0)),
            "sel_avg_pts": float(sel.get("avg_pts", 0.0)),
            "hold_trades": int(hold.get("trades", 0)),
            "hold_calls": int(hold.get("calls", 0)),
            "hold_puts": int(hold.get("puts", 0)),
            "setups_by_side": m.get("setups_by_side"),
            "thr_sides": m.get("thr_sides"),
            "by_regime": by_reg,
        })

    ref = run_summaries[0]
    exact_match = all(
        r["tradable_sides"] == ref["tradable_sides"]
        and r["sel_trades"] == ref["sel_trades"]
        and r["sel_calls"] == ref["sel_calls"]
        and r["sel_puts"] == ref["sel_puts"]
        and r["hold_trades"] == ref["hold_trades"]
        and r["setups_by_side"] == ref["setups_by_side"]
        and r["thr_sides"] == ref["thr_sides"]
        and r["by_regime"] == ref["by_regime"]
        for r in run_summaries[1:]
    )
    out = {
        "ok": True,
        "stable": bool(exact_match),
        "checked_at": datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S"),
        "version": S1_VERSION,
        "spec_id": s1_spec_hash(f"{tf_m}m"),
        "tf": f"{tf_m}m",
        "runs_checked": n_runs,
        "runs": run_summaries,
        "tradable_sides": ref["tradable_sides"],
        "sel_trades": ref["sel_trades"],
        "sel_calls": ref["sel_calls"],
        "sel_puts": ref["sel_puts"],
        "by_regime": ref["by_regime"],
        "put_diagnostics": models[0]["report"].get("put_diagnostics"),
        "ev_threshold_curve": models[0]["report"].get("ev_threshold_curve"),
    }
    if save_path is not None:
        sp = _Path(save_path)
        sp.parent.mkdir(parents=True, exist_ok=True)
        tmp = sp.with_name(f".{sp.name}.{_os.getpid()}.tmp")
        tmp.write_text(json.dumps(out, indent=2, default=str))
        _os.replace(tmp, sp)
    return out
