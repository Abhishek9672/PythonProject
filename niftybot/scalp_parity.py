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
from .logs import log
from .scalp_v4 import (
    FastHistGBDT,
    apply_open_position_action,
    archive_invalid_manual_rows,
    evaluate_discovery_strategies,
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


_MIRROR_SWAP_PAIRS: Dict[str, Tuple[str, float]] = {
    "upw": ("loww", 1.0),
    "loww": ("upw", 1.0),
    "d_dhi": ("d_dlo", -1.0),
    "d_dlo": ("d_dhi", -1.0),
    "or_hi": ("or_lo", -1.0),
    "or_lo": ("or_hi", -1.0),
    "d_pdh": ("d_pdl", -1.0),
    "d_pdl": ("d_pdh", -1.0),
    "reg_up": ("reg_down", 1.0),
    "reg_down": ("reg_up", 1.0),
    "pb_in_up": ("pb_in_dn", 1.0),
    "pb_in_dn": ("pb_in_up", 1.0),
    "cascade_up": ("cascade_dn", 1.0),
    "cascade_dn": ("cascade_up", 1.0),
    "call_pdh_brk": ("put_pdl_brk", 1.0),
    "put_pdl_brk": ("call_pdh_brk", 1.0),
}
_MIRROR_NEG_FEATURES = frozenset({
    "r1", "r2", "r3", "r5", "r10", "r15", "r30", "r60", "body",
    "d_e20", "d_e50", "e_gap", "rsi", "d_avg", "d_open", "d_pdc", "gap",
    "hhll", "streak", "trend5", "x_avg_range", "x_r1_vol",
    "morn_d_avg", "morn_orb", "mid_d_avg", "aft_d_avg", "aft_d_open", "aft_r30",
    "pts_d_avg", "pts_aft_trend", "pts_morn_ext", "wick_net_pts",
    "b_r1", "b_r5", "b_rel5",
    "mf_obi", "mf_stk_buy", "mf_vwap_br", "mf_fut_oi_chg", "oc_pcr_dev", "oc_oi_skew",
})
_OPPOSITE_REGIME: Dict[str, str] = {"UP": "DOWN", "DOWN": "UP", "RANGE": "RANGE", "VOLATILE": "VOLATILE"}


def build_directional_mirror_matrix(feat_names: Sequence[str]) -> np.ndarray:
    """Point 1: Exact involution matrix `M_flip` (`X @ M_flip`) mapping raw features to PUT-mirrored directional space."""
    p = len(feat_names)
    idx_map = {nm: i for i, nm in enumerate(feat_names)}
    M_f = np.zeros((p, p), dtype=float)
    for i, nm in enumerate(feat_names):
        if nm in _MIRROR_SWAP_PAIRS and _MIRROR_SWAP_PAIRS[nm][0] in idx_map:
            j = idx_map[_MIRROR_SWAP_PAIRS[nm][0]]
            M_f[i, j] = _MIRROR_SWAP_PAIRS[nm][1]
        elif nm in _MIRROR_NEG_FEATURES:
            M_f[i, i] = -1.0
        else:
            M_f[i, i] = 1.0
    return M_f


def _ridge_to_raw_affine(
    mu: np.ndarray, sd: np.ndarray, ym: np.ndarray, W: np.ndarray, M_in: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert `ym + ((X @ M_in - mu) / sd) @ W` into exact raw-feature affine form `(b0, G)` (`b0 + X @ G`)."""
    u = W / sd[:, None]
    b0 = ym - (mu @ u)
    G = (M_in @ u) if M_in is not None else u
    return b0, G


def _raw_affine_to_basis(
    b0: np.ndarray, G: np.ndarray, mu_ref: np.ndarray, sd_ref: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Express `b0 + X @ G` identically in standardized `(mu_ref, sd_ref)` basis `(ym_out, W_out)`."""
    ym_out = b0 + (mu_ref @ G)
    W_out = sd_ref[:, None] * G
    return ym_out, W_out


def fit_symmetric_and_side_fold(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    c_mask: np.ndarray,
    p_mask: np.ndarray,
    reg_tr: np.ndarray,
    c_cols: Sequence[int],
    p_cols: Sequence[int],
    M_flip: np.ndarray,
    l2: float,
    l2_reg: float,
    side_blend: float = 0.25,
) -> Tuple[
    Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
]:
    """Point 1: Fit side-conditioned + sign-mirrored global & per-regime Ridge heads without bull-drift dilution.
    Returns `(base_fit, call_fit, put_fit, regime_fits)` in exact `(mu, sd, ym, W)` form for 1-for-1 live parity."""
    from .scalp import S1_REGIMES, _ridge_multi_fit

    n_tr = max(len(X_tr), 1)
    if n_tr >= 3000 and l2 <= 6000.0:
        scale_f = max(1.0, (55000.0 / float(n_tr)) ** (0.5 if l2 > 2500.0 else 0.75))
        l2 = l2 * scale_f
        l2_reg = l2_reg * scale_f

    mu_b, sd_b, ym_b, W_b = _ridge_multi_fit(X_tr, Y_tr, l2)
    c_idx = list(c_cols)
    p_idx = list(p_cols)
    has_c = int(c_mask.sum()) >= 80
    has_p = int(p_mask.sum()) >= 80

    if has_c or has_p:
        parts_x = []
        parts_y = []
        if has_c:
            parts_x.append(X_tr[c_mask])
            parts_y.append(Y_tr[c_mask][:, c_idx])
        if has_p:
            parts_x.append(X_tr[p_mask] @ M_flip)
            parts_y.append(Y_tr[p_mask][:, p_idx])
        X_mir = np.vstack(parts_x)
        Y_mir = np.vstack(parts_y)
        mu_m, sd_m, ym_m, W_m = _ridge_multi_fit(X_mir, Y_mir, l2)
        b_mc, G_mc = _ridge_to_raw_affine(mu_m, sd_m, ym_m, W_m, None)
        b_mp, G_mp = _ridge_to_raw_affine(mu_m, sd_m, ym_m, W_m, M_flip)
    else:
        b_mc, G_mc = _ridge_to_raw_affine(mu_b, sd_b, ym_b[c_idx], W_b[:, c_idx], None)
        b_mp, G_mp = _ridge_to_raw_affine(mu_b, sd_b, ym_b[p_idx], W_b[:, p_idx], None)

    if int(c_mask.sum()) >= 200:
        mu_c, sd_c, ym_cs, W_cs = _ridge_multi_fit(X_tr[c_mask], Y_tr[c_mask][:, c_idx], l2)
        b_cs, G_cs = _ridge_to_raw_affine(mu_c, sd_c, ym_cs, W_cs, None)
        b_c = side_blend * b_cs + (1.0 - side_blend) * b_mc
        G_c = side_blend * G_cs + (1.0 - side_blend) * G_mc
    else:
        mu_c, sd_c = mu_b, sd_b
        b_c, G_c = b_mc, G_mc
    ym_c, W_c = _raw_affine_to_basis(b_c, G_c, mu_c, sd_c)

    if int(p_mask.sum()) >= 200:
        mu_p, sd_p, ym_ps, W_ps = _ridge_multi_fit(X_tr[p_mask], Y_tr[p_mask][:, p_idx], l2)
        b_ps, G_ps = _ridge_to_raw_affine(mu_p, sd_p, ym_ps, W_ps, None)
        b_p = side_blend * b_ps + (1.0 - side_blend) * b_mp
        G_p = side_blend * G_ps + (1.0 - side_blend) * G_mp
    else:
        mu_p, sd_p = mu_b, sd_b
        b_p, G_p = b_mp, G_mp
    ym_p, W_p = _raw_affine_to_basis(b_p, G_p, mu_p, sd_p)

    reg_fits: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    total_cols = Y_tr.shape[1]
    other_cols = [j for j in range(total_cols) if j not in set(c_idx) and j not in set(p_idx)]

    for rg in S1_REGIMES:
        m_rg = reg_tr == rg
        if int(m_rg.sum()) < 120:
            continue
        mu_r, sd_r, ym_rb, W_rb = _ridge_multi_fit(X_tr[m_rg], Y_tr[m_rg], l2_reg)
        ym_r = ym_rb.copy()
        W_r = W_rb.copy()
        opp_rg = _OPPOSITE_REGIME.get(rg, rg)

        # CALL columns in regime `rg`: pool `rg` CALL bars + mirrored `opp_rg` PUT bars
        mc_r = m_rg & c_mask
        mp_opp = (reg_tr == opp_rg) & p_mask
        if int(mc_r.sum()) + int(mp_opp.sum()) >= 120:
            rx_c, ry_c = [], []
            if mc_r.any():
                rx_c.append(X_tr[mc_r])
                ry_c.append(Y_tr[mc_r][:, c_idx])
            if mp_opp.any():
                rx_c.append(X_tr[mp_opp] @ M_flip)
                ry_c.append(Y_tr[mp_opp][:, p_idx])
            mur_c, sdr_c, ymr_c, Wr_c = _ridge_multi_fit(np.vstack(rx_c), np.vstack(ry_c), l2_reg)
            br_c, Gr_c = _ridge_to_raw_affine(mur_c, sdr_c, ymr_c, Wr_c, None)
            if int(mc_r.sum()) >= 140:
                mus_rc, sds_rc, yms_rc, Ws_rc = _ridge_multi_fit(X_tr[mc_r], Y_tr[mc_r][:, c_idx], l2_reg)
                bs_rc, Gs_rc = _ridge_to_raw_affine(mus_rc, sds_rc, yms_rc, Ws_rc, None)
                br_c = side_blend * bs_rc + (1.0 - side_blend) * br_c
                Gr_c = side_blend * Gs_rc + (1.0 - side_blend) * Gr_c
        else:
            br_c, Gr_c = b_c, G_c
        ym_r[c_idx], W_r[:, c_idx] = _raw_affine_to_basis(br_c, Gr_c, mu_r, sd_r)

        # PUT columns in regime `rg`: pool `rg` PUT bars + mirrored `opp_rg` CALL bars
        mp_r = m_rg & p_mask
        mc_opp = (reg_tr == opp_rg) & c_mask
        if int(mp_r.sum()) + int(mc_opp.sum()) >= 120:
            rx_p, ry_p = [], []
            if mc_opp.any():
                rx_p.append(X_tr[mc_opp])
                ry_p.append(Y_tr[mc_opp][:, c_idx])
            if mp_r.any():
                rx_p.append(X_tr[mp_r] @ M_flip)
                ry_p.append(Y_tr[mp_r][:, p_idx])
            mur_p, sdr_p, ymr_p, Wr_p = _ridge_multi_fit(np.vstack(rx_p), np.vstack(ry_p), l2_reg)
            br_p, Gr_p = _ridge_to_raw_affine(mur_p, sdr_p, ymr_p, Wr_p, M_flip)
            if int(mp_r.sum()) >= 140:
                mus_rp, sds_rp, yms_rp, Ws_rp = _ridge_multi_fit(X_tr[mp_r], Y_tr[mp_r][:, p_idx], l2_reg)
                bs_rp, Gs_rp = _ridge_to_raw_affine(mus_rp, sds_rp, yms_rp, Ws_rp, None)
                br_p = side_blend * bs_rp + (1.0 - side_blend) * br_p
                Gr_p = side_blend * Gs_rp + (1.0 - side_blend) * Gr_p
        else:
            br_p, Gr_p = b_p, G_p
        ym_r[p_idx], W_r[:, p_idx] = _raw_affine_to_basis(br_p, Gr_p, mu_r, sd_r)

        if other_cols:
            ym_r[other_cols] = ym_rb[other_cols]
            W_r[:, other_cols] = W_rb[:, other_cols]
        reg_fits[rg] = (mu_r, sd_r, ym_r, W_r)

    return (mu_b, sd_b, ym_b, W_b), (mu_c, sd_c, ym_c, W_c), (mu_p, sd_p, ym_p, W_p), reg_fits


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
    feat_names: Optional[Sequence[str]] = None,
    tf_min: int = 1,
    n_days: int = 0,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """Fit live global, side-conditioned + mirrored, per-regime Ridge, and residual Histogram GBDT heads."""
    from .scalp import _daycode, _shift

    use_feats = list(feat_names) if feat_names is not None else [f"f{i}" for i in range(X.shape[1])]
    M_flip = build_directional_mirror_matrix(use_feats)
    c_rv, p_rv = allow_call[rv], allow_put[rv]
    reg_rv = reg_at[rv]

    # Build symmetric full-grid matrix on `rv` so `L = (si_c, 1)` pairs with `(si_c, -1)` and `S = (si_p, -1)` pairs with `(si_p, 1)`
    k_all = [(si, sgn) for si in range(len(active_setups)) for sgn in (1, -1)]
    m_k = len(k_all)
    Y_full = np.column_stack(
        [np.nan_to_num(outs[k][3][rv], nan=0.0) for k in k_all]
        + [np.nan_to_num((outs[k][2][rv] > 0).astype(float), nan=0.0) for k in k_all]
        + [Ylive[:, 4]]
    )
    c_cols_all = [i for i, k in enumerate(k_all) if k[1] > 0] + [m_k + i for i, k in enumerate(k_all) if k[1] > 0]
    p_cols_all = [i for i, k in enumerate(k_all) if k[1] < 0] + [m_k + i for i, k in enumerate(k_all) if k[1] < 0]
    (mu_l, sd_l, ym_l, W_l), (mu_fc, sd_fc, ym_fc, W_fc), (mu_fp, sd_fp, ym_fp, W_fp), reg_full = fit_symmetric_and_side_fold(
        X[rv], Y_full, c_rv, p_rv, reg_rv, c_cols_all, p_cols_all, M_flip, l2, l2_reg
    )

    idx_l = k_all.index(L)
    idx_s = k_all.index(S)
    n_c = len(active_setups)
    c_pos_l = [i for i, k in enumerate(k_all) if k[1] > 0].index(idx_l)
    p_pos_s = [i for i, k in enumerate(k_all) if k[1] < 0].index(idx_s)
    cols_5 = [idx_l, idx_s, m_k + idx_l, m_k + idx_s, 2 * m_k]

    ym_lc = ym_fc[[c_pos_l, n_c + c_pos_l]]
    W_lc = W_fc[:, [c_pos_l, n_c + c_pos_l]]
    ym_lp = ym_fp[[p_pos_s, n_c + p_pos_s]]
    W_lp = W_fp[:, [p_pos_s, n_c + p_pos_s]]

    Plive_tr = np.zeros((len(rv), 5), float)
    Plive_tr[:, [0, 2]] = ym_lc + ((X[rv] - mu_fc) / sd_fc) @ W_lc
    Plive_tr[:, [1, 3]] = ym_lp + ((X[rv] - mu_fp) / sd_fp) @ W_lp
    Plive_tr[:, 4] = ym_l[-1] + ((X[rv] - mu_l) / sd_l) @ W_l[:, -1]

    regime_models: Dict[str, Any] = {}
    for rg, (mu_r, sd_r, ym_r, W_r) in reg_full.items():
        m_rg = reg_rv == rg
        ym_r5 = ym_r[cols_5]
        W_r5 = W_r[:, cols_5]
        if m_rg.any():
            Plive_tr[m_rg] = 0.25 * Plive_tr[m_rg] + 0.75 * (ym_r5 + ((X[rv[m_rg]] - mu_r) / sd_r) @ W_r5)
        regime_models[rg] = {"mu": mu_r.tolist(), "sd": sd_r.tolist(), "ym": [float(v) for v in ym_r5], "w": W_r5.tolist()}

    idx_mid_l = k_all.index((si_mid, 1))
    idx_mid_s = k_all.index((si_mid, -1))
    c_pos_mid = [i for i, k in enumerate(k_all) if k[1] > 0].index(idx_mid_l)
    p_pos_mid = [i for i, k in enumerate(k_all) if k[1] < 0].index(idx_mid_s)
    Pmid_tr = np.column_stack([
        ym_fc[c_pos_mid] + ((X[rv] - mu_fc) / sd_fc) @ W_fc[:, c_pos_mid],
        ym_fp[p_pos_mid] + ((X[rv] - mu_fp) / sd_fp) @ W_fp[:, p_pos_mid],
    ])
    for rg, (mu_r, sd_r, ym_r, W_r) in reg_full.items():
        m_rg = reg_rv == rg
        if m_rg.any():
            Pmid_tr[m_rg, 0] = 0.25 * Pmid_tr[m_rg, 0] + 0.75 * (ym_r[idx_mid_l] + ((X[rv[m_rg]] - mu_r) / sd_r) @ W_r[:, idx_mid_l])
            Pmid_tr[m_rg, 1] = 0.25 * Pmid_tr[m_rg, 1] + 0.75 * (ym_r[idx_mid_s] + ((X[rv[m_rg]] - mu_r) / sd_r) @ W_r[:, idx_mid_s])

    ymid_rv = np.column_stack([Y_full[:, idx_mid_l], Y_full[:, idx_mid_s]])
    rv_gb_l = rv[c_rv] if c_rv.sum() >= 200 else rv
    res_l = (ymid_rv[c_rv, 0] - Pmid_tr[c_rv, 0]) if c_rv.sum() >= 200 else (ymid_rv[:, 0] - Pmid_tr[:, 0])
    rv_gb_s = rv[p_rv] if p_rv.sum() >= 200 else rv
    res_s = (ymid_rv[p_rv, 1] - Pmid_tr[p_rv, 1]) if p_rv.sum() >= 200 else (ymid_rv[:, 1] - Pmid_tr[:, 1])
    if tf_min == 5 and n_days >= 500:
        gb_long = FastHistGBDT(n_trees=8, lr=0.04, min_leaf=max(150, len(rv_gb_l) // 180), l2_leaf=120.0).fit(X[rv_gb_l], res_l).to_dict()
        gb_short = FastHistGBDT(n_trees=8, lr=0.04, min_leaf=max(150, len(rv_gb_s) // 180), l2_leaf=120.0).fit(X[rv_gb_s], res_s).to_dict()
    else:
        gb_leaf_l = max(60, len(rv_gb_l) // 250)
        gb_leaf_s = max(60, len(rv_gb_s) // 250)
        gb_l2_l = 35.0 * max(1.0, (25000.0 / max(len(rv_gb_l), 1)) ** 0.5)
        gb_l2_s = 35.0 * max(1.0, (25000.0 / max(len(rv_gb_s), 1)) ** 0.5)
        gb_long = FastHistGBDT(n_trees=12, lr=0.10, min_leaf=gb_leaf_l, l2_leaf=gb_l2_l).fit(X[rv_gb_l], res_l).to_dict()
        gb_short = FastHistGBDT(n_trees=12, lr=0.10, min_leaf=gb_leaf_s, l2_leaf=gb_l2_s).fit(X[rv_gb_s], res_s).to_dict()
    gbdt_live = {
        "long": gb_long,
        "short": gb_short,
        "dir": FastHistGBDT(n_trees=10, lr=0.08, min_leaf=max(90, len(rv) // 300), l2_leaf=50.0).fit(X[rv], Ylive[:, 4] - Plive_tr[:, 4]).to_dict(),
    }
    live: Dict[str, Any] = {"_side_fits": ((mu_fc, sd_fc, ym_lc, W_lc), (mu_fp, sd_fp, ym_lp, W_lp))}
    mv = np.abs(_shift(d["Close"].to_numpy(float), _daycode(d.index), -1) - d["Close"].to_numpy(float)) / atr_pts
    live["dir"] = {
        "mu": mu_l.tolist(), "sd": sd_l.tolist(),
        "ym": float(ym_l[-1]), "w": W_l[:, -1].tolist(),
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
            "raw_pts": round(float(raw_pts), 3) if "kx" in mm else round(float(exp_nifty_pts), 3),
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

    strat_cands = evaluate_discovery_strategies(f_last_row, last_ex, sides, tf_min=tf_min, delta=delta)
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
        "strategy_candidates": strat_cands,
        "ema20": round(e20_px, 1),
        "ema50": round(e50_px, 1),
        "orh": None if np.isnan(last_ex["orh"]) else round(float(last_ex["orh"]), 1),
        "orl": None if np.isnan(last_ex["orl"]) else round(float(last_ex["orl"]), 1),
        "cost_pts": round(cost_v, 2),
        "cost_src": cost_src,
        "latency_ms": latency_ms,
        "thr": thr_best,
        "thr_sides": thr_sides,
        "tradable_sides": {s: bool(tradable_map.get(s, True)) for s in ("CALL", "PUT")},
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
            target_bk = eng.paper if eng.paper.pos is not None else eng.practice
            if target_bk.pos is None:
                return 409, {"error": "no open scalp position"}
            px = float(eng.last_px or target_bk.pos["entry"])
            oc_pub = eng.chain.public() if eng.chain is not None else None
            d_val = eng._live_delta(target_bk.pos["side"])
            if target_bk.realistic:
                sim = s1_sim_option_pnl(target_bk.pos, px, now, "book_50pct" if act == "book_half" else None, oc_pub)
                opt_p, slip_p = float(sim["option_pts"]), float(sim["slippage_pts"])
            else:
                opt_p = d_val * target_bk.pos["sg"] * (px - target_bk.pos["entry"]) - target_bk.pos["cost"]
                slip_p = 0.0
            partial_row, resp = apply_open_position_action(
                act, target_bk.pos, px, now, account_fn()["lot"], opt_p, slip_p
            )
            pos_ref = target_bk.pos
            eng.invalidate_today()
        if partial_row is not None:
            if target_bk.live_adapter is not None and (pos_ref or {}).get("live_opened"):
                if hasattr(target_bk.live_adapter, "on_partial_close"):
                    target_bk.live_adapter.on_partial_close(pos_ref or {}, int(partial_row.get("lots") or 0))
            with target_bk._io_lock:
                persist_closed_scalp(partial_row, pos_ref or {}, target_bk.COLS, db_file=_c.DB_FILE)
        if pos_ref is not None:
            if target_bk.live_adapter is not None:
                target_bk.live_adapter.sync_live_protection(pos_ref)
            target_bk._sync_open_disk(0.0, force=True)
        return 200, resp

    if act == "close":
        req_book = req.get("book")
        close_tr = None
        with eng.lock:
            if req_book == "practice":
                book = eng.practice
            elif req_book == "paper":
                book = eng.paper
            else:
                book = eng.paper if eng.paper.pos is not None else eng.practice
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
            elif mode in ("discovery", "trend", "model", "sniper"):
                practice_cfg["on"] = True
                practice_cfg["mode"] = mode
            else:
                return 400, {"error": "unknown practice mode"}
            try:
                from . import config as _cfg_mod
                from .scalp_v4 import S1_PRACTICE as _live_practice_cfg
                if practice_cfg is _live_practice_cfg and not _cfg_mod.is_test_runner():
                    pm_payload: Dict[str, Any] = {"on": practice_cfg["on"], "mode": practice_cfg["mode"]}
                    if int(practice_cfg.get("paper_lots") or 0) > 0:
                        pm_payload["paper_lots"] = int(practice_cfg["paper_lots"])
                    (_cfg_mod.BASE_DIR / "practice_mode.json").write_text(json.dumps(pm_payload))
            except Exception as exc:
                log.warning("execute_scalp_desk_action: ignored error: %s", exc)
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
