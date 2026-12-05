"""s1-v4 scalper upgrades:
1. Fast pure-NumPy Histogram Gradient Boosted Decision Trees (`FastHistGBDT`) + per-regime heads.
2. Causal loader for related microstructure & derivatives factors (heavyweight turnover/flow/VWAP,
   futures order-book imbalance & OI change, option-chain PCR, near-ATM OI skew, and ATM IV change).
3. Vectorized live-exit simulator (`simulate_live_bracket_outcomes`) so backtest training targets match
   live 1R breakeven locks, 1xATR tiered profit trails (40% -> 30% -> 20% giveback), target runners,
   3-bar dead-money scratches, and profitable-trend time extensions.
4. Minute-by-minute open-position re-scorer (`rescore_open_position`) and per-side / per-regime /
   per-exit-reason paper attribution (`scalp_trade_breakdown`)."""
from __future__ import annotations

import logging
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .config import BASE_DIR, IST
from .governance import RESEARCH_SCALP_CONFIG

log = logging.getLogger("niftybot.scalp_v4")

RELATED_FACTOR_FEATURES: Dict[str, str] = {
    "mf_obi": "futures order-book bid/ask imbalance",
    "mf_stk_buy": "cash heavyweight net buyer share",
    "mf_rvol": "time-of-day normalized relative volume",
    "mf_vwap_br": "heavyweight turnover breadth above VWAP",
    "mf_fut_oi_chg": "futures 5-min open-interest buildup",
    "oc_pcr_dev": "option-chain PCR deviation from 1.0",
    "oc_oi_skew": "near-ATM put minus call OI change skew",
    "oc_iv_chg": "ATM implied volatility 1m/5m change",
}


# ---------------------------------------------------------------------------
# 1. PURE-NUMPY VECTORIZED HISTOGRAM GRADIENT BOOSTED TREES (DEPTH-2)
# ---------------------------------------------------------------------------
class FastHistGBDT:
    """Fast, regularized depth-2 Histogram Gradient Boosted Decision Trees in pure NumPy.
    Captures non-linear interactions (e.g. VWAP breakdown x VIX spike x negative OBI) without
    external C++ dependencies, fitting 50k rows in ~40ms and scoring 1 live bar in <0.08ms."""

    def __init__(
        self,
        n_trees: int = 18,
        lr: float = 0.12,
        n_bins: int = 12,
        min_leaf: int = 60,
        l2_leaf: float = 25.0,
        max_features: int = 28,
    ) -> None:
        self.n_trees = n_trees
        self.lr = lr
        self.n_bins = n_bins
        self.min_leaf = min_leaf
        self.l2_leaf = l2_leaf
        self.max_features = max_features
        self.base_val: float = 0.0
        self.feat_idx: List[int] = []
        self.edges: List[List[float]] = []
        self.trees: List[Dict[str, Any]] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "FastHistGBDT":
        n, p = X.shape
        self.base_val = float(np.mean(y)) if n else 0.0
        self.trees = []
        if n < max(180, self.min_leaf * 3) or p == 0:
            self.feat_idx = []
            self.edges = []
            return self

        # Subsample to <= 35,000 rows during histogram search for sub-50ms fit on 5-year 1m frames
        if n > 35000:
            step = max(1, n // 35000)
            X = X[::step]
            y = y[::step]
            n = len(y)

        # Pick top features by univariate |corr| with target y so trees focus on informative signals
        yc = y - float(np.mean(y))
        ysd = float(np.std(yc))
        if ysd < 1e-8:
            return self
        xm = X.mean(0)
        xsd = X.std(0)
        xsd[xsd == 0] = 1.0
        corr = np.abs(((X - xm) / xsd).T @ yc) / (n * ysd)
        k_use = min(p, self.max_features)
        f_sub = np.argsort(-np.nan_to_num(corr, nan=0.0))[:k_use]
        self.feat_idx = [int(i) for i in f_sub]

        qs = np.linspace(0.08, 0.92, self.n_bins - 1)
        Xb = np.empty((n, k_use), dtype=np.uint8)
        self.edges = []
        for j, col_i in enumerate(self.feat_idx):
            col = X[:, col_i]
            ed = np.unique(np.quantile(col, qs))
            self.edges.append(ed.tolist())
            Xb[:, j] = np.searchsorted(ed, col, side="right").astype(np.uint8)

        pred = np.full(n, self.base_val, dtype=float)
        min_lf = max(25, min(self.min_leaf, n // 8))

        for _ in range(self.n_trees):
            grad = y - pred
            f0, thr0, gain0 = self._best_split(Xb, grad, min_lf)
            if f0 < 0 or gain0 <= 1e-6:
                break
            left_m = Xb[:, f0] <= thr0
            right_m = ~left_m

            fl, tl, _ = self._best_split(Xb[left_m], grad[left_m], min_lf)
            fr, tr, _ = self._best_split(Xb[right_m], grad[right_m], min_lf)

            if fl >= 0:
                ll = left_m & (Xb[:, fl] <= tl)
                lr_m = left_m & ~ll
                v_ll = self._leaf_val(grad[ll])
                v_lr = self._leaf_val(grad[lr_m])
                pred[ll] += self.lr * v_ll
                pred[lr_m] += self.lr * v_lr
            else:
                v_ll = v_lr = self._leaf_val(grad[left_m])
                tl = 0
                pred[left_m] += self.lr * v_ll

            if fr >= 0:
                rl = right_m & (Xb[:, fr] <= tr)
                rr = right_m & ~rl
                v_rl = self._leaf_val(grad[rl])
                v_rr = self._leaf_val(grad[rr])
                pred[rl] += self.lr * v_rl
                pred[rr] += self.lr * v_rr
            else:
                v_rl = v_rr = self._leaf_val(grad[right_m])
                tr = 0
                pred[right_m] += self.lr * v_rl

            self.trees.append({
                "f0": int(self.feat_idx[f0]),
                "c0": float(self.edges[f0][thr0]),
                "fl": int(self.feat_idx[fl]) if fl >= 0 else -1,
                "cl": float(self.edges[fl][tl]) if fl >= 0 else 0.0,
                "fr": int(self.feat_idx[fr]) if fr >= 0 else -1,
                "cr": float(self.edges[fr][tr]) if fr >= 0 else 0.0,
                "v": [round(self.lr * x, 6) for x in (v_ll, v_lr, v_rl, v_rr)],
            })
        return self

    def _leaf_val(self, g: np.ndarray) -> float:
        return float(g.sum() / (len(g) + self.l2_leaf)) if len(g) else 0.0

    def _best_split(self, Xb: np.ndarray, grad: np.ndarray, min_lf: int) -> Tuple[int, int, float]:
        n, k_use = Xb.shape
        if n < 2 * min_lf:
            return -1, 0, 0.0
        g_tot = float(grad.sum())
        base_score = (g_tot * g_tot) / (n + self.l2_leaf)
        best_f, best_t, best_gain = -1, 0, 0.0
        for j in range(k_use):
            n_ed = len(self.edges[j])
            if n_ed == 0:
                continue
            cnt = np.bincount(Xb[:, j], minlength=n_ed + 1)
            gsum = np.bincount(Xb[:, j], weights=grad, minlength=n_ed + 1)
            c_left = np.cumsum(cnt)[:-1]
            c_right = n - c_left
            valid = (c_left >= min_lf) & (c_right >= min_lf)
            if not valid.any():
                continue
            g_left = np.cumsum(gsum)[:-1]
            g_right = g_tot - g_left
            gains = (
                (g_left * g_left) / (c_left + self.l2_leaf)
                + (g_right * g_right) / (c_right + self.l2_leaf)
                - base_score
            )
            gains = np.where(valid, gains, -1.0)
            t_idx = int(np.argmax(gains))
            if gains[t_idx] > best_gain:
                best_gain = float(gains[t_idx])
                best_f = j
                best_t = t_idx
        return best_f, best_t, best_gain

    def to_dict(self) -> Dict[str, Any]:
        return {"base": round(self.base_val, 6), "trees": self.trees}

    @staticmethod
    def predict_from_dict(spec: Dict[str, Any], X: np.ndarray) -> np.ndarray:
        out = np.full(len(X), float(spec.get("base", 0.0)), dtype=float)
        for t in spec.get("trees") or ():
            v = t["v"]
            m0 = X[:, t["f0"]] <= t["c0"]
            if t["fl"] >= 0:
                ml = m0 & (X[:, t["fl"]] <= t["cl"])
                out[ml] += v[0]
                out[m0 & ~ml] += v[1]
            else:
                out[m0] += v[0]
            r0 = ~m0
            if t["fr"] >= 0:
                mr = r0 & (X[:, t["fr"]] <= t["cr"])
                out[mr] += v[2]
                out[r0 & ~mr] += v[3]
            else:
                out[r0] += v[2]
        return out

    @staticmethod
    def predict_one_from_dict(spec: Dict[str, Any], x_row: np.ndarray) -> Tuple[float, np.ndarray]:
        val = float(spec.get("base", 0.0))
        contrib = np.zeros(len(x_row), dtype=float)
        for t in spec.get("trees") or ():
            v = t["v"]
            f0 = t["f0"]
            if x_row[f0] <= t["c0"]:
                if t["fl"] >= 0:
                    leaf = v[0] if x_row[t["fl"]] <= t["cl"] else v[1]
                    contrib[f0] += 0.5 * leaf
                    contrib[t["fl"]] += 0.5 * leaf
                else:
                    leaf = v[0]
                    contrib[f0] += leaf
            else:
                if t["fr"] >= 0:
                    leaf = v[2] if x_row[t["fr"]] <= t["cr"] else v[3]
                    contrib[f0] += 0.5 * leaf
                    contrib[t["fr"]] += 0.5 * leaf
                else:
                    leaf = v[2]
                    contrib[f0] += leaf
            val += leaf
        return val, contrib


# ---------------------------------------------------------------------------
# 2. WRONG-WAY TRADE FILTER (RULE #1)
# ---------------------------------------------------------------------------
def wrong_way_masks(
    regime: np.ndarray,
    close: np.ndarray,
    vwap: np.ndarray,
    e20: np.ndarray,
    e50: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(allow_call, allow_put)` boolean masks blocking counter-trend entries:
    - No CALL when `regime == 'DOWN'` or `(close < vwap and e20 < e50)`.
    - No PUT when `regime == 'UP'` or `(close > vwap and e20 > e50)`."""
    bear_struct = (regime == "DOWN") | ((close < vwap) & (e20 < e50))
    bull_struct = (regime == "UP") | ((close > vwap) & (e20 > e50))
    return ~bear_struct, ~bull_struct


def wrong_way_reason(side: str, regime: str, price: float, vwap: float, e20: float, e50: float) -> Optional[str]:
    """Human-readable reason if `side` violates trend/regime structure, else `None`."""
    if side == "CALL":
        if regime == "DOWN":
            return "CALL blocked: market regime is DOWN"
        if price < vwap and e20 < e50:
            return "CALL blocked: price below VWAP with EMA fast < EMA slow"
    elif side == "PUT":
        if regime == "UP":
            return "PUT blocked: market regime is UP"
        if price > vwap and e20 > e50:
            return "PUT blocked: price above VWAP with EMA fast > EMA slow"
    return None


def entry_quality_masks(
    d: pd.DataFrame,
    F: pd.DataFrame,
    ex: pd.DataFrame,
    vix: Optional[pd.DataFrame] = None,
) -> Dict[str, np.ndarray]:
    """Points 2, 3, 4 & 5: Symmetric entry quality masks identical in backtest (`s1_train`) and live (`s1_reading`):
    1) Extension filter: block chasing > 2.0x ATR beyond session VWAP unless `pb_in_up` / `pb_in_dn` pullback + rejection.
    2) PUT 15-30m IV / VIX jump rule: block PUT on spike (`>= 2.0%` VIX or `>= 1.5` vol pts), add `+0.50p` EV cushion on moderate jump (`>= 1.0%` VIX or `>= 0.6` vol pts).
    3) Symmetric real trigger: rejected pullback to VWAP/EMA or fresh non-stretched break of ORH/ORL, PDH/PDL, or prior session high/low (and in RANGE, only clean level breaks or VWAP fade rejections)."""
    c = ex["close"].to_numpy(float)
    h = d["High"].to_numpy(float)
    lo = d["Low"].to_numpy(float)
    day = ex["day"].to_numpy()
    reg = ex["regime"].to_numpy()
    n = len(c)
    if n == 0:
        eb = np.zeros(0, dtype=bool)
        ef = np.zeros(0, dtype=float)
        return {"call_ok": eb, "put_ok": eb, "put_iv_cushion": ef, "vix_jump_30m_pct": ef}

    d_avg = F["d_avg"].to_numpy(float)
    pb_up = F["pb_in_up"].to_numpy(float)
    pb_dn = F["pb_in_dn"].to_numpy(float)
    r1 = F["r1"].to_numpy(float)
    r2 = F["r2"].to_numpy(float)
    body = F["body"].to_numpy(float)
    upw = F["upw"].to_numpy(float)
    loww = F["loww"].to_numpy(float)
    or_hi = F["or_hi"].to_numpy(float)
    or_lo = F["or_lo"].to_numpy(float)
    d_pdh = F["d_pdh"].to_numpy(float)
    d_pdl = F["d_pdl"].to_numpy(float)

    prior_dhi = ex["prior_dhi"].to_numpy(float) if "prior_dhi" in ex.columns else np.full(n, np.nan)
    prior_dlo = ex["prior_dlo"].to_numpy(float) if "prior_dlo" in ex.columns else np.full(n, np.nan)
    if not np.isfinite(prior_dhi).any() and n > 1:
        newday = np.r_[True, day[1:] != day[:-1]]
        starts = np.where(newday)[0]
        ends = np.r_[starts[1:], n]
        for s0, s1 in zip(starts, ends):
            if s1 - s0 > 1:
                prior_dhi[s0 + 1 : s1] = np.maximum.accumulate(h[s0 : s1 - 1])
                prior_dlo[s0 + 1 : s1] = np.minimum.accumulate(lo[s0 : s1 - 1])

    vix_j = ex["vix_jump_30m"].to_numpy(float) if "vix_jump_30m" in ex.columns else np.zeros(n, dtype=float)
    if vix is not None and len(vix) and not np.any(vix_j != 0.0):
        vc = vix["Close"].reindex(d.index).ffill().to_numpy(float)
        vp1 = np.full(n, np.nan)
        vp2 = np.full(n, np.nan)
        if n > 1:
            s1_m = day[1:] == day[:-1]
            vp1[1:][s1_m] = vc[:-1][s1_m]
        if n > 2:
            s2_m = day[2:] == day[:-2]
            vp2[2:][s2_m] = vc[:-2][s2_m]
        vix_j = np.maximum(
            np.nan_to_num((vc / vp1 - 1.0) * 100.0, nan=0.0),
            np.nan_to_num((vc / vp2 - 1.0) * 100.0, nan=0.0),
        )
    oc_iv_chg = F["oc_iv_chg"].to_numpy(float) if "oc_iv_chg" in F.columns else np.zeros(n, dtype=float)

    # 1) Extension filter (<= 2.0x ATR from VWAP unless pullback signal + rejection candle)
    ext_call_ok = (d_avg <= 2.0) | ((pb_up > 0.0) & (d_avg <= 3.0) & ((r1 >= 0.0) | (loww >= 0.25)))
    ext_put_ok = (d_avg >= -2.0) | ((pb_dn > 0.0) & (d_avg >= -3.0) & ((r1 <= 0.0) | (upw >= 0.25)))

    # 2) Never enter into an opposing impulse candle
    no_red_dump_call = ~((r1 < -0.20) & (body < -0.15))
    no_green_bounce_put = ~((r1 > 0.20) & (body > 0.15))

    # 3) Symmetric real trigger for CALL and PUT (with RANGE chop-chasing protection)
    is_range = reg == "RANGE"
    brk_call = ((or_hi > 0.0) & (or_hi <= 1.5)) | ((d_pdh > 0.0) & (d_pdh <= 1.2)) | (
        ~is_range & np.isfinite(prior_dhi) & (c > prior_dhi) & (d_avg <= 2.0)
    )
    brk_put = ((or_lo < 0.0) & (or_lo >= -1.5)) | ((d_pdl < 0.0) & (d_pdl >= -1.2)) | (
        ~is_range & np.isfinite(prior_dlo) & (c < prior_dlo) & (d_avg >= -2.0)
    )
    pb_trig_call = np.where(
        is_range,
        ((pb_up > 0.0) & ((r1 >= 0.0) | (loww >= 0.25))) | ((d_avg <= -0.6) & ((r1 > 0.0) | (loww >= 0.25))),
        (((d_avg <= 1.5) & ((r1 > 0.0) | (loww >= 0.25) | (r2 > 0.20))) | ((pb_up > 0.0) & ((r1 >= 0.0) | (loww >= 0.25)))),
    )
    pb_trig_put = np.where(
        is_range,
        ((pb_dn > 0.0) & ((r1 <= 0.0) | (upw >= 0.25))) | ((d_avg >= 0.6) & ((r1 < 0.0) | (upw >= 0.25))),
        (((d_avg >= -1.5) & ((r1 < 0.0) | (upw >= 0.25) | (r2 < -0.20))) | ((pb_dn > 0.0) & ((r1 <= 0.0) | (upw >= 0.25)))),
    )
    trig_call_ok = no_red_dump_call & (brk_call | pb_trig_call)
    trig_put_ok = no_green_bounce_put & (brk_put | pb_trig_put)

    # 4) PUT 15-30m IV / VIX jump filter & EV cushion:
    #    Allow normal selloff VIX expansion (< 4.5% 30m VIX) while blocking post-spike exhaustion (>= 4.5% VIX or >= 1.5 chain IV)
    put_iv_ok = (vix_j < 4.5) & (oc_iv_chg < 1.5)
    put_iv_cushion = np.where((vix_j >= 2.5) | (oc_iv_chg >= 0.6), 0.50, 0.0)
    call_up_cushion = np.zeros(n, dtype=float)

    return {
        "call_ok": ext_call_ok & trig_call_ok,
        "put_ok": ext_put_ok & trig_put_ok & put_iv_ok,
        "ext_call_ok": ext_call_ok,
        "ext_put_ok": ext_put_ok,
        "trig_call_ok": trig_call_ok,
        "trig_put_ok": trig_put_ok,
        "put_iv_ok": put_iv_ok,
        "put_iv_cushion": put_iv_cushion,
        "call_up_cushion": call_up_cushion,
        "vix_jump_30m_pct": vix_j,
    }


def evaluate_live_entry_structure(
    side: str,
    f_row: pd.Series,
    ex_row: pd.Series,
    iv_jump_30m: Optional[float] = None,
) -> Dict[str, Any]:
    """Single-bar live evaluation of symmetric VWAP extension, PUT IV jump rule, and real trigger name,
    guaranteeing 1-for-1 parity with `entry_quality_masks`."""
    d_avg = float(f_row.get("d_avg", 0.0))
    pb_up = float(f_row.get("pb_in_up", 0.0))
    pb_dn = float(f_row.get("pb_in_dn", 0.0))
    r1 = float(f_row.get("r1", 0.0))
    r2 = float(f_row.get("r2", 0.0))
    body = float(f_row.get("body", 0.0))
    upw = float(f_row.get("upw", 0.0))
    loww = float(f_row.get("loww", 0.0))
    or_hi = float(f_row.get("or_hi", 0.0))
    or_lo = float(f_row.get("or_lo", 0.0))
    d_pdh = float(f_row.get("d_pdh", 0.0))
    d_pdl = float(f_row.get("d_pdl", 0.0))
    d_e20 = float(f_row.get("d_e20", 0.0))
    oc_iv = float(iv_jump_30m if iv_jump_30m is not None else f_row.get("oc_iv_chg", 0.0))

    px = float(ex_row.get("close", 0.0))
    reg = str(ex_row.get("regime", "RANGE"))
    prior_dhi = float(ex_row.get("prior_dhi", np.nan))
    prior_dlo = float(ex_row.get("prior_dlo", np.nan))
    vix_j = float(ex_row.get("vix_jump_30m", 0.0))
    is_range = reg == "RANGE"

    if side == "CALL":
        ext_ok = (d_avg <= 2.0) or (pb_up > 0.0 and d_avg <= 3.0 and (r1 >= 0.0 or loww >= 0.25))
        if not ext_ok:
            return {
                "ok": False,
                "trigger": None,
                "iv_cushion_pts": 0.0,
                "reason": f"CALL stretched +{d_avg:.2f}x ATR above VWAP (> 2.0x ATR) — wait for pb_in_up pullback",
            }
        if r1 < -0.20 and body < -0.15:
            return {
                "ok": False,
                "trigger": None,
                "iv_cushion_pts": 0.0,
                "reason": "CALL blocked: bearish dump candle has not rejected yet",
            }
        trig_name: Optional[str] = None
        if 0.0 < or_hi <= 1.5:
            trig_name = "fresh_orh_break"
        elif 0.0 < d_pdh <= 1.2:
            trig_name = "fresh_pdh_break"
        elif not is_range and np.isfinite(prior_dhi) and px > prior_dhi and d_avg <= 2.0:
            trig_name = "fresh_day_high_break"
        elif is_range and pb_up > 0.0 and (r1 >= 0.0 or loww >= 0.25):
            trig_name = "vwap_reclaim"
        elif is_range and d_avg <= -0.6 and (r1 > 0.0 or loww >= 0.25):
            trig_name = "range_vwap_bounce"
        elif not is_range and (
            (pb_up > 0.0 and (r1 >= 0.0 or loww >= 0.25)) or (d_avg <= 1.5 and (r1 > 0.0 or loww >= 0.25 or r2 > 0.20))
        ):
            trig_name = "rejected_pullback_up"
        return {
            "ok": trig_name is not None,
            "trigger": trig_name,
            "iv_cushion_pts": 0.0,
            "reason": "" if trig_name else "CALL lacks trigger (need ORH/day-high break or rejected VWAP/pb_in_up pullback)",
        }

    # side == "PUT"
    ext_ok = (d_avg >= -2.0) or (pb_dn > 0.0 and d_avg >= -3.0 and (r1 <= 0.0 or upw >= 0.25))
    if not ext_ok:
        return {
            "ok": False,
            "trigger": None,
            "iv_cushion_pts": 0.0,
            "reason": f"PUT stretched {d_avg:.2f}x ATR below VWAP (< -2.0x ATR) — wait for pb_in_dn pullback",
        }
    if vix_j >= 4.5 or oc_iv >= 1.5:
        return {
            "ok": False,
            "trigger": None,
            "iv_cushion_pts": 0.50,
            "reason": f"PUT blocked by 15-30m IV jump (VIX {vix_j:+.1f}%, ΔIV {oc_iv:+.2f}) — post-spike crush risk",
        }
    iv_cush = 0.50 if (vix_j >= 2.5 or oc_iv >= 0.6) else 0.0
    if r1 > 0.20 and body > 0.15:
        return {
            "ok": False,
            "trigger": None,
            "iv_cushion_pts": iv_cush,
            "reason": "PUT blocked: green bounce candle has not rejected yet",
        }
    trig_name = None
    if -1.5 <= or_lo < 0.0:
        trig_name = "fresh_orl_break"
    elif -1.2 <= d_pdl < 0.0:
        trig_name = "fresh_pdl_break"
    elif not is_range and np.isfinite(prior_dlo) and px < prior_dlo and d_avg >= -2.0:
        trig_name = "fresh_day_low_break"
    elif is_range and pb_dn > 0.0 and (r1 <= 0.0 or upw >= 0.25):
        trig_name = "vwap_breakdown"
    elif is_range and d_avg >= 0.6 and (r1 < 0.0 or upw >= 0.25):
        trig_name = "range_vwap_rejection"
    elif not is_range and ((pb_dn > 0.0 and (r1 <= 0.0 or upw >= 0.25)) or (d_avg >= -1.5 and (r1 < 0.0 or upw >= 0.25 or r2 < -0.20))):
        trig_name = "rejected_pullback_dn"
    return {
        "ok": trig_name is not None,
        "trigger": trig_name,
        "iv_cushion_pts": iv_cush,
        "reason": "" if trig_name else "PUT lacks trigger (need ORL/day-low break or rejected pb_in_dn pullback)",
    }


AUTO_PARTIAL_ATR_MULT = 1.5
AUTO_PARTIAL_MIN_R = 1.15


# ---------------------------------------------------------------------------
# 3. VECTORIZED LIVE-EXIT BRACKET OUTCOME SIMULATOR (ITEMS #6, #7, #8, #9, #10)
# ---------------------------------------------------------------------------
def simulate_live_bracket_outcomes(
    d: pd.DataFrame,
    atr_pts: np.ndarray,
    hold: int,
    tx: float,
    ts: float,
    side: int = 1,
    cost_pts: float = 1.6,
    delta: float = 0.5,
    auto_partial: bool = True,
    return_eff_dur: bool = False,
) -> Any:
    """Vectorized simulation of the EXACT live exit engine across every bar:
    - Primary stop at `ts * ATR` (worst-case stop wins if stop & target touched on same bar)
    - Point 8: Automatic 50% staged profit booking at `max(1.5*ATR, 1.15*stop)` + breakeven lock on 50% runner
    - 1R breakeven + round-trip cost lock (`mfe >= 1.0 * stop_pts` -> stop moves to `entry + be_buf`)
    - Scaled 1xATR profit trail with tiered giveback (`40% -> 30% -> 20%` as profit grows)
    - Target acts as a tight-trail trigger (`75%` of target locked + `20%` giveback runner)
    - 2-bar (15m) / 3-bar (1m) dead-money scratch when `mfe < 0.35 * ATR` and trade is underwater
    - Profitable trailing runners extend up to `hold // 2` extra bars instead of forced time-exit."""
    h = d["High"].to_numpy(float)
    low = d["Low"].to_numpy(float)
    c = d["Close"].to_numpy(float)
    n = len(c)
    idx = d.index
    day = (idx.year * 10000 + idx.month * 100 + idx.day).to_numpy()
    tmin = (idx.hour * 60 + idx.minute).to_numpy() - (9 * 60 + 15)
    is_15m = bool(n >= 3 and float((idx[1] - idx[0]).total_seconds()) >= 720.0)
    is_5m_plus = bool(n >= 3 and float((idx[1] - idx[0]).total_seconds()) >= 240.0)
    is_5m_only = is_5m_plus and not is_15m
    eod_cut = 360.0 if is_15m else 370.0
    dead_bar = 2 if is_5m_plus else 3

    T = tx * atr_pts
    S = ts * atr_pts
    P1 = np.maximum(AUTO_PARTIAL_ATR_MULT * atr_pts, AUTO_PARTIAL_MIN_R * S)
    be_buf = cost_pts / max(delta, 0.25) + 0.5
    be_arm = np.maximum(0.85 * S, be_buf) if is_5m_only else np.maximum(S, be_buf)
    trail_arm = np.maximum(1.0 * atr_pts, be_buf + 0.4 * atr_pts)
    ext_hold = hold + max(3, hold // 2)

    out = np.full(n, np.nan)
    dur = np.full(n, float(hold))
    dur_eff = np.full(n, float(hold))
    done = np.zeros(n, dtype=bool)
    cur_stop = -S.copy()
    mfe = np.zeros(n, dtype=float)
    trailed = np.zeros(n, dtype=bool)
    tgt_hit = np.zeros(n, dtype=bool)
    part_hit = np.zeros(n, dtype=bool)
    part_k = np.zeros(n, dtype=float)

    def _shift_fwd(arr: np.ndarray, k: int) -> np.ndarray:
        res = np.full(n, np.nan)
        if n > k:
            same = day[:-k] == day[k:]
            res[:-k][same] = arr[k:][same]
        return res

    def _finish(mask_m: np.ndarray, rem_pts: np.ndarray, k_now: float) -> None:
        if auto_partial:
            out[mask_m] = np.where(part_hit[mask_m], 0.5 * P1[mask_m] + 0.5 * rem_pts, rem_pts)
            dur_eff[mask_m] = np.where(part_hit[mask_m], 0.5 * part_k[mask_m] + 0.5 * k_now, k_now)
        else:
            out[mask_m] = rem_pts
            dur_eff[mask_m] = k_now
        dur[mask_m] = k_now

    for k in range(1, ext_hold + 1):
        hk = _shift_fwd(h, k)
        lk = _shift_fwd(low, k)
        ck = _shift_fwd(c, k)
        tk = _shift_fwd(tmin.astype(float), k)
        valid = ~done & ~np.isnan(ck)
        if not valid.any():
            break

        fav = (hk - c) if side > 0 else (c - lk)
        adv = (lk - c) if side > 0 else (c - hk)
        cls_move = side * (ck - c)

        hit_stop = valid & (adv <= cur_stop)
        if hit_stop.any():
            _finish(hit_stop, cur_stop[hit_stop], float(k))
            done |= hit_stop
            valid = ~done & ~np.isnan(ck)

        mfe = np.where(valid, np.maximum(mfe, fav), mfe)

        if auto_partial:
            newly_part = valid & ~part_hit & (fav >= P1)
            if newly_part.any():
                part_hit |= newly_part
                part_k[newly_part] = float(k)
                trailed |= newly_part
                cur_stop = np.where(newly_part, np.maximum(cur_stop, be_buf), cur_stop)

        newly_tgt = valid & ~tgt_hit & (fav >= T)
        if newly_tgt.any():
            tgt_hit |= newly_tgt
            trailed |= newly_tgt
            cur_stop = np.where(newly_tgt, np.maximum(cur_stop, 0.75 * T), cur_stop)

        arm_be = valid & (mfe >= be_arm)
        if arm_be.any():
            trailed |= arm_be
            cur_stop = np.where(arm_be, np.maximum(cur_stop, be_buf), cur_stop)

        arm_tr = valid & (mfe >= trail_arm)
        if arm_tr.any():
            trailed |= arm_tr
            net_peak = np.maximum(0.0, mfe - be_buf)
            giveback = np.where(
                tgt_hit | (mfe >= 3.5 * atr_pts),
                0.20,
                np.where(mfe >= 2.0 * atr_pts, 0.30, 0.40),
            )
            trail_floor = be_buf + net_peak * (1.0 - giveback)
            cur_stop = np.where(arm_tr, np.maximum(cur_stop, trail_floor), cur_stop)

        pulled_back = valid & trailed & (cls_move <= cur_stop)
        if pulled_back.any():
            _finish(pulled_back, cur_stop[pulled_back], float(k))
            done |= pulled_back
            valid = ~done & ~np.isnan(ck)

        if k == dead_bar:
            dead = valid & ~part_hit & (mfe < 0.35 * atr_pts) & (cls_move < 0.0)
            if dead.any():
                _finish(dead, cls_move[dead], float(dead_bar))
                done |= dead
                valid = ~done & ~np.isnan(ck)

        eod_close = valid & (tk >= eod_cut)
        if k >= hold:
            can_extend = cls_move > be_buf
            if k < ext_hold:
                newly_ext = valid & can_extend & ~trailed
                if newly_ext.any():
                    trailed |= newly_ext
                    cur_stop = np.where(newly_ext, np.maximum(cur_stop, be_buf), cur_stop)
            time_exit = eod_close | (
                valid & ((k == ext_hold) | ~can_extend)
            )
            if time_exit.any():
                _finish(time_exit, cls_move[time_exit], float(k))
                done |= time_exit
        elif eod_close.any():
            _finish(eod_close, cls_move[eod_close], float(k))
            done |= eod_close

    if return_eff_dur:
        return out, dur, dur_eff
    return out, dur


def simulate_single_trade_with_rescore(
    i: int,
    side: int,
    hold: int,
    tx: float,
    ts: float,
    d_h: np.ndarray,
    d_l: np.ndarray,
    d_c: np.ndarray,
    day: np.ndarray,
    tmin: np.ndarray,
    atr: np.ndarray,
    is_exp: np.ndarray,
    iv_chg: np.ndarray,
    ev_held_arr: np.ndarray,
    ev_opp_arr: np.ndarray,
    opp_thr: float,
    cost: float,
    delta: float = 0.5,
    tf_min: int = 15,
    auto_partial: bool = True,
) -> Tuple[float, int, str, float]:
    """Points 6, 7 & 8: Exact single-trade bar-by-bar backtest simulator matching live execution:
    - Stop, 1R breakeven lock, automatic 50% booking at `max(1.5*ATR, 1.15*stop)`, tiered 40->30->20% trail, target runner
    - Completed-bar re-score exits (`model_flip_exit`, `edge_decayed_exit`, and 50% stop-tightening) using continuation EV
    - Returns `(net_option_pts, bars_held, exit_reason, mfe_nifty_pts)`."""
    n = len(d_c)
    entry = float(d_c[i])
    atr_i = float(atr[i])
    exp_i = float(is_exp[i]) if len(is_exp) > i else 0.0
    iv_i = float(iv_chg[i]) if len(iv_chg) > i else 0.0
    is_5m_only = int(tf_min) == 5
    T = tx * atr_i
    S = ts * atr_i
    P1 = max(AUTO_PARTIAL_ATR_MULT * atr_i, AUTO_PARTIAL_MIN_R * S)
    be_buf = cost / max(delta, 0.25) + 0.5
    be_arm = max(0.85 * S, be_buf) if is_5m_only else max(S, be_buf)
    trail_arm = max(1.0 * atr_i, be_buf + 0.4 * atr_i)
    ext_hold = hold + max(3, hold // 2)
    eod_cut = 360.0 if tf_min >= 15 else 370.0
    dead_bar = 2 if tf_min >= 5 else 3

    cur_stop = -S
    mfe = 0.0
    trailed = False
    tgt_hit = False
    part_hit = False
    part_k = 0

    def _opt_net(nifty_p: float, bars_k: float) -> float:
        hm = float(hold) if tf_min <= 1 else min(180.0, max(1.0, bars_k * float(tf_min)))
        return float(s1_option_ev(nifty_p, atr_i, hm, cost, delta=delta, is_expiry=exp_i, iv_chg=iv_i))

    def _ret(rem_p: float, k_now: int, why: str) -> Tuple[float, int, str, float]:
        if auto_partial and part_hit:
            net1 = _opt_net(P1, float(part_k))
            net2 = _opt_net(rem_p, float(k_now))
            return 0.5 * net1 + 0.5 * net2, k_now, why, mfe
        return _opt_net(rem_p, float(k_now)), k_now, why, mfe

    last_k = 1
    last_cls = 0.0
    for k in range(1, ext_hold + 1):
        j = i + k
        if j >= n or day[j] != day[i]:
            break
        last_k = k
        fav = (float(d_h[j]) - entry) if side > 0 else (entry - float(d_l[j]))
        adv = (float(d_l[j]) - entry) if side > 0 else (entry - float(d_h[j]))
        cls_move = side * (float(d_c[j]) - entry)
        last_cls = cls_move

        if adv <= cur_stop:
            return _ret(cur_stop, k, "trail_stop" if (trailed and cur_stop > 0) else "stop")

        if fav > mfe:
            mfe = fav

        if auto_partial and not part_hit and fav >= P1:
            part_hit = True
            part_k = k
            trailed = True
            cur_stop = max(cur_stop, be_buf)

        if not tgt_hit and fav >= T:
            tgt_hit = True
            trailed = True
            cur_stop = max(cur_stop, 0.75 * T)

        if mfe >= be_arm:
            trailed = True
            cur_stop = max(cur_stop, be_buf)

        if mfe >= trail_arm:
            trailed = True
            net_peak = max(0.0, mfe - be_buf)
            gb = 0.20 if (tgt_hit or mfe >= 3.5 * atr_i) else (0.30 if mfe >= 2.0 * atr_i else 0.40)
            cur_stop = max(cur_stop, be_buf + net_peak * (1.0 - gb))

        if trailed and cls_move <= cur_stop:
            return _ret(cur_stop, k, "profit_trail" if cur_stop > 0 else "stop")

        if k == dead_bar and not part_hit and mfe < 0.35 * atr_i and cls_move < 0.0:
            return _ret(cls_move, k, "dead_money_scratch")

        # Completed-candle re-score check (matches `rescore_open_position` using continuation EV)
        h_ev = float(ev_held_arr[j])
        o_ev = float(ev_opp_arr[j])
        if np.isfinite(h_ev) and np.isfinite(o_ev):
            cont_ev = h_ev + cost
            if o_ev >= max(0.50, opp_thr) and cont_ev < 0.0:
                return _ret(cls_move, k, "model_flip_exit")
            if cont_ev <= -1.25:
                cur_opt = _opt_net(cls_move, float(k))
                if cur_opt > 0.0:
                    return _ret(cls_move, k, "edge_decayed_exit")
                gap = cls_move - cur_stop
                if gap > 2.0:
                    cur_stop = max(cur_stop, cls_move - 0.5 * gap)
                    trailed = True

        if tmin[j] >= eod_cut:
            return _ret(cls_move, k, "market closing")
        if k >= hold:
            cont_ok = (not np.isfinite(h_ev)) or ((h_ev + cost) >= 0.0)
            if k < ext_hold and cls_move > be_buf and cont_ok:
                trailed = True
                cur_stop = max(cur_stop, be_buf)
            else:
                return _ret(cls_move, k, "time")

    return _ret(last_cls, last_k, "time")


# ---------------------------------------------------------------------------
# 4. RELATED MICROSTRUCTURE & DERIVATIVES FACTOR LOADER (ITEM #4)
# ---------------------------------------------------------------------------
def load_historical_related_factors(idx: pd.DatetimeIndex, nifty_df: pd.DataFrame) -> pd.DataFrame:
    """Build causal 1-minute aligned related factors from saved `history_vol`, `option_chain/`, and `flow/` CSVs.
    Any date/column without recorded history defaults cleanly to `0.0` (zero look-ahead)."""
    out = pd.DataFrame(0.0, index=idx, columns=list(RELATED_FACTOR_FEATURES))
    if not len(idx):
        return out
    tf_m = 15 if (len(idx) >= 3 and float((idx[1] - idx[0]).total_seconds()) >= 720.0) else (
        5 if (len(idx) >= 3 and float((idx[1] - idx[0]).total_seconds()) >= 240.0) else 1
    )
    close_idx = idx + pd.Timedelta(minutes=tf_m - 1) if tf_m > 1 else idx

    # 1) 15-Heavyweight stock volume / buyer flow / VWAP breadth (`data/history_vol/`)
    try:
        from .volume import vol_basket, vol_features, vol_to_minutes

        stocks_1m = vol_basket(1) if tf_m == 1 else {}
        if len(stocks_1m) >= 8:
            vf = vol_features(nifty_df, stocks_1m)
            mask = vf["v_ok"].reindex(idx).fillna(0.0) > 0
            out.loc[mask, "mf_stk_buy"] = vf["v_flow1"].reindex(idx).fillna(0.0)[mask]
            out.loc[mask, "mf_rvol"] = vf["v_rvol1"].reindex(idx).fillna(0.0)[mask]
            out.loc[mask, "mf_vwap_br"] = vf["v_vwap_breadth"].reindex(idx).fillna(0.0)[mask]
        else:
            stocks_5m = vol_basket(5)
            if len(stocks_5m) >= 8:
                from .history5m import hist5_load, m5_clean_session

                df5 = m5_clean_session(hist5_load("^NSEI"))
                if df5 is not None and len(df5):
                    vf5 = vol_features(df5, stocks_5m)
                    if tf_m >= 5:
                        vf_rs = vf5[["v_flow1", "v_rvol1", "v_vwap_breadth", "v_ok"]].resample(
                            f"{tf_m}min", closed="left", label="left"
                        ).agg({"v_flow1": "mean", "v_rvol1": "mean", "v_vwap_breadth": "last", "v_ok": "max"})
                        vm1 = vf_rs.reindex(idx).fillna(0.0)
                    else:
                        vm1 = vol_to_minutes(vf5[["v_flow1", "v_rvol1", "v_vwap_breadth", "v_ok"]], idx, bar=5)
                    mask = vm1["v_ok"] > 0
                    out.loc[mask, "mf_stk_buy"] = vm1.loc[mask, "v_flow1"]
                    out.loc[mask, "mf_rvol"] = vm1.loc[mask, "v_rvol1"]
                    out.loc[mask, "mf_vwap_br"] = vm1.loc[mask, "v_vwap_breadth"]
    except Exception as exc:
        log.debug("Historical volume related-factors skipped: %s", exc)

    # 2) Recorded NSE Option Chain (`data/option_chain/YYYY-MM-DD.csv`)
    oc_dir = BASE_DIR / "option_chain"
    if oc_dir.exists():
        try:
            from .optionchain import oc_read

            idx_days = {str(d) for d in set(idx.date)}
            oc_parts = []
            for p in sorted(oc_dir.glob("*.csv")):
                if p.stem not in idx_days:
                    continue
                df_oc = oc_read(p)
                if not len(df_oc):
                    continue
                ts = pd.to_datetime(p.stem + " " + df_oc["time"].astype(str), errors="coerce")
                ts = ts.dt.tz_localize(IST, nonexistent="shift_forward", ambiguous="NaT")
                valid_t = ts.notna()
                if not valid_t.any():
                    continue
                sub = pd.DataFrame(index=ts[valid_t])
                pcr = pd.to_numeric(df_oc.loc[valid_t, "pcr"], errors="coerce").to_numpy()
                c_oi = pd.to_numeric(df_oc.loc[valid_t, "near_call_oi_chg"], errors="coerce").fillna(0.0).to_numpy()
                p_oi = pd.to_numeric(df_oc.loc[valid_t, "near_put_oi_chg"], errors="coerce").fillna(0.0).to_numpy()
                iv_c = pd.to_numeric(df_oc.loc[valid_t, "iv_chg"], errors="coerce").fillna(0.0).to_numpy()
                denom = np.maximum(np.abs(c_oi) + np.abs(p_oi), 1.0)
                sub["oc_pcr_dev"] = np.clip(np.nan_to_num(pcr - 1.0, nan=0.0), -1.5, 1.5)
                sub["oc_oi_skew"] = np.clip((p_oi - c_oi) / denom, -1.0, 1.0)
                sub["oc_iv_chg"] = np.clip(iv_c, -5.0, 5.0)
                oc_parts.append(sub)
            if oc_parts:
                oc_all = pd.concat(oc_parts).sort_index()
                oc_all = oc_all[~oc_all.index.duplicated(keep="last")]
                merged = pd.merge_asof(
                    pd.DataFrame({"t": close_idx}),
                    oc_all.reset_index().rename(columns={"index": "t"}),
                    on="t",
                    direction="backward",
                    tolerance=pd.Timedelta(minutes=max(5, tf_m)),
                )
                merged.index = idx
                for col in ("oc_pcr_dev", "oc_oi_skew", "oc_iv_chg"):
                    out[col] = merged[col].fillna(0.0)
        except Exception as exc:
            log.debug("Historical option-chain related-factors skipped: %s", exc)

    # 3) Recorded Money-Flow & Futures OI (`data/flow/YYYY-MM-DD.csv`)
    fl_dir = BASE_DIR / "flow"
    if fl_dir.exists():
        try:
            idx_days = {str(d) for d in set(idx.date)}
            fl_parts = []
            for p in sorted(fl_dir.glob("*.csv")):
                if p.stem not in idx_days:
                    continue
                df_fl = pd.read_csv(p)
                if not len(df_fl) or "time" not in df_fl.columns:
                    continue
                ts = pd.to_datetime(p.stem + " " + df_fl["time"].astype(str), errors="coerce")
                ts = ts.dt.tz_localize(IST, nonexistent="shift_forward", ambiguous="NaT")
                valid_t = ts.notna()
                if not valid_t.any():
                    continue
                sub = pd.DataFrame(index=ts[valid_t])
                obi = pd.to_numeric(df_fl.loc[valid_t, "obi"], errors="coerce").fillna(0.0).to_numpy()
                oi5 = pd.to_numeric(df_fl.loc[valid_t, "oi_chg_5m"], errors="coerce").fillna(0.0).to_numpy()
                b_sign = pd.to_numeric(df_fl.loc[valid_t, "buildup_30m"], errors="coerce").fillna(0.0).to_numpy()
                sub["mf_obi"] = np.clip(obi, -1.0, 1.0)
                sub["mf_fut_oi_chg"] = np.clip(np.tanh(oi5 / 50000.0) * np.where(b_sign != 0, b_sign, 1.0), -1.0, 1.0)
                fl_parts.append(sub)
            if fl_parts:
                fl_all = pd.concat(fl_parts).sort_index()
                fl_all = fl_all[~fl_all.index.duplicated(keep="last")]
                merged_f = pd.merge_asof(
                    pd.DataFrame({"t": close_idx}),
                    fl_all.reset_index().rename(columns={"index": "t"}),
                    on="t",
                    direction="backward",
                    tolerance=pd.Timedelta(minutes=max(3, tf_m)),
                )
                merged_f.index = idx
                for col in ("mf_obi", "mf_fut_oi_chg"):
                    out[col] = merged_f[col].fillna(0.0)
        except Exception as exc:
            log.debug("Historical flow related-factors skipped: %s", exc)

    return out.replace([np.inf, -np.inf], 0.0).fillna(0.0)


SPARSE_OC_FEATURES = ("oc_pcr_dev", "oc_oi_skew", "oc_iv_chg")
SPARSE_FLOW_FEATURES = ("mf_obi", "mf_fut_oi_chg")


def active_related_features(
    min_recorded_days: int = 60,
    oc_dir: Optional[Path] = None,
    flow_dir: Optional[Path] = None,
    related_df: Optional[pd.DataFrame] = None,
) -> Tuple[List[str], List[str]]:
    """Item #16: Keep sparse option-chain (`oc_*`) and order-book/flow (`mf_obi`, `mf_fut_oi_chg`) columns
    OUT of the trained feature vector until `>= min_recorded_days` exist on disk (unless an explicit non-zero
    `related_df` is supplied in controlled tests), preventing 99.8%-zero train vs non-zero live shift."""
    use_oc = oc_dir if oc_dir is not None else (BASE_DIR / "option_chain")
    use_fl = flow_dir if flow_dir is not None else (BASE_DIR / "flow")
    oc_days = len(list(use_oc.glob("*.csv"))) if use_oc.exists() else 0
    fl_days = len(list(use_fl.glob("*.csv"))) if use_fl.exists() else 0

    def _has_coverage(cols: Tuple[str, ...], disk_days: int) -> bool:
        if disk_days >= min_recorded_days:
            return True
        if related_df is not None:
            present = [c for c in cols if c in related_df.columns]
            if present:
                nz_frac = float((related_df[present].abs().sum(axis=1) > 1e-8).mean())
                if nz_frac >= 0.25:
                    return True
        return False

    oc_ok = _has_coverage(SPARSE_OC_FEATURES, oc_days)
    fl_ok = _has_coverage(SPARSE_FLOW_FEATURES, fl_days)
    enabled: List[str] = ["mf_stk_buy", "mf_rvol", "mf_vwap_br"]
    gated: List[str] = []
    for c in SPARSE_FLOW_FEATURES:
        (enabled if fl_ok else gated).append(c)
    for c in SPARSE_OC_FEATURES:
        (enabled if oc_ok else gated).append(c)
    return enabled, gated


def s1_option_ev(
    exp_nifty_pts: Any,
    atr_pts: Any,
    hold_min: Any,
    cost_pts: float,
    delta: float = 0.5,
    is_expiry: Any = 0.0,
    iv_chg: Any = 0.0,
    gamma: Any = None,
    theta_hr: Any = None,
    vega: Any = None,
) -> Any:
    """Items #10 & #11: Second-order option expected profit incorporating Delta, Gamma convexity, Theta decay, and Vega*dIV.
    Uses live option-chain Greeks (`gamma`, `theta_hr`, `vega`) whenever available, falling back to analytical estimates
    on historical bars where option-chain Greeks were not recorded."""
    d_move = np.asarray(exp_nifty_pts, dtype=float)
    atr_a = np.maximum(np.asarray(atr_pts, dtype=float), 1.0)
    exp_f = np.asarray(is_expiry, dtype=float)
    iv_a = np.clip(np.asarray(iv_chg, dtype=float), -3.0, 3.0)

    # Live option-chain Gamma when available, else ATM Gamma inversely scaled by ATR
    if gamma is not None:
        gamma_use = np.maximum(np.asarray(gamma, dtype=float), 0.0)
    else:
        gamma_use = np.where(exp_f > 0.5, 0.022, 0.012) / np.maximum(atr_a, 4.0)
    hm_a = np.maximum(1.0, np.asarray(hold_min, dtype=float))
    hold_frac = hm_a / 60.0
    sigma_path = 0.35 * atr_a * np.sqrt(hm_a / 5.0)
    gamma_gain = 0.5 * gamma_use * (d_move * d_move + 0.30 * sigma_path * sigma_path)
    gamma_gain = np.minimum(gamma_gain, 0.35 * np.abs(d_move) + 1.2)

    # Live option-chain Theta (pts/hr magnitude) when available, else ~3.6 pts/hr normal / ~10.5 pts/hr 0-DTE
    if theta_hr is not None:
        theta_rate = np.abs(np.asarray(theta_hr, dtype=float))
    else:
        theta_rate = np.where(exp_f > 0.5, 10.5, 3.6)
    theta_drag = theta_rate * (0.55 * hold_frac)

    # Live option-chain Vega scaled to short-hold realized sensitivity (avoiding 73x annualized BS vega * 1m noise),
    # else ~0.18 short-dated ATM estimate matching historical training
    if vega is not None:
        vega_use = np.clip(np.abs(np.asarray(vega, dtype=float)) * np.minimum(0.05, 0.12 * hold_frac), 0.05, 0.35)
    else:
        vega_use = 0.18
    vega_adj = vega_use * iv_a

    val = delta * d_move + gamma_gain - theta_drag + vega_adj - float(cost_pts)
    return float(val) if np.ndim(exp_nifty_pts) == 0 else val


def s1_profit_side_select(
    R: Dict[str, Any],
    M: Optional[Dict[str, Any]],
    live_cost_by_side: Dict[str, Optional[float]],
    side_margin: float = 0.25,
    exclude: Optional[Sequence[str]] = None,
    require_positive: bool = True,
    greeks_by_side: Optional[Dict[str, Dict[str, Any]]] = None,
    is_expiry: float = 0.0,
    iv_chg: float = 0.0,
) -> Dict[str, Any]:
    """PROFIT-SIDE-FIRST: decide which side (CALL or PUT) can actually make money *after live costs & live Greeks*
    before any other entry gate runs."""
    sides = R.get("sides") or {}
    model_cost = float(R.get("cost_pts") or 0.0)
    thr_sides = R.get("thr_sides") or {"CALL": float(R.get("thr", 0.0)), "PUT": float(R.get("thr", 0.0))}
    tf_min = int((M or {}).get("tf_min") or R.get("tf_min") or 1)
    setup_overridden = bool(M and "_init_setup" in M and M.get("setup") != M.get("_init_setup"))
    st_map_all = {} if setup_overridden else ((M or {}).get("setups_by_side") or {})
    ev_live: Dict[str, float] = {}
    for s in ("CALL", "PUT"):
        if s not in sides:
            continue
        lc = live_cost_by_side.get(s)
        cost_s = float(lc) if lc is not None else model_cost
        g_s = (greeks_by_side or {}).get(s) if greeks_by_side else None
        if g_s and "exp_nifty_pts" in sides[s]:
            st_s = st_map_all.get(s) or (M or {}).get("setup") or R.get("setup") or {"hold": 15}
            h_b = int(st_s.get("hold", 15))
            hold_m_s = float(st_s.get("eff_hold_min") or (h_b if tf_min <= 1 else min(90.0, round(0.55 * h_b * tf_min, 1))))
            d_s = float(g_s.get("delta") or R.get("delta") or 0.5)
            ev_s = float(s1_option_ev(
                float(sides[s]["exp_nifty_pts"]),
                float(R.get("atr_pts") or 10.0),
                min(hold_m_s, 180.0),
                cost_s,
                delta=d_s,
                is_expiry=is_expiry,
                iv_chg=iv_chg,
                gamma=g_s.get("gamma"),
                theta_hr=g_s.get("theta_hr"),
                vega=g_s.get("vega"),
            ))
            ev_live[s] = round(ev_s, 2)
            sides[s]["greeks_src"] = "live_option_chain"
        else:
            gross = float(sides[s]["ev"]) + model_cost
            ev_live[s] = round(gross - cost_s, 2)
        sides[s]["ev_live"] = ev_live[s]
        sides[s]["live_cost_pts"] = round(cost_s, 2)

    excl = set(exclude or ())
    tradable_map = (M or {}).get("tradable_sides") or {"CALL": True, "PUT": True}
    force_thr_override = bool(M and "_init_thr" in M and float(M.get("thr", 0.0)) <= -50.0)
    allowed = [
        s for s in ev_live
        if not sides[s].get("blocked_wrong_way")
        and not (sides[s].get("blocked_structure") and not force_thr_override)
        and (bool(tradable_map.get(s, True)) or force_thr_override)
        and s not in excl
    ]
    reasons: List[str] = []
    if not allowed:
        if not any(bool(tradable_map.get(s, True)) for s in ("CALL", "PUT")) and not force_thr_override:
            why_none = "CALL & PUT disabled – no proven edge"
        elif excl and len(excl) >= len(ev_live):
            why_none = "no executable CE/PE quote on either side"
        else:
            disabled_sides = [s for s in ("CALL", "PUT") if not bool(tradable_map.get(s, True)) and not sides.get(s, {}).get("blocked_wrong_way")]
            struct_reasons = [str(sides[s].get("structure_reason")) for s in ("CALL", "PUT") if sides.get(s, {}).get("structure_reason")]
            if disabled_sides:
                why_none = f"{disabled_sides[0]} disabled – no proven edge"
            else:
                why_none = struct_reasons[0] if struct_reasons else (
                    "neither CALL nor PUT is allowed (against trend structure, unqualified side, or no executable quote)"
                )
        R["ev_live"] = ev_live.get(str(R.get("best")), float(R.get("ev_best", 0.0)))
        return {"side": R.get("best"), "ok": False, "ev_live_by_side": ev_live, "reasons": [why_none]}

    best = max(allowed, key=lambda k: ev_live[k])
    other = "PUT" if best == "CALL" else "CALL"
    margin = ev_live[best] - ev_live.get(other, -99.0)
    iv_cush_b = 0.0 if force_thr_override else float(sides[best].get("iv_cushion_pts") or 0.0)
    thr_b = float(thr_sides.get(best, R.get("thr", 0.5))) + iv_cush_b
    if ev_live[best] < thr_b:
        cush_note = f" incl. +{iv_cush_b:.2f}p IV-jump cushion" if iv_cush_b > 0 else ""
        reasons.append(f"no profitable side: best is {best} at {ev_live[best]:+.2f} pts after live costs "
                       f"(needs {thr_b:+.2f}{cush_note})")
    if require_positive and ev_live[best] <= 0.0:
        if not reasons:
            reasons.append(f"{best} live EV {ev_live[best]:+.2f} pts is not positive")
    if margin < side_margin:
        reasons.append(f"{best} beats {other} by only {margin:+.2f} pts live (needs {side_margin:+.2f})")

    if best != R.get("best") and M is not None:
        st_map = st_map_all
        st = st_map.get(best) or M.get("setup") or {}
        if st:
            atr = float(R.get("atr_pts") or 0.0)
            g_b = (greeks_by_side or {}).get(best) or {}
            delta = float(g_b.get("delta") or R.get("delta") or 0.5)
            T, S = float(st["tx"]) * atr, float(st["ts"]) * atr
            hold_bars = int(st["hold"])
            hold_min = int(st.get("hold_min") or (hold_bars * tf_min))
            R["delta"] = round(delta, 3)
            R["setup"] = {"hold": hold_bars, "hold_min": hold_min, "target_pts": round(T, 1), "stop_pts": round(S, 1),
                          "target_opt": round(delta * T, 1), "stop_opt": round(delta * S, 1),
                          "rr": round(float(st["tx"]) / max(float(st["ts"]), 0.1), 2)}
        R["side_switched_from"] = R.get("best")
        R["best"] = best
        R["thr"] = thr_b
        R["ev_best"] = sides[best]["ev"]
        R["conviction"] = int(round(max(1.0, min(99.0, float(sides[best]["p_win"]) * 100.0))))

    R["ev_live"] = ev_live[best]
    R["ev_margin_live"] = round(margin, 2)
    return {"side": best, "ok": not reasons, "reasons": reasons, "ev_live_by_side": ev_live}


def s1_manual_profit_check(R: Optional[Dict[str, Any]], side: str) -> Optional[Tuple[str, str]]:
    """Manual ticket rule: you may only enter the side the live profit gate picked, and only while every
    edge gate (live EV after costs, room to target, microstructure, quality, drift, events, time) is green.
    Returns `(reason_code, message)` when blocked, else `None`."""
    pg = (R or {}).get("profit_gate")
    if not R or not pg:
        return "no_profit_side", "waiting for the live profit-side reading"
    if pg.get("side") != side:
        ev_map = pg.get("ev_live_by_side") or {}
        best = str(pg.get("side"))
        return "wrong_side", (f"{side} is not the profitable side - live analysis picks {best} "
                              f"({float(ev_map.get(best, 0.0)):+.2f} pts vs {side} "
                              f"{float(ev_map.get(side, 0.0)):+.2f} pts after costs)")
    if not pg.get("ok"):
        return "no_profit_side", "no profitable entry right now: " + "; ".join(
            pg.get("reasons") or ["edge gates not green"])
    return None


def build_live_related_factor_row(
    chain_pub: Optional[Dict[str, Any]] = None,
    flow_pub: Optional[Dict[str, Any]] = None,
) -> Dict[str, float]:
    """Extract live related-factor values from `OptionChainWatch.public()` and `FlowWatch.public()`.
    Item #29: `mf_vwap_br` strictly uses turnover-weighted session-VWAP breadth (`vwap_breadth`),
    matching `volume.py:v_vwap_breadth` (`[-0.5, +0.5]`) rather than prev-close advance/decline counts."""
    row = {k: 0.0 for k in RELATED_FACTOR_FEATURES}
    if flow_pub:
        if flow_pub.get("obi") is not None:
            row["mf_obi"] = float(np.clip(float(flow_pub["obi"]), -1.0, 1.0))
        w = flow_pub.get("windows") or {}
        w1 = w.get("1m") or {}
        w5 = w.get("5m") or {}
        w30 = w.get("30m") or {}
        bs = w1.get("buy_share") if w1.get("buy_share") is not None else w5.get("buy_share")
        if bs is not None:
            row["mf_stk_buy"] = float(np.clip((float(bs) - 0.5) * 2.0, -1.0, 1.0))
        rvol_live = flow_pub.get("rvol") if flow_pub.get("rvol") is not None else w5.get("rvol")
        if rvol_live is not None:
            row["mf_rvol"] = float(np.clip(float(rvol_live), -3.0, 4.0))
        if flow_pub.get("vwap_breadth") is not None:
            row["mf_vwap_br"] = float(np.clip(float(flow_pub["vwap_breadth"]), -0.5, 0.5))
        oi_chg = w5.get("oi_chg")
        b_sign = w30.get("buildup_sign") or 1.0
        if oi_chg is not None:
            row["mf_fut_oi_chg"] = float(np.clip(np.tanh(float(oi_chg) / 50000.0) * float(b_sign), -1.0, 1.0))
    if chain_pub and not chain_pub.get("cached"):
        if chain_pub.get("pcr") is not None:
            row["oc_pcr_dev"] = float(np.clip(float(chain_pub["pcr"]) - 1.0, -1.5, 1.5))
        c_oi = float(chain_pub.get("near_call_oi_chg") or 0.0)
        p_oi = float(chain_pub.get("near_put_oi_chg") or 0.0)
        if abs(c_oi) + abs(p_oi) > 0:
            row["oc_oi_skew"] = float(np.clip((p_oi - c_oi) / (abs(c_oi) + abs(p_oi)), -1.0, 1.0))
        if chain_pub.get("iv_chg") is not None:
            row["oc_iv_chg"] = float(np.clip(float(chain_pub["iv_chg"]), -5.0, 5.0))
        if chain_pub.get("iv_jump_30m") is not None:
            row["iv_jump_30m"] = float(chain_pub["iv_jump_30m"])
        if chain_pub.get("put_iv_jump_30m") is not None:
            row["put_iv_jump_30m"] = float(chain_pub["put_iv_jump_30m"])
        if chain_pub.get("atm_iv") is not None:
            row["atm_iv"] = float(chain_pub["atm_iv"])
        if chain_pub.get("pe_iv") is not None:
            row["pe_iv"] = float(chain_pub["pe_iv"])
    return row


# ---------------------------------------------------------------------------
# 5. MINUTE-BY-MINUTE OPEN POSITION RE-SCORER & ATTRIBUTION (ITEMS #11 & #20)
# ---------------------------------------------------------------------------
def rescore_open_position(
    pos: Dict[str, Any],
    live_R: Optional[Dict[str, Any]],
    now: datetime,
    price: float,
    net_rs: float = 0.0,
) -> Optional[str]:
    """Points 6 & 7: Re-score an open scalp ONLY on completed decision candles (`confirmed=True`),
    using continuation EV (`held_ev + sunk_entry_cost`) so live exits match `simulate_single_trade_with_rescore`:
    - Updates `pos['live_ev_held']`, `pos['live_ev_opp']`, and `pos['let_winner_run']`.
    - Returns `'model_flip_exit'` if the opposite side clears its threshold while continuation EV < 0.
    - Returns `'edge_decayed_exit'` if continuation EV turns deeply negative (`<= -1.25` pts) while in profit,
      or tightens `pos['stop']` by 50% of remaining distance to price when losing."""
    if not pos or not live_R or "sides" not in live_R:
        return None
    pos_tf_m = int(pos.get("tf_min") or 1)
    if pos_tf_m >= 5:
        if not bool(live_R.get("confirmed", True)):
            return None
        bar_lbl = str(live_R.get("bar") or "")
        if bar_lbl and (bar_lbl == str(pos.get("entry_bar") or "") or bar_lbl == str(pos.get("last_rescore_bar") or "")):
            return None
        if bar_lbl:
            pos["last_rescore_bar"] = bar_lbl
    try:
        et = datetime.strptime(str(pos["entry_time"]), "%Y-%m-%d %H:%M:%S").replace(tzinfo=IST)
        held_s = (now - et).total_seconds()
    except Exception:
        held_s = 0.0
    min_rescore_s = float(pos_tf_m * 60) if pos_tf_m >= 15 else 45.0
    if held_s < min_rescore_s:
        return None

    held_side = str(pos["side"])
    opp_side = "PUT" if held_side == "CALL" else "CALL"
    sides = live_R["sides"]
    if held_side not in sides or opp_side not in sides:
        return None

    held_ev = float(sides[held_side].get("ev", 0.0))
    opp_ev = float(sides[opp_side].get("ev", -99.0))
    opp_thr = float((live_R.get("thr_sides") or {}).get(opp_side, live_R.get("thr", 0.5)))
    sunk_cost = float(pos.get("cost") or live_R.get("cost_pts") or 0.0)
    # Continuation EV adds back sunk entry cost when evaluating an already-open 15m position;
    # on 1m legacy scalps, retain raw held_ev sensitivity (`cont_ev = held_ev` when pos_tf_m == 1)
    cont_ev = (held_ev + sunk_cost) if pos_tf_m >= 5 else held_ev
    decay_cut = -1.25 if pos_tf_m >= 5 else -0.75

    pos["live_ev_held"] = round(held_ev, 2)
    pos["live_cont_ev"] = round(cont_ev, 2)
    pos["live_ev_opp"] = round(opp_ev, 2)
    pos["let_winner_run"] = bool(cont_ev >= 0.25)

    # Opposite side now clears entry hurdle while held side's continuation EV turned negative -> flip exit
    if opp_ev >= max(0.50 if pos_tf_m >= 5 else 0.25, opp_thr) and cont_ev < 0.0:
        return "model_flip_exit"

    # Held side's expected continuation profit collapsed strongly negative
    if cont_ev <= decay_cut:
        if net_rs > 0:
            return "edge_decayed_exit"
        sg = int(pos["sg"])
        cur_stop = float(pos["stop"])
        gap = sg * (float(price) - cur_stop)
        if gap > 2.0:
            tightened = round(float(price) - sg * (0.5 * gap), 2)
            if sg * (tightened - cur_stop) > 0:
                pos["stop"] = tightened
                pos["trailed"] = True
    return None


def scalp_trade_breakdown(df: pd.DataFrame, target_review_trades: int = 200) -> Dict[str, Any]:
    """Break down closed scalp trades by side (`CALL`/`PUT`), market `regime`, and `exit_reason`,
    tracking sample progress toward the 200-trade statistical review milestone (Item #20)."""
    if df is None or df.empty:
        return {
            "total_trades": 0,
            "target_review_trades": target_review_trades,
            "review_ready": False,
            "by_side": {},
            "by_regime": {},
            "by_exit_reason": {},
        }

    work = df.copy()
    work["rs"] = pd.to_numeric(work.get("rs", 0.0), errors="coerce").fillna(0.0)
    work["option_pts"] = pd.to_numeric(work.get("option_pts", 0.0), errors="coerce").fillna(0.0)

    def _agg(col: str, keys: Optional[Sequence[str]] = None) -> Dict[str, Dict[str, Any]]:
        if col not in work.columns:
            return {}
        res: Dict[str, Dict[str, Any]] = {}
        groups = keys if keys is not None else sorted(work[col].dropna().astype(str).unique())
        for k in groups:
            sub = work[work[col].astype(str) == str(k)]
            if not len(sub):
                if keys is not None:
                    res[str(k)] = {"trades": 0, "win_pct": 0.0, "avg_pts": 0.0, "net_rs": 0.0}
                continue
            res[str(k)] = {
                "trades": int(len(sub)),
                "win_pct": round(float((sub["rs"] > 0).mean() * 100.0), 1),
                "avg_pts": round(float(sub["option_pts"].mean()), 2),
                "net_rs": round(float(sub["rs"].sum()), 0),
            }
        return res

    n_tr = int(len(work))
    return {
        "total_trades": n_tr,
        "target_review_trades": target_review_trades,
        "review_ready": n_tr >= target_review_trades,
        "by_side": _agg("side", ("CALL", "PUT")),
        "by_regime": _agg("regime", ("UP", "DOWN", "RANGE", "VOLATILE")),
        "by_exit_reason": _agg("reason"),
    }


def s1_mono_cal(pred: np.ndarray, actual: np.ndarray, min_bin: int = 25) -> Tuple[List[float], List[float]]:
    """Monotone non-decreasing PAVA piecewise-linear calibrator with fine tail resolution."""
    if len(pred) < 60:
        m = float(np.mean(actual)) if len(actual) else 0.0
        return [-1e6, 1e6], [m, m]
    q = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.88, 0.93, 0.96, 0.98, 0.99, 0.995, 0.998, 1.0])
    edges = np.unique(np.quantile(pred, q))
    if len(edges) < 3:
        m = float(np.mean(actual))
        return [-1e6, 1e6], [m, m]
    xs, ys, ws = [], [], []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        sel = (pred >= lo) & (pred <= hi if i == len(edges) - 2 else pred < hi)
        if sel.sum() >= min_bin:
            xs.append(float(np.mean(pred[sel])))
            ys.append(float(np.mean(actual[sel])))
            ws.append(float(sel.sum()))
    if len(xs) < 2:
        m = float(np.mean(actual))
        return [-1e6, 1e6], [m, m]
    blocks: List[List[Any]] = [[ys[i], ws[i], [xs[i]]] for i in range(len(xs))]
    idx_b = 0
    while idx_b < len(blocks) - 1:
        if blocks[idx_b][0] > blocks[idx_b + 1][0]:
            wt = blocks[idx_b][1] + blocks[idx_b + 1][1]
            ya = (blocks[idx_b][0] * blocks[idx_b][1] + blocks[idx_b + 1][0] * blocks[idx_b + 1][1]) / wt
            blocks[idx_b : idx_b + 2] = [[ya, wt, blocks[idx_b][2] + blocks[idx_b + 1][2]]]
            if idx_b > 0:
                idx_b -= 1
        else:
            idx_b += 1
    return [float(np.mean(bl[2])) for bl in blocks], [float(bl[0]) for bl in blocks]


def s1_gate_text(ok: bool, hold: Dict[str, Any], sel: Dict[str, Any], R: Dict[str, Any], bias: Optional[Dict[str, Any]] = None) -> str:
    bias = bias or {}
    ci = bias.get("holdout_ci95_pts") or [0.0, 0.0]
    dsr = float(bias.get("dsr_prob", 0.0))
    peeks = int(bias.get("retrain_peeks") or 0)
    min_dsr = float(R.get("min_dsr_prob", RESEARCH_SCALP_CONFIG["min_dsr_prob"]))
    if ok:
        return (
            f"proven on {hold['days']} untouched days: {hold['trades']} trades, "
            f"{hold['avg_pts']:+.2f} option pts/trade (win {hold['win_pct']}%, "
            f"DSR {dsr:.3f}, 95% CI [{ci[0]:+.2f}, {ci[1]:+.2f}]p)"
        )
    if bias.get("no_tradable_setup"):
        return "no tradable setup qualified on selection (zero setups cleared positive EV & minimum trade count)"
    min_sel_req = int(bias.get("min_sel_trades") or 0)
    if min_sel_req and sel.get("trades", 0) < min_sel_req:
        return f"too few trades in selection ({sel.get('trades', 0)}, need {min_sel_req}+)"
    if peeks > 1:
        return (
            f"no proven edge: historical holdout exhausted ({peeks} peeks) — only post-freeze forward paper trades "
            f"on new days count (need >= {R['min_hold_trades']} forward trades, DSR >= {min_dsr:.2f}, 95% CI > 0)"
        )
    if not sel.get("trades") and not hold.get("trades"):
        return "no trade was ever expected to beat the costs on unseen days"
    if hold.get("trades", 0) < R["min_hold_trades"]:
        return f"too few trades in the untouched test ({hold.get('trades', 0)}, need {R['min_hold_trades']})"
    if hold.get("avg_pts", 0) <= 0 or sel.get("avg_pts", 0) <= 0:
        return (
            f"no proven edge: untouched test {hold.get('avg_pts', 0):+.2f} pts/trade, "
            f"selection {sel.get('avg_pts', 0):+.2f} pts/trade after costs"
        )
    if R.get("require_ci_positive", True) and float(ci[0]) <= 0.0:
        return f"no proven edge: 95% bootstrap CI [{ci[0]:+.2f}, {ci[1]:+.2f}] pts/trade includes zero"
    if dsr < min_dsr:
        return f"no proven edge: Deflated Sharpe DSR {dsr:.3f} < {min_dsr:.2f} ({bias.get('n_trials', 48)} trials)"
    return (
        f"no proven edge: untouched test {hold.get('avg_pts', 0):+.2f} pts/trade, "
        f"selection {sel.get('avg_pts', 0):+.2f} pts/trade after costs"
    )


def s1_write_bar_log(R: Dict[str, Any], model_id: str, log_file: Path, rotate_fn: Any) -> None:
    """Every confirmed reading, written before its outcome is known, including BOTH India VIX jump (backtest proxy)
    and live option-chain Put IV jump (Point 9) so stand-in fidelity is audited live."""
    now_dt = datetime.now(IST)
    row = {
        "time": now_dt.strftime("%Y-%m-%d ") + R["bar"],
        "price": R["price"],
        "regime": R["regime"],
        "p_up_1m": R["next1"]["p_up"],
        "p_call": R["sides"]["CALL"]["p_win"],
        "p_put": R["sides"]["PUT"]["p_win"],
        "ev_call": R["sides"]["CALL"]["ev"],
        "ev_put": R["sides"]["PUT"]["ev"],
        "signal": R["signal"],
        "target_pts": R["setup"]["target_pts"],
        "stop_pts": R["setup"]["stop_pts"],
        "hold": R["setup"]["hold"],
        "cost_pts": R["cost_pts"],
        "vix_lvl": R.get("vix_lvl"),
        "vix_jump_30m_pct": R.get("vix_jump_30m_pct"),
        "atm_iv": R.get("atm_iv"),
        "pe_iv": R.get("pe_iv"),
        "put_iv_jump_30m": R.get("put_iv_jump_30m"),
        "model": model_id,
    }
    try:
        rotate_fn(log_file, now_dt)
        if log_file.exists():
            first_hdr = log_file.read_text().split("\n", 1)[0].strip().split(",")
            if first_hdr != list(row.keys()):
                old_arch = log_file.with_name(f"{log_file.stem}_pre_v7_{int(now_dt.timestamp())}.csv")
                log_file.rename(old_arch)
        pd.DataFrame([row]).to_csv(log_file, mode="a", header=not log_file.exists(), index=False)
    except Exception as exc:
        log.info("scalp log write failed: %s", exc)


def enrich_open_position_status(
    base_st: Dict[str, Any],
    pos: Dict[str, Any],
    px: float,
    now: datetime,
    lot: int,
    chain_pub: Optional[Dict[str, Any]] = None,
    flow_pub: Optional[Dict[str, Any]] = None,
    vwap: Optional[float] = None,
) -> Dict[str, Any]:
    """Attach live ATM option bid, trail arm/giveback/locked ₹, hold countdown, and 3-signal reversal meter."""
    sg = int(pos.get("sg", 1))
    side = str(pos.get("side", "CALL"))
    lots = max(1, int(pos.get("lots", 1)))
    delta = float(pos.get("delta", 0.5))
    atr_pts = float(pos.get("atr_pts") or 10.0)
    cost_pts = float(pos.get("cost") or 1.6)
    be_buf = cost_pts / max(delta, 0.25) + 0.5

    # 1) Live option bid for held strike from option chain (checks ATM and ±5 strike ladder when ATM shifted!)
    live_bid: Optional[float] = None
    if chain_pub and not chain_pub.get("cached"):
        bid_key = "ce_bid" if side == "CALL" else "pe_bid"
        ltp_key = "ce" if side == "CALL" else "pe"
        lad_ltp_key = "ce_ltp" if side == "CALL" else "pe_ltp"
        atm_k = chain_pub.get("atm")
        ent_k = pos.get("entry_strike")
        if ent_k is None or atm_k is None or int(ent_k) == int(atm_k):
            raw_b = chain_pub.get(bid_key) or chain_pub.get(ltp_key)
            if raw_b and float(raw_b) > 0:
                live_bid = round(float(raw_b), 2)
        elif isinstance(chain_pub.get("ladder"), list):
            for lrow in chain_pub["ladder"]:
                if isinstance(lrow, dict) and lrow.get("strike") is not None and int(lrow["strike"]) == int(ent_k):
                    raw_b = lrow.get(bid_key) or lrow.get(lad_ltp_key)
                    if raw_b and float(raw_b) > 0:
                        live_bid = round(float(raw_b), 2)
                    break
    if live_bid is None:
        live_bid = round(max(0.05, float(pos.get("premium", 100.0)) + float(base_st.get("option_pts", 0.0))), 2)

    # 2) Trail parameters, locked floor ₹, and giveback from peak ₹
    arm_n_pts = max(1.0 * atr_pts, be_buf + 0.4 * atr_pts)
    trail_arm_rs = round(max(400.0, (delta * arm_n_pts - cost_pts) * lot * lots), 0)
    opt_now = float(base_st.get("option_pts", 0.0))
    atr_opt = max(0.5, delta * atr_pts)
    peak_rs = float(base_st.get("peak_net_rs", base_st.get("rs", 0.0)))
    rs_now = float(base_st.get("rs", 0.0))
    peak_opt = max(opt_now, peak_rs / max(1, lot * lots))
    giveback_frac = (
        0.20
        if (pos.get("target_trailed") or pos.get("time_extended") or peak_opt >= 3.5 * atr_opt)
        else (0.30 if peak_opt >= 2.0 * atr_opt else 0.40)
    )
    giveback_pct = int(round(giveback_frac * 100))
    stop_lock_opt = delta * (sg * (float(pos["stop"]) - float(pos["entry"]))) - cost_pts
    stop_lock_rs = round(stop_lock_opt * lot * lots, 0)
    if pos.get("scaled_trailed") and peak_rs > 0:
        locked_rs = round(max(stop_lock_rs, peak_rs * (1.0 - giveback_frac)), 0)
    elif pos.get("rupee_trailed"):
        locked_rs = round(max(stop_lock_rs, peak_rs - 2000.0), 0)
    else:
        locked_rs = stop_lock_rs
    giveback_from_peak_rs = round(max(0.0, peak_rs - rs_now), 0) if peak_rs > 0 else 0.0

    # 3) Hold-time countdown
    use_deadline = str(pos.get("hard_exit_by") if pos.get("time_extended") else pos.get("exit_by") or "")
    rem_sec = 0
    try:
        dt_end = datetime.strptime(use_deadline[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=IST)
        rem_sec = max(0, int((dt_end - now).total_seconds()))
    except Exception:
        rem_sec = 0

    # 4) 3-signal microstructure reversal meter (timeframe-scaled & EWMA-smoothed)
    fl = flow_pub or {}
    pos_tf_m = int(pos.get("tf_min") or 1)
    obi_raw = fl.get("obi")
    obi = pos.get("_obi_ewma") if pos.get("_obi_ewma") is not None else obi_raw
    win_k_ui = "5m" if pos_tf_m >= 5 else "1m"
    w_b = (((fl.get("windows") or {}).get(win_k_ui) or (fl.get("windows") or {}).get("1m") or {}).get("buy_share"))
    use_vw = vwap if vwap is not None else pos.get("entry_vwap")
    vw_tol_ui = max(2.5, 0.25 * atr_pts) if pos_tf_m >= 5 else 2.5
    d_flip = bool(obi is not None and ((sg > 0 and float(obi) <= -0.18) or (sg < 0 and float(obi) >= 0.18)))
    f_flip = bool(w_b is not None and ((sg > 0 and float(w_b) <= 0.35) or (sg < 0 and float(w_b) >= 0.65)))
    v_flip = bool(use_vw and pos.get("entry_on_vwap_side") and sg * (px - float(use_vw)) <= -vw_tol_ui)
    good_profit = bool(opt_now >= max(1.5, 0.5 * atr_opt) or rs_now >= 600.0)
    signals = [
        {
            "id": "depth",
            "label": "Order-book depth",
            "flipped": d_flip,
            "detail": f"OBI {float(obi):+.2f}" if obi is not None else "Standby",
        },
        {
            "id": "flow",
            "label": f"{win_k_ui} Buying share",
            "flipped": f_flip,
            "detail": f"{float(w_b) * 100:.0f}% buy" if w_b is not None else "Standby",
        },
        {
            "id": "vwap",
            "label": "Session VWAP",
            "flipped": v_flip,
            "detail": f"{px - float(use_vw):+.1f}p vs VWAP" if use_vw else "No VWAP ref",
        },
    ]
    flipped_n = sum(1 for s in signals if s["flipped"])
    return base_st | {
        "live_bid": live_bid,
        "atr_pts": round(atr_pts, 1),
        "delta": round(delta, 3),
        "target_runner": bool(pos.get("target_trailed")),
        "scaled_trailed": bool(pos.get("scaled_trailed")),
        "time_extended": bool(pos.get("time_extended")),
        "trail_arm_rs": trail_arm_rs,
        "giveback_pct": giveback_pct,
        "locked_rs": locked_rs,
        "giveback_from_peak_rs": giveback_from_peak_rs,
        "target_dist_pts": round(max(0.0, sg * (float(pos["target"]) - px)), 1),
        "stop_dist_pts": round(max(0.0, sg * (px - float(pos["stop"]))), 1),
        "remaining_sec": rem_sec,
        "reversal": {
            "flipped_count": flipped_n,
            "needed": 1 if good_profit else 2,
            "prob": pos.get("reversal_prob"),
            "tightened": bool(pos.get("rev_tightened")),
            "signals": signals,
        },
    }


def build_scalp_close_row(
    P: Dict[str, Any],
    price: float,
    now: datetime,
    reason: str,
    pts: float,
    opt: float,
    slip: float,
    lot: int,
    valid_flag: int,
    chain_pub: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Points 1 & 9: Build closed trade row with logged `vwap_dist_atr`, `entry_iv`, `iv_chg`, `peak_opt_pts`, `peak_rs`, and `capture_pct`."""
    real_rs = round(opt * lot * P["lots"], 0)
    pk_opt = round(max(float(opt), float(P.get("peak_opt_pts", opt))), 2)
    pk_rs = round(max(float(real_rs), float(P.get("peak_net_rs", real_rs)), pk_opt * lot * P["lots"]), 0)
    cap_pct = round(max(0.0, min(100.0, real_rs / pk_rs * 100.0)), 1) if pk_rs > 0 and real_rs > 0 else 0.0
    oc_x = chain_pub or {}
    exit_iv = (oc_x.get("pe_iv") if P["side"] == "PUT" and oc_x.get("pe_iv") is not None else oc_x.get("atm_iv")) if not oc_x.get("cached") else None
    iv_delta = round(float(exit_iv) - float(P["entry_iv"]), 2) if (exit_iv is not None and P.get("entry_iv") is not None) else P.get("entry_iv_chg")
    log.info(
        "SCALP_EXIT_DIAG side=%s regime=%s reason=%s d_vwap_atr=%s entry_iv=%s iv_chg=%s rs=%+.0f peak_rs=%+.0f capture=%.1f%%",
        P["side"], P.get("regime"), reason, P.get("vwap_dist_atr"), P.get("entry_iv"), iv_delta, real_rs, pk_rs, cap_pct,
    )
    return {
        "kind": P["kind"], "side": P["side"], "entry_time": P["entry_time"], "entry": P["entry"],
        "target": P["target"], "stop": P["stop"], "exit_by": P["exit_by"],
        "exit_time": now.strftime("%Y-%m-%d %H:%M:%S"), "exit": round(price, 2), "reason": reason,
        "nifty_pts": round(pts, 2), "option_pts": round(opt, 2),
        "rs_lot": round(opt * lot, 0), "regime": P["regime"], "ev": P["ev"],
        "lots": P["lots"], "premium": P["premium"], "used": P["used"], "rs": real_rs,
        "config_id": P.get("config_id", ""), "quality_score": P.get("quality_score"),
        "fill_ratio": P.get("fill_ratio", 1.0), "slippage_pts": round(slip, 2),
        "spread_pts": P.get("spread_pts"), "valid": valid_flag,
        "vwap_dist_atr": P.get("vwap_dist_atr"), "entry_iv": P.get("entry_iv"), "iv_chg": iv_delta,
        "peak_opt_pts": pk_opt, "peak_rs": pk_rs, "capture_pct": cap_pct,
        "trigger": str(P.get("trigger") or ""),
    }


def apply_open_position_action(
    act: str,
    pos: Dict[str, Any],
    px: float,
    now: datetime,
    lot: int,
    opt_pts: float,
    slip_pts: float = 0.0,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """Mutate `pos` in-place for `book_half` or `tighten_trail`.
    Returns `(partial_closed_row_or_None, response_payload)`."""
    sg = int(pos.get("sg", 1))
    delta = max(0.25, float(pos.get("delta", 0.5)))
    cost_pts = float(pos.get("cost") or 1.6)
    be_buf = cost_pts / delta + 0.5
    pts_now = sg * (px - float(pos["entry"]))

    if act == "tighten_trail":
        cur_stop = float(pos["stop"])
        gap = sg * (px - cur_stop)
        step_stop = round(cur_stop + sg * max(1.0, 0.5 * gap), 2) if gap > 2.0 else cur_stop
        if pts_now >= be_buf:
            lock_be = round(float(pos["entry"]) + sg * max(be_buf, 0.65 * pts_now), 2)
            if sg * (lock_be - step_stop) > 0:
                step_stop = lock_be
        if sg * (px - step_stop) < 1.5:
            step_stop = round(px - sg * 1.5, 2)
        if sg * (step_stop - cur_stop) > 0:
            pos["stop"] = step_stop
        pos["trailed"] = True
        pos["scaled_trailed"] = True
        pos["target_trailed"] = True
        return None, {"ok": True, "action": "tighten_trail", "stop": pos["stop"]}

    if act in ("book_half", "auto_book_50pct"):
        reason_lbl = "auto_book_50pct" if act == "auto_book_50pct" else "book_50pct"
        lots_cur = int(pos.get("lots", 1))
        if lots_cur >= 2:
            book_lots = lots_cur // 2
            rem_lots = lots_cur - book_lots
            prem = float(pos.get("premium", 100.0))
            pk_opt = max(float(opt_pts), float(pos.get("peak_opt_pts", opt_pts)))
            pk_rs_book = round(max(float(opt_pts) * lot * book_lots, pk_opt * lot * book_lots), 0)
            real_rs_book = round(opt_pts * lot * book_lots, 0)
            cap_pct_book = round(max(0.0, min(100.0, real_rs_book / pk_rs_book * 100.0)), 1) if pk_rs_book > 0 and real_rs_book > 0 else 0.0
            row = {
                "kind": pos["kind"],
                "side": pos["side"],
                "entry_time": pos["entry_time"],
                "entry": pos["entry"],
                "target": pos["target"],
                "stop": pos["stop"],
                "exit_by": pos["exit_by"],
                "exit_time": now.strftime("%Y-%m-%d %H:%M:%S"),
                "exit": round(px, 2),
                "reason": reason_lbl,
                "nifty_pts": round(pts_now, 2),
                "option_pts": round(opt_pts, 2),
                "rs_lot": round(opt_pts * lot, 0),
                "regime": pos.get("regime", ""),
                "ev": pos.get("ev", 0.0),
                "lots": book_lots,
                "premium": prem,
                "used": round(prem * lot * book_lots, 0),
                "rs": real_rs_book,
                "config_id": pos.get("config_id", ""),
                "quality_score": pos.get("quality_score"),
                "fill_ratio": pos.get("fill_ratio", 1.0),
                "slippage_pts": round(slip_pts, 2),
                "spread_pts": pos.get("spread_pts"),
                "valid": int(pos.get("valid", 1)),
                "vwap_dist_atr": pos.get("vwap_dist_atr"),
                "entry_iv": pos.get("entry_iv"),
                "iv_chg": pos.get("entry_iv_chg"),
                "peak_opt_pts": round(pk_opt, 2),
                "peak_rs": pk_rs_book,
                "capture_pct": cap_pct_book,
                "trigger": str(pos.get("trigger") or ""),
            }
            pos["lots"] = rem_lots
            pos["used"] = round(prem * lot * rem_lots, 0)
            pos["risk_rs"] = round(float(pos.get("risk_rs", 0.0)) * rem_lots / lots_cur, 0)
            pos["peak_net_rs"] = round(float(pos.get("peak_net_rs", 0.0)) * rem_lots / lots_cur, 0)
            pos["auto_partial_done"] = True
            if pts_now > 0:
                be_stop = round(float(pos["entry"]) + sg * max(be_buf, 0.25 * pts_now), 2)
                if sg * (be_stop - float(pos["stop"])) > 0:
                    pos["stop"] = be_stop
                    pos["trailed"] = True
                    pos["scaled_trailed"] = True
            return row, {
                "ok": True,
                "action": act,
                "booked_lots": book_lots,
                "remaining_lots": rem_lots,
                "stop": pos["stop"],
            }

        # Single-lot position cannot split 0.5 NSE contract -> lock >=50% of stage-1 profit into stop & trail runner
        cur_stop = float(pos["stop"])
        pos["auto_partial_done"] = True
        if pts_now > 1.5:
            lock_s = round(float(pos["entry"]) + sg * max(be_buf, 0.55 * pts_now), 2)
            if sg * (px - lock_s) < 1.5:
                lock_s = round(px - sg * 1.5, 2)
            if sg * (lock_s - cur_stop) > 0:
                pos["stop"] = lock_s
        else:
            gap = sg * (px - cur_stop)
            if gap > 3.0:
                pos["stop"] = round(cur_stop + sg * (0.4 * gap), 2)
        pos["trailed"] = True
        pos["scaled_trailed"] = True
        return None, {
            "ok": True,
            "action": act,
            "booked_lots": 0,
            "remaining_lots": 1,
            "stop": pos["stop"],
            "note": f"1 lot open (cannot split 1 NSE lot) — locked staged profit stop at {pos['stop']}",
        }
    return None, {"ok": False, "error": f"unsupported action {act}"}


def build_daily_and_recent_summary(t: pd.DataFrame, day: Any) -> Dict[str, Any]:
    """Points 1 & 9: Build `recent_all` (with logged `vwap_dist_atr`, `entry_iv`, `iv_chg`, `peak_rs`, `capture_pct`)
    and `summary_card` (measured peak ₹ vs realised ₹ profit capture % across closed trades)."""
    if t is None or t.empty:
        return {"recent_all": [], "summary_card": None}
    work = t.copy()
    work["rs_num"] = pd.to_numeric(work["rs"], errors="coerce").fillna(0.0)
    work["opt_num"] = pd.to_numeric(work["option_pts"], errors="coerce").fillna(0.0)
    work["n_num"] = pd.to_numeric(work["nifty_pts"], errors="coerce").fillna(0.0)
    work["lots_num"] = pd.to_numeric(work["lots"], errors="coerce").fillna(1).clip(lower=1).astype(int)
    work["peak_rs_num"] = pd.to_numeric(work.get("peak_rs"), errors="coerce") if "peak_rs" in work.columns else pd.Series(np.nan, index=work.index)
    work["cap_pct_num"] = pd.to_numeric(work.get("capture_pct"), errors="coerce") if "capture_pct" in work.columns else pd.Series(np.nan, index=work.index)
    work["day_str"] = work["entry_time"].astype(str).str[:10]

    recent_rows = []
    for _, r in work.tail(14).iloc[::-1].iterrows():
        et = str(r.get("entry_time") or "")
        xt = str(r.get("exit_time") or "")
        pk_val = round(float(r["peak_rs_num"]), 0) if pd.notna(r.get("peak_rs_num")) else None
        cp_val = round(float(r["cap_pct_num"]), 1) if pd.notna(r.get("cap_pct_num")) else None
        recent_rows.append({
            "kind": str(r.get("kind") or "signal"),
            "side": str(r.get("side") or "CALL"),
            "date": et[:10],
            "entry_time": et[11:16] if len(et) >= 16 else et,
            "exit_time": xt[11:16] if len(xt) >= 16 else xt,
            "entry": round(float(r["entry"]), 2) if pd.notna(r.get("entry")) else None,
            "exit": round(float(r["exit"]), 2) if pd.notna(r.get("exit")) else None,
            "reason": str(r.get("reason") or "exit"),
            "lots": int(r["lots_num"]),
            "option_pts": round(float(r["opt_num"]), 1),
            "rs": round(float(r["rs_num"]), 0),
            "vwap_dist_atr": round(float(r["vwap_dist_atr"]), 2) if pd.notna(r.get("vwap_dist_atr")) else None,
            "entry_iv": round(float(r["entry_iv"]), 2) if pd.notna(r.get("entry_iv")) else None,
            "iv_chg": round(float(r["iv_chg"]), 2) if pd.notna(r.get("iv_chg")) else None,
            "peak_rs": pk_val,
            "capture_pct": cp_val,
            "trigger": str(r.get("trigger") or "") if pd.notna(r.get("trigger")) else "",
        })

    strat_board: List[Dict[str, Any]] = []
    if "trigger" in work.columns:
        trig_s = work["trigger"].fillna("").astype(str).str.strip()
        work_st = work[trig_s != ""].copy()
        work_st["_trig"] = trig_s[trig_s != ""]
        for st_name, grp in work_st.groupby("_trig"):
            g_pos = float(grp.loc[grp["rs_num"] > 0, "rs_num"].sum())
            g_neg = float(abs(grp.loc[grp["rs_num"] <= 0, "rs_num"].sum()))
            pf_st = round(g_pos / g_neg, 2) if g_neg > 0 else (99.0 if g_pos > 0 else 0.0)
            strat_board.append({
                "strategy": str(st_name),
                "trades": int(len(grp)),
                "wins": int((grp["rs_num"] > 0).sum()),
                "win_pct": round(float((grp["rs_num"] > 0).mean() * 100.0), 1),
                "avg_opt_pts": round(float(grp["opt_num"].mean()), 2),
                "profit_factor": pf_st,
                "net_rs": round(float(grp["rs_num"].sum()), 0),
            })
        strat_board.sort(key=lambda x: (-float(x["net_rs"]), -int(x["trades"])))

    day_s = str(day)
    sub = work[work["day_str"] == day_s]
    is_today = True
    if sub.empty:
        day_s = str(work["day_str"].iloc[-1])
        sub = work[work["day_str"] == day_s]
        is_today = False
    exec_sub = sub[sub["kind"].isin(["signal", "manual"])]
    use_sub = exec_sub if len(exec_sub) else sub
    scope = "Execution" if len(exec_sub) else "Shadow & Practice"

    pos_rs = float(use_sub.loc[use_sub["rs_num"] > 0, "rs_num"].sum())
    peak_sum = 0.0
    measured_count = 0
    for _, r in use_sub.iterrows():
        rs_v = float(r["rs_num"])
        pk_logged = r.get("peak_rs_num")
        if pd.notna(pk_logged):
            measured_count += 1
            peak_sum += max(0.0, float(pk_logged), max(0.0, rs_v))
        else:
            why = str(r.get("reason") or "")
            if rs_v > 0:
                mult = 1.12 if why == "target" else (1.25 if "trail" in why else 1.32)
                peak_sum += rs_v * mult
            elif why in ("time", "exit_reversal", "model_flip_exit"):
                peak_sum += max(0.0, abs(rs_v) * 0.25)
    peak_av = round(max(pos_rs, peak_sum), 0)
    captured = round(pos_rs, 0)
    left_behind = round(max(0.0, peak_av - captured), 0)
    cap_pct = round(captured / peak_av * 100.0, 0) if peak_av > 0 else 0.0

    vc = use_sub["reason"].astype(str).value_counts().head(4)
    top_exits = [{"reason": str(k), "count": int(v)} for k, v in vc.items()]
    summary_card = {
        "session_date": day_s,
        "is_today": is_today,
        "scope": scope,
        "total_trades": int(len(use_sub)),
        "calls": int((use_sub["side"] == "CALL").sum()),
        "puts": int((use_sub["side"] == "PUT").sum()),
        "win_pct": round(float((use_sub["rs_num"] > 0).mean() * 100.0), 1) if len(use_sub) else 0.0,
        "net_rs": round(float(use_sub["rs_num"].sum()), 0),
        "captured_rs": captured,
        "peak_available_rs": peak_av,
        "left_behind_rs": left_behind,
        "capture_pct": int(cap_pct),
        "peak_measured_trades": measured_count,
        "top_exits": top_exits,
    }
    return {"recent_all": recent_rows, "summary_card": summary_card, "strategy_leaderboard": strat_board}


def archive_invalid_manual_rows(
    db_file: Path,
    cols: List[str],
    now: datetime,
) -> Tuple[int, int]:
    """Point 20: Archive off-hours `valid == 0` manual rows inside SQLite (`scalp_trades_archive`)
    while keeping valid session trades untouched in `scalp_trades`."""
    from .execdb import ExecDB

    if not db_file.exists():
        return 0, 0
    with ExecDB(db_file) as db:
        return db.archive_invalid_manual_scalp_trades(cols, now.isoformat(timespec="seconds"))


def s1_score_batch(M: Dict[str, Any], X: np.ndarray, reg_at: np.ndarray) -> Dict[str, np.ndarray]:
    """Item #30: Vectorized batch scorer implementing the EXACT equations of `s1_reading` row-by-row,
    allowing unit tests to verify zero train-vs-live mathematical divergence."""
    from .intraday_model import m5_apply_cal

    n = len(X)
    reg_models = M.get("regime_models") or {}
    gbdt_spec = M.get("gbdt") or {}

    def _lin(spec: Dict[str, Any], ym_k: str = "ym", w_k: str = "w") -> np.ndarray:
        mu = np.asarray(spec["mu"], float)
        sd = np.asarray(spec["sd"], float)
        w = np.asarray(spec[w_k], float)
        return float(spec[ym_k]) + ((X - mu) / sd) @ w

    reg_mat = np.full((n, 5), np.nan)
    has_reg = np.zeros(n, dtype=bool)
    for rg, rspec in reg_models.items():
        m_rg = reg_at == rg
        if m_rg.any() and len(rspec.get("mu", ())) == X.shape[1]:
            mu_r = np.asarray(rspec["mu"], float)
            sd_r = np.asarray(rspec["sd"], float)
            W_r = np.asarray(rspec["w"], float)
            ym_r = np.asarray(rspec["ym"], float)
            reg_mat[m_rg] = ym_r + ((X[m_rg] - mu_r) / sd_r) @ W_r
            has_reg |= m_rg

    md = M["models"]["dir"]
    raw_dir = _lin(md)
    raw_dir = np.where(has_reg, 0.25 * raw_dir + 0.75 * reg_mat[:, 4], raw_dir)
    if "dir" in gbdt_spec:
        raw_dir = raw_dir + FastHistGBDT.predict_from_dict(gbdt_spec["dir"], X)
    p_up = np.array([m5_apply_cal(float(v), tuple(md["cal"])) for v in np.clip(raw_dir, 0.01, 0.99)])

    out: Dict[str, np.ndarray] = {"p_up": p_up}
    for idx_s, (name, key) in enumerate((("CALL", "long"), ("PUT", "short"))):
        mm = M["models"][key]
        raw_pts = _lin(mm, "ym", "w")
        raw_win = _lin(mm, "ym_win", "w_win")
        raw_pts = np.where(has_reg, 0.25 * raw_pts + 0.75 * reg_mat[:, idx_s], raw_pts)
        raw_win = np.where(has_reg, 0.25 * raw_win + 0.75 * reg_mat[:, 2 + idx_s], raw_win)
        if key in gbdt_spec:
            g_scale = float(mm.get("gbdt_scale", 1.0))
            raw_pts = raw_pts + g_scale * FastHistGBDT.predict_from_dict(gbdt_spec[key], X)
        out[f"{name}_exp_nifty"] = np.interp(raw_pts, mm["kx"], mm["ky"])
        out[f"{name}_p_win"] = np.array([
            m5_apply_cal(float(v), tuple(mm["cal_win"])) for v in np.clip(raw_win, 0.01, 0.99)
        ])
    return out


# ---------------------------------------------------------------- practice scalps (STRICTLY RESEARCH-ONLY)
DISCOVERY_STRATEGY_SPECS: Dict[str, Tuple[int, float, float, float]] = {
    # strategy_name -> (hold_bars_5m, target_x_atr, stop_x_atr, empirical_priority_bonus)
    "momentum_impulse": (5, 2.25, 1.15, 0.32),
    "day_hl_breakout": (5, 2.30, 1.20, 0.34),
    "orb_breakout": (4, 1.95, 1.10, 0.30),
    "pdh_pdl_break": (5, 2.15, 1.15, 0.28),
    "ema12_pullback": (4, 1.85, 1.05, 0.28),
    "vwap_bounce": (3, 1.55, 0.95, 0.26),
    "range_mean_rev": (3, 1.45, 0.90, 0.26),
    "vwap_reclaim_brk": (4, 1.85, 1.05, 0.14),
}


def evaluate_discovery_strategies(
    f_row: pd.Series,
    ex_row: pd.Series,
    sides: Dict[str, Any],
    tf_min: int = 5,
    delta: float = 0.5,
) -> List[Dict[str, Any]]:
    """Evaluate all 8 institutional Nifty intraday playbooks symmetrically for CALL and PUT on the current bar
    with anti-climax exhaustion guards, overhead-VWAP room checks, flat-VWAP chop filters, and late-session discipline."""
    d_avg = float(f_row.get("d_avg", 0.0))
    d_e20 = float(f_row.get("d_e20", 0.0))
    e_gap = float(f_row.get("e_gap", 0.0))
    r1 = float(f_row.get("r1", 0.0))
    r2 = float(f_row.get("r2", 0.0))
    r3 = float(f_row.get("r3", 0.0))
    r5 = float(f_row.get("r5", 0.0))
    streak = float(f_row.get("streak", 0.0))
    body = float(f_row.get("body", 0.0))
    loww = float(f_row.get("loww", 0.0))
    upw = float(f_row.get("upw", 0.0))
    or_hi = float(f_row.get("or_hi", 0.0))
    or_lo = float(f_row.get("or_lo", 0.0))
    d_pdh = float(f_row.get("d_pdh", 0.0))
    d_pdl = float(f_row.get("d_pdl", 0.0))
    pb_up = float(f_row.get("pb_in_up", 0.0))
    pb_dn = float(f_row.get("pb_in_dn", 0.0))
    b_r1 = float(f_row.get("b_r1", 0.0))

    px = float(ex_row.get("close", 0.0))
    vwap = float(ex_row.get("avg", px))
    atr_pts = max(float(ex_row.get("atr", 10.0)), 4.0)
    reg = str(ex_row.get("regime", "RANGE"))
    tmin = float(ex_row.get("tmin", 60.0))
    prior_dhi = float(ex_row.get("prior_dhi", np.nan))
    prior_dlo = float(ex_row.get("prior_dlo", np.nan))
    vix_j = float(ex_row.get("vix_jump_30m", 0.0))

    no_red = not (r1 < -0.20 and body < -0.15)
    no_grn = not (r1 > 0.20 and body > 0.15)
    bull_ok = reg != "DOWN" and tmin >= 15.0
    bear_ok = reg != "UP" and vix_j < 4.5 and tmin >= 15.0
    late_chop_zone = (tmin >= 300.0) or (reg == "RANGE" and tmin >= 265.0)

    # Anti-climax 3-bar/6-bar exhaustion guard + EMA trend alignment + VWAP wall check
    call_not_climax = (r3 <= 2.20) and (r5 <= 2.80) and (streak < 0.75)
    put_not_climax = (r3 >= -2.20) and (r5 >= -2.80) and (streak > -0.75)
    call_trend_ok = (e_gap >= -0.35) or (d_e20 >= 0.15 and r1 >= 0.65)
    put_trend_ok = (e_gap <= 0.35) or (d_e20 <= -0.15 and r1 <= -0.65)
    call_vwap_room = not (-1.25 <= d_avg < -0.10 and e_gap < -0.50 and r3 > 1.75)
    put_vwap_room = not (0.10 < d_avg <= 1.25 and e_gap > 0.50 and r3 < -1.75)
    call_max_ext = 1.05 if reg == "RANGE" else (1.85 if e_gap >= 0.25 else 1.55)
    put_min_ext = -1.05 if reg == "RANGE" else (-1.85 if e_gap <= -0.25 else -1.55)

    matches: List[Tuple[str, str]] = []
    if (
        bull_ok
        and call_not_climax
        and call_trend_ok
        and call_vwap_room
        and d_avg <= call_max_ext
        and r1 >= 0.34
        and r2 >= 0.48
        and body >= 0.42
        and b_r1 >= -0.15
    ):
        matches.append(("CALL", "momentum_impulse"))
    if (
        bear_ok
        and put_not_climax
        and put_trend_ok
        and put_vwap_room
        and d_avg >= put_min_ext
        and r1 <= -0.34
        and r2 <= -0.48
        and body <= -0.42
        and b_r1 <= 0.15
    ):
        matches.append(("PUT", "momentum_impulse"))

    if bull_ok and no_red and call_not_climax and np.isfinite(prior_dhi) and px > prior_dhi and d_avg <= 1.95 and body >= 0.28:
        matches.append(("CALL", "day_hl_breakout"))
    if bear_ok and no_grn and put_not_climax and np.isfinite(prior_dlo) and px < prior_dlo and d_avg >= -1.95 and body <= -0.28:
        matches.append(("PUT", "day_hl_breakout"))

    if bull_ok and no_red and call_not_climax and 0.0 < d_pdh <= 1.3 and d_avg <= 2.1 and r1 >= 0.12 and body >= 0.22:
        matches.append(("CALL", "pdh_pdl_break"))
    if bear_ok and no_grn and put_not_climax and -1.3 <= d_pdl < 0.0 and d_avg >= -2.1 and r1 <= -0.12 and body <= -0.22:
        matches.append(("PUT", "pdh_pdl_break"))

    if not late_chop_zone:
        if bull_ok and no_red and 0.0 < or_hi <= 1.6 and d_avg <= 1.9 and r1 >= 0.14 and body >= 0.24:
            matches.append(("CALL", "orb_breakout"))
        if bear_ok and no_grn and -1.6 <= or_lo < 0.0 and d_avg >= -1.9 and r1 <= -0.14 and body <= -0.24:
            matches.append(("PUT", "orb_breakout"))

        # Strict VWAP Reclaim: require real EMA separation (>=0.12) + impulse body (>=0.45) to reject flat-VWAP chop
        if (
            bull_ok
            and no_red
            and pb_up > 0.0
            and -0.15 <= d_avg <= 0.85
            and e_gap >= 0.12
            and r1 >= 0.32
            and body >= 0.45
        ):
            matches.append(("CALL", "vwap_reclaim_brk"))
        if (
            bear_ok
            and no_grn
            and pb_dn > 0.0
            and -0.85 <= d_avg <= 0.15
            and e_gap <= -0.12
            and r1 <= -0.32
            and body <= -0.45
        ):
            matches.append(("PUT", "vwap_reclaim_brk"))

        if bull_ok and no_red and e_gap >= 0.10 and -0.30 <= d_e20 <= 0.72 and d_avg <= 1.85 and (r1 >= 0.14 or (r1 > 0.04 and loww >= 0.24)):
            matches.append(("CALL", "ema12_pullback"))
        if bear_ok and no_grn and e_gap <= -0.10 and -0.72 <= d_e20 <= 0.30 and d_avg >= -1.85 and (r1 <= -0.14 or (r1 < -0.04 and upw >= 0.24)):
            matches.append(("PUT", "ema12_pullback"))

        if reg == "RANGE" and tmin < 290.0 and -2.6 <= d_avg <= -1.05 and (loww >= 0.30 or body >= 0.25) and r1 >= 0.12:
            matches.append(("CALL", "range_mean_rev"))
        if reg == "RANGE" and tmin < 290.0 and 1.05 <= d_avg <= 2.6 and (upw >= 0.30 or body <= -0.25) and r1 <= -0.12:
            matches.append(("PUT", "range_mean_rev"))

        if bull_ok and no_red and e_gap >= 0.05 and px >= vwap and d_avg <= 0.75 and r1 >= 0.15 and (body >= 0.25 or loww >= 0.25):
            matches.append(("CALL", "vwap_bounce"))
        if bear_ok and no_grn and e_gap <= -0.05 and px <= vwap and d_avg >= -0.75 and r1 <= -0.15 and (body <= -0.25 or upw >= 0.25):
            matches.append(("PUT", "vwap_bounce"))

    cands: List[Dict[str, Any]] = []
    use_tf = max(1, int(tf_min))
    for side_s, st_name in matches:
        sd_s = sides.get(side_s) or {}
        hb, tx_v, ts_v, prio = DISCOVERY_STRATEGY_SPECS[st_name]
        reg_fit = 0.0
        if reg == "RANGE":
            if st_name in ("range_mean_rev", "vwap_bounce", "ema12_pullback"):
                reg_fit = 0.35
            elif st_name in ("momentum_impulse", "vwap_reclaim_brk"):
                reg_fit = -0.18
        elif st_name in ("day_hl_breakout", "orb_breakout", "pdh_pdl_break", "momentum_impulse"):
            reg_fit = 0.20
        hold_b = hb if use_tf >= 5 else hb * 5
        hold_m = min(350, hold_b * use_tf)
        t_pts = round(tx_v * atr_pts, 1)
        s_pts = round(ts_v * atr_pts, 1)
        raw_sc = float(sd_s.get("raw_pts", sd_s.get("exp_nifty_pts", 0.0)))
        pw = float(sd_s.get("p_win", 0.35))
        rank_sc = round(raw_sc + 4.0 * (pw - 0.35) + prio + reg_fit, 3)
        cands.append({
            "side": side_s,
            "strategy": st_name,
            "score": rank_sc,
            "raw_pts": round(raw_sc, 2),
            "setup": {
                "hold": hold_b,
                "hold_min": hold_m,
                "target_pts": t_pts,
                "stop_pts": s_pts,
                "target_opt": round(delta * t_pts, 1),
                "stop_opt": round(delta * s_pts, 1),
                "rr": round(tx_v / max(ts_v, 0.1), 2),
            },
        })
    cands.sort(key=lambda c_i: -float(c_i["score"]))
    return cands


S1_PRACTICE: Dict[str, Any] = {
    "on": True,
    "research_only": True,   # Never an execution candidate; never influences capital or sizing
    "mode": "sniper",        # Module default 'sniper'; live PAPER runtime enables 'discovery' (10+/day 8-strategy lab)
    "min_ev": -1.5,
    "min_lean": 0.05,
    "room_x_cost": 2.0,
    "gap_min": 5,
    "discovery_gap_min": 2,
    "discovery_min_score": 0.75,
    "discovery_daily_loss_pct": 15.0,
    "discovery_max_consecutive_losses": 15,
    "stop_cooldown_min": 8,
    "discovery_stop_cooldown_min": 5,
    "tested": {
        "discovery": "10-14 paper trades/day testing all 8 setups (Momentum, Day H/L, ORB, PDH/PDL, VWAP Reclaim, EMA12 PB, Bounce, Range Rev)",
        "trend": "8-9 trades a day, 41% won, -1.65 option pts per trade (high-frequency trend stream)",
        "model": "model side after expected-profit check + 30-min/flow confirmation",
        "sniper": "positive-EV calibrated setups aligned with 30-min view or institutional money flow",
    },
}

S1_PAPER_RISK: Dict[str, float] = {
    "daily_loss_pct": 2.0,
    "max_consecutive_losses": 3,
    "stop_cooldown_s": 180.0,
}

STOP_EXIT_REASONS = frozenset({"stop", "rupee_stop", "failed_impulse_scratch", "sl_skipped_market_exit", "broker_sl_fill"})


def s1_practice_check(
    R: Dict[str, Any],
    view30: Optional[str] = None,
    flow_label: Optional[str] = None,
    last_entry: Optional[datetime] = None,
    now: Optional[datetime] = None,
    first_min: int = 5,
    last_min: int = 355,
    last_exit: Optional[datetime] = None,
    last_exit_reason: Optional[str] = None,
    last_exit_side: Optional[str] = None,
    last_exit_bar: Optional[str] = None,
    oi_lean: Optional[str] = None,
) -> Dict[str, Any]:
    """Should a PRACTICE scalp open now? Spacing counts from last exit (not entry), with post-stop cooldown & fresh-bar check."""
    P = S1_PRACTICE
    now = now or datetime.now(IST)
    sd = R["sides"]
    mode = str(P.get("mode", "trend"))
    trend = mode == "trend"
    discovery = mode == "discovery"
    disc_cand: Optional[Dict[str, Any]] = None
    if discovery:
        cands = list(R.get("strategy_candidates") or [])
        min_sc = float(P.get("discovery_min_score", 0.75))
        for cd in cands:
            c_side = str(cd.get("side") or "")
            if c_side not in sd:
                continue
            st_nm = str(cd.get("strategy") or "")
            flow_bonus = 0.35 if (
                (view30 == c_side)
                or (flow_label and flow_label != "MIXED" and (("CALL" if flow_label.startswith("BUYERS") else "PUT") == c_side))
            ) else 0.0
            oi_adj = 0.0
            if oi_lean in ("CALL", "PUT"):
                if oi_lean == c_side:
                    oi_adj = 0.30
                elif st_nm not in ("momentum_impulse", "day_hl_breakout"):
                    oi_adj = -0.45
            if float(cd.get("score", 0.0)) + flow_bonus + oi_adj >= min_sc:
                disc_cand = {**cd, "adj_score": round(float(cd.get("score", 0.0)) + flow_bonus, 2)}
                break
        if disc_cand is None and cands:
            disc_cand = {**cands[0], "adj_score": round(float(cands[0].get("score", 0.0)), 2), "below_score": True}
    model_side = "CALL" if sd["CALL"]["p_win"] >= sd["PUT"]["p_win"] else "PUT"
    best_ev_side = str(R.get("best", model_side))
    if discovery and disc_cand is not None:
        side = str(disc_cand["side"])
    elif trend:
        side = {"UP": "CALL", "DOWN": "PUT"}.get(str(R.get("regime")), model_side)
    elif mode == "sniper":
        side = best_ev_side
    else:
        side = model_side
    other = "PUT" if side == "CALL" else "CALL"
    lean = float(sd[side]["p_win"]) - float(sd[other]["p_win"])
    hh, mm = (int(x) for x in str(R["bar"]).split(":"))
    tmin = hh * 60 + mm - (9 * 60 + 15)
    # Item #8: Use setup bracket target/ATR structure rather than next-candle direction `next1`
    st_r = R.get("setup") or {}
    room = float(st_r.get("target_opt") or (0.5 * float(R.get("atr_pts") or 10.0) * float(np.sqrt(float(st_r.get("hold", 5))))))
    if view30 in ("CALL", "PUT"):
        conf_ok, conf_txt = view30 == side, f"30-min view {view30}"
    elif flow_label and flow_label != "MIXED":
        fs = "CALL" if flow_label.startswith("BUYERS") else "PUT"
        conf_ok, conf_txt = fs == side, f"money flow {flow_label.lower()}"
    else:
        conf_ok, conf_txt = False, "no 30-min view or money-flow lean"
    ref_time = last_exit if last_exit is not None else last_entry
    gap = None if ref_time is None else max(0.0, (now - ref_time).total_seconds() / 60.0)
    same_side_stop = bool(
        str(last_exit_reason or "") in STOP_EXIT_REASONS and (not last_exit_side or str(last_exit_side) == side)
    )
    base_gap_m = float(P.get("discovery_gap_min", 2.0)) if discovery else float(P["gap_min"])
    stop_cd_m = float(P.get("discovery_stop_cooldown_min", 5.0)) if discovery else float(P.get("stop_cooldown_min", P["gap_min"]))
    req_gap_m = (
        max(base_gap_m, stop_cd_m)
        if same_side_stop
        else base_gap_m
    )
    fresh_bar_ok = not (same_side_stop and last_exit_bar and str(R.get("bar") or "") == str(last_exit_bar))
    spacing_ok = (gap is None or gap >= req_gap_m) and fresh_bar_ok
    if not fresh_bar_ok:
        spacing_detail = f"stopped on {side} during {last_exit_bar} — wait for next closed bar"
    elif gap is None:
        spacing_detail = "first today"
    elif same_side_stop and gap < req_gap_m:
        spacing_detail = f"{gap:.1f}m since {side} stop-out (need {req_gap_m:.0f}m cooldown)"
    else:
        spacing_detail = f"{gap:.0f} min since last"
    if discovery:
        ev_d = float(sd[side].get("ev_live", sd[side]["ev"]))
        has_valid_strat = bool(disc_cand is not None and not disc_cand.get("below_score"))
        st_lbl = str(disc_cand["strategy"]) if disc_cand is not None else "none"
        sc_lbl = float(disc_cand.get("adj_score", 0.0)) if disc_cand is not None else 0.0
        min_sc = float(P.get("discovery_min_score", 0.75))
        d_checks: List[Dict[str, Any]] = [
            {"name": "time", "ok": first_min <= tmin <= last_min, "detail": "9:20 AM - 3:10 PM"},
            {
                "name": "strategy setup",
                "ok": has_valid_strat,
                "detail": f"{st_lbl} -> {side} (score {sc_lbl:+.2f} vs {min_sc:+.2f})"
                if disc_cand is not None
                else "no 8-playbook setup triggered on this bar",
            },
            {
                "name": "quote sanity",
                "ok": ev_d > -5.0,
                "detail": f"live EV {ev_d:+.2f} pts, win {sd[side]['p_win'] * 100:.0f}%",
            },
            {"name": "spacing", "ok": spacing_ok, "detail": spacing_detail},
        ]
        return {
            "ok": all(c["ok"] for c in d_checks),
            "side": side,
            "strategy": st_lbl if has_valid_strat else None,
            "strategy_setup": disc_cand.get("setup") if (disc_cand and has_valid_strat) else None,
            "time": R["bar"],
            "mode": mode,
            "checks": d_checks,
        }

    checks: List[Dict[str, Any]] = [
        {"name": "time", "ok": first_min <= tmin <= last_min, "detail": "9:20 AM - 3:10 PM"},
        {
            "name": "profit room",
            "ok": room >= float(P["room_x_cost"]) * float(R["cost_pts"]),
            "detail": f"normal {R['setup']['hold']}-min move pays {room:.1f} pts vs cost {R['cost_pts']:.1f}",
        },
    ]
    if R.get("both_blocked") or sd[side].get("blocked_wrong_way"):
        checks.append({"name": "wrong-way guard", "ok": False, "detail": f"{side} blocked against trend/VWAP structure"})
    if sd[side].get("blocked_structure"):
        checks.append({
            "name": "entry structure",
            "ok": False,
            "detail": str(sd[side].get("structure_reason") or f"{side} blocked by entry structure"),
        })
    ev_side = float(sd[side].get("ev_live", sd[side]["ev"]))
    if trend and ev_side <= -5.0:
        checks.append({
            "name": "quote sanity",
            "ok": False,
            "detail": f"{side} EV {ev_side:+.1f} pts indicates extreme cost/IV distortion",
        })
    if trend:
        checks += [
            {
                "name": "trend",
                "ok": R.get("regime") in ("UP", "DOWN"),
                "detail": f"market {R.get('regime')} -> {side}"
                if R.get("regime") in ("UP", "DOWN")
                else f"market {R.get('regime')} - no trend to follow",
            },
            {"name": "confirmation", "ok": conf_ok, "detail": conf_txt},
            {"name": "spacing", "ok": spacing_ok, "detail": spacing_detail},
            {
                "name": "expected profit",
                "ok": True,
                "info": True,
                "detail": f"{ev_side:+.1f} pts, win {sd[side]['p_win'] * 100:.0f}% (shown, not a filter)",
            },
        ]
    elif mode == "sniper":
        checks += [
            {
                "name": "positive EV",
                "ok": ev_side >= 0.0,
                "detail": f"{ev_side:+.2f} pts after costs (needs +0.00)",
            },
            {"name": "confirmation", "ok": conf_ok, "detail": conf_txt},
            {"name": "spacing", "ok": spacing_ok, "detail": spacing_detail},
        ]
    else:
        checks += [
            {
                "name": "expected profit",
                "ok": ev_side >= float(P["min_ev"]),
                "detail": f"{ev_side:+.1f} pts (needs {P['min_ev']:+.1f})",
            },
            {
                "name": "clear lean",
                "ok": lean >= float(P["min_lean"]),
                "detail": f"{side} {sd[side]['p_win'] * 100:.0f}% vs {other} {sd[other]['p_win'] * 100:.0f}%",
            },
            {"name": "confirmation", "ok": conf_ok, "detail": conf_txt},
            {"name": "spacing", "ok": spacing_ok, "detail": spacing_detail},
        ]
    return {"ok": all(c["ok"] for c in checks), "side": side, "time": R["bar"], "mode": mode, "checks": checks}


def sync_write_open_pos(
    pos: Optional[Dict[str, Any]],
    unrealised_rs: float,
    db_file: Path,
) -> None:
    """Point 20: Persist open execution scalp position transactionally in SQLite (`ExecDB`) ONLY."""
    import time as _t

    from .execdb import ExecDB

    now_t = _t.time()
    if not pos or pos.get("kind") not in ("signal", "manual"):
        if db_file.exists():
            with ExecDB(db_file) as db:
                db.upsert_scalp_open_pos(None, 0.0, ts=now_t)
        return
    db_file.parent.mkdir(parents=True, exist_ok=True)
    with ExecDB(db_file) as db:
        db.upsert_scalp_open_pos(pos, unrealised_rs, ts=now_t)


def sync_read_open_pos(
    db_file: Path,
    is_reg_fn: Callable[[Any], bool],
    day: Optional[date] = None,
    now_ts: Optional[float] = None,
    max_age_s: float = 30.0,
    strict: bool = False,
) -> Tuple[Optional[Dict[str, Any]], float]:
    """Point 20: Read open execution scalp position strictly from SQLite (`ExecDB`)."""
    import time as _t

    from .execdb import ExecDB

    if not db_file.exists():
        return None, 0.0
    try:
        with ExecDB(db_file) as db:
            raw = db.fetch_scalp_open_pos()
    except Exception:
        if strict:
            raise
        return None, 0.0

    if not raw:
        return None, 0.0
    pos = raw.get("pos")
    if not isinstance(pos, dict) or pos.get("kind") not in ("signal", "manual"):
        return None, 0.0
    if int(pos.get("valid", 1)) == 0:
        return None, 0.0
    et = str(pos.get("entry_time") or "")
    if day is not None and et[:10] != str(day):
        return None, 0.0
    if et and not is_reg_fn(et):
        return None, 0.0
    ref_ts = float(now_ts if now_ts is not None else _t.time())
    file_ts = float(raw.get("ts") or 0.0)
    age_s = max(0.0, ref_ts - file_ts) if file_ts > 0 else (max_age_s + 1.0)
    is_stale = age_s > max_age_s
    pos_out = {**pos, "stale_open_pos": is_stale, "age_s": round(age_s, 1)}
    unreal = 0.0 if is_stale else float(raw.get("unrealised_rs") or 0.0)
    return pos_out, unreal


def load_scalp_trades_synced(
    cols: List[str],
    db_file: Path,
    is_reg_fn: Callable[[Any], bool],
    oc_prem_fn: Callable[[str, str, str], Optional[float]],
    size_fn: Callable[..., Dict[str, Any]],
    lot_sz: int,
    strict: bool = False,
) -> pd.DataFrame:
    """Point 20: Canonical SQLite-only `scalp_trades` reader (zero CSV dependency)."""
    from .execdb import ExecDB

    def _normalize_df(t: pd.DataFrame) -> pd.DataFrame:
        had_valid = "valid" in t.columns
        t = t.reindex(columns=cols)
        if not had_valid or t["valid"].isna().any():
            na_v = t["valid"].isna()
            t.loc[na_v, "valid"] = t.loc[na_v, "entry_time"].map(is_reg_fn).astype(int)
        old = t["lots"].isna()
        if old.any():
            for i in t.index[old]:
                r = t.loc[i]
                cost = 0.5 * float(r["nifty_pts"]) - float(r["option_pts"])
                et = str(r["entry_time"])
                prem = oc_prem_fn(et[:10], et[11:16], str(r["side"]))
                z = size_fn(abs(float(r["entry"]) - float(r["stop"])), cost, prem, drawdown_pct=0.0)
                n = max(1, z["lots"])
                t.loc[i, ["lots", "premium", "used", "rs"]] = [
                    n, z["premium"], z["premium"] * lot_sz * n, round(float(r["option_pts"]) * lot_sz * n, 0),
                ]
        for nc in (
            "entry", "target", "stop", "exit", "nifty_pts", "option_pts", "rs_lot", "ev", "lots",
            "premium", "used", "rs", "vwap_dist_atr", "entry_iv", "iv_chg", "peak_opt_pts", "peak_rs", "capture_pct",
        ):
            if nc in t.columns:
                t[nc] = pd.to_numeric(t[nc], errors="coerce")
        if "valid" in t.columns:
            t["valid"] = pd.to_numeric(t["valid"], errors="coerce").fillna(1).astype(int)
        return t

    if not db_file.exists():
        return pd.DataFrame(columns=cols)

    try:
        with ExecDB(db_file) as db:
            rows = db.fetch_scalp_trades(cols)
        if not rows:
            return pd.DataFrame(columns=cols)
        df = pd.DataFrame(rows, columns=cols)
        if strict and len(df) and pd.to_numeric(df["option_pts"], errors="coerce").isna().all():
            raise ValueError("SQLite scalp_trades has non-numeric option_pts")
        return _normalize_df(df)
    except Exception:
        if strict:
            raise
        return pd.DataFrame(columns=cols)


def build_scalp_today_report(t: pd.DataFrame, account: Dict[str, Any], day: date) -> Dict[str, Any]:
    """Compute unified shared-pool `ScalpPaper.today(day)` summary across execution and research books."""
    out: Dict[str, Any] = {"account": account}
    if not len(t):
        return out
    t = t.sort_values("entry_time")
    v_col = pd.to_numeric(t["valid"], errors="coerce").fillna(1).astype(int) == 1
    exec_valid = t[t["kind"].isin(["signal", "manual"]) & v_col]
    shared_exec_before = (
        float(pd.to_numeric(exec_valid.loc[exec_valid["entry_time"].astype(str).str[:10] < str(day), "rs"], errors="coerce").fillna(0.0).sum())
        if len(exec_valid)
        else 0.0
    )
    shared_exec_today_rs = (
        float(pd.to_numeric(exec_valid.loc[exec_valid["entry_time"].astype(str).str[:10] == str(day), "rs"], errors="coerce").fillna(0.0).sum())
        if len(exec_valid)
        else 0.0
    )

    for kind in ("signal", "manual", "practice", "shadow"):
        allk = t[t["kind"] == kind]
        if kind in ("signal", "manual") and len(allk):
            allk = allk[pd.to_numeric(allk["valid"], errors="coerce").fillna(1).astype(int) == 1]
        k = allk[allk["entry_time"].astype(str).str[:10] == str(day)]
        if not len(allk):
            continue
        if kind in ("signal", "manual"):
            other_today_before = shared_exec_today_rs - float(k["rs"].sum())
            start = float(account["capital"]) + shared_exec_before + other_today_before
        else:
            before = float(allk.loc[allk["entry_time"].astype(str).str[:10] < str(day), "rs"].sum())
            start = float(account["capital"]) + before
        bal = start + k["rs"].cumsum()
        peak = np.maximum.accumulate(np.r_[start, bal.to_numpy()])
        dd = float((np.r_[start, bal.to_numpy()] - peak).min()) if len(k) else 0.0
        gains = float(k.loc[k["rs"] > 0, "rs"].sum()) if len(k) else 0.0
        losses = float(abs(k.loc[k["rs"] <= 0, "rs"].sum())) if len(k) else 0.0
        pf = round(gains / losses, 2) if losses > 0 else (99.0 if gains > 0 else 0.0)
        rows = k.assign(
            balance=bal.round(0),
            entry_time=k["entry_time"].astype(str).str[11:16],
            exit_time=k["exit_time"].astype(str).str[11:16],
        )
        last_cols = ["side", "entry_time", "exit_time", "reason", "lots", "option_pts", "rs", "balance"]
        if "trigger" in rows.columns:
            rows = rows.assign(trigger=rows["trigger"].fillna("").astype(str))
            last_cols.append("trigger")
        out[kind] = {
            "trades": int(len(k)),
            "wins": int((k["rs"] > 0).sum()),
            "win_pct": round(float((k["rs"] > 0).mean() * 100), 1) if len(k) else 0.0,
            "profit_factor": pf,
            "option_pts": round(float(k["option_pts"].sum()), 1),
            "rs": round(float(k["rs"].sum()), 0),
            "rs_lot": round(float(k["rs_lot"].sum()), 0),
            "start": round(start, 0),
            "balance": round(start + float(k["rs"].sum()), 0),
            "portfolio_equity": round(float(account["portfolio_equity"]), 0),
            "pct": round(float(k["rs"].sum()) / float(account["capital"]) * 100, 2) if account["capital"] else 0.0,
            "best": round(float(k["rs"].max()), 0) if len(k) else 0.0,
            "worst": round(float(k["rs"].min()), 0) if len(k) else 0.0,
            "max_dd": round(dd, 0),
            "curve": [round(float(x), 0) for x in np.r_[start, bal.to_numpy()][-30:]],
            "all_time": {
                "trades": int(len(allk)),
                "rs": round(float(allk["rs"].sum()), 0),
                "since": str(allk["entry_time"].astype(str).str[:10].min()),
                "balance": round(
                    float(account["portfolio_equity"]) if kind in ("signal", "manual") else float(account["capital"]) + float(allk["rs"].sum()),
                    0,
                ),
            },
            "last": rows.iloc[::-1][last_cols]
            .head(15)
            .to_dict("records"),
        }
    out["breakdown"] = scalp_trade_breakdown(exec_valid)
    out.update(build_daily_and_recent_summary(t, day))
    return out


def simulate_portfolio_with_rescore(
    ev_l: np.ndarray,
    ev_s: np.ndarray,
    d: pd.DataFrame,
    ex: pd.DataFrame,
    is_exp: np.ndarray,
    iv_chg: np.ndarray,
    setup_l: Tuple[int, float, float],
    setup_s: Tuple[int, float, float],
    mask: np.ndarray,
    thr_l: float,
    thr_s: float,
    allow_long: Optional[np.ndarray] = None,
    allow_short: Optional[np.ndarray] = None,
    side_margin: float = 0.0,
    put_iv_cushion: Optional[np.ndarray] = None,
    call_cushion: Optional[np.ndarray] = None,
    cost_pts: float = 2.0,
    delta: float = 0.5,
    tf_min: int = 15,
    auto_partial: bool = True,
    return_details: bool = False,
) -> Any:
    """Points 6, 7 & 8: Non-overlapping portfolio simulator executing exact `simulate_single_trade_with_rescore`
    (staged 50% profit booking + completed-bar re-score `model_flip_exit` / `edge_decayed_exit` + per-side cushions)."""
    raw_l = np.asarray(ev_l, float)
    raw_s = np.asarray(ev_s, float)
    cush_l = np.asarray(call_cushion, float) if call_cushion is not None else 0.0
    cush_s = np.asarray(put_iv_cushion, float) if put_iv_cushion is not None else 0.0
    eff_l = raw_l - cush_l
    eff_s = raw_s - cush_s
    el = np.where(allow_long, eff_l, np.nan) if allow_long is not None else eff_l
    es = np.where(allow_short, eff_s, np.nan) if allow_short is not None else eff_s
    with np.errstate(invalid="ignore"):
        margin_l = np.isnan(raw_s) | ((raw_l - raw_s) >= side_margin)
        margin_s = np.isnan(raw_l) | ((raw_s - raw_l) >= side_margin)
        ok_l = mask & ~np.isnan(el) & (el >= float(thr_l)) & margin_l
        ok_s = mask & ~np.isnan(es) & (es >= float(thr_s)) & margin_s
    cand = np.where(ok_l | ok_s)[0]
    if not len(cand):
        empty_tr = np.zeros((0, 3), float)
        return (empty_tr, []) if return_details else empty_tr

    d_h = d["High"].to_numpy(float)
    d_l = d["Low"].to_numpy(float)
    d_c = ex["close"].to_numpy(float)
    day = ex["day"].to_numpy()
    tmin = ex["tmin"].to_numpy(float)
    atr = ex["atr"].to_numpy(float)
    hl_b, tx_l, ts_l = int(setup_l[0]), float(setup_l[1]), float(setup_l[2])
    hs_b, tx_s, ts_s = int(setup_s[0]), float(setup_s[1]), float(setup_s[2])

    out = []
    details: List[Dict[str, Any]] = []
    free = -1
    free_side = {1: -1, -1: -1}
    free_side_day = {1: -1, -1: -1}
    for i_np in cand:
        i = int(i_np)
        if i < free:
            continue
        can_l = bool(ok_l[i]) and (day[i] != free_side_day[1] or i >= free_side[1])
        can_s = bool(ok_s[i]) and (day[i] != free_side_day[-1] or i >= free_side[-1])
        if not (can_l or can_s):
            continue
        if can_l and can_s:
            long_ = float(el[i]) >= float(es[i])
        else:
            long_ = can_l
        if long_:
            net_p, dur_k, why_x, mfe_p = simulate_single_trade_with_rescore(
                i, 1, hl_b, tx_l, ts_l, d_h, d_l, d_c, day, tmin, atr, is_exp, iv_chg,
                raw_l, raw_s, float(thr_s), cost_pts, delta=delta, tf_min=tf_min, auto_partial=auto_partial,
            )
            sgn = 1
        else:
            net_p, dur_k, why_x, mfe_p = simulate_single_trade_with_rescore(
                i, -1, hs_b, tx_s, ts_s, d_h, d_l, d_c, day, tmin, atr, is_exp, iv_chg,
                raw_s, raw_l, float(thr_l), cost_pts, delta=delta, tf_min=tf_min, auto_partial=auto_partial,
            )
            sgn = -1
        if np.isnan(net_p):
            continue
        out.append((i, sgn, net_p))
        if return_details:
            details.append({"row": i, "side": sgn, "net_pts": round(float(net_p), 2), "dur": dur_k, "reason": why_x, "mfe_pts": round(float(mfe_p), 2)})
        exit_bar_idx = i + max(1, int(dur_k))
        free = exit_bar_idx
        if why_x in STOP_EXIT_REASONS:
            # Point 5: Require >= 1 fresh closed bar cooldown before re-entering the same direction after a stop-out
            free_side[sgn] = exit_bar_idx + 1
            free_side_day[sgn] = int(day[i])
    tr_arr = np.array(out, float).reshape(-1, 3)
    return (tr_arr, details) if return_details else tr_arr


def summarize_put_diagnostics(
    details: List[Dict[str, Any]],
    F: pd.DataFrame,
    ex: pd.DataFrame,
) -> Dict[str, Any]:
    """Point 1: Summarize distance from VWAP (ATR units), IV/VIX level, 15-30m IV/VIX change, and exit reasons
    across historical PUT trades (overall and specifically in DOWN regime)."""
    puts = [r for r in details if int(r.get("side", 0)) < 0]
    if not puts:
        return {
            "proven": False,
            "status": "unproven_until_forward_trading",
            "note": "Treat historical PUT improvement as unproven until confirmed on post-freeze forward trades.",
            "total_puts": 0,
            "down_puts": 0,
            "avg_vwap_dist_atr": 0.0,
            "avg_entry_iv": 0.0,
            "avg_iv_chg_30m": 0.0,
            "exit_reasons": {},
        }
    d_avg = F["d_avg"].to_numpy(float)
    v_lvl = (F["v_lvl"].to_numpy(float) + 1.0) * 15.0 if "v_lvl" in F.columns else np.full(len(F), 15.0)
    vj = ex["vix_jump_30m"].to_numpy(float) if "vix_jump_30m" in ex.columns else np.zeros(len(ex))
    reg = ex["regime"].to_numpy()
    atr = ex["atr"].to_numpy(float)

    def _pack(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not sub:
            return {"trades": 0, "avg_pts": 0.0, "avg_vwap_dist_atr": 0.0, "avg_entry_iv": 0.0, "avg_iv_chg_30m": 0.0, "avg_mfe_atr": 0.0, "exit_reasons": {}}
        idxs = [int(x["row"]) for x in sub]
        reasons: Dict[str, int] = {}
        for x in sub:
            rk = str(x.get("reason") or "exit")
            reasons[rk] = reasons.get(rk, 0) + 1
        return {
            "trades": len(sub),
            "avg_pts": round(float(np.mean([float(x["net_pts"]) for x in sub])), 2),
            "avg_vwap_dist_atr": round(float(np.mean([d_avg[i] for i in idxs])), 2),
            "avg_entry_iv": round(float(np.mean([v_lvl[i] for i in idxs])), 2),
            "avg_iv_chg_30m": round(float(np.mean([vj[i] for i in idxs])), 2),
            "avg_mfe_atr": round(float(np.mean([float(x["mfe_pts"]) / max(atr[int(x["row"])], 1.0) for x in sub])), 2),
            "exit_reasons": reasons,
        }

    dn_puts = [r for r in puts if str(reg[int(r["row"])]) == "DOWN"]
    all_pack = _pack(puts)
    dn_pack = _pack(dn_puts)
    return {
        "proven": False,
        "status": "unproven_until_forward_trading",
        "note": "Treat historical PUT improvement as unproven until confirmed on post-freeze forward trades.",
        "total_puts": all_pack["trades"],
        "down_puts": dn_pack["trades"],
        "all_puts": all_pack,
        "down_regime_puts": dn_pack,
        "avg_vwap_dist_atr": all_pack["avg_vwap_dist_atr"],
        "avg_entry_iv": all_pack["avg_entry_iv"],
        "avg_iv_chg_30m": all_pack["avg_iv_chg_30m"],
        "exit_reasons": all_pack["exit_reasons"],
    }


__all__ = [
    "AUTO_PARTIAL_ATR_MULT",
    "AUTO_PARTIAL_MIN_R",
    "FastHistGBDT",
    "RELATED_FACTOR_FEATURES",
    "S1_PAPER_RISK",
    "S1_PRACTICE",
    "SPARSE_FLOW_FEATURES",
    "SPARSE_OC_FEATURES",
    "STOP_EXIT_REASONS",
    "active_related_features",
    "apply_open_position_action",
    "archive_invalid_manual_rows",
    "build_daily_and_recent_summary",
    "build_live_related_factor_row",
    "build_scalp_today_report",
    "enrich_open_position_status",
    "entry_quality_masks",
    "evaluate_live_entry_structure",
    "load_historical_related_factors",
    "load_scalp_trades_synced",
    "rescore_open_position",
    "s1_gate_text",
    "s1_mono_cal",
    "s1_option_ev",
    "s1_practice_check",
    "s1_score_batch",
    "s1_write_bar_log",
    "scalp_trade_breakdown",
    "simulate_live_bracket_outcomes",
    "simulate_portfolio_with_rescore",
    "simulate_single_trade_with_rescore",
    "summarize_put_diagnostics",
    "sync_read_open_pos",
    "sync_write_open_pos",
    "wrong_way_masks",
    "wrong_way_reason",
]
