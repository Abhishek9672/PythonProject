"""1-minute institutional scalper: microstructure & session-regime features, multi-target Ridge
with monotone PAVA tail calibration, honest walk-forward + untouched holdout validation,
sub-millisecond incremental tick readings, trailing profit-lock execution, and 1-click paper desk.

How a scalp is defined (identical in testing and live):
    at the close of a 1-minute candle, buy an at-the-money CALL (or PUT);
    exit when Nifty moves `target` points for you, `stop` points against you, or after `hold` minutes.
    target/stop are multiples of the 1-minute ATR, so they widen when the market is jumpy.
    Option profit = delta x Nifty points - cost (spread + charges, live from the option chain when known)."""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .advisor import M5_OPTION_COST_PTS
from .config import BASE_DIR, IST
from .governance import (
    RESEARCH_SCALP_CONFIG,
    nse_holiday_dates,
    s1_drift_reference,
    s1_last_retrain_spec_hash,
    s1_overfit_metrics,
    s1_record_retrain_run,
    s1_retrain_extra_trials,
    shift_expiry_for_holidays,
)
from .history5m import HIST1_DIR, hist5_load
from .indicators import adx, ema
from .intraday_model import m5_calibrator, m5_folds
from .scalp_parity import (
    build_directional_mirror_matrix,
    build_fold_parity_payload,
    compute_ev_threshold_curve,
    fit_live_scalp_heads,
    fit_symmetric_and_side_fold,
    s1_public,
    s1_reading,
    verify_retrain_stability,
)
from .scalp_parity import ridge_pred_one as _ridge_pred_one
from .scalp_v4 import (
    RELATED_FACTOR_FEATURES,
    FastHistGBDT,
    active_related_features,
    entry_quality_masks,
    load_historical_related_factors,
    s1_gate_text,
    s1_mono_cal,
    s1_option_ev,
    simulate_live_bracket_outcomes,
    simulate_portfolio_with_rescore,
    summarize_put_diagnostics,
    wrong_way_masks,
)
from .sizing import nifty_lot_size

S1_VERSION = "s1-v11"
S1_DEFAULT_TF = "5m"
S1_DEFAULT_TF_MIN = 5
S1_STRATEGY_SOURCE_FILES = ("scalp.py", "scalp_v4.py", "scalp_pipeline.py")
# (hold bars, target x ATR, stop x ATR) - timeframe-specific setup grids tested side by side;
# chosen strictly on the selection period, with zero losing-setup fallback.
S1_SETUPS_1M = ((5, 2.5, 1.5), (10, 4.0, 2.0), (15, 5.0, 2.5), (20, 6.0, 3.5), (25, 7.0, 4.0), (30, 8.0, 4.5))
S1_SETUPS_5M = ((3, 1.50, 0.90), (4, 1.75, 1.00), (5, 2.05, 1.10), (6, 2.35, 1.25), (8, 2.75, 1.40), (10, 3.15, 1.55))
S1_SETUPS_15M = ((2, 1.5, 1.0), (3, 1.8, 1.1), (4, 2.2, 1.3), (5, 2.6, 1.5), (6, 3.0, 1.7), (8, 3.5, 2.0))
S1_SETUPS = S1_SETUPS_1M
# Point 2: Symmetric 5m EV grid net of all-in spread + theta + gamma costs (8 levels -> 96 trials)
S1_EV_GRID = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5)
S1_RULES = {"delta": 0.5, "first_min": 5, "last_min": 355,  # entries 9:20 .. 15:10
            "side_margin": 0.25, "min_ev_thr": 0.0,         # chosen side EV net of costs & beat opposite by >= 0.25p
            "holdout_days": 120, "min_days": 120, "min_sel_trades": 45, "min_hold_trades": 100,
            "min_dsr_prob": 0.95, "require_ci_positive": True, "seal_holdout_in_fit": True,
            "l2": 8000.0, "folds": 12, "stride": 1, "tail_days": 15}


def s1_setups_for_tf(tf_min: int = 1) -> tuple[tuple[int, float, float], ...]:
    """Return timeframe-calibrated `(hold_bars, target_x_atr, stop_x_atr)` setup grid."""
    if int(tf_min) >= 15:
        return S1_SETUPS_15M
    if int(tf_min) >= 5:
        return S1_SETUPS_5M
    return S1_SETUPS
S1_SYMS = {"nifty": "^NSEI", "bank": "^NSEBANK", "vix": "^INDIAVIX"}
S1_MODEL_FILE_NAME = "scalp_model.json"
S1_LOG_FILE = BASE_DIR / "scalp_log.csv"


def _infer_bar_minutes(d: pd.DataFrame | None) -> int:
    """Infer bar timeframe in minutes (1, 5, 15) from same-day candle spacing."""
    if d is None or len(d) < 3:
        return 1
    tail_idx = d.index[-min(len(d), 80):]
    diffs = (tail_idx[1:] - tail_idx[:-1]).total_seconds() / 60.0
    same_d = np.asarray(tail_idx[1:].date) == np.asarray(tail_idx[:-1].date)
    valid = diffs[same_d & (diffs >= 1.0) & (diffs <= 60.0)]
    if not len(valid):
        return 1
    med = int(round(float(np.median(valid))))
    return 15 if med >= 12 else (5 if med >= 4 else 1)


def _atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    """Write a DataFrame to `path` atomically via a unique per-process temp file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        df.to_csv(tmp, index=False)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


# ---------------------------------------------------------------- data
def s1_clean(d: pd.DataFrame | None, min_bars: int = 300) -> pd.DataFrame | None:
    """Regular session only (9:15 .. 15:29); past days with too few candles (special sessions) dropped."""
    if d is None or not len(d):
        return d
    if d.index.has_duplicates or not d.index.is_monotonic_increasing:
        d = d[~d.index.duplicated(keep="last")].sort_index()
    t = d.index.hour * 60 + d.index.minute
    d = d[(t >= 9 * 60 + 15) & (t <= 15 * 60 + 29)]
    if not len(d):
        return d
    days = pd.Series(d.index.date, index=d.index)
    n = days.map(days.value_counts())
    return d[(n >= min_bars) | (days == days.iloc[-1])]


def s1_history(sym: str) -> pd.DataFrame | None:
    return s1_clean(hist5_load(sym, HIST1_DIR))


def s1_days(sym: str = "^NSEI") -> int:
    h = hist5_load(sym, HIST1_DIR)
    return 0 if h is None else len(set(h.index.date))


class TickBars:
    """1-minute open/high/low/close built from live ticks, one series per symbol (today only)."""

    def __init__(self):
        self.bars: dict[str, dict] = {}
        self.lock = threading.Lock()

    def add(self, sym: str, price: float, ts: float | None = None):
        if not price or price <= 0:
            return
        t = datetime.fromtimestamp(ts or time.time(), IST)
        mins = t.hour * 60 + t.minute
        if not (9 * 60 + 15 <= mins <= 15 * 60 + 29):
            return
        key = pd.Timestamp(t.replace(second=0, microsecond=0))
        with self.lock:
            b = self.bars.setdefault(sym, {})
            if b and next(iter(b)).date() != key.date():
                b.clear()
            bar = b.get(key)
            if bar is None:
                b[key] = [price, price, price, price]
            else:
                bar[1], bar[2], bar[3] = max(bar[1], price), min(bar[2], price), price

    def frame(self, sym: str) -> pd.DataFrame:
        with self.lock:
            b = dict(self.bars.get(sym, {}))
        if not b:
            return pd.DataFrame(columns=["Open", "High", "Low", "Close"])
        return pd.DataFrame(list(b.values()), index=pd.DatetimeIndex(list(b.keys())),
                            columns=["Open", "High", "Low", "Close"]).sort_index()


def s1_combine(hist: pd.DataFrame | None, today: pd.DataFrame | None, ticks: pd.DataFrame | None,
               upto: pd.Timestamp | None = None) -> pd.DataFrame | None:
    """Saved history + today's Yahoo 1-min candles + candles built from live ticks.
    Yahoo wins for the minutes it has; ticks fill the rest (usually the last minute or two).
    upto: keep only candles that START before this time (drops the forming minute)."""
    parts = [x[["Open", "High", "Low", "Close"]].astype(float) for x in (hist, today, ticks)
             if x is not None and len(x)]
    if not parts:
        return None
    d = pd.concat(parts)
    d = d[~d.index.duplicated(keep="last")].sort_index()
    if upto is not None:
        d = d[d.index < upto]
    return d


def _merge_prefer(base: pd.DataFrame | None, extra: pd.DataFrame | None) -> pd.DataFrame | None:
    """base wins on overlap; extra only adds minutes base doesn't have."""
    if base is None or not len(base):
        return extra
    if extra is None or not len(extra):
        return base
    add = extra[~extra.index.isin(base.index)]
    return pd.concat([base, add]).sort_index()


# ---------------------------------------------------------------- features
S1_FEATURES = {
    "r1": "last 1-min move (ATR units)", "r2": "2-min move", "r3": "3-min move", "r5": "5-min move",
    "r10": "10-min move", "r15": "15-min move", "r30": "30-min move", "r60": "60-min move",
    "body": "candle body / range", "upw": "upper wick / range", "loww": "lower wick / range",
    "rng_x": "candle range / ATR", "atr_bp": "1-min ATR (basis points)", "atr_rank": "ATR vs last 2 days",
    "atr_pts": "1-min ATR in Nifty pts (room vs fixed costs)", "atr_sq": "volatility convexity",
    "d_e20": "distance from fast EMA (8 on 15m=2h, 12 on 5m=1h, 20 on 1m)",
    "d_e50": "distance from slow EMA (21 on 15m=5.25h, 30 on 5m=2.5h, 50 on 1m)",
    "e_gap": "fast EMA - slow EMA (ATR units)",
    "rsi": "RSI 14 (centred)", "d_avg": "distance from today's VWAP/TWAP", "d_dhi": "distance from day high",
    "d_dlo": "distance from day low", "d_open": "distance from day open", "or_hi": "above 15-min opening range high",
    "or_lo": "below 15-min opening range low", "d_pdh": "distance from yesterday's high",
    "d_pdl": "distance from yesterday's low", "d_pdc": "distance from yesterday's close", "gap": "opening gap %",
    "hhll": "higher highs - lower lows (5 candles)", "streak": "up/down candles in a row",
    "tmin": "time of day", "first15": "first 15 minutes", "last30": "last 30 minutes", "expiry": "expiry day",
    "adx5": "ADX 14 on 5-min (trend strength)", "trend5": "EMA 20/50 on 5-min (trend direction)",
    "reg_up": "regime: trending up", "reg_down": "regime: trending down", "reg_vol": "regime: volatile",
    "x_r5_trend": "5-min move x trend", "x_avg_range": "average-price pull in a range",
    "x_r1_vol": "last move x volatile",
    # Session-regime & microstructure confluence features
    "morn_d_avg": "morning extension vs day avg", "morn_orb": "morning opening-range impulse",
    "mid_d_avg": "midday consolidation vs day avg", "aft_d_avg": "afternoon institutional trend vs day avg",
    "aft_d_open": "afternoon trend from day open", "aft_r30": "afternoon 30-min momentum",
    "pts_d_avg": "point-scaled trend vs day avg", "pts_aft_trend": "point-scaled afternoon trend",
    "pts_morn_ext": "point-scaled morning extension",
    "pb_in_up": "pullback dip inside established uptrend", "pb_in_dn": "pullback bounce inside established downtrend",
    "cascade_dn": "high-ATR downside momentum cascade", "cascade_up": "high-ATR upside momentum cascade",
    "wick_net_pts": "point-weighted wick rejection", "vix_x_trend": "India VIX confirming trend",
    "put_vix_spike": "VIX spike + downside breakdown", "put_pdl_brk": "breakdown below yesterday's low",
    "call_pdh_brk": "breakout above yesterday's high", "morn_gap_fade": "morning gap-up exhaustion fade",
    "b_r1": "Bank Nifty 1-min move", "b_r5": "Bank Nifty 5-min move",
    "b_rel5": "Bank Nifty vs Nifty (5 min)", "v_r5": "India VIX 5-min change", "v_lvl": "India VIX level",
    **RELATED_FACTOR_FEATURES,
}
S1_REGIMES = ("UP", "DOWN", "RANGE", "VOLATILE")


def _daycode(idx: pd.DatetimeIndex) -> np.ndarray:
    return (idx.year * 10000 + idx.month * 100 + idx.day).to_numpy()


def _shift(a: np.ndarray, day: np.ndarray, k: int) -> np.ndarray:
    """a[t-k] for k > 0 (the past), a[t+|k|] for k < 0 (the future) - only within the same day, else NaN."""
    out = np.full(len(a), np.nan)
    if k > 0 and len(a) > k:
        same = day[k:] == day[:-k]
        out[k:][same] = a[:-k][same]
    elif k < 0 and len(a) > -k:
        k = -k
        same = day[:-k] == day[k:]
        out[:-k][same] = a[k:][same]
    return out


def s1_is_expiry(dates: np.ndarray) -> np.ndarray:
    """Nifty weekly expiry: Thursday until Aug 2025, Tuesday from Sep 2025, shifted to the
    preceding NSE trading day whenever scheduled expiry falls on an NSE holiday."""
    if len(dates) == 0:
        return np.zeros(0, dtype=float)
    d = pd.DatetimeIndex(pd.to_datetime(dates))
    hols = nse_holiday_dates()
    if not hols:
        tue = d >= pd.Timestamp("2025-09-01")
        return np.where(tue, d.weekday == 1, d.weekday == 3).astype(float)
    uniq_days = sorted({ts.date() for ts in d})
    exp_days: set[date] = set()
    for u in uniq_days:
        target_wd = 1 if u >= date(2025, 9, 1) else 3
        sched = u + timedelta(days=(target_wd - u.weekday()))
        exp_days.add(shift_expiry_for_holidays(sched, hols))
    return np.array([1.0 if ts.date() in exp_days else 0.0 for ts in d], dtype=float)


def _aligned_close(other: pd.DataFrame | None, idx: pd.DatetimeIndex) -> np.ndarray | None:
    if other is None or not len(other):
        return None
    s = other["Close"].astype(float)
    if s.index.has_duplicates or not s.index.is_monotonic_increasing:
        s = s[~s.index.duplicated(keep="last")].sort_index()
    out = s.reindex(idx)
    if out.notna().mean() < 0.5:
        return None
    return out.ffill(limit=3).to_numpy()


def _fast_pct_rank(a: np.ndarray, win: int = 750, min_p: int = 60, last_only: bool = False) -> np.ndarray:
    """Causal rolling percentile rank matching pandas `rolling.rank(pct=True)` average-tie semantics."""
    n = len(a)
    if n == 0:
        return np.zeros(0)
    if last_only:
        out = np.full(n, 0.5)
        if n >= min_p:
            w = a[max(0, n - win): n]
            v = a[-1]
            out[-1] = float((np.sum(w < v) + 0.5 * (np.sum(w == v) + 1.0)) / len(w))
        return out
    if n <= 2000:
        out = np.full(n, 0.5)
        for i in range(min_p - 1, n):
            w = a[max(0, i - win + 1): i + 1]
            v = a[i]
            out[i] = float((np.sum(w < v) + 0.5 * (np.sum(w == v) + 1.0)) / len(w))
        return out
    return pd.Series(a).rolling(win, min_periods=min_p).rank(pct=True).fillna(0.5).to_numpy()


def s1_features(d: pd.DataFrame, bank: pd.DataFrame | None = None,
                vix: pd.DataFrame | None = None, last_only: bool = False,
                related: pd.DataFrame | dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Inputs for every 1-minute candle, using only that candle and earlier ones.
    Returns (features, extra) - extra has atr points, regime, vwap/avg, e20/e50, orh/orl and minute-of-day."""
    idx = d.index
    o, h, l, c = (d[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))  # noqa: E741
    n = len(c)
    if not n:
        return pd.DataFrame(columns=list(S1_FEATURES), index=idx), pd.DataFrame(
            columns=["atr", "regime", "tmin", "day", "close", "avg", "e20", "e50", "orh", "orl"], index=idx)
    day = _daycode(idx)
    newday = np.r_[True, day[1:] != day[:-1]]
    pc = np.r_[np.nan, c[:-1]]
    pc[newday] = np.nan
    tr = np.where(np.isnan(pc), h - l, np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc))))
    atr_pts = pd.Series(tr).ewm(span=14, min_periods=1).mean().to_numpy()
    atr_pts = np.maximum(atr_pts, c * 0.00005)
    tmin = (idx.hour * 60 + idx.minute).to_numpy() - (9 * 60 + 15)
    starts = np.where(newday)[0]
    ends = np.r_[starts[1:], n]
    day_idx = np.cumsum(newday) - 1
    dopen = o[starts][day_idx]
    dhi = np.empty(n, float)
    dlo = np.empty(n, float)
    prior_dhi = np.full(n, np.nan)
    prior_dlo = np.full(n, np.nan)
    for s0, s1 in zip(starts, ends):
        dhi[s0:s1] = np.maximum.accumulate(h[s0:s1])
        dlo[s0:s1] = np.minimum.accumulate(l[s0:s1])
        if s1 - s0 > 1:
            prior_dhi[s0 + 1 : s1] = dhi[s0 : s1 - 1]
            prior_dlo[s0 + 1 : s1] = dlo[s0 : s1 - 1]
    tp = (h + l + c) / 3
    csum_tp = np.cumsum(tp)
    base_tp = np.where(starts[day_idx] > 0, csum_tp[np.maximum(starts[day_idx] - 1, 0)], 0.0)
    avg = (csum_tp - base_tp) / (np.arange(n) - starts[day_idx] + 1)

    tf_bar_m = _infer_bar_minutes(d)
    # Point 4: Minute-calibrated windows across 1m, 5m, and 15m bars:
    # - On 15m: lags (1, 2, 3, 4, 6, 8, 12, 16) bars = (15, 30, 45, 60, 90, 120, 180, 240) minutes
    # - On 5m:  lags (1, 2, 3, 6, 9, 12, 18, 24) bars = (5, 10, 15, 30, 45, 60, 90, 120) minutes
    # - On 1m:  lags (1, 2, 3, 5, 10, 15, 30, 60) bars = (1, 2, 3, 5, 10, 15, 30, 60) minutes
    ret_slots = ("r1", "r2", "r3", "r5", "r10", "r15", "r30", "r60")
    if tf_bar_m >= 15:
        ret_lags = (1, 2, 3, 4, 6, 8, 12, 16)
    elif tf_bar_m >= 5:
        ret_lags = (1, 2, 3, 6, 9, 12, 18, 24)
    else:
        ret_lags = (1, 2, 3, 5, 10, 15, 30, 60)

    F = {}
    for slot_k, lag_k in zip(ret_slots, ret_lags):
        ck = _shift(c, day, lag_k)
        ck = np.where(np.isnan(ck), dopen, ck)
        val = (c - ck) / atr_pts
        F[slot_k] = np.clip(val, -15, 15) if slot_k == "r60" else val

    rng = h - l
    safe = np.where(rng > 0, rng, 1.0)
    F["body"] = np.where(rng > 0, (c - o) / safe, 0.0)
    F["upw"] = np.where(rng > 0, (h - np.maximum(o, c)) / safe, 0.0)
    F["loww"] = np.where(rng > 0, (np.minimum(o, c) - l) / safe, 0.0)
    F["rng_x"] = rng / atr_pts
    F["atr_bp"] = atr_pts / c * 1e4
    # ATR percentile rank over ~2 trading days (~750 minutes: 50 bars on 15m, 150 on 5m, 750 on 1m)
    atr_win = max(40, int(round(750 / tf_bar_m)))
    atr_min_p = max(10, int(round(60 / tf_bar_m)))
    atr_rank = _fast_pct_rank(atr_pts, atr_win, atr_min_p, last_only=last_only)
    F["atr_rank"] = atr_rank
    F["atr_pts"] = np.clip(atr_pts, 2.0, 40.0) / 10.0
    F["atr_sq"] = np.clip(atr_pts / 10.0, 0.2, 4.0) ** 2

    # EMAs sized for bar timeframe (~2h fast / ~5h slow on 15m -> spans 8 / 21)
    span_fast, span_slow = (8, 21) if tf_bar_m >= 15 else ((12, 30) if tf_bar_m >= 5 else (20, 50))
    cs = pd.Series(c)
    e20 = cs.ewm(span=span_fast, adjust=False).mean().to_numpy()
    e50 = cs.ewm(span=span_slow, adjust=False).mean().to_numpy()
    F["d_e20"], F["d_e50"], F["e_gap"] = (c - e20) / atr_pts, (c - e50) / atr_pts, (e20 - e50) / atr_pts
    dlt = np.r_[0.0, np.diff(c)]
    rsi_p = 10 if tf_bar_m >= 15 else 14
    up = pd.Series(np.maximum(dlt, 0.0)).ewm(alpha=1 / rsi_p, adjust=False).mean().to_numpy()
    dn = pd.Series(np.maximum(-dlt, 0.0)).ewm(alpha=1 / rsi_p, adjust=False).mean().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        rsi_v = np.where(dn > 0, 100.0 - 100.0 / (1.0 + up / dn), np.where(up > 0, 100.0, 50.0))
    F["rsi"] = (rsi_v - 50) / 50
    F["d_avg"], F["d_dhi"], F["d_dlo"] = (c - avg) / atr_pts, (c - dhi) / atr_pts, (c - dlo) / atr_pts
    F["d_open"] = (c - dopen) / atr_pts

    orh_d = np.maximum.reduceat(np.where(tmin < 15, h, -np.inf), starts)
    orl_d = np.minimum.reduceat(np.where(tmin < 15, l, np.inf), starts)
    orh = np.where(np.isfinite(orh_d), orh_d, np.nan)[day_idx]
    orl = np.where(np.isfinite(orl_d), orl_d, np.nan)[day_idx]
    after = (tmin >= 15) & ~np.isnan(orh)
    F["or_hi"] = np.where(after, np.maximum(c - orh, 0) / atr_pts, 0.0)
    F["or_lo"] = np.where(after, np.minimum(c - orl, 0) / atr_pts, 0.0)

    dh_d = np.maximum.reduceat(h, starts)
    dl_d = np.minimum.reduceat(l, starts)
    dc_d = c[ends - 1]
    pdh = np.r_[np.nan, dh_d[:-1]][day_idx]
    pdl = np.r_[np.nan, dl_d[:-1]][day_idx]
    pdc = np.r_[np.nan, dc_d[:-1]][day_idx]
    F["d_pdh"] = np.nan_to_num((c - pdh) / atr_pts)
    F["d_pdl"] = np.nan_to_num((c - pdl) / atr_pts)
    F["d_pdc"] = np.nan_to_num((c - pdc) / atr_pts)
    F["gap"] = np.nan_to_num((dopen / pdc - 1) * 100)

    hh_win = 4 if tf_bar_m >= 15 else 5
    hl = np.zeros(n)
    for k in range(hh_win):
        h0, h1 = _shift(h, day, k) if k else h, _shift(h, day, k + 1)
        l0, l1 = _shift(l, day, k) if k else l, _shift(l, day, k + 1)
        hl += np.nan_to_num((h0 > h1).astype(float) * ~np.isnan(h1)) - np.nan_to_num((l0 < l1).astype(float) * ~np.isnan(l1))
    F["hhll"] = hl / hh_win
    sg = np.sign(np.nan_to_num(c - pc))
    run_new = np.r_[True, sg[1:] != sg[:-1]]
    run_starts = np.where(run_new)[0]
    cnt = np.arange(n) - run_starts[np.cumsum(run_new) - 1] + 1
    F["streak"] = np.clip(sg * cnt, -5, 5) / 5
    F["tmin"] = tmin / 375
    F["first15"] = (tmin < 15).astype(float)
    F["last30"] = (tmin >= 345).astype(float)
    F["expiry"] = s1_is_expiry(np.asarray(idx.date))

    # --- regime: computed directly on 5m / 15m completed bars (never resampling 15m -> 5m!), or causal 5m on 1m bars
    if tf_bar_m >= 5:
        d_reg = d[["Open", "High", "Low", "Close"]]
        adx_s = adx(d_reg, 10 if tf_bar_m >= 15 else 14) if len(d_reg) > 2 else pd.Series(0.0, index=idx)
        tr_v = np.nan_to_num((e20 / np.maximum(e50, 1e-8) - 1.0) * 1000.0, nan=0.0)
        adx_v = np.nan_to_num(adx_s.to_numpy(float), nan=0.0)
        adx_thr = 20.0 if tf_bar_m >= 15 else 22.0
    else:
        d5 = d[["Open", "High", "Low", "Close"]].resample("5min").agg(
            {"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
        adx5 = adx(d5, 14) if len(d5) > 2 else pd.Series(0.0, index=d5.index)
        tr5 = (ema(d5["Close"], 20) / ema(d5["Close"], 50) - 1) * 1000 if len(d5) else d5["Close"]
        r5f = pd.DataFrame({"adx": adx5.to_numpy(), "tr": tr5.to_numpy()},
                           index=d5.index + pd.Timedelta(minutes=4)).sort_index()
        if len(r5f):
            pos = np.searchsorted(r5f.index.asi8, idx.asi8, side="right") - 1
            adx_v = np.where(pos >= 0, r5f["adx"].to_numpy()[np.maximum(pos, 0)], 0.0)
            tr_v = np.where(pos >= 0, r5f["tr"].to_numpy()[np.maximum(pos, 0)], 0.0)
            adx_v = np.nan_to_num(adx_v, nan=0.0)
            tr_v = np.nan_to_num(tr_v, nan=0.0)
        else:
            adx_v, tr_v = np.zeros(n), np.zeros(n)
        adx_thr = 22.0

    F["adx5"], F["trend5"] = adx_v / 50, np.clip(tr_v, -10, 10) / 5
    regime = np.where(atr_rank > 0.85, "VOLATILE",
                      np.where((adx_v > adx_thr) & (tr_v > 0), "UP", np.where((adx_v > adx_thr) & (tr_v < 0), "DOWN", "RANGE")))
    F["reg_up"], F["reg_down"], F["reg_vol"] = ((regime == r).astype(float) for r in ("UP", "DOWN", "VOLATILE"))
    trend_sign = np.where(regime == "UP", 1.0, np.where(regime == "DOWN", -1.0, 0.0))
    F["x_r5_trend"] = F["r5"] * trend_sign
    F["x_avg_range"] = F["d_avg"] * (regime == "RANGE")
    F["x_r1_vol"] = F["r1"] * F["reg_vol"]

    # --- Bank Nifty and India VIX (minute-calibrated: 15m/60m on 15m bars, 5m/30m on 5m bars, 1m/5m on 1m bars)
    lag_med = 4 if tf_bar_m >= 15 else (6 if tf_bar_m >= 5 else 5)
    n_med = _shift(c, day, lag_med)
    nret5 = np.nan_to_num((c / n_med - 1) * 1e4)
    bc = _aligned_close(bank, idx)
    if bc is not None:
        b1, b_med = _shift(bc, day, 1), _shift(bc, day, lag_med)
        F["b_r1"] = np.clip(np.nan_to_num((bc / b1 - 1) * 1e4), -100, 100) / 10
        br5 = np.clip(np.nan_to_num((bc / b_med - 1) * 1e4), -200, 200)
        F["b_r5"], F["b_rel5"] = br5 / 10, (br5 - nret5) / 10
    else:
        F["b_r1"] = F["b_r5"] = F["b_rel5"] = np.zeros(n)
    vc = _aligned_close(vix, idx)
    vix_jump_30m = np.zeros(n, dtype=float)
    if vc is not None:
        v_med = _shift(vc, day, lag_med)
        F["v_r5"] = np.clip(np.nan_to_num((vc / v_med - 1) * 100), -10, 10)
        F["v_lvl"] = np.nan_to_num(vc / 15 - 1)
        vp1 = _shift(vc, day, 1)
        vp2 = _shift(vc, day, 2 if tf_bar_m >= 15 else (6 if tf_bar_m >= 5 else 30))
        vix_jump_30m = np.maximum(
            np.nan_to_num((vc / vp1 - 1.0) * 100.0, nan=0.0),
            np.nan_to_num((vc / vp2 - 1.0) * 100.0, nan=0.0),
        )
    else:
        F["v_r5"] = F["v_lvl"] = np.zeros(n)

    # --- Institutional session-regime & microstructure confluence
    if tf_bar_m >= 5:
        for fk_r in ("r1", "r2", "r3", "r5", "r10", "r15", "r30", "r60"):
            F[fk_r] = np.clip(F[fk_r], -6.0, 6.0)
        F["rng_x"] = np.clip(F["rng_x"], 0.0, 5.0)
        for fk_d in ("d_e20", "d_e50", "e_gap", "d_avg", "d_dhi", "d_dlo", "d_open", "or_hi", "or_lo", "d_pdh", "d_pdl", "d_pdc"):
            F[fk_d] = np.clip(F[fk_d], -5.0, 5.0)
        F["gap"] = np.clip(F["gap"], -2.5, 2.5)

    d_avg, d_open, r5, r15, r30 = F["d_avg"], F["d_open"], F["r5"], F["r15"], F["r30"]
    morn = ((tmin >= 5) & (tmin < 75)).astype(float)
    mid = ((tmin >= 75) & (tmin < 210)).astype(float)
    aft = (tmin >= 210).astype(float)
    atr10 = np.clip(atr_pts / 10.0, 0.2, 4.0) if tf_bar_m >= 5 else (atr_pts / 10.0)

    F["morn_d_avg"] = morn * np.clip(d_avg, -8, 8)
    F["morn_orb"] = morn * np.clip(F["or_hi"] + F["or_lo"], -6, 6)
    F["mid_d_avg"] = mid * np.clip(d_avg, -8, 8)
    F["aft_d_avg"] = aft * np.clip(d_avg, -8, 8)
    F["aft_d_open"] = aft * np.clip(d_open, -10, 10)
    F["aft_r30"] = aft * np.clip(r30, -8, 8)
    F["pts_d_avg"] = np.clip(d_avg * atr_pts / 20.0, -10, 10)
    F["pts_aft_trend"] = aft * np.clip(d_avg * atr_pts / 20.0, -10, 10)
    F["pts_morn_ext"] = morn * np.clip(d_open * atr_pts / 20.0, -10, 10)
    if tf_bar_m >= 5:
        r1_v, r2_v, body_v = F["r1"], F["r2"], F["body"]
        loww_v, upw_v = F["loww"], F["upw"]
        or_hi_v, or_lo_v, e_gap_v, d_e20_v = F["or_hi"], F["or_lo"], F["e_gap"], F["d_e20"]
        min_d6 = np.minimum.reduce([np.nan_to_num(_shift(d_avg, day, k), nan=9.0) for k in range(1, 7)])
        max_d6 = np.maximum.reduce([np.nan_to_num(_shift(d_avg, day, k), nan=-9.0) for k in range(1, 7)])
        min_de20_4 = np.minimum.reduce([np.nan_to_num(_shift(d_e20_v, day, k), nan=9.0) for k in range(1, 5)])
        max_de20_4 = np.maximum.reduce([np.nan_to_num(_shift(d_e20_v, day, k), nan=-9.0) for k in range(1, 5)])
        max_orhi6 = np.maximum.reduce([np.nan_to_num(_shift(or_hi_v, day, k), nan=0.0) for k in range(1, 7)])
        min_orlo6 = np.minimum.reduce([np.nan_to_num(_shift(or_lo_v, day, k), nan=0.0) for k in range(1, 7)])
        dip_reclaim = (
            ((min_d6 <= -0.45) | ((min_orlo6 <= -0.10) & (or_lo_v == 0.0)) | ((e_gap_v > 0.0) & (min_d6 <= 0.25)))
            & (d_avg >= -0.35) & (d_avg <= 1.35)
            & ((r1_v >= 0.18) | ((r1_v >= 0.0) & (loww_v >= 0.30)))
            & ((body_v >= 0.22) | (loww_v >= 0.35))
        )
        stretch_brk = (
            ((max_d6 >= 0.45) | ((max_orhi6 >= 0.10) & (or_hi_v == 0.0)) | ((e_gap_v < 0.0) & (max_d6 >= -0.25)))
            & (d_avg <= 0.35) & (d_avg >= -1.35)
            & ((r1_v <= -0.18) | ((r1_v <= 0.0) & (upw_v >= 0.30)))
            & ((body_v <= -0.22) | (upw_v >= 0.35))
        )
        ema_pb_up = (
            (e_gap_v > 0.35) & (min_de20_4 <= 0.20) & (d_e20_v >= -0.05) & (d_e20_v <= 0.75)
            & (d_avg > 1.35) & (d_avg <= 2.85)
            & ((r1_v >= 0.15) | ((r1_v >= 0.0) & (loww_v >= 0.30)))
            & ((body_v >= 0.20) | (loww_v >= 0.35))
        )
        ema_pb_dn = (
            (e_gap_v < -0.35) & (max_de20_4 >= -0.20) & (d_e20_v <= 0.05) & (d_e20_v >= -0.75)
            & (d_avg < -1.35) & (d_avg >= -2.85)
            & ((r1_v <= -0.15) | ((r1_v <= 0.0) & (upw_v >= 0.30)))
            & ((body_v <= -0.20) | (upw_v >= 0.35))
        )
        base_pb_up = ((d_avg > 1.5) & (e_gap_v > 0)).astype(float) * np.clip(-r5, 0, 4)
        base_pb_dn = ((d_avg < -1.5) & (e_gap_v < 0)).astype(float) * np.clip(r5, 0, 4)
        F["pb_in_up"] = np.maximum.reduce([
            base_pb_up,
            dip_reclaim.astype(float) * np.clip((0.85 + 0.55 * np.maximum(0.0, -min_d6) + 0.75 * np.maximum(0.0, r1_v) + 0.45 * body_v) * atr10, 0.25, 6.0),
            ema_pb_up.astype(float) * np.clip((0.75 + 0.50 * np.maximum(0.0, -min_de20_4) + 0.70 * np.maximum(0.0, r1_v) + 0.40 * body_v) * atr10, 0.25, 6.0),
        ])
        F["pb_in_dn"] = np.maximum.reduce([
            base_pb_dn,
            stretch_brk.astype(float) * np.clip((0.85 + 0.55 * np.maximum(0.0, max_d6) + 0.75 * np.maximum(0.0, -r1_v) + 0.45 * (-body_v)) * atr10, 0.25, 6.0),
            ema_pb_dn.astype(float) * np.clip((0.75 + 0.50 * np.maximum(0.0, max_de20_4) + 0.70 * np.maximum(0.0, -r1_v) + 0.40 * (-body_v)) * atr10, 0.25, 6.0),
        ])
        up_lost = (regime == "UP") & ((c < avg) | stretch_brk | ((r1_v < -0.25) & (r2_v <= -0.75)))
        dn_lost = (regime == "DOWN") & ((c > avg) | dip_reclaim | ((r1_v > 0.25) & (r2_v >= 0.75)))
        if up_lost.any() or dn_lost.any():
            regime = regime.copy()
            regime[up_lost] = "RANGE"
            regime[dn_lost] = "RANGE"
            F["reg_up"], F["reg_down"] = (regime == "UP").astype(float), (regime == "DOWN").astype(float)
            trend_sign = np.where(regime == "UP", 1.0, np.where(regime == "DOWN", -1.0, 0.0))
            F["x_r5_trend"] = F["r5"] * trend_sign
            F["x_avg_range"] = F["d_avg"] * (regime == "RANGE")
    else:
        F["pb_in_up"] = ((d_avg > 1.5) & (F["e_gap"] > 0)).astype(float) * np.clip(-r5, -2, 4)
        F["pb_in_dn"] = ((d_avg < -1.5) & (F["e_gap"] < 0)).astype(float) * np.clip(r5, -2, 4)
    F["cascade_dn"] = ((d_avg < -2.5) & (r5 < -1.5)).astype(float) * atr10
    F["cascade_up"] = ((d_avg > 2.5) & (r5 > 1.5)).astype(float) * atr10
    F["wick_net_pts"] = (F["loww"] - F["upw"]) * atr10
    F["vix_x_trend"] = -F["v_r5"] * np.tanh(d_avg / 2.0)
    F["put_vix_spike"] = np.clip(F["v_r5"], 0, 8) * np.clip(-r15, 0, 6) * atr10
    F["put_pdl_brk"] = (F["d_pdl"] < 0).astype(float) * np.clip(-d_avg, 0, 6) * atr10
    F["call_pdh_brk"] = (F["d_pdh"] > 0).astype(float) * np.clip(d_avg, 0, 6) * atr10
    F["morn_gap_fade"] = morn * np.clip(F["gap"], 0.3, 3.0) * np.clip(-r5, 0, 4) * atr10
    if tf_bar_m >= 5:
        for fk_c in ("put_vix_spike", "put_pdl_brk", "call_pdh_brk", "morn_gap_fade", "cascade_dn", "cascade_up"):
            F[fk_c] = np.clip(F[fk_c], 0.0, 8.0)
        F["wick_net_pts"] = np.clip(F["wick_net_pts"], -5.0, 5.0)

    for rk in RELATED_FACTOR_FEATURES:
        if isinstance(related, pd.DataFrame) and rk in related.columns:
            F[rk] = related[rk].reindex(idx).fillna(0.0).to_numpy(float)
        elif isinstance(related, dict):
            arr_r = np.zeros(n, dtype=float)
            arr_r[-1] = float(related.get(rk, 0.0))
            F[rk] = arr_r
        else:
            F[rk] = np.zeros(n, dtype=float)
    if tf_bar_m >= 5 and "mf_rvol" in F:
        F["mf_rvol"] = np.clip(F["mf_rvol"], -3.0, 4.0)

    Fd = pd.DataFrame({k: F[k] for k in S1_FEATURES}, index=idx)
    Fd = Fd.replace([np.inf, -np.inf], 0.0).fillna(0.0)
    extra = pd.DataFrame({"atr": atr_pts, "regime": regime, "tmin": tmin, "day": day, "close": c,
                          "avg": avg, "e20": e20, "e50": e50, "orh": orh, "orl": orl,
                          "prior_dhi": prior_dhi, "prior_dlo": prior_dlo, "vix_jump_30m": vix_jump_30m}, index=idx)
    return Fd, extra


# ---------------------------------------------------------------- outcomes
def s1_outcomes(d: pd.DataFrame, atr_pts: np.ndarray, hold: int, tx: float, ts: float,
                side: int = 1, live_exits: bool = False, cost_pts: float = 0.0,
                delta: float = 0.5, auto_partial: bool | None = None,
                return_eff_dur: bool = False) -> tuple:
    """For a trade entered at each candle's close: Nifty points made and bars held."""
    if live_exits:
        use_ap = (_infer_bar_minutes(d) >= 5) if auto_partial is None else bool(auto_partial)
        return simulate_live_bracket_outcomes(
            d, atr_pts, hold, tx, ts, side=side, cost_pts=cost_pts, delta=delta,
            auto_partial=use_ap, return_eff_dur=return_eff_dur,
        )
    h, l, c = (d[k].to_numpy(float) for k in ("High", "Low", "Close"))  # noqa: E741
    day = _daycode(d.index)
    T, S = tx * atr_pts, ts * atr_pts
    out = np.full(len(c), np.nan)
    ext = np.full(len(c), float(hold))
    done = np.zeros(len(c), bool)
    for k in range(1, hold + 1):
        hk, lk = _shift(h, day, -k), _shift(l, day, -k)
        valid = ~np.isnan(hk)
        if side > 0:
            hit_s, hit_t = valid & (lk <= c - S), valid & (hk >= c + T)
        else:
            hit_s, hit_t = valid & (hk >= c + S), valid & (lk <= c - T)
        new = ~done & (hit_s | hit_t)
        out[new & hit_s] = -S[new & hit_s]
        win = new & ~hit_s & hit_t
        out[win] = T[win]
        ext[new] = k
        done |= new
    ch = _shift(c, day, -hold)
    rest = ~done & ~np.isnan(ch)
    out[rest] = side * (ch[rest] - c[rest])
    return out, ext


def s1_next1(d: pd.DataFrame) -> np.ndarray:
    """1 if the next 1-minute candle closes higher, 0 if lower, NaN if unchanged or the day ended."""
    c = d["Close"].to_numpy(float)
    nx = _shift(c, _daycode(d.index), -1)
    y = np.where(nx > c, 1.0, np.where(nx < c, 0.0, np.nan))
    y[np.isnan(nx)] = np.nan
    return y


# ---------------------------------------------------------------- calibration & testing
def s1_cost_pts() -> float:
    return float(M5_OPTION_COST_PTS())


def s1_simulate(
    ev_l,
    ev_s,
    net_l,
    net_s,
    ex_l,
    ex_s,
    mask,
    thr: float,
    thr_short: float | None = None,
    allow_long: np.ndarray | None = None,
    allow_short: np.ndarray | None = None,
    side_margin: float = 0.0,
) -> np.ndarray:
    """Trades one at a time (no overlapping positions): rows (entry_row, side, net_option_pts).
    Enforces per-side EV thresholds, wrong-way masks, and `side_margin` over the opposite side."""
    thr_l = float(thr)
    thr_s = float(thr if thr_short is None else thr_short)
    raw_l = np.asarray(ev_l, float)
    raw_s = np.asarray(ev_s, float)
    el = np.where(allow_long, raw_l, np.nan) if allow_long is not None else raw_l
    es = np.where(allow_short, raw_s, np.nan) if allow_short is not None else raw_s
    with np.errstate(invalid="ignore"):
        margin_l = np.isnan(raw_s) | ((raw_l - raw_s) >= side_margin)
        margin_s = np.isnan(raw_l) | ((raw_s - raw_l) >= side_margin)
        ok_l = mask & ~np.isnan(el) & (el >= thr_l) & margin_l
        ok_s = mask & ~np.isnan(es) & (es >= thr_s) & margin_s
    cand = np.where(ok_l | ok_s)[0]
    out, free = [], -1
    for i in cand:
        if i < free:
            continue
        if ok_l[i] and ok_s[i]:
            long_ = float(el[i]) >= float(es[i])
        else:
            long_ = bool(ok_l[i])
        net, k = (net_l[i], ex_l[i]) if long_ else (net_s[i], ex_s[i])
        if np.isnan(net):
            continue
        out.append((i, 1 if long_ else -1, net))
        free = i + max(1, int(k))
    return np.array(out, float).reshape(-1, 3)


def s1_stats(tr: np.ndarray, days: int, lot: int | None = None) -> dict:
    lot = lot or nifty_lot_size()
    if not len(tr):
        return {"trades": 0, "days": int(days)}
    net = tr[:, 2]
    gains = float(net[net > 0].sum()) if (net > 0).any() else 0.0
    losses = float(abs(net[net <= 0].sum())) if (net <= 0).any() else 0.0
    pf = round(gains / losses, 2) if losses > 0 else (99.0 if gains > 0 else 0.0)
    eq = np.cumsum(net)
    dd = round(float((eq - np.maximum.accumulate(np.r_[0.0, eq])[1:]).min()), 1)
    sd = float(net.std())
    sharpe = round(float(net.mean() / sd * np.sqrt(max(1.0, len(net) / max(days, 1) * 252))), 2) if sd > 1e-6 else 0.0
    return {"trades": int(len(net)), "days": int(days), "per_day": round(len(net) / max(days, 1), 1),
            "win_pct": round(float((net > 0).mean() * 100), 1), "avg_pts": round(float(net.mean()), 2),
            "total_pts": round(float(net.sum()), 1), "profit_factor": pf, "max_dd_pts": dd, "sharpe": sharpe,
            "rs_per_day": round(float(net.sum() * lot / max(days, 1)), 0),
            "calls": int((tr[:, 1] > 0).sum()), "puts": int((tr[:, 1] < 0).sum())}


def _ridge_multi_fit(X: np.ndarray, Y: np.ndarray, l2: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simultaneous multi-target Ridge regression solved via Cholesky/LU normal equations."""
    mu = X.mean(0)
    sd = X.std(0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    ym = Y.mean(0)
    A = Z.T @ Z
    A.flat[::A.shape[0] + 1] += l2
    W = np.linalg.solve(A, Z.T @ (Y - ym))
    return mu, sd, ym, W


def s1_train(d: pd.DataFrame, bank=None, vix=None, cost: float | None = None, rules: dict | None = None,
             progress=None, extra: pd.DataFrame | None = None,
             related: pd.DataFrame | None = None) -> dict:
    """Purged walk-forward training using live-matching exits, per-regime Ridge + FastHistGBDT non-linear
    boosters, wrong-way trend guards, and independent CALL vs PUT setup & threshold selection."""
    R = dict(S1_RULES, **(rules or {}))
    cost = s1_cost_pts() if cost is None else float(cost)
    delta = R["delta"]
    t0 = time.time()
    F, ex = s1_features(d, bank, vix, related=related)
    # Item #16: Drop sparse OC/flow features from training matrix unless >= 60 recorded days exist on disk
    _, gated_sparse = active_related_features(
        min_recorded_days=int(R.get("min_sparse_days", 60)),
        related_df=related if isinstance(related, pd.DataFrame) else None,
    )
    if gated_sparse:
        F = F.drop(columns=[c for c in gated_sparse if c in F.columns])
    if extra is not None:
        F = pd.concat([F, extra.reindex(F.index).fillna(0.0)], axis=1)
    X = F.to_numpy(float)
    n = len(X)
    dates = np.asarray(d.index.date)
    tmin = ex["tmin"].to_numpy()
    tf_min = int(R.get("tf_min") or _infer_bar_minutes(d))
    f_min = max(int(R["first_min"]), tf_min) if tf_min > 1 and "first_min" not in (rules or {}) else int(R["first_min"])
    l_min = 345 if tf_min >= 15 and "last_min" not in (rules or {}) else int(R["last_min"])
    entry_ok = (tmin >= f_min) & (tmin <= l_min)
    atr_pts = ex["atr"].to_numpy()
    is_exp_arr = F["is_exp"].to_numpy(float) if "is_exp" in F.columns else np.zeros(n)
    iv_chg_arr = F["oc_iv_chg"].to_numpy(float) if "oc_iv_chg" in F.columns else np.zeros(n)
    reg_at = ex["regime"].to_numpy()
    allow_call, allow_put = wrong_way_masks(
        reg_at, ex["close"].to_numpy(), ex["avg"].to_numpy(), ex["e20"].to_numpy(), ex["e50"].to_numpy()
    )
    n_days = len(set(dates))
    min_fold_days = (240 if (tf_min >= 5 and n_days >= 600 and "min_days" not in (rules or {})) else R["min_days"])
    di, folds = m5_folds(dates, min(min_fold_days, max(20, n_days // 3)), R["folds"])
    if not folds:
        return {"ok": False, "reason": f"only {n_days} days of {tf_min}m history - need {R['min_days'] + 20}+",
                "days": n_days, "tf": f"{tf_min}m", "tf_min": tf_min}

    # Point 9 & 10: Apply identical room-to-target/trail, event-window, and session/expiry-roll gates in backtest simulator
    gate_masks = None
    if bool(R.get("backtest_gates", True)):
        from .scalp_pipeline import historical_backtest_gate_masks

        gate_masks = historical_backtest_gate_masks(
            d, ex, is_exp_arr, tf_min=tf_min, cost_pts=cost, delta=delta,
        )

    y1 = s1_next1(d)
    use_live_exits = bool(R.get("live_exits", True))
    enforce_struct = bool(R.get("enforce_entry_structure", tf_min >= 5))
    use_rescore_sim = bool(R.get("rescore_exits", tf_min >= 5 and use_live_exits))
    auto_partial = bool(R.get("auto_partial", tf_min >= 5))
    ev_grid_use = tuple(
        R.get("ev_grid")
        or ((0.0, 0.25, 0.5, 0.75, 1.0) if (tf_min == 5 and n_days >= 500) else (S1_EV_GRID if tf_min >= 5 else (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)))
    )
    eq_masks = entry_quality_masks(d, F, ex, vix=vix) if enforce_struct else None
    allow_call_entry = (allow_call & eq_masks["call_ok"]) if eq_masks is not None else allow_call
    allow_put_entry = (allow_put & eq_masks["put_ok"]) if eq_masks is not None else allow_put
    put_iv_cush = eq_masks["put_iv_cushion"] if eq_masks is not None else None
    call_cush = eq_masks.get("call_up_cushion") if eq_masks is not None else None

    active_setups = tuple(R.get("setups") or s1_setups_for_tf(tf_min))
    outs = {}
    eff_durs = {}
    for si, (hold, tx, ts) in enumerate(active_setups):
        for side in (1, -1):
            if use_live_exits:
                o_, e_, e_eff = s1_outcomes(
                    d, atr_pts, hold, tx, ts, side=side,
                    live_exits=True, cost_pts=cost, delta=delta,
                    auto_partial=auto_partial, return_eff_dur=True,
                )
            else:
                o_, e_ = s1_outcomes(d, atr_pts, hold, tx, ts, side=side, live_exits=False, cost_pts=cost, delta=delta)
                e_eff = e_
            realized_m = float(hold) if tf_min <= 1 else np.minimum(180.0, e_eff * float(tf_min))
            net_opt = s1_option_ev(o_, atr_pts, realized_m, cost, delta=delta, is_expiry=is_exp_arr, iv_chg=iv_chg_arr)
            outs[(si, side)] = (o_, e_, net_opt, np.clip(o_, -120.0, 120.0))
            eff_durs[(si, side)] = e_eff

    k_list = list(outs)
    m_k = len(k_list)
    si_mid = len(active_setups) // 2
    idx_mid_l = k_list.index((si_mid, 1))
    idx_mid_s = k_list.index((si_mid, -1))
    tx_mid = active_setups[si_mid][1]
    oos_pts = {k: np.full(n, np.nan) for k in k_list}
    oos_win = {k: np.full(n, np.nan) for k in k_list}
    oos_dir = np.full(n, np.nan)
    fold_of = np.full(n, -1)
    base_l2_cfg = float(R["l2"]) if (rules and "l2" in rules) else (4500.0 if tf_min == 5 else (900.0 if tf_min >= 15 else float(R["l2"])))
    l2 = base_l2_cfg if n_days >= 200 else min(base_l2_cfg, 500.0)
    l2_reg = max(250.0, l2 * (0.75 if tf_min == 5 else 0.5))
    fit_call_pool = allow_call
    fit_put_pool = allow_put
    max_hold = max(h for h, _, _ in active_setups) + max(3, max(h for h, _, _ in active_setups) // 2)
    purge_bars = max(int(R.get("purge_bars", max_hold)), max_hold)
    embargo_days = int(R.get("embargo_days", 1 if n_days >= 80 else 0))
    last_fold_snap: dict | None = None

    M_flip = build_directional_mirror_matrix(list(F.columns))
    c_cols = [i for i, k in enumerate(k_list) if k[1] > 0] + [m_k + i for i, k in enumerate(k_list) if k[1] > 0]
    p_cols = [i for i, k in enumerate(k_list) if k[1] < 0] + [m_k + i for i, k in enumerate(k_list) if k[1] < 0]
    min_tr_rows = 400 if tf_min == 1 else max(80, int(400 // max(1, tf_min // 3)))
    min_ok_rows = 250 if tf_min == 1 else max(60, int(250 // max(1, tf_min // 3)))
    for fi, (k0, k1) in enumerate(folds):
        te = (di >= k0) & (di < k1)
        if not te.any():
            continue
        te_first = int(np.where(te)[0][0])
        tr_rows = np.where((di < max(0, k0 - embargo_days)) & entry_ok)[0]
        tr_rows = tr_rows[tr_rows + purge_bars < te_first]
        if len(tr_rows) < min_tr_rows:
            continue
        Ypts = np.column_stack([outs[k][3][tr_rows] for k in k_list])
        Ywin = np.column_stack([(outs[k][2][tr_rows] > 0).astype(float) for k in k_list])
        ydir = np.nan_to_num(y1[tr_rows], nan=0.5)
        ok_tr = np.isfinite(Ypts).all(axis=1)
        if ok_tr.sum() < min_ok_rows:
            continue
        fold_of[te] = fi
        tr_v = tr_rows[ok_tr]
        Yall = np.column_stack([Ypts[ok_tr], Ywin[ok_tr], ydir[ok_tr]])
        c_sub = fit_call_pool[tr_v]
        p_sub = fit_put_pool[tr_v]
        reg_tr = reg_at[tr_v]
        reg_te = reg_at[te]
        (mu, sd, ym, W), (mu_c, sd_c, ym_c, W_c), (mu_p, sd_p, ym_p, W_p), fold_reg_fits = fit_symmetric_and_side_fold(
            X[tr_v], Yall, c_sub, p_sub, reg_tr, c_cols, p_cols, M_flip, l2, l2_reg
        )
        Pte = ym + ((X[te] - mu) / sd) @ W
        Ptr = ym + ((X[tr_v] - mu) / sd) @ W
        Pte[:, c_cols] = ym_c + ((X[te] - mu_c) / sd_c) @ W_c
        Ptr[:, c_cols] = ym_c + ((X[tr_v] - mu_c) / sd_c) @ W_c
        Pte[:, p_cols] = ym_p + ((X[te] - mu_p) / sd_p) @ W_p
        Ptr[:, p_cols] = ym_p + ((X[tr_v] - mu_p) / sd_p) @ W_p

        for rg, (mu_r, sd_r, ym_r, W_r) in fold_reg_fits.items():
            m_rg_tr = reg_tr == rg
            m_rg_te = reg_te == rg
            if m_rg_te.any():
                Pte[m_rg_te] = 0.25 * Pte[m_rg_te] + 0.75 * (ym_r + ((X[te][m_rg_te] - mu_r) / sd_r) @ W_r)
            if m_rg_tr.any():
                Ptr[m_rg_tr] = 0.25 * Ptr[m_rg_tr] + 0.75 * (ym_r + ((X[tr_v[m_rg_tr]] - mu_r) / sd_r) @ W_r)

        # Non-linear Histogram GBDT residual booster conditioned on each side's eligible market structure
        tr_gb_l = tr_v[c_sub] if c_sub.sum() >= 200 else tr_v
        res_gb_l = (Yall[c_sub, idx_mid_l] - Ptr[c_sub, idx_mid_l]) if c_sub.sum() >= 200 else (Yall[:, idx_mid_l] - Ptr[:, idx_mid_l])
        tr_gb_s = tr_v[p_sub] if p_sub.sum() >= 200 else tr_v
        res_gb_s = (Yall[p_sub, idx_mid_s] - Ptr[p_sub, idx_mid_s]) if p_sub.sum() >= 200 else (Yall[:, idx_mid_s] - Ptr[:, idx_mid_s])
        if tf_min == 5 and n_days >= 500:
            gb_l = FastHistGBDT(n_trees=8, lr=0.04, min_leaf=max(150, len(tr_gb_l) // 180), l2_leaf=120.0).fit(X[tr_gb_l], res_gb_l).to_dict()
            gb_s = FastHistGBDT(n_trees=8, lr=0.04, min_leaf=max(150, len(tr_gb_s) // 180), l2_leaf=120.0).fit(X[tr_gb_s], res_gb_s).to_dict()
        else:
            gb_leaf_l = max(60, len(tr_gb_l) // 250)
            gb_leaf_s = max(60, len(tr_gb_s) // 250)
            gb_l2_l = 35.0 * max(1.0, (25000.0 / max(len(tr_gb_l), 1)) ** 0.5)
            gb_l2_s = 35.0 * max(1.0, (25000.0 / max(len(tr_gb_s), 1)) ** 0.5)
            gb_l = FastHistGBDT(n_trees=12, lr=0.10, min_leaf=gb_leaf_l, l2_leaf=gb_l2_l).fit(X[tr_gb_l], res_gb_l).to_dict()
            gb_s = FastHistGBDT(n_trees=12, lr=0.10, min_leaf=gb_leaf_s, l2_leaf=gb_l2_s).fit(X[tr_gb_s], res_gb_s).to_dict()
        gb_d = FastHistGBDT(n_trees=10, lr=0.08, min_leaf=max(90, len(tr_v) // 300), l2_leaf=50.0).fit(X[tr_v], Yall[:, -1] - Ptr[:, -1]).to_dict()
        boost_l, boost_s, boost_d = (
            FastHistGBDT.predict_from_dict(gb_l, X[te]),
            FastHistGBDT.predict_from_dict(gb_s, X[te]),
            FastHistGBDT.predict_from_dict(gb_d, X[te]),
        )
        for idx_k, k in enumerate(k_list):
            oos_pts[k][te] = Pte[:, idx_k] + (boost_l if k[1] > 0 else boost_s) * (active_setups[k[0]][1] / tx_mid)
            oos_win[k][te] = np.clip(Pte[:, m_k + idx_k], 0.01, 0.99)
        oos_dir[te] = np.clip(Pte[:, -1] + boost_d, 0.01, 0.99)
        if R.get("capture_fold_parity"):
            last_fold_snap = {
                "fold_idx": fi, "test_rows": np.where(te)[0], "base": (mu, sd, ym, W),
                "call": (mu_c, sd_c, ym_c, W_c), "put": (mu_p, sd_p, ym_p, W_p),
                "regimes": fold_reg_fits, "gbdt": {"long": gb_l, "short": gb_s, "dir": gb_d},
            }
        if progress:
            progress(f"testing on unseen days: block {fi + 1} of {len(folds)}")

    tested = fold_of >= 0
    tdays = np.array(sorted(set(dates[tested])))
    if len(tdays) < 30:
        return {"ok": False, "reason": f"only {len(tdays)} test days", "days": n_days, "tf": f"{tf_min}m", "tf_min": tf_min}
    hd = min(R["holdout_days"], len(tdays) // 3)
    hold_start = tdays[-hd]
    in_hold, in_sel = tested & (dates >= hold_start), tested & (dates < hold_start)
    sel_days, hold_days = len(set(dates[in_sel])), len(set(dates[in_hold]))

    cal_pts, cal_win, ev, eff_hold_map = {}, {}, {}, {}
    for k in k_list:
        si_k, sgn_k = k
        hold_m, tx_m, ts_m = active_setups[si_k]
        sess_k = gate_masks["session_ok"](hold_m) if gate_masks is not None else (tmin <= 370 - hold_m)
        rm_ck, rm_pk = gate_masks["room_masks"](tx_m, ts_m) if gate_masks is not None else (np.ones(n, bool), np.ones(n, bool))
        c_qual, p_qual = allow_call_entry & rm_ck, allow_put_entry & rm_pk
        side_qual = c_qual if sgn_k > 0 else p_qual
        side_mask = allow_call if sgn_k > 0 else allow_put
        ok_side = in_sel & entry_ok & side_qual & sess_k & np.isfinite(oos_pts[k]) & np.isfinite(outs[k][0])
        if ok_side.sum() < 200:
            ok_side = in_sel & entry_ok & side_mask & sess_k & np.isfinite(oos_pts[k]) & np.isfinite(outs[k][0])
        if ok_side.sum() < 120:
            ok_side = in_sel & entry_ok & sess_k & np.isfinite(oos_pts[k]) & np.isfinite(outs[k][0])
        hold_eff_m = (
            float(hold_m) if tf_min <= 1
            else float(np.clip(round(float(np.nanmedian(eff_durs[k][ok_side])) * tf_min, 1), 10.0, 90.0))
            if ok_side.sum() >= 20 else min(90.0, round(0.50 * hold_m * tf_min, 1))
        )
        eff_hold_map[k] = hold_eff_m
        ok_c_sym = in_sel & entry_ok & c_qual & sess_k & np.isfinite(oos_pts[(si_k, 1)]) & np.isfinite(outs[(si_k, 1)][0])
        ok_p_sym = in_sel & entry_ok & p_qual & sess_k & np.isfinite(oos_pts[(si_k, -1)]) & np.isfinite(outs[(si_k, -1)][0])
        if enforce_struct and ok_c_sym.sum() >= 200 and ok_p_sym.sum() >= 200:
            pred_cal = np.r_[oos_pts[(si_k, 1)][ok_c_sym], oos_pts[(si_k, -1)][ok_p_sym]]
            act_cal = np.r_[outs[(si_k, 1)][0][ok_c_sym], outs[(si_k, -1)][0][ok_p_sym]]
            kx, ky = s1_mono_cal(pred_cal, act_cal, min_bin=35 if tf_min == 5 else 25)
            # Anchor deeply negative opposing-side scores (`oos_pts <= -1.5`) so wrong-way sides never clamp at positive ky[0]
            ok_neg_c = in_sel & entry_ok & sess_k & np.isfinite(oos_pts[(si_k, 1)]) & np.isfinite(outs[(si_k, 1)][0]) & (oos_pts[(si_k, 1)] <= min(-1.5, kx[0] - 0.5))
            ok_neg_p = in_sel & entry_ok & sess_k & np.isfinite(oos_pts[(si_k, -1)]) & np.isfinite(outs[(si_k, -1)][0]) & (oos_pts[(si_k, -1)] <= min(-1.5, kx[0] - 0.5))
            if int(ok_neg_c.sum()) + int(ok_neg_p.sum()) >= 50:
                p_neg = np.r_[oos_pts[(si_k, 1)][ok_neg_c], oos_pts[(si_k, -1)][ok_neg_p]]
                a_neg = np.r_[outs[(si_k, 1)][0][ok_neg_c], outs[(si_k, -1)][0][ok_neg_p]]
                x_neg = float(np.mean(p_neg))
                y_neg = min(float(np.mean(a_neg)), float(ky[0]) - 0.5)
                if x_neg < float(kx[0]) - 0.25:
                    kx = [x_neg] + list(kx)
                    ky = [y_neg] + list(ky)
        else:
            kx, ky = s1_mono_cal(oos_pts[k][ok_side], outs[k][0][ok_side], min_bin=25)
        cal_pts[k] = (kx, ky)
        exp_n_k = np.interp(np.nan_to_num(oos_pts[k], nan=-1e6), kx, ky)
        e = s1_option_ev(exp_n_k, atr_pts, hold_eff_m, cost, delta=delta, is_expiry=is_exp_arr, iv_chg=iv_chg_arr)
        e[np.isnan(oos_pts[k])] = np.nan
        ev[k] = e
        w_act = (outs[k][2][ok_side] > 0).astype(float)
        cal_win[k] = m5_calibrator(oos_win[k][ok_side], w_act) if ok_side.sum() > 160 and w_act.min() != w_act.max() else (0.0, 1.0)

    sel_folds = sorted(set(fold_of[in_sel & (fold_of >= 0)]))
    n_trials = 2 * len(active_setups) * len(ev_grid_use)
    fold_scores = np.zeros((len(sel_folds), n_trials), float) if len(sel_folds) >= 3 else None
    grid = []
    trial_j = 0
    nan_arr = np.full(n, np.nan)

    def _pick_side(side_sgn: int) -> tuple[int, float, dict, bool]:
        nonlocal trial_j
        best_s = None
        base_allow = allow_call_entry if side_sgn > 0 else allow_put_entry
        side_lbl = "CALL" if side_sgn > 0 else "PUT"
        if sel_days >= 200:
            def_min_tr = 30 if (tf_min >= 5 and enforce_struct and sel_days >= 500) else ((25 if side_sgn > 0 else 15) if enforce_struct else max(35, int(round(sel_days * (0.065 if side_sgn > 0 else 0.04)))))
            min_side_tr = int(R.get("min_side_trades_call" if side_sgn > 0 else "min_side_trades_put", def_min_tr))
        else:
            min_side_tr = max(8 if enforce_struct else 12, int(round(sel_days * (0.14 if side_sgn > 0 else 0.05))))
        min_non_vol = 8 if (tf_min >= 5 and enforce_struct and sel_days >= 500 and "min_non_vol_trades" not in R) else int(R.get("min_non_vol_trades", 0))
        for si_i, (hold_m, tx_i, ts_i) in enumerate(active_setups):
            key_i = (si_i, side_sgn)
            opp_i = (si_i, -side_sgn)
            sess_i = gate_masks["session_ok"](hold_m) if gate_masks is not None else (tmin <= 370 - hold_m)
            if gate_masks is not None:
                rm_c, rm_p = gate_masks["room_masks"](tx_i, ts_i)
                s_allow = base_allow & (rm_c if side_sgn > 0 else rm_p)
            else:
                s_allow = base_allow
            mask_s = in_sel & entry_ok & sess_i
            for thr_i in ev_grid_use:
                if use_rescore_sim:
                    tr_s = simulate_portfolio_with_rescore(
                        ev[key_i] if side_sgn > 0 else nan_arr,
                        nan_arr if side_sgn > 0 else ev[key_i],
                        d, ex, is_exp_arr, iv_chg_arr,
                        (hold_m, tx_i, ts_i), (hold_m, tx_i, ts_i),
                        mask_s, thr_i if side_sgn > 0 else 1e9, 1e9 if side_sgn > 0 else thr_i,
                        allow_long=s_allow if side_sgn > 0 else None,
                        allow_short=None if side_sgn > 0 else s_allow,
                        put_iv_cushion=put_iv_cush, call_cushion=call_cush,
                        cost_pts=cost, delta=delta, tf_min=tf_min, auto_partial=auto_partial,
                    )
                    if side_sgn > 0 and len(tr_s):
                        # Feed actual opposite-side EV during rescore check
                        tr_s = simulate_portfolio_with_rescore(
                            ev[key_i], ev[opp_i], d, ex, is_exp_arr, iv_chg_arr,
                            (hold_m, tx_i, ts_i), (hold_m, tx_i, ts_i),
                            mask_s, thr_i, 1e9, allow_long=s_allow, allow_short=np.zeros(n, bool),
                            put_iv_cushion=put_iv_cush, call_cushion=call_cush,
                            cost_pts=cost, delta=delta, tf_min=tf_min, auto_partial=auto_partial,
                        )
                    elif side_sgn < 0 and len(tr_s):
                        tr_s = simulate_portfolio_with_rescore(
                            ev[opp_i], ev[key_i], d, ex, is_exp_arr, iv_chg_arr,
                            (hold_m, tx_i, ts_i), (hold_m, tx_i, ts_i),
                            mask_s, 1e9, thr_i, allow_long=np.zeros(n, bool), allow_short=s_allow,
                            put_iv_cushion=put_iv_cush, call_cushion=call_cush,
                            cost_pts=cost, delta=delta, tf_min=tf_min, auto_partial=auto_partial,
                        )
                elif side_sgn > 0:
                    tr_s = s1_simulate(ev[key_i], nan_arr, outs[key_i][2], nan_arr, outs[key_i][1], outs[key_i][1], mask_s, thr_i, allow_long=s_allow)
                else:
                    tr_s = s1_simulate(nan_arr, ev[key_i], nan_arr, outs[key_i][2], outs[key_i][1], outs[key_i][1], mask_s, 1e9, thr_short=thr_i, allow_short=s_allow)
                st_s = s1_stats(tr_s, sel_days)
                grid.append({"side": side_lbl, "setup": si_i, "hold": hold_m, "tx": tx_i, "ts": ts_i, "thr": thr_i, **st_s})
                if fold_scores is not None and len(tr_s):
                    f_tr = fold_of[tr_s[:, 0].astype(int)]
                    for f_idx, f_id in enumerate(sel_folds):
                        fold_scores[f_idx, trial_j] = float(tr_s[f_tr == f_id, 2].sum())
                trial_j += 1
                non_vol_ok = True
                if min_non_vol > 0 and len(tr_s):
                    non_vol_ok = int(sum(reg_at[int(r_i)] != "VOLATILE" for r_i in tr_s[:, 0])) >= min_non_vol
                if st_s["trades"] >= min_side_tr and non_vol_ok and st_s.get("avg_pts", -1) > 0:
                    if best_s is None or float(st_s.get("sharpe", 0.0)) > float(best_s[2].get("sharpe", 0.0)):
                        best_s = (si_i, thr_i, st_s, True)
        if best_s is None:
            return (0, 1e9, s1_stats(np.zeros((0, 3)), sel_days), False)
        return best_s

    side_margin = float(R.get("side_margin", 0.25))
    (si_c, thr_c, _, tradable_c), (si_p, thr_p, _, tradable_p) = _pick_side(1), _pick_side(-1)
    tradable_sides = {"CALL": bool(tradable_c), "PUT": bool(tradable_p)}
    no_tradable_setup = not (tradable_c or tradable_p)
    hold_c, tx_c, ts_c = active_setups[si_c]
    hold_p, tx_p, ts_p = active_setups[si_p]
    hold_max_sel = max(hold_c, hold_p)
    L, S = (si_c, 1), (si_p, -1)

    if gate_masks is not None:
        rm_c_sel, _ = gate_masks["room_masks"](tx_c, ts_c)
        _, rm_p_sel = gate_masks["room_masks"](tx_p, ts_p)
        allow_call_sim = allow_call_entry & rm_c_sel & gate_masks["session_ok"](hold_c)
        allow_put_sim = allow_put_entry & rm_p_sel & gate_masks["session_ok"](hold_p)
        sess_comb = gate_masks["session_ok"](min(hold_c, hold_p))
    else:
        allow_call_sim = allow_call_entry
        allow_put_sim = allow_put_entry
        sess_comb = tmin <= 370 - hold_max_sel
    allow_call_qualified = allow_call_sim & bool(tradable_c)
    allow_put_qualified = allow_put_sim & bool(tradable_p)

    mask_sel_comb = in_sel & entry_ok & sess_comb
    mask_hold = in_hold & entry_ok & sess_comb
    mask_all = tested & entry_ok & sess_comb

    def _run_port(m_arr: np.ndarray, tc_v: float, tp_v: float, ac_v: np.ndarray, ap_v: np.ndarray, sm_v: float, details: bool = False):
        if use_rescore_sim:
            return simulate_portfolio_with_rescore(
                ev[L], ev[S], d, ex, is_exp_arr, iv_chg_arr,
                (hold_c, tx_c, ts_c), (hold_p, tx_p, ts_p),
                m_arr, tc_v, tp_v, allow_long=ac_v, allow_short=ap_v,
                side_margin=sm_v, put_iv_cushion=put_iv_cush, call_cushion=call_cush,
                cost_pts=cost, delta=delta, tf_min=tf_min, auto_partial=auto_partial, return_details=details,
            )
        tr_out = s1_simulate(
            ev[L], ev[S], outs[L][2], outs[S][2], outs[L][1], outs[S][1],
            m_arr, tc_v, thr_short=tp_v, allow_long=ac_v, allow_short=ap_v, side_margin=sm_v,
        )
        return (tr_out, []) if details else tr_out

    sel_tr = _run_port(mask_sel_comb, thr_c, thr_p, allow_call_qualified, allow_put_qualified, side_margin)
    sel_st = s1_stats(sel_tr, sel_days)
    hold_tr = _run_port(mask_hold, thr_c, thr_p, allow_call_qualified, allow_put_qualified, side_margin)
    hold_st = s1_stats(hold_tr, hold_days)
    forced = s1_stats(s1_simulate(
        ev[L], ev[S], outs[L][2], outs[S][2], outs[L][1], outs[S][1],
        mask_hold, -1e9, thr_short=-1e9, allow_long=allow_call & (rm_c_sel if gate_masks else True), allow_short=allow_put & (rm_p_sel if gate_masks else True),
    ), hold_days)
    all_tr, all_details = _run_port(mask_all, thr_c, thr_p, allow_call_qualified, allow_put_qualified, side_margin, details=True)
    if tradable_c:
        hold, tx, ts = hold_c, tx_c, ts_c
    elif tradable_p:
        hold, tx, ts = hold_p, tx_p, ts_p
    else:
        hold, tx, ts = hold_c, tx_c, ts_c
    qual_thrs = [t_v for t_v, ok_v in ((thr_c, tradable_c), (thr_p, tradable_p)) if ok_v]
    thr = round(min(qual_thrs), 2) if qual_thrs else round(float(ev_grid_use[0]), 2)

    hold_curve = []
    if len(hold_tr):
        cum = 0.0
        for row_i, side_i, net_i in hold_tr:
            cum += float(net_i)
            hold_curve.append({"d": str(dates[int(row_i)]), "side": "CALL" if side_i > 0 else "PUT",
                               "pts": round(float(net_i), 2), "cum": round(cum, 1)})

    regime_basis = "signals"
    if not len(all_tr):
        all_tr = s1_simulate(
            ev[L], ev[S], outs[L][2], outs[S][2], outs[L][1], outs[S][1],
            mask_all, -1e9, thr_short=-1e9, allow_long=allow_call_sim, allow_short=allow_put_sim,
        )
        regime_basis = "anyway"
    by_regime = {r: s1_stats(all_tr[[reg_at[int(i)] == r for i in all_tr[:, 0]]] if len(all_tr) else all_tr, len(set(dates[tested]))) for r in S1_REGIMES}
    by_regime_sel = {r: s1_stats(sel_tr[[reg_at[int(i)] == r for i in sel_tr[:, 0]]] if len(sel_tr) else sel_tr, sel_days) for r in S1_REGIMES}
    put_diag = summarize_put_diagnostics(all_details, F, ex) if all_details else {"proven": False, "status": "unproven_until_forward_trading", "total_puts": 0, "down_puts": 0, "exit_reasons": {}}
    ev_curve = compute_ev_threshold_curve(_run_port, s1_stats, mask_sel_comb, sel_days, allow_call_qualified, allow_put_qualified, side_margin)

    # 1-minute direction: honest out-of-sample numbers (calibrator fitted strictly on selection, never holdout)
    ok1 = tested & ~np.isnan(oos_dir) & ~np.isnan(y1)
    ok1_sel = in_sel & ~np.isnan(oos_dir) & ~np.isnan(y1)
    dir_rep = {"n": int(ok1.sum())}
    if ok1.sum() > 100:
        p_, a_ = oos_dir[ok1], y1[ok1]
        base = float(np.nanmean(y1[~tested])) if (~tested).any() else 0.5
        brier, brier0 = float(np.mean((p_ - a_) ** 2)), float(np.mean((base - a_) ** 2))
        dir_rep.update(acc=round(float(((p_ >= 0.5) == (a_ == 1)).mean() * 100), 1),
                       acc_base=round(float(max(a_.mean(), 1 - a_.mean()) * 100), 1),
                       skill_pct=round((1 - brier / brier0) * 100, 2) if brier0 else 0.0)
        p_cal = oos_dir[ok1_sel] if ok1_sel.sum() > 100 else p_
        a_cal = y1[ok1_sel] if ok1_sel.sum() > 100 else a_
        dir_rep["cal"] = list(m5_calibrator(p_cal, a_cal))

    grid_n = 2 * len(active_setups) * len(ev_grid_use)
    extra_peeks = int(R.get("extra_trials", s1_retrain_extra_trials(grid_n)))
    bias_audit = s1_overfit_metrics(hold_tr, dates, grid, fold_scores=fold_scores, extra_trials=extra_peeks)
    bias_audit["retrain_peeks"] = extra_peeks
    holdout_exhausted = extra_peeks > 1
    bias_audit["holdout_exhausted"] = holdout_exhausted
    bias_audit["no_tradable_setup"] = no_tradable_setup
    bias_audit["tradable_sides"] = tradable_sides
    min_sel_req = int(R.get("min_sel_trades", 45 if enforce_struct else 120)) if sel_days >= 200 else max(10, int(sel_days * 0.25))
    bias_audit["min_sel_trades"] = min_sel_req
    min_dsr = float(R.get("min_dsr_prob", RESEARCH_SCALP_CONFIG["min_dsr_prob"]))
    ci_bounds = bias_audit.get("holdout_ci95_pts") or [0.0, 0.0]
    ci_lo = float(ci_bounds[0])
    ci_ok = (ci_lo > 0.0) if R.get("require_ci_positive", True) else True
    dsr_ok = float(bias_audit.get("dsr_prob", 0.0)) >= min_dsr
    gate_ok = (
        not no_tradable_setup
        and not holdout_exhausted
        and sel_st.get("trades", 0) >= min_sel_req
        and hold_st.get("trades", 0) >= R["min_hold_trades"]
        and hold_st.get("avg_pts", -1) > 0
        and sel_st.get("avg_pts", -1) > 0
        and dsr_ok
        and ci_ok
    )

    # Fit live global + per-regime + GBDT models without peeking at untouched holdout when sealed
    seal_hold = bool(R.get("seal_holdout_in_fit", True)) and int((~in_hold & entry_ok).sum()) >= 500
    sess_fit = gate_masks["session_ok"](hold_max_sel) if gate_masks is not None else (tmin <= 370 - hold_max_sel)
    fit_mask = (~in_hold if seal_hold else np.ones(n, dtype=bool)) & entry_ok & sess_fit
    rows_live = np.where(fit_mask)[0]
    ok_live = np.isfinite(outs[L][3][rows_live]) & np.isfinite(outs[S][3][rows_live])
    rv = rows_live[ok_live]
    Ylive = np.column_stack([
        outs[L][3][rv], outs[S][3][rv],
        (outs[L][2][rv] > 0).astype(float), (outs[S][2][rv] > 0).astype(float),
        np.nan_to_num(y1[rv], nan=0.5),
    ])
    live, regime_models, gbdt_live = fit_live_scalp_heads(
        X, rv, Ylive, fit_call_pool, fit_put_pool, reg_at, outs, active_setups, si_mid, tx_mid, L, S, d, atr_pts, dir_rep, l2, l2_reg,
        feat_names=list(F.columns), tf_min=tf_min, n_days=n_days,
    )
    side_fits = live.pop("_side_fits")
    for idx_side, (key_name, k) in enumerate((("long", L), ("short", S))):
        kx_f, ky_f = cal_pts[k]
        cw_f = cal_win[k]
        net_rv, o_rv = outs[k][2][rv], outs[k][0][rv]
        mu_s, sd_s, ym_s, W_s = side_fits[idx_side]
        live[key_name] = {
            "mu": mu_s.tolist(), "sd": sd_s.tolist(), "ym": float(ym_s[0]), "w": W_s[:, 0].tolist(),
            "ym_win": float(ym_s[1]), "w_win": W_s[:, 1].tolist(),
            "gbdt_scale": round(active_setups[k[0]][1] / tx_mid, 6),
            "kx": kx_f, "ky": ky_f, "cal_win": list(cw_f),
            "win_pts": float(np.mean(o_rv[net_rv > 0])) if (net_rv > 0).any() else 0.0,
            "loss_pts": float(np.mean(o_rv[net_rv <= 0])) if (net_rv <= 0).any() else 0.0,
        }
    def _st_dict(hb: int, tx_v: float, ts_v: float, tradable_v: bool = True, key_k: tuple[int, int] | None = None) -> dict:
        eff_m = eff_hold_map.get(key_k, float(hb) if tf_min <= 1 else min(90.0, round(0.50 * hb * tf_min, 1))) if key_k else (
            float(hb) if tf_min <= 1 else min(90.0, round(0.50 * hb * tf_min, 1))
        )
        return {"hold": hb, "hold_min": min(350, hb * tf_min), "eff_hold_min": eff_m,
                "tx": tx_v, "ts": ts_v, "tradable": bool(tradable_v)}

    setups_by_side = {
        "CALL": _st_dict(hold_c, tx_c, ts_c, tradable_c, L),
        "PUT": _st_dict(hold_p, tx_p, ts_p, tradable_p, S),
    }
    thr_sides = {
        "CALL": round(float(thr_c), 2) if tradable_c else 1e9,
        "PUT": round(float(thr_p), 2) if tradable_p else 1e9,
    }
    drift_ref = s1_drift_reference(X[rv], reg_at[rv], list(F.columns), cost, hold_st)
    validation = {"purge_bars": purge_bars, "embargo_days": embargo_days, "folds": len(folds),
                  "holdout_sealed": seal_hold, "retrain_peeks": extra_peeks,
                  "holdout_exhausted": holdout_exhausted, "backtest_gates_matched": bool(gate_masks is not None),
                  "live_exits_matched": use_live_exits, "rescore_exits_matched": use_rescore_sim,
                  "auto_partial_matched": auto_partial, "entry_structure_matched": enforce_struct,
                  "ema_spans": [8, 21] if tf_min >= 15 else ([12, 30] if tf_min >= 5 else [20, 50]),
                  "gated_sparse_features": gated_sparse,
                  "tradable_sides": tradable_sides, "no_tradable_setup": no_tradable_setup}
    out_model = {"ok": True, "version": S1_VERSION, "tf": f"{tf_min}m", "tf_min": tf_min,
                 "spec_id": s1_spec_hash(f"{tf_min}m"), "enforce_entry_structure": enforce_struct,
                 "features": list(F.columns), "days": n_days,
                 "first": str(dates[0]), "last": str(dates[-1]), "cost_pts": round(cost, 2), "delta": delta,
                 "side_margin": side_margin,
                 "tradable_sides": tradable_sides, "no_tradable_setup": no_tradable_setup,
                 "setup": _st_dict(hold, tx, ts, not no_tradable_setup, L if tradable_c else S),
                 "_init_setup": _st_dict(hold, tx, ts, not no_tradable_setup, L if tradable_c else S),
                 "setups_by_side": setups_by_side,
                 "thr": thr, "_init_thr": thr, "thr_sides": thr_sides,
                 "models": live, "regime_models": regime_models, "gbdt": gbdt_live,
                 "validation": validation, "drift_ref": drift_ref,
                 "report": {"selection": sel_st, "holdout": hold_st, "forced": forced, "by_regime": by_regime,
                            "by_regime_selection": by_regime_sel, "put_diagnostics": put_diag,
                            "ev_threshold_curve": ev_curve,
                            "direction": dir_rep, "regime_basis": regime_basis, "holdout_curve": hold_curve[-120:],
                            "holdout_from": str(hold_start), "test_days": int(len(tdays)),
                            "bias_audit": bias_audit,
                            "grid": sorted(grid, key=lambda g: -g.get("total_pts", -1e9))[:8]},
                 "gate": {"ok": bool(gate_ok), "why": s1_gate_text(gate_ok, hold_st, sel_st, R, bias_audit)},
                 "trained": datetime.now(IST).strftime("%Y-%m-%d %H:%M"), "secs": round(time.time() - t0, 1)}

    if R.get("capture_fold_parity") and last_fold_snap is not None:
        out_model["_fold_parity"] = build_fold_parity_payload(
            out_model, last_fold_snap, k_list, L, S, m_k, live, oos_pts, oos_win, oos_dir, ev, cal_pts, cal_win
        )
    return out_model


# ---------------------------------------------------------------- saved model
def s1_model_path() -> Path:
    return HIST1_DIR / S1_MODEL_FILE_NAME


def s1_fingerprint(d: pd.DataFrame, cost: float, tf: str = S1_DEFAULT_TF) -> str:
    days = sorted(set(d.index.date))
    return f"{S1_VERSION}|{tf}|{len(days)}|{days[-1] if days else ''}|{cost:.2f}"


def s1_save(M: dict):
    HIST1_DIR.mkdir(parents=True, exist_ok=True)
    tmp = s1_model_path().with_suffix(".tmp")
    tmp.write_text(json.dumps(M, default=str))
    os.replace(tmp, s1_model_path())


def s1_load_saved() -> dict | None:
    try:
        M = json.loads(s1_model_path().read_text())
        return M if M.get("version") == S1_VERSION else None
    except Exception:
        return None


def s1_strategy_source_hash() -> str:
    """Point 1: Hash the strategy source files (`scalp.py`, `scalp_v4.py`, `scalp_pipeline.py`) so ANY rule,
    filter, or code edit changes `spec_id` and is immediately detected by the spec freeze guard."""
    pkg_dir = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for fname in S1_STRATEGY_SOURCE_FILES:
        fpath = pkg_dir / fname
        h.update(fname.encode("utf-8") + b"\n")
        if fpath.exists():
            norm = fpath.read_text(encoding="utf-8").replace("\r\n", "\n")
            h.update(norm.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()[:16]


def s1_spec_hash(tf: str = S1_DEFAULT_TF) -> str:
    """Deterministic hash of model version, active timeframe, features, setups, EV grid, training rules,
    AND strategy source code (`scalp.py`, `scalp_v4.py`, `scalp_pipeline.py`)."""
    tf_m = int(str(tf).rstrip("m") or S1_DEFAULT_TF_MIN)
    spec = {
        "version": S1_VERSION,
        "tf": f"{tf_m}m",
        "features": list(S1_FEATURES),
        "setups": [list(x) for x in s1_setups_for_tf(tf_m)],
        "ev_grid": list(S1_EV_GRID),
        "rules": {k: S1_RULES[k] for k in sorted(S1_RULES)},
        "source_hash": s1_strategy_source_hash(),
    }
    return hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]


def s1_get_model(force: bool = False, progress=None, tf: str | None = None) -> dict:
    """Point 3, 4 & 5: Default to 15m decision bars, enforce spec freeze against `--retrain` and spec edits,
    and stop re-testing against the old holdout while frozen."""
    from .scalp_pipeline import enforce_spec_freeze_guard, is_spec_frozen, s1_resample_ohlcv

    use_tf = tf or S1_DEFAULT_TF
    tf_min = int(use_tf.rstrip("m"))
    cur_spec = s1_spec_hash(use_tf)
    enforce_spec_freeze_guard(force_retrain=force, current_spec_id=cur_spec)

    d_1m = s1_history(S1_SYMS["nifty"])
    if d_1m is None or not len(d_1m):
        return {"ok": False, "reason": "no 1-minute history yet - run: python nifty50_bot.py history-1m --years 5",
                "days": 0, "tf": use_tf, "tf_min": tf_min}
    cost = s1_cost_pts()
    fp = s1_fingerprint(d_1m, cost, tf=use_tf)
    M = None if force else s1_load_saved()
    frozen_now, _ = is_spec_frozen()
    # Point 5: While frozen, never re-train or re-evaluate against the historical holdout!
    if M and M.get("ok") and M.get("tf", "1m") == use_tf and (frozen_now or M.get("fingerprint") == fp):
        return M

    prev_spec = s1_last_retrain_spec_hash()
    grid_n = 2 * len(s1_setups_for_tf(tf_min)) * len(S1_EV_GRID)
    if force:
        run_kind = "manual_retrain"
    elif prev_spec is not None and prev_spec != cur_spec:
        run_kind = "spec_change"
    else:
        run_kind = "scheduled_daily_refresh"
    prior_peeks = s1_retrain_extra_trials(grid_n)
    add_trials = 0
    if prev_spec is not None:
        if run_kind == "spec_change":
            add_trials = grid_n
        elif run_kind == "manual_retrain":
            add_trials = 1
    extra_peeks = prior_peeks + add_trials

    b_1m = s1_history(S1_SYMS["bank"])
    v_1m = s1_history(S1_SYMS["vix"])
    if tf_min > 1:
        d = s1_resample_ohlcv(d_1m, tf_min)
        bank = s1_resample_ohlcv(b_1m, tf_min)
        vix = s1_resample_ohlcv(v_1m, tf_min)
    else:
        d, bank, vix = d_1m, b_1m, v_1m
    assert d is not None
    rel_hist = load_historical_related_factors(d.index, d)
    train_rules = {
        "extra_trials": extra_peeks,
        "tf_min": tf_min,
        "first_min": max(int(S1_RULES["first_min"]), tf_min) if tf_min > 1 else int(S1_RULES["first_min"]),
        "last_min": 345 if tf_min >= 15 else int(S1_RULES["last_min"]),
    }
    M = s1_train(d, bank, vix, cost, rules=train_rules, progress=progress, related=rel_hist)
    M["fingerprint"] = fp
    M["tf"] = use_tf
    M["tf_min"] = tf_min
    M["spec_id"] = cur_spec
    if M.get("ok"):
        s1_record_retrain_run(M, kind=run_kind, spec_hash=cur_spec, grid_n=grid_n)
        s1_save(M)
    return M


# ---------------------------------------------------------------- practice scalps & public re-exports
from .scalp_v4 import S1_PAPER_RISK, S1_PRACTICE, s1_practice_check  # noqa: E402, F401

__all_reexports__ = (_ridge_pred_one, s1_reading, s1_public, verify_retrain_stability)
