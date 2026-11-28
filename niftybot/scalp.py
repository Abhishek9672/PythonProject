"""1-minute institutional scalper: microstructure & session-regime features, multi-target Ridge
with monotone PAVA tail calibration, honest walk-forward + untouched holdout validation,
sub-millisecond incremental tick readings, trailing profit-lock execution, and 1-click paper desk.

How a scalp is defined (identical in testing and live):
    at the close of a 1-minute candle, buy an at-the-money CALL (or PUT);
    exit when Nifty moves `target` points for you, `stop` points against you, or after `hold` minutes.
    target/stop are multiples of the 1-minute ATR, so they widen when the market is jumpy.
    Option profit = delta x Nifty points - cost (spread + charges, live from the option chain when known).

Part of the niftybot package - every module sees every name, exactly as when this
was one file (see niftybot/__init__.py)."""
from __future__ import annotations

from collections import deque

from .config import *  # noqa: F401,F403
from .logs import *  # noqa: F401,F403
from .indicators import *  # noqa: F401,F403
from .data import *  # noqa: F401,F403
from .signals import *  # noqa: F401,F403
from .options import *  # noqa: F401,F403
from .sizing import *  # noqa: F401,F403
from .execdb import *  # noqa: F401,F403
from .brokers import *  # noqa: F401,F403
from .state import *  # noqa: F401,F403
from .engine import *  # noqa: F401,F403
from .backtest import *  # noqa: F401,F403
from .intraday_model import *  # noqa: F401,F403
from .history5m import *  # noqa: F401,F403
from .intraday_view import *  # noqa: F401,F403
from .news import *  # noqa: F401,F403
from .advisor import *  # noqa: F401,F403
from .overnight import *  # noqa: F401,F403
from .livefeed import *  # noqa: F401,F403


S1_VERSION = "s1-v3"
# (hold minutes, target x ATR, stop x ATR) - asymmetric reward:risk setups tested side by side;
# chosen strictly on the selection period, then verified once on the untouched holdout period.
S1_SETUPS = (
    (5, 2.5, 1.5),
    (10, 4.0, 2.0),
    (15, 5.0, 2.5),
    (20, 6.0, 3.5),
    (25, 7.0, 4.0),
    (30, 8.0, 4.5),
)
S1_EV_GRID = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)   # minimum expected option pts after costs to trade
S1_RULES = {"delta": 0.5, "first_min": 5, "last_min": 355,  # entries 9:20 .. 15:10
            "holdout_days": 120, "min_days": 120, "min_hold_trades": 100,
            "min_dsr_prob": 0.95, "require_ci_positive": True, "seal_holdout_in_fit": True,
            "l2": 8000.0, "folds": 12, "stride": 1, "tail_days": 3}
S1_SYMS = {"nifty": "^NSEI", "bank": "^NSEBANK", "vix": "^INDIAVIX"}
S1_MODEL_FILE_NAME = "scalp_model.json"
S1_TRADES_FILE = BASE_DIR / "scalp_paper_trades.csv"
S1_ARCHIVE_FILE = BASE_DIR / "scalp_paper_trades_archive.csv"
S1_LOG_FILE = BASE_DIR / "scalp_log.csv"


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
    "d_e20": "distance from EMA 20", "d_e50": "distance from EMA 50", "e_gap": "EMA 20 - EMA 50",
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
    """Causal rolling percentile rank. Sub-millisecond when only the latest row is needed live."""
    n = len(a)
    if n == 0:
        return np.zeros(0)
    if last_only:
        out = np.full(n, 0.5)
        if n >= min_p:
            w = a[max(0, n - win): n]
            out[-1] = float(np.mean(w <= a[-1]))
        return out
    if n <= 2000:
        out = np.full(n, 0.5)
        for i in range(min_p - 1, n):
            w = a[max(0, i - win + 1): i + 1]
            out[i] = float(np.mean(w <= a[i]))
        return out
    return pd.Series(a).rolling(win, min_periods=min_p).rank(pct=True).fillna(0.5).to_numpy()


def s1_features(d: pd.DataFrame, bank: pd.DataFrame | None = None,
                vix: pd.DataFrame | None = None, last_only: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Inputs for every 1-minute candle, using only that candle and earlier ones.
    Returns (features, extra) - extra has atr points, regime, vwap/avg, orh/orl and minute-of-day."""
    idx = d.index
    o, h, l, c = (d[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    n = len(c)
    if not n:
        return pd.DataFrame(columns=list(S1_FEATURES), index=idx), pd.DataFrame(
            columns=["atr", "regime", "tmin", "day", "close", "avg", "orh", "orl"], index=idx)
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
    for s0, s1 in zip(starts, ends):
        dhi[s0:s1] = np.maximum.accumulate(h[s0:s1])
        dlo[s0:s1] = np.minimum.accumulate(l[s0:s1])
    tp = (h + l + c) / 3
    csum_tp = np.cumsum(tp)
    base_tp = np.where(starts[day_idx] > 0, csum_tp[np.maximum(starts[day_idx] - 1, 0)], 0.0)
    avg = (csum_tp - base_tp) / (np.arange(n) - starts[day_idx] + 1)

    F = {}
    for k in (1, 2, 3, 5, 10, 15, 30, 60):
        ck = _shift(c, day, k)
        ck = np.where(np.isnan(ck), dopen, ck)
        val = (c - ck) / atr_pts
        F[f"r{k}"] = np.clip(val, -15, 15) if k == 60 else val

    rng = h - l
    safe = np.where(rng > 0, rng, 1.0)
    F["body"] = np.where(rng > 0, (c - o) / safe, 0.0)
    F["upw"] = np.where(rng > 0, (h - np.maximum(o, c)) / safe, 0.0)
    F["loww"] = np.where(rng > 0, (np.minimum(o, c) - l) / safe, 0.0)
    F["rng_x"] = rng / atr_pts
    F["atr_bp"] = atr_pts / c * 1e4
    atr_rank = _fast_pct_rank(atr_pts, 750, 60, last_only=last_only)
    F["atr_rank"] = atr_rank
    F["atr_pts"] = np.clip(atr_pts, 2.0, 40.0) / 10.0
    F["atr_sq"] = np.clip(atr_pts / 10.0, 0.2, 4.0) ** 2

    cs = pd.Series(c)
    e20 = cs.ewm(span=20, adjust=False).mean().to_numpy()
    e50 = cs.ewm(span=50, adjust=False).mean().to_numpy()
    F["d_e20"], F["d_e50"], F["e_gap"] = (c - e20) / atr_pts, (c - e50) / atr_pts, (e20 - e50) / atr_pts
    dlt = np.r_[0.0, np.diff(c)]
    up = pd.Series(np.maximum(dlt, 0.0)).ewm(alpha=1 / 14, adjust=False).mean().to_numpy()
    dn = pd.Series(np.maximum(-dlt, 0.0)).ewm(alpha=1 / 14, adjust=False).mean().to_numpy()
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

    hl = np.zeros(n)
    for k in range(5):
        h0, h1 = _shift(h, day, k) if k else h, _shift(h, day, k + 1)
        l0, l1 = _shift(l, day, k) if k else l, _shift(l, day, k + 1)
        hl += np.nan_to_num((h0 > h1).astype(float) * ~np.isnan(h1)) - np.nan_to_num((l0 < l1).astype(float) * ~np.isnan(l1))
    F["hhll"] = hl / 5
    sg = np.sign(np.nan_to_num(c - pc))
    run_new = np.r_[True, sg[1:] != sg[:-1]]
    run_starts = np.where(run_new)[0]
    cnt = np.arange(n) - run_starts[np.cumsum(run_new) - 1] + 1
    F["streak"] = np.clip(sg * cnt, -5, 5) / 5
    F["tmin"] = tmin / 375
    F["first15"] = (tmin < 15).astype(float)
    F["last30"] = (tmin >= 345).astype(float)
    F["expiry"] = s1_is_expiry(np.asarray(idx.date))

    # --- regime from completed 5-min candles (a 5-min candle is usable from its 5th minute's close)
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

    F["adx5"], F["trend5"] = adx_v / 50, np.clip(tr_v, -10, 10) / 5
    regime = np.where(atr_rank > 0.85, "VOLATILE",
                      np.where((adx_v > 22) & (tr_v > 0), "UP", np.where((adx_v > 22) & (tr_v < 0), "DOWN", "RANGE")))
    F["reg_up"], F["reg_down"], F["reg_vol"] = ((regime == r).astype(float) for r in ("UP", "DOWN", "VOLATILE"))
    trend_sign = np.where(regime == "UP", 1.0, np.where(regime == "DOWN", -1.0, 0.0))
    F["x_r5_trend"] = F["r5"] * trend_sign
    F["x_avg_range"] = F["d_avg"] * (regime == "RANGE")
    F["x_r1_vol"] = F["r1"] * F["reg_vol"]

    # --- Bank Nifty and India VIX (0 when not available)
    n5 = _shift(c, day, 5)
    nret5 = np.nan_to_num((c / n5 - 1) * 1e4)
    bc = _aligned_close(bank, idx)
    if bc is not None:
        b1, b5 = _shift(bc, day, 1), _shift(bc, day, 5)
        F["b_r1"] = np.clip(np.nan_to_num((bc / b1 - 1) * 1e4), -100, 100) / 10
        br5 = np.clip(np.nan_to_num((bc / b5 - 1) * 1e4), -200, 200)
        F["b_r5"], F["b_rel5"] = br5 / 10, (br5 - nret5) / 10
    else:
        F["b_r1"] = F["b_r5"] = F["b_rel5"] = np.zeros(n)
    vc = _aligned_close(vix, idx)
    if vc is not None:
        v5 = _shift(vc, day, 5)
        F["v_r5"] = np.clip(np.nan_to_num((vc / v5 - 1) * 100), -10, 10)
        F["v_lvl"] = np.nan_to_num(vc / 15 - 1)
    else:
        F["v_r5"] = F["v_lvl"] = np.zeros(n)

    # --- Institutional session-regime & microstructure confluence
    d_avg, d_open, r5, r15, r30 = F["d_avg"], F["d_open"], F["r5"], F["r15"], F["r30"]
    morn = ((tmin >= 5) & (tmin < 75)).astype(float)
    mid = ((tmin >= 75) & (tmin < 210)).astype(float)
    aft = (tmin >= 210).astype(float)
    atr10 = atr_pts / 10.0

    F["morn_d_avg"] = morn * np.clip(d_avg, -8, 8)
    F["morn_orb"] = morn * np.clip(F["or_hi"] + F["or_lo"], -6, 6)
    F["mid_d_avg"] = mid * np.clip(d_avg, -8, 8)
    F["aft_d_avg"] = aft * np.clip(d_avg, -8, 8)
    F["aft_d_open"] = aft * np.clip(d_open, -10, 10)
    F["aft_r30"] = aft * np.clip(r30, -8, 8)
    F["pts_d_avg"] = np.clip(d_avg * atr_pts / 20.0, -10, 10)
    F["pts_aft_trend"] = aft * np.clip(d_avg * atr_pts / 20.0, -10, 10)
    F["pts_morn_ext"] = morn * np.clip(d_open * atr_pts / 20.0, -10, 10)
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

    Fd = pd.DataFrame({k: F[k] for k in S1_FEATURES}, index=idx)
    Fd = Fd.replace([np.inf, -np.inf], 0.0).fillna(0.0)
    extra = pd.DataFrame({"atr": atr_pts, "regime": regime, "tmin": tmin, "day": day, "close": c,
                          "avg": avg, "e20": e20, "orh": orh, "orl": orl}, index=idx)
    return Fd, extra


# ---------------------------------------------------------------- outcomes
def s1_outcomes(d: pd.DataFrame, atr_pts: np.ndarray, hold: int, tx: float, ts: float,
                side: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """For a trade entered at each candle's close: Nifty points made (+target, -stop, or the move after
    `hold` minutes) and how many minutes it lasted. When target and stop are both touched inside the
    same candle we count the stop (we can't know which came first - assume the worse).
    NaN when the day ends before the trade could finish."""
    h, l, c = (d[k].to_numpy(float) for k in ("High", "Low", "Close"))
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


def s1_mono_cal(pred: np.ndarray, actual: np.ndarray) -> tuple[list[float], list[float]]:
    """Monotone non-decreasing PAVA piecewise-linear calibrator with fine tail resolution."""
    if len(pred) < 60:
        m = float(np.mean(actual)) if len(actual) else 0.0
        return [-1e6, 1e6], [m, m]
    q = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.88, 0.93, 0.96, 0.98, 0.99, 0.995, 1.0])
    edges = np.unique(np.quantile(pred, q))
    if len(edges) < 3:
        m = float(np.mean(actual))
        return [-1e6, 1e6], [m, m]
    xs, ys, ws = [], [], []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        sel = (pred >= lo) & (pred <= hi if i == len(edges) - 2 else pred < hi)
        if sel.sum() >= 25:
            xs.append(float(np.mean(pred[sel])))
            ys.append(float(np.mean(actual[sel])))
            ws.append(float(sel.sum()))
    if len(xs) < 2:
        m = float(np.mean(actual))
        return [-1e6, 1e6], [m, m]
    blocks = [[ys[i], ws[i], [xs[i]]] for i in range(len(xs))]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            wt = blocks[i][1] + blocks[i + 1][1]
            ya = (blocks[i][0] * blocks[i][1] + blocks[i + 1][0] * blocks[i + 1][1]) / wt
            blocks[i: i + 2] = [[ya, wt, blocks[i][2] + blocks[i + 1][2]]]
            if i > 0:
                i -= 1
        else:
            i += 1
    return [float(np.mean(bl[2])) for bl in blocks], [float(bl[0]) for bl in blocks]


def s1_simulate(ev_l, ev_s, net_l, net_s, ex_l, ex_s, mask, thr: float) -> np.ndarray:
    """Trades one at a time (no overlapping positions): rows (entry_row, side, net_option_pts)."""
    best = np.fmax(ev_l, ev_s)
    with np.errstate(invalid="ignore"):
        cand = np.where(mask & (best >= thr))[0]
    out, free = [], -1
    for i in cand:
        if i < free:
            continue
        long_ = ev_l[i] >= ev_s[i] or np.isnan(ev_s[i])
        net, k = (net_l[i], ex_l[i]) if long_ else (net_s[i], ex_s[i])
        if np.isnan(net):
            continue
        out.append((i, 1 if long_ else -1, net))
        free = i + int(k)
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
             progress=None, extra: pd.DataFrame | None = None) -> dict:
    """Walk-forward test of every setup via multi-target Ridge + PAVA tail calibration on the selection
    period, one honest look at the untouched holdout period, then the live models trained on all data."""
    R = dict(S1_RULES, **(rules or {}))
    cost = s1_cost_pts() if cost is None else float(cost)
    delta = R["delta"]
    t0 = time.time()
    F, ex = s1_features(d, bank, vix)
    if extra is not None:
        F = pd.concat([F, extra.reindex(F.index).fillna(0.0)], axis=1)
    X = F.to_numpy(float)
    n = len(X)
    dates = np.asarray(d.index.date)
    tmin = ex["tmin"].to_numpy()
    entry_ok = (tmin >= R["first_min"]) & (tmin <= R["last_min"])
    atr_pts = ex["atr"].to_numpy()
    di, folds = m5_folds(dates, min(R["min_days"], max(20, len(set(dates)) // 3)), R["folds"])
    n_days = len(set(dates))
    if not folds:
        return {"ok": False, "reason": f"only {n_days} days of 1-minute history - need {R['min_days'] + 20}+",
                "days": n_days}

    y1 = s1_next1(d)
    outs = {}
    for si, (hold, tx, ts) in enumerate(S1_SETUPS):
        for side in (1, -1):
            o_, e_ = s1_outcomes(d, atr_pts, hold, tx, ts, side)
            outs[(si, side)] = (o_, e_, delta * o_ - cost, np.clip(o_, -120.0, 120.0))

    k_list = list(outs)
    m_k = len(k_list)
    oos_pts = {k: np.full(n, np.nan) for k in k_list}
    oos_win = {k: np.full(n, np.nan) for k in k_list}
    oos_dir = np.full(n, np.nan)
    fold_of = np.full(n, -1)
    l2 = float(R["l2"]) if n > 50000 else min(float(R["l2"]), 500.0)
    max_hold = max(h for h, _, _ in S1_SETUPS)
    purge_bars = max(int(R.get("purge_bars", max_hold)), max_hold)
    embargo_days = int(R.get("embargo_days", 1 if n_days >= 80 else 0))

    for fi, (k0, k1) in enumerate(folds):
        te = (di >= k0) & (di < k1)
        if not te.any():
            continue
        te_first = int(np.where(te)[0][0])
        tr_rows = np.where((di < max(0, k0 - embargo_days)) & entry_ok)[0]
        # Purge overlapping holding windows across the train/test boundary
        tr_rows = tr_rows[tr_rows + purge_bars < te_first]
        if len(tr_rows) < 400:
            continue
        Ypts = np.column_stack([outs[k][3][tr_rows] for k in k_list])
        Ywin = np.column_stack([(outs[k][2][tr_rows] > 0).astype(float) for k in k_list])
        ydir = np.nan_to_num(y1[tr_rows], nan=0.5)
        ok_tr = np.isfinite(Ypts).all(axis=1)
        if ok_tr.sum() < 250:
            continue
        fold_of[te] = fi
        tr_v = tr_rows[ok_tr]
        Yall = np.column_stack([Ypts[ok_tr], Ywin[ok_tr], ydir[ok_tr]])
        mu, sd, ym, W = _ridge_multi_fit(X[tr_v], Yall, l2)
        Pte = ym + ((X[te] - mu) / sd) @ W
        for idx_k, k in enumerate(k_list):
            oos_pts[k][te] = Pte[:, idx_k]
            oos_win[k][te] = np.clip(Pte[:, m_k + idx_k], 0.01, 0.99)
        oos_dir[te] = np.clip(Pte[:, -1], 0.01, 0.99)
        if progress:
            progress(f"testing on unseen days: block {fi + 1} of {len(folds)}")

    tested = fold_of >= 0
    tdays = np.array(sorted(set(dates[tested])))
    if len(tdays) < 30:
        return {"ok": False, "reason": f"only {len(tdays)} test days", "days": n_days}
    hd = min(R["holdout_days"], len(tdays) // 3)
    hold_start = tdays[-hd]
    in_hold = tested & (dates >= hold_start)
    in_sel = tested & (dates < hold_start)
    sel_days, hold_days = len(set(dates[in_sel])), len(set(dates[in_hold]))

    # Calibrate strictly on the selection period
    cal_pts, cal_win, ev = {}, {}, {}
    for k in k_list:
        hold_m = S1_SETUPS[k[0]][0]
        ok = in_sel & entry_ok & (tmin <= 370 - hold_m) & np.isfinite(oos_pts[k]) & np.isfinite(outs[k][0])
        kx, ky = s1_mono_cal(oos_pts[k][ok], outs[k][0][ok])
        cal_pts[k] = (kx, ky)
        e = delta * np.interp(np.nan_to_num(oos_pts[k], nan=-1e6), kx, ky) - cost
        e[np.isnan(oos_pts[k])] = np.nan
        ev[k] = e
        w_act = (outs[k][2][ok] > 0).astype(float)
        cal_win[k] = m5_calibrator(oos_win[k][ok], w_act) if ok.sum() > 250 and w_act.min() != w_act.max() else (0.0, 1.0)

    # Choose setup + threshold strictly on selection period (requiring realistic trade frequency so holdout is well-sampled)
    freq_mult = 2.55 if sel_days >= 200 else 1.45
    min_sel_trades = max(30, int(np.ceil(R["min_hold_trades"] * freq_mult * sel_days / max(1, hold_days))))
    sel_folds = sorted(set(fold_of[in_sel & (fold_of >= 0)]))
    n_trials = len(S1_SETUPS) * len(S1_EV_GRID)
    fold_scores = np.zeros((len(sel_folds), n_trials), float) if len(sel_folds) >= 3 else None
    best, grid = None, []
    trial_j = 0
    for si, (hold_m, tx, ts) in enumerate(S1_SETUPS):
        L, S = (si, 1), (si, -1)
        mask_sel = in_sel & entry_ok & (tmin <= 370 - hold_m)
        for thr in S1_EV_GRID:
            tr = s1_simulate(ev[L], ev[S], outs[L][2], outs[S][2], outs[L][1], outs[S][1], mask_sel, thr)
            st = s1_stats(tr, sel_days)
            grid.append({"setup": si, "hold": hold_m, "tx": tx, "ts": ts, "thr": thr, **st})
            if fold_scores is not None and len(tr):
                f_tr = fold_of[tr[:, 0].astype(int)]
                for f_idx, f_id in enumerate(sel_folds):
                    fold_scores[f_idx, trial_j] = float(tr[f_tr == f_id, 2].sum())
            trial_j += 1
            if st["trades"] >= min_sel_trades and st.get("avg_pts", -1) > 0:
                if best is None or st["total_pts"] > best[2]["total_pts"]:
                    best = (si, thr, st)
    if best is None:
        for g in grid:
            if g["trades"] >= 30 and (best is None or g["total_pts"] > best[2]["total_pts"]):
                best = (g["setup"], g["thr"], {k: v for k, v in g.items() if k not in ("setup", "hold", "tx", "ts", "thr")})
    if best is None:
        best = (0, S1_EV_GRID[0], s1_stats(np.zeros((0, 3)), sel_days))

    si, thr, sel_st = best
    hold, tx, ts = S1_SETUPS[si]
    L, S = (si, 1), (si, -1)
    mask_hold = in_hold & entry_ok & (tmin <= 370 - hold)
    mask_all = tested & entry_ok & (tmin <= 370 - hold)
    hold_tr = s1_simulate(ev[L], ev[S], outs[L][2], outs[S][2], outs[L][1], outs[S][1], mask_hold, thr)
    hold_st = s1_stats(hold_tr, hold_days)
    forced = s1_stats(s1_simulate(ev[L], ev[S], outs[L][2], outs[S][2], outs[L][1], outs[S][1],
                                  mask_hold, -1e9), hold_days)
    all_tr = s1_simulate(ev[L], ev[S], outs[L][2], outs[S][2], outs[L][1], outs[S][1], mask_all, thr)

    # Compact holdout equity curve for UI charting
    hold_curve = []
    if len(hold_tr):
        cum = 0.0
        for row_i, side_i, net_i in hold_tr:
            cum += float(net_i)
            hold_curve.append({"d": str(dates[int(row_i)]), "side": "CALL" if side_i > 0 else "PUT",
                               "pts": round(float(net_i), 2), "cum": round(cum, 1)})

    reg_at = ex["regime"].to_numpy()
    regime_basis = "signals"
    if not len(all_tr):
        all_tr = s1_simulate(ev[L], ev[S], outs[L][2], outs[S][2], outs[L][1], outs[S][1], mask_all, -1e9)
        regime_basis = "anyway"
    by_regime = {}
    for r in S1_REGIMES:
        rows_r = all_tr[[reg_at[int(i)] == r for i in all_tr[:, 0]]] if len(all_tr) else all_tr
        by_regime[r] = s1_stats(rows_r, len(set(dates[tested])))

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

    grid_n = len(S1_SETUPS) * len(S1_EV_GRID)
    extra_peeks = int(R.get("extra_trials", s1_retrain_extra_trials(grid_n)))
    bias_audit = s1_overfit_metrics(hold_tr, dates, grid, fold_scores=fold_scores, extra_trials=extra_peeks)
    min_dsr = float(R.get("min_dsr_prob", RESEARCH_SCALP_CONFIG["min_dsr_prob"]))
    ci_bounds = bias_audit.get("holdout_ci95_pts") or [0.0, 0.0]
    ci_lo = float(ci_bounds[0])
    ci_ok = (ci_lo > 0.0) if R.get("require_ci_positive", True) else True
    dsr_ok = float(bias_audit.get("dsr_prob", 0.0)) >= min_dsr
    gate_ok = (
        hold_st.get("trades", 0) >= R["min_hold_trades"]
        and hold_st.get("avg_pts", -1) > 0
        and sel_st.get("avg_pts", -1) > 0
        and dsr_ok
        and ci_ok
    )

    # Fit live models without peeking at the untouched holdout when sealed (prevents holdout contamination)
    seal_hold = bool(R.get("seal_holdout_in_fit", True)) and int((~in_hold & entry_ok).sum()) >= 500
    fit_mask = (~in_hold if seal_hold else np.ones(n, dtype=bool)) & entry_ok & (tmin <= 370 - hold)
    rows_live = np.where(fit_mask)[0]
    ok_live = np.isfinite(outs[L][3][rows_live]) & np.isfinite(outs[S][3][rows_live])
    rv = rows_live[ok_live]
    Ylive = np.column_stack([
        outs[L][3][rv], outs[S][3][rv],
        (outs[L][2][rv] > 0).astype(float), (outs[S][2][rv] > 0).astype(float),
        np.nan_to_num(y1[rv], nan=0.5),
    ])
    mu_l, sd_l, ym_l, W_l = _ridge_multi_fit(X[rv], Ylive, l2)

    # Calibrators come strictly from selection (`cal_pts`, `cal_win`) - never fitted on holdout!
    live = {}
    for idx_side, (key_name, k) in enumerate((("long", L), ("short", S))):
        kx_f, ky_f = cal_pts[k]
        cw_f = cal_win[k]
        net_rv = outs[k][2][rv]
        o_rv = outs[k][0][rv]
        live[key_name] = {
            "mu": mu_l.tolist(), "sd": sd_l.tolist(),
            "ym": float(ym_l[idx_side]), "w": W_l[:, idx_side].tolist(),
            "ym_win": float(ym_l[2 + idx_side]), "w_win": W_l[:, 2 + idx_side].tolist(),
            "kx": kx_f, "ky": ky_f, "cal_win": list(cw_f),
            "win_pts": float(np.mean(o_rv[net_rv > 0])) if (net_rv > 0).any() else 0.0,
            "loss_pts": float(np.mean(o_rv[net_rv <= 0])) if (net_rv <= 0).any() else 0.0,
        }
    mv = np.abs(_shift(d["Close"].to_numpy(float), _daycode(d.index), -1) - d["Close"].to_numpy(float)) / atr_pts
    live["dir"] = {
        "mu": mu_l.tolist(), "sd": sd_l.tolist(),
        "ym": float(ym_l[4]), "w": W_l[:, 4].tolist(),
        "cal": dir_rep.get("cal", [0.0, 1.0]), "move_x_atr": float(np.nanmean(mv[rv])) if len(rv) else float(np.nanmean(mv)),
    }
    drift_ref = s1_drift_reference(X[rv], reg_at[rv], list(F.columns), cost, hold_st)
    validation = {"purge_bars": purge_bars, "embargo_days": embargo_days, "folds": len(folds),
                  "holdout_sealed": seal_hold, "retrain_peeks": extra_peeks}
    return {"ok": True, "version": S1_VERSION, "features": list(F.columns), "days": n_days,
            "first": str(dates[0]), "last": str(dates[-1]), "cost_pts": round(cost, 2), "delta": delta,
            "setup": {"hold": hold, "tx": tx, "ts": ts}, "thr": thr, "models": live,
            "validation": validation, "drift_ref": drift_ref,
            "report": {"selection": sel_st, "holdout": hold_st, "forced": forced, "by_regime": by_regime,
                       "direction": dir_rep, "regime_basis": regime_basis, "holdout_curve": hold_curve[-120:],
                       "holdout_from": str(hold_start), "test_days": int(len(tdays)),
                       "bias_audit": bias_audit,
                       "grid": sorted(grid, key=lambda g: -g.get("total_pts", -1e9))[:8]},
            "gate": {"ok": bool(gate_ok), "why": s1_gate_text(gate_ok, hold_st, sel_st, R, bias_audit)},
            "trained": datetime.now(IST).strftime("%Y-%m-%d %H:%M"), "secs": round(time.time() - t0, 1)}


def s1_gate_text(ok: bool, hold: dict, sel: dict, R: dict, bias: dict | None = None) -> str:
    bias = bias or {}
    ci = bias.get("holdout_ci95_pts") or [0.0, 0.0]
    dsr = float(bias.get("dsr_prob", 0.0))
    min_dsr = float(R.get("min_dsr_prob", RESEARCH_SCALP_CONFIG["min_dsr_prob"]))
    if ok:
        return (f"proven on {hold['days']} untouched days: {hold['trades']} trades, "
                f"{hold['avg_pts']:+.2f} option pts/trade (win {hold['win_pct']}%, "
                f"DSR {dsr:.3f}, 95% CI [{ci[0]:+.2f}, {ci[1]:+.2f}]p)")
    if not sel.get("trades") and not hold.get("trades"):
        return "no trade was ever expected to beat the costs on unseen days"
    if hold.get("trades", 0) < R["min_hold_trades"]:
        return f"too few trades in the untouched test ({hold.get('trades', 0)}, need {R['min_hold_trades']})"
    if hold.get("avg_pts", 0) <= 0 or sel.get("avg_pts", 0) <= 0:
        return (f"no proven edge: untouched test {hold.get('avg_pts', 0):+.2f} pts/trade, "
                f"selection {sel.get('avg_pts', 0):+.2f} pts/trade after costs")
    if R.get("require_ci_positive", True) and float(ci[0]) <= 0.0:
        return f"no proven edge: 95% bootstrap CI [{ci[0]:+.2f}, {ci[1]:+.2f}] pts/trade includes zero"
    if dsr < min_dsr:
        return f"no proven edge: Deflated Sharpe DSR {dsr:.3f} < {min_dsr:.2f} ({bias.get('n_trials', 48)} trials)"
    return (f"no proven edge: untouched test {hold.get('avg_pts', 0):+.2f} pts/trade, "
            f"selection {sel.get('avg_pts', 0):+.2f} pts/trade after costs")


# ---------------------------------------------------------------- saved model
def s1_model_path() -> Path:
    return HIST1_DIR / S1_MODEL_FILE_NAME


def s1_fingerprint(d: pd.DataFrame, cost: float) -> str:
    days = sorted(set(d.index.date))
    return f"{S1_VERSION}|{len(days)}|{days[-1] if days else ''}|{cost:.2f}"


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


def s1_spec_hash() -> str:
    """Deterministic hash of model version, features, setups, EV grid & training rules.
    Used to distinguish routine scheduled daily walk-forward refreshes from research re-tuning peeks."""
    spec = {
        "version": S1_VERSION,
        "features": list(S1_FEATURES),
        "setups": [list(x) for x in S1_SETUPS],
        "ev_grid": list(S1_EV_GRID),
        "rules": {k: S1_RULES[k] for k in sorted(S1_RULES)},
    }
    return hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]


def s1_get_model(force: bool = False, progress=None) -> dict:
    """The saved model if it matches today's history, else train (~9s on 5 years) and save.
    Routine daily data refreshes do NOT inflate DSR N_trials; manual `--retrain` (`force=True`)
    and model-spec edits DO increment cumulative holdout peeks."""
    d = s1_history(S1_SYMS["nifty"])
    if d is None or not len(d):
        return {"ok": False, "reason": "no 1-minute history yet - run: python nifty50_bot.py history-1m --years 5",
                "days": 0}
    cost = s1_cost_pts()
    fp = s1_fingerprint(d, cost)
    M = None if force else s1_load_saved()
    if M and M.get("fingerprint") == fp:
        return M
    cur_spec = s1_spec_hash()
    prev_spec = s1_last_retrain_spec_hash()
    grid_n = len(S1_SETUPS) * len(S1_EV_GRID)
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
    M = s1_train(d, s1_history(S1_SYMS["bank"]), s1_history(S1_SYMS["vix"]), cost,
                 rules={"extra_trials": extra_peeks}, progress=progress)
    M["fingerprint"] = fp
    if M.get("ok"):
        s1_record_retrain_run(M, kind=run_kind, spec_hash=cur_spec, grid_n=grid_n)
        s1_save(M)
    return M


def _ridge_pred_one(mm: dict, x_row: np.ndarray, ym_key: str = "ym", w_key: str = "w") -> tuple[float, np.ndarray]:
    mu = np.asarray(mm["mu"], float)
    sd = np.asarray(mm["sd"], float)
    w = np.asarray(mm[w_key], float)
    z = (x_row - mu) / sd
    contrib = z * w
    return float(mm[ym_key] + contrib.sum()), contrib


# ---------------------------------------------------------------- live reading
def s1_reading(M: dict, d: pd.DataFrame, bank=None, vix=None, now: datetime | None = None,
               cost: float | None = None, confirmed: bool = False, cost_src: str = "estimate",
               delta_override: float | None = None, drift_monitor=None) -> dict:
    """CALL / PUT / WAIT for a scalp entered at the last candle's price, with top alpha drivers & confidence."""
    t_start = time.perf_counter()
    now = now or datetime.now(IST)
    F, ex = s1_features(d, bank, vix, last_only=True)
    feat_names = M["features"]
    x = F[feat_names].to_numpy(float)[-1]
    last_ex = ex.iloc[-1]
    px = float(last_ex["close"])
    atr_pts = float(last_ex["atr"])
    regime = str(last_ex["regime"])
    tmin = int(last_ex["tmin"])
    cost = M["cost_pts"] if cost is None else float(cost)
    if drift_monitor is not None:
        drift_monitor.observe(x, regime, cost if cost_src == "live option chain" else None)
    delta = float(delta_override) if delta_override and 0.15 <= delta_override <= 0.85 else float(M["delta"])

    md = M["models"]["dir"]
    if "ym" in md:
        raw_dir, _ = _ridge_pred_one(md, x)
        p_up = m5_apply_cal(float(np.clip(raw_dir, 0.01, 0.99)), tuple(md["cal"]))
    else:
        L = LogitModel()
        L.mu, L.sd, L.w = np.array(md["mu"]), np.array(md["sd"]), np.array(md["w"])
        p_up = m5_apply_cal(float(L.predict(x.reshape(1, -1))[0]), tuple(md["cal"]))

    st = M["setup"]
    T, S = st["tx"] * atr_pts, st["ts"] * atr_pts
    sides = {}
    contribs = {}
    for name, key in (("CALL", "long"), ("PUT", "short")):
        mm = M["models"][key]
        if "kx" in mm:
            raw_pts, cb = _ridge_pred_one(mm, x, "ym", "w")
            raw_win, _ = _ridge_pred_one(mm, x, "ym_win", "w_win")
            exp_nifty_pts = float(np.interp(raw_pts, mm["kx"], mm["ky"]))
            p = m5_apply_cal(float(np.clip(raw_win, 0.01, 0.99)), tuple(mm["cal_win"]))
            ev = delta * exp_nifty_pts - cost
            contribs[name] = cb
        else:
            L = LogitModel()
            L.mu, L.sd, L.w = np.array(mm["mu"]), np.array(mm["sd"]), np.array(mm["w"])
            p = m5_apply_cal(float(L.predict(x.reshape(1, -1))[0]), tuple(mm["cal"]))
            exp_nifty_pts = float(p * mm["win_pts"] + (1 - p) * mm["loss_pts"])
            ev = delta * exp_nifty_pts - cost
            contribs[name] = np.zeros(len(feat_names))
        sides[name] = {"p_win": round(p, 3), "ev": round(ev, 2), "exp_nifty_pts": round(exp_nifty_pts, 1)}

    best = max(sides, key=lambda k: sides[k]["ev"])
    other = "PUT" if best == "CALL" else "CALL"
    lot = nifty_lot_size()
    cb_best = contribs[best]
    top_idx = np.argsort(-np.abs(cb_best))[:5]
    drivers = [{"key": feat_names[i], "name": S1_FEATURES.get(feat_names[i], feat_names[i]),
                "impact": round(float(cb_best[i] * delta), 2), "val": round(float(x[i]), 2)}
               for i in top_idx if abs(cb_best[i]) > 1e-4]

    # Conviction score 0..100 based on calibrated EV above threshold & side separation
    ev_best = sides[best]["ev"]
    sep = ev_best - sides[other]["ev"]
    conviction = int(np.clip(50 + 18 * ev_best + 4 * sep, 5, 99))

    why = []
    in_time = S1_RULES["first_min"] <= tmin <= min(S1_RULES["last_min"], 370 - st["hold"]) and now.weekday() < 5
    if not in_time:
        why.append("entries only 9:20 - 3:10 PM")
    if ev_best < M["thr"]:
        why.append(f"expected {ev_best:+.2f} pts after costs (needs {M['thr']:+.2f})")
    if not M["gate"]["ok"]:
        why.append(M["gate"]["why"])

    latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    if "LATENCY" in globals():
        LATENCY.record("inference", latency_ms)
    return {
        "time": now.strftime("%H:%M:%S"), "bar": d.index[-1].strftime("%H:%M"), "confirmed": bool(confirmed),
        "price": round(px, 2), "regime": regime, "atr_pts": round(atr_pts, 1), "delta": round(delta, 3),
        "vwap": round(float(last_ex["avg"]), 1), "ema20": round(float(last_ex["e20"]), 1),
        "orh": None if np.isnan(last_ex["orh"]) else round(float(last_ex["orh"]), 1),
        "orl": None if np.isnan(last_ex["orl"]) else round(float(last_ex["orl"]), 1),
        "cost_pts": round(cost, 2), "cost_src": cost_src, "latency_ms": latency_ms, "thr": M["thr"],
        "next1": {"p_up": round(p_up, 3), "move_pts": round(md["move_x_atr"] * atr_pts, 1)},
        "setup": {"hold": st["hold"], "target_pts": round(T, 1), "stop_pts": round(S, 1),
                  "target_opt": round(delta * T, 1), "stop_opt": round(delta * S, 1),
                  "rr": round(st["tx"] / max(st["ts"], 0.1), 2)},
        "sides": sides, "best": best, "ev_best": ev_best, "ev_live": ev_best, "ev_rs_lot": round(ev_best * lot, 0),
        "conviction": conviction, "drivers": drivers,
        "signal": ("BUY " + best) if not why else "WAIT",
        "shadow": bool(in_time and ev_best >= M["thr"] and not M["gate"]["ok"]),
        "why": why,
    }


def s1_public(M: dict) -> dict:
    """What the page needs about the model (no weights)."""
    if not M or not M.get("ok"):
        return {"ok": False, "reason": (M or {}).get("reason", "training..."), "days": (M or {}).get("days", 0)}
    return {"ok": True, "version": M.get("version", S1_VERSION), "days": M["days"],
            "first": M["first"], "last": M["last"], "setup": M["setup"],
            "thr": M["thr"], "gate": M["gate"], "report": M["report"], "cost_pts": M["cost_pts"],
            "validation": M.get("validation"), "config_id": s1_config_fingerprint(M),
            "trained": M["trained"], "secs": M.get("secs"), "inputs": len(M["features"])}


# ---------------------------------------------------------------- practice scalps (STRICTLY RESEARCH-ONLY)
S1_PRACTICE = {
    "on": True,
    "research_only": True,   # Never an execution candidate; never influences capital or sizing
    "mode": "trend",         # "trend", "model", or "sniper"
    "min_ev": -1.5,
    "min_lean": 0.05,
    "room_x_cost": 2.0,
    "gap_min": 5,
    "tested": {
        "trend": "8-9 trades a day, 41% won, -1.65 option pts per trade (high-frequency trend stream)",
        "model": "model side after expected-profit check + 30-min/flow confirmation",
        "sniper": "positive-EV calibrated setups aligned with 30-min view or institutional money flow",
    },
}

S1_PAPER_RISK = {"daily_loss_pct": 2.0, "max_consecutive_losses": 3}


def s1_practice_check(R: dict, view30: str | None = None, flow_label: str | None = None,
                      last_entry: datetime | None = None, now: datetime | None = None) -> dict:
    """Should a PRACTICE scalp open now? Every check is listed with its numbers."""
    P = S1_PRACTICE
    now = now or datetime.now(IST)
    sd = R["sides"]
    mode = P.get("mode", "trend")
    trend = mode == "trend"
    model_side = "CALL" if sd["CALL"]["p_win"] >= sd["PUT"]["p_win"] else "PUT"
    best_ev_side = R.get("best", model_side)
    if trend:
        side = {"UP": "CALL", "DOWN": "PUT"}.get(R.get("regime"), model_side)
    elif mode == "sniper":
        side = best_ev_side
    else:
        side = model_side
    other = "PUT" if side == "CALL" else "CALL"
    lean = sd[side]["p_win"] - sd[other]["p_win"]
    hh, mm = (int(x) for x in R["bar"].split(":"))
    tmin = hh * 60 + mm - (9 * 60 + 15)
    room = 0.5 * R["next1"]["move_pts"] * np.sqrt(R["setup"]["hold"])
    if view30 in ("CALL", "PUT"):
        conf_ok, conf_txt = view30 == side, f"30-min view {view30}"
    elif flow_label and flow_label != "MIXED":
        fs = "CALL" if flow_label.startswith("BUYERS") else "PUT"
        conf_ok, conf_txt = fs == side, f"money flow {flow_label.lower()}"
    else:
        conf_ok, conf_txt = False, "no 30-min view or money-flow lean"
    gap = None if last_entry is None else (now - last_entry).total_seconds() / 60
    checks = [{"name": "time", "ok": S1_RULES["first_min"] <= tmin <= S1_RULES["last_min"], "detail": "9:20 AM - 3:10 PM"},
              {"name": "profit room", "ok": room >= P["room_x_cost"] * R["cost_pts"],
               "detail": f"normal {R['setup']['hold']}-min move pays {room:.1f} pts vs cost {R['cost_pts']:.1f}"}]
    if trend:
        checks += [
            {"name": "trend", "ok": R.get("regime") in ("UP", "DOWN"),
             "detail": f"market {R.get('regime')} -> {side}" if R.get("regime") in ("UP", "DOWN")
             else f"market {R.get('regime')} - no trend to follow"},
            {"name": "confirmation", "ok": conf_ok, "detail": conf_txt},
            {"name": "spacing", "ok": gap is None or gap >= P["gap_min"],
             "detail": "first today" if gap is None else f"{gap:.0f} min since last"},
            {"name": "expected profit", "ok": True, "info": True,
             "detail": f"{sd[side]['ev']:+.1f} pts, win {sd[side]['p_win'] * 100:.0f}% (shown, not a filter)"}]
    elif mode == "sniper":
        checks += [
            {"name": "positive EV", "ok": sd[side]["ev"] >= 0.0,
             "detail": f"{sd[side]['ev']:+.2f} pts after costs (needs +0.00)"},
            {"name": "confirmation", "ok": conf_ok, "detail": conf_txt},
            {"name": "spacing", "ok": gap is None or gap >= P["gap_min"],
             "detail": "first today" if gap is None else f"{gap:.0f} min since last"}]
    else:
        checks += [
            {"name": "expected profit", "ok": sd[side]["ev"] >= P["min_ev"],
             "detail": f"{sd[side]['ev']:+.1f} pts (needs {P['min_ev']:+.1f})"},
            {"name": "clear lean", "ok": lean >= P["min_lean"],
             "detail": f"{side} {sd[side]['p_win'] * 100:.0f}% vs {other} {sd[other]['p_win'] * 100:.0f}%"},
            {"name": "confirmation", "ok": conf_ok, "detail": conf_txt},
            {"name": "spacing", "ok": gap is None or gap >= P["gap_min"],
             "detail": "first today" if gap is None else f"{gap:.0f} min since last"}]
    return {"ok": all(c["ok"] for c in checks), "side": side, "time": R["bar"], "mode": mode, "checks": checks}


# ---------------------------------------------------------------- paper scalps
def s1_account() -> dict:
    """Paper scalping account: the bot's capital (Rs 1 lakh) and its option limits from config.py."""
    return {"capital": float(CFG.risk.capital), "risk_pct": float(CFG.options.max_risk_pct),
            "premium_pct": float(CFG.options.max_premium_pct), "lot": int(nifty_lot_size())}


def s1_size(stop_pts: float, cost: float, premium: float | None, delta: float = 0.5,
            capital: float | None = None, drawdown_pct: float | None = None) -> dict:
    """How many lots a scalp may use: loss at the stop <= risk_pct of capital AND premium paid
    <= premium_pct of capital, scaled down automatically when portfolio drawdown exceeds the cut threshold."""
    A = s1_account()
    cap = A["capital"] if capital is None else float(capital)
    dd_mult = drawdown_multiplier(drawdown_pct)
    lot = A["lot"]
    prem = float(premium) if premium and premium > 0 else float(M5_OPTION_RULES["premium"])
    risk_lot = (delta * abs(stop_pts) + cost) * lot
    by_risk = int(cap * A["risk_pct"] / 100 * dd_mult // risk_lot) if risk_lot > 0 else 0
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
        self.pos = {"kind": kind, "side": side, "sg": sg, "entry_time": entry_ts,
                    "entry": R["price"], "target": round(R["price"] + sg * st["target_pts"], 2),
                    "stop": init_stop, "init_stop": init_stop, "target_pts": st["target_pts"], "stop_pts": st["stop_pts"],
                    "exit_by": (now + timedelta(minutes=st["hold"])).strftime("%Y-%m-%d %H:%M:%S"),
                    "cost": R["cost_pts"], "regime": R["regime"], "delta": delta,
                    "ev": ev_val,
                    "lots": lots, "premium": prem_used, "used": used_rs, "risk_rs": risk_rs,
                    "config_id": config_id or R.get("config_id", ""),
                    "quality_score": quality_score if quality_score is not None else (R.get("quality") or {}).get("score"),
                    "valid": is_valid,
                    "mfe_pts": 0.0, "mae_pts": 0.0, "trailed": False, **fill_meta}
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
        return {k: P[k] for k in ("kind", "side", "entry_time", "entry", "target", "stop", "exit_by",
                                  "lots", "premium", "used", "risk_rs")} | {
            "init_stop": P.get("init_stop", P["stop"]), "trailed": bool(P.get("trailed", False)),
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
        self.pos = None
        self._sync_open_disk(0.0)
        return row

    def on_tick(self, price: float, now: datetime, delta: float = 0.5) -> dict | None:
        P = self.pos
        if not P or not price:
            return None
        sg = P["sg"]
        pts = sg * (price - P["entry"])
        P["mfe_pts"] = max(float(P.get("mfe_pts", 0.0)), pts)
        P["mae_pts"] = min(float(P.get("mae_pts", 0.0)), pts)

        # Smart trailing / breakeven profit-lock when enabled
        if self.trail and P.get("target_pts", 0) > 0:
            tgt_pts = float(P["target_pts"])
            use_d = float(P.get("delta", delta))
            be_buf = P["cost"] / max(use_d, 0.25) + 1.0
            if P["mfe_pts"] >= 0.65 * tgt_pts:
                # Lock breakeven + cost buffer, and trail 45% behind peak MFE once past 75% of target
                lock_pts = max(be_buf, P["mfe_pts"] - 0.45 * tgt_pts) if P["mfe_pts"] >= 0.75 * tgt_pts else be_buf
                new_stop = round(P["entry"] + sg * lock_pts, 2)
                if sg * (new_stop - P["stop"]) > 0:
                    P["stop"] = new_stop
                    P["trailed"] = True

        reason = None
        if sg * (price - P["target"]) >= 0:
            reason = "target"
        elif sg * (price - P["stop"]) <= 0:
            reason = "trail_stop" if P.get("trailed") and pts > 0 else "stop"
        elif now.strftime("%Y-%m-%d %H:%M:%S") >= P["exit_by"]:
            reason = "time"
        elif now.time() >= dtime(15, 25) and str(P.get("entry_time", ""))[11:19] < "15:25:00":
            reason = "market closing"
        if not reason:
            use_d_mtm = float(P.get("delta", delta))
            self._sync_open_disk(round((use_d_mtm * pts - P["cost"]) * s1_account()["lot"] * P["lots"], 0))
            return None
        return self.close_now(price, now, reason, delta)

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
        l = day_df["Low"].to_numpy(float)
        tp = (h + l + c) / 3.0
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
        self.last_gates = {"feed": feed_g, "quote": quote_g, "drift": drift_g, "quality": qual_g,
                           "portfolio": port_g, "kill_rules": kill_g}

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
                if self.paper.on_tick(self.last_px, now, (M or {}).get("delta", 0.5)):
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


def s1_text(M: dict, R: dict | None = None) -> str:
    """Plain-text report for the command line."""
    if not M.get("ok"):
        return "SCALP 1-MIN: " + M.get("reason", "not ready")
    rp, st = M["report"], M["setup"]
    val = M.get("validation") or {}
    bias = rp.get("bias_audit") or {}
    L = [f"SCALP 1-MIN  ({M['days']} days of 1-min history, {M['first']} .. {M['last']}, trained {M['trained']} in {M.get('secs', '?')}s)",
         f"setup     target {st['tx']} x ATR, stop {st['ts']} x ATR, max hold {st['hold']} min, "
         f"trade when expected >= {M['thr']:+.2f} option pts after costs ({M['cost_pts']} pts)",
         f"purged WF purge {val.get('purge_bars', 30)} bars, embargo {val.get('embargo_days', 0)} session(s), "
         f"{val.get('folds', '?')} folds | config {s1_config_fingerprint(M)}"]
    for name, k in (("selection", "selection"), ("untouched", "holdout")):
        s = rp[k]
        if s.get("trades"):
            pf = f", PF {s['profit_factor']}" if "profit_factor" in s else ""
            L.append(f"{name:<10}{s['days']} days: {s['trades']} trades ({s['per_day']}/day), win {s['win_pct']}%, "
                     f"{s['avg_pts']:+.2f} pts/trade{pf}, Rs {s['rs_per_day']:+,.0f}/day per lot")
        else:
            L.append(f"{name:<10}{s.get('days', 0)} days: no trades")
    if bias:
        ci = bias.get("holdout_ci95_pts", [0, 0])
        L.append(f"bias-audit {bias.get('n_trials', 48)} trials: DSR {bias.get('dsr_prob', 0):.3f}, "
                 f"PBO {bias.get('pbo_pct', 'n/a')}%, holdout 95% CI [{ci[0]:+.2f}, {ci[1]:+.2f}] pts/tr "
                 f"(P>0 = {bias.get('boot_prob_pos', 0):.2f})")
    fo = rp.get("forced") or {}
    if fo.get("trades"):
        L.append(f"anyway    trading the better side every time on untouched days: {fo['trades']} trades, "
                 f"win {fo['win_pct']}%, {fo['avg_pts']:+.2f} pts/trade, Rs {fo['rs_per_day']:+,.0f}/day per lot")
    dr = rp["direction"]
    if dr.get("acc") is not None:
        L.append(f"next 1 min right {dr['acc']}% (always-guess {dr['acc_base']}%), skill {dr['skill_pct']:+.2f}%")
    L.append(("by regime " if rp.get("regime_basis") != "anyway" else "anyway by regime ") + " | ".join(
        f"{r} {v.get('trades', 0)} tr {v.get('avg_pts', 0):+.2f}" for r, v in rp["by_regime"].items()))
    L.append("VERDICT   " + ("EDGE PROVEN - " if M["gate"]["ok"] else "NO TRADE - ") + M["gate"]["why"])
    if R:
        L.append(f"NOW {R['bar']}  {R['signal']}  ({R['best']} expected {R['ev_best']:+.2f} pts, conviction {R.get('conviction', 50)}%, "
                 f"next 1 min up {R['next1']['p_up'] * 100:.0f}%, regime {R['regime']}, {R.get('latency_ms', 0)} ms)")
    return "\n".join(L)


__all__ = [_k for _k in list(globals()) if not _k.startswith("__")]
