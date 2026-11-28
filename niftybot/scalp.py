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


__all__ = [_k for _k in list(globals()) if not _k.startswith("__")]
