"""5-minute model: inputs, candle patterns, training and testing.

Part of the niftybot package - every module sees every name, exactly as when this
was one file (see niftybot/__init__.py)."""
from __future__ import annotations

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


# ---------------------------------------------------------------------------
# NIFTY 5-MINUTE DOWN-CHANCE (information only - never places trades)
# ---------------------------------------------------------------------------

M5_LOG = BASE_DIR / "nifty_5m_log.csv"
M5_FEATURES = {
    "r1": "last 5-min move",
    "r3": "move over last 15 min",
    "r6": "move over last 30 min",
    "r12": "move over last 60 min",
    "dist_e9": "distance from 5-min EMA9",
    "dist_e20": "distance from 5-min EMA20",
    "rsi": "5-min RSI",
    "range_pos": "position in today's high-low range",
    "day_ret": "change vs yesterday's close",
    "gap": "today's opening gap",
    "body": "last candle body (close vs open)",
    "volat": "recent 5-min volatility",
    "tod": "time of day",
    "tod2": "time of day (late-session effect)",
    "vix_r6": "India VIX change over 30 min",
    "bn_r3": "Bank Nifty move over 15 min",
    "bn_r6": "Bank Nifty move over 30 min",
    "rel_r6": "Bank Nifty vs Nifty over 30 min",
    "es_r6": "S&P 500 futures move over 30 min",
    "nq_r6": "Nasdaq futures move over 30 min",
    "crude_r6": "Brent crude move over 30 min",
    "inr_r6": "USD/INR move over 30 min",
}
M5_GLOBAL = {"es_r6": "es_fut", "nq_r6": "nq_fut", "crude_r6": "crude", "inr_r6": "usdinr"}

# Everything else Yahoo has as 5-min data. Each adds its 30-min move as a model input.
# A symbol Yahoo doesn't serve just drops out (its input stays 0 and gets no weight).
M5_EXTERNAL = {
    # India: sectors and breadth
    "^CNXIT": "Nifty IT", "^CNXAUTO": "Nifty Auto", "^CNXFMCG": "Nifty FMCG", "^CNXPHARMA": "Nifty Pharma",
    "^CNXMETAL": "Nifty Metal", "^CNXENERGY": "Nifty Energy", "^CNXREALTY": "Nifty Realty",
    "^CNXPSUBANK": "Nifty PSU Bank", "NIFTY_FIN_SERVICE.NS": "Nifty Fin Services",
    "^NSEMDCP50": "Nifty Midcap 50", "^BSESN": "Sensex",
    # Asia
    "^N225": "Nikkei", "^HSI": "Hang Seng", "000001.SS": "Shanghai", "^KS11": "KOSPI", "^TWII": "Taiwan",
    # Europe (open from about 1:30 PM IST)
    "^STOXX50E": "Euro Stoxx 50", "^GDAXI": "DAX", "^FTSE": "FTSE 100",
    # US futures and fear gauge
    "YM=F": "Dow futures", "RTY=F": "Russell futures", "^VIX": "US VIX",
    # commodities
    "CL=F": "WTI crude", "GC=F": "Gold", "SI=F": "Silver", "HG=F": "Copper", "NG=F": "Natural gas",
    # currencies and rates
    "DX-Y.NYB": "Dollar index", "JPY=X": "USD/JPY", "CNY=X": "USD/CNY", "EURUSD=X": "EUR/USD", "^TNX": "US 10y yield",
    # risk appetite
    "BTC-USD": "Bitcoin",
}
M5_HEAVYWEIGHTS = ["RELIANCE.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS", "TCS.NS", "BHARTIARTL.NS",
                   "LT.NS", "ITC.NS", "SBIN.NS", "AXISBANK.NS"]


def m5_ext_col(sym: str) -> str:
    return "x_" + "".join(ch if ch.isalnum() else "_" for ch in sym.lower()).strip("_")


def m5_labels() -> dict:
    lab = dict(M5_FEATURES)
    lab.update(M5_PATTERN_FEATURES)
    lab.update({m5_ext_col(k): f"{v} 30-min move" for k, v in M5_EXTERNAL.items()})
    lab["hw_breadth"] = "share of top-10 Nifty stocks up in 15 min"
    lab["hw_rel"] = "top-10 Nifty stocks vs Nifty over 15 min"
    return lab


_M5_EXT: dict = {"day": None, "data": {}, "t": 0.0}


def _split_download(raw: pd.DataFrame, syms: list[str]) -> dict:
    out = {}
    if raw is None or raw.empty:
        return out
    for sy in syms:
        try:
            d = raw[sy] if isinstance(raw.columns, pd.MultiIndex) else raw
            d = d[["Open", "High", "Low", "Close"]].dropna()
        except KeyError:
            continue
        if len(d):
            idx = d.index if d.index.tz is not None else d.index.tz_localize("UTC")
            d.index = idx.tz_convert(IST)
            out[sy] = d
    return out


def m5_load_external(feed) -> dict:
    """All extra markets in ONE batch download: 60 days once a day, then just today's candles
    on each reading (keeps Yahoo happy). Missing symbols are simply left out."""
    yf_ = getattr(feed, "yf", None)
    if yf_ is None:
        return {}
    syms = list(M5_EXTERNAL) + M5_HEAVYWEIGHTS
    today = today_ist()
    ylog = logging.getLogger("yfinance")
    old = ylog.level
    ylog.setLevel(logging.CRITICAL)
    try:
        if _M5_EXT["day"] != today:
            raw = yf_.download(syms, period="60d", interval="5m", group_by="ticker", threads=True,
                               progress=False, auto_adjust=True)
            got = _split_download(raw, syms)
            data = {}
            for sy in syms:                                   # add to / fall back on saved history
                m = hist5_merge(sy, got.get(sy))
                if m is not None:
                    data[sy] = m
            _M5_EXT.update(day=today, data=data, t=time.time())
        elif time.time() - _M5_EXT["t"] > 60:
            raw = yf_.download(syms, period="1d", interval="5m", group_by="ticker", threads=True,
                               progress=False, auto_adjust=True)
            for sy, d in _split_download(raw, syms).items():
                old_d = _M5_EXT["data"].get(sy)
                both = d if old_d is None else pd.concat([old_d, d])
                _M5_EXT["data"][sy] = both[~both.index.duplicated(keep="last")].sort_index()
            _M5_EXT["t"] = time.time()
    except Exception as e:
        log.warning("Extra 5-min markets unavailable: %s", e)
    finally:
        ylog.setLevel(old)
    return _M5_EXT["data"]


def m5_external_features(df: pd.DataFrame, ext: dict | None) -> pd.DataFrame:
    """30-min move of every extra market as of each Nifty candle, plus heavyweight breadth."""
    f = pd.DataFrame(index=df.index)
    ext = ext or {}

    def aligned(sy):
        d = ext.get(sy)
        if d is None or not len(d):
            return None
        c = d["Close"].sort_index()
        c = c[~c.index.duplicated(keep="last")]
        return c.reindex(df.index, method="ffill")

    for sy in M5_EXTERNAL:
        c = aligned(sy)
        f[m5_ext_col(sy)] = ((c / c.shift(6) - 1) * 100).fillna(0.0) if c is not None else 0.0
    day = pd.Series(df.index.date, index=df.index)
    r3n = (df["Close"].groupby(day).pct_change(3, fill_method=None) * 100).fillna(0.0)
    moves = []
    for sy in M5_HEAVYWEIGHTS:
        c = aligned(sy)
        if c is not None:
            moves.append((c.groupby(day).pct_change(3, fill_method=None) * 100).fillna(0.0))
    if moves:
        m = pd.concat(moves, axis=1)
        f["hw_breadth"] = (m > 0).mean(axis=1)
        f["hw_rel"] = m.mean(axis=1) - r3n
    else:
        f["hw_breadth"], f["hw_rel"] = 0.5, 0.0
    return f.replace([np.inf, -np.inf], 0.0).fillna(0.0)


M5_L2_GRID = (3.0, 30.0, 300.0, 3000.0)


def m5_fit(X: np.ndarray, y: np.ndarray, days: np.ndarray, grid=M5_L2_GRID) -> LogitModel:
    """Pick how hard to rein the model in, using ONLY the given (training) days:
    fit on all but the last 5 of them, score on those 5, keep the best, refit on all."""
    uniq = sorted(set(days))
    if len(uniq) < 10:
        return LogitModel(l2=100.0).fit(X, y)
    cut = uniq[-max(5, min(20, len(uniq) // 10))]
    tr, va = days < cut, days >= cut
    best, best_b = 100.0, np.inf
    for l2 in grid:
        p = LogitModel(l2=l2).fit(X[tr], y[tr]).predict(X[va])
        br = float(np.mean((p - y[va]) ** 2))
        if br < best_b:
            best, best_b = l2, br
    m = LogitModel(l2=best).fit(X, y)
    m.chosen_l2 = best
    return m


# ---- candle patterns & trading levels (5-min) ---------------------------------
M5_PATTERN_FEATURES = {
    "pat_engulf": "engulfing pattern (+bull / -bear)",
    "pat_hammer": "hammer (+) / shooting star (-)",
    "pat_doji": "doji (indecision)",
    "pat_marubozu": "marubozu (strong full-body candle, +/-)",
    "pat_inside": "inside bar",
    "pat_3": "three soldiers (+) / three crows (-)",
    "pat_star": "morning star (+) / evening star (-)",
    "pat_score": "all candle patterns combined",
    "lv_pdh": "distance to yesterday's high %",
    "lv_pdl": "distance to yesterday's low %",
    "lv_pdc": "distance to yesterday's close %",
    "lv_open": "distance to today's open %",
    "lv_orb": "opening-range breakout (+above / -below 9:15-9:30 range)",
    "lv_pivot": "distance to pivot point %",
    "lv_r1": "distance to R1 %",
    "lv_s1": "distance to S1 %",
    "lv_round": "distance to nearest 100 level %",
    "lv_dayavg": "distance to today's average price %",
    "ind_st": "Supertrend 10,3 (+up / -down)",
    "ind_bb": "Bollinger %B (0 = lower band, 1 = upper)",
    "ind_macd": "MACD histogram (5-min)",
    "ind_stoch": "Stochastic %K (14)",
}


def m5_patterns_levels(df: pd.DataFrame) -> pd.DataFrame:
    """Classic candle patterns and levels traders watch, per completed 5-min candle.
    Every value uses only that candle and earlier ones."""
    o, h, l, c = df["Open"], df["High"], df["Low"], df["Close"]
    day = pd.Series(df.index.date, index=df.index)
    rng = (h - l).replace(0, np.nan)
    body = (c - o)
    ab = body.abs()
    up_w = h - np.maximum(o, c)
    lo_w = np.minimum(o, c) - l
    bull, bear = body > 0, body < 0
    po, pc = o.shift(1), c.shift(1)
    same_day = day.eq(day.shift(1))
    f = pd.DataFrame(index=df.index)
    eng_b = bull & (pc < po) & (c >= po) & (o <= pc) & same_day
    eng_s = bear & (pc > po) & (c <= po) & (o >= pc) & same_day
    f["pat_engulf"] = eng_b.astype(int) - eng_s.astype(int)
    small = ab <= 0.35 * rng
    hammer = small & (lo_w >= 2 * ab) & (up_w <= 0.25 * rng)
    star = small & (up_w >= 2 * ab) & (lo_w <= 0.25 * rng)
    f["pat_hammer"] = hammer.astype(int) - star.astype(int)
    f["pat_doji"] = (ab <= 0.1 * rng).astype(int)
    f["pat_marubozu"] = ((ab >= 0.9 * rng) & bull).astype(int) - ((ab >= 0.9 * rng) & bear).astype(int)
    f["pat_inside"] = ((h <= h.shift(1)) & (l >= l.shift(1)) & same_day).astype(int)
    three_up = bull & bull.shift(1, fill_value=False) & bull.shift(2, fill_value=False) & (c > pc) & (pc > c.shift(2))
    three_dn = bear & bear.shift(1, fill_value=False) & bear.shift(2, fill_value=False) & (c < pc) & (pc < c.shift(2))
    f["pat_3"] = three_up.astype(int) - three_dn.astype(int)
    b2, b1 = body.shift(2), body.shift(1)
    r1 = rng.shift(1)
    morning = (b2 < 0) & (b1.abs() <= 0.3 * r1) & bull & (c > (o.shift(2) + c.shift(2)) / 2)
    evening = (b2 > 0) & (b1.abs() <= 0.3 * r1) & bear & (c < (o.shift(2) + c.shift(2)) / 2)
    f["pat_star"] = morning.astype(int) - evening.astype(int)
    f["pat_score"] = f[["pat_engulf", "pat_hammer", "pat_marubozu", "pat_3", "pat_star"]].sum(axis=1)
    # levels from yesterday and from today so far
    dh, dl, dc = h.groupby(day).max(), l.groupby(day).min(), c.groupby(day).last()
    pdh, pdl, pdc = day.map(dh.shift(1)), day.map(dl.shift(1)), day.map(dc.shift(1))
    pct = lambda lvl: ((c / lvl - 1) * 100).astype(float)
    f["lv_pdh"], f["lv_pdl"], f["lv_pdc"] = pct(pdh), pct(pdl), pct(pdc)
    f["lv_open"] = pct(day.map(o.groupby(day).first()))
    first3 = df.groupby(day).head(3)                                  # 9:15-9:30 opening range
    orh, orl = day.map(first3["High"].groupby(first3.index.date).max()), day.map(first3["Low"].groupby(first3.index.date).min())
    n_in_day = c.groupby(day).cumcount()
    orb = np.where(c > orh, 1, np.where(c < orl, -1, 0))
    f["lv_orb"] = np.where(n_in_day >= 2, orb, 0)                      # range known after the 3rd candle
    piv = (pdh + pdl + pdc) / 3
    f["lv_pivot"], f["lv_r1"], f["lv_s1"] = pct(piv), pct(2 * piv - pdl), pct(2 * piv - pdh)
    f["lv_round"] = ((c - (c / 100).round() * 100) / c * 100).astype(float)
    tp = (h + l + c) / 3
    f["lv_dayavg"] = pct(tp.groupby(day).cumsum() / (n_in_day + 1))
    # indicators
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr10 = tr.ewm(alpha=1 / 10, adjust=False).mean()
    mid = (h + l) / 2
    ub, lb = (mid + 3 * atr10).values, (mid - 3 * atr10).values
    cv = c.values
    fu, fl = ub.copy(), lb.copy()
    st = np.ones(len(cv))
    for i in range(1, len(cv)):
        fu[i] = ub[i] if (ub[i] < fu[i - 1] or cv[i - 1] > fu[i - 1]) else fu[i - 1]
        fl[i] = lb[i] if (lb[i] > fl[i - 1] or cv[i - 1] < fl[i - 1]) else fl[i - 1]
        st[i] = 1 if cv[i] > fu[i - 1] else -1 if cv[i] < fl[i - 1] else st[i - 1]
    f["ind_st"] = st
    m20, s20 = c.rolling(20).mean(), c.rolling(20).std()
    f["ind_bb"] = ((c - (m20 - 2 * s20)) / (4 * s20)).clip(-0.5, 1.5)
    macd_line = ema(c, 12) - ema(c, 26)
    f["ind_macd"] = (macd_line - ema(macd_line, 9)) / c * 100
    ll, hh = l.rolling(14).min(), h.rolling(14).max()
    f["ind_stoch"] = ((c - ll) / (hh - ll).replace(0, np.nan) * 100)
    fill = {"ind_bb": 0.5, "ind_stoch": 50.0}
    return f[list(M5_PATTERN_FEATURES)].replace([np.inf, -np.inf], np.nan).fillna(fill).fillna(0.0)


def m5_pattern_summary(df: pd.DataFrame, P: pd.DataFrame) -> dict:
    """What a trader would read off the chart right now."""
    r = P.iloc[-1]
    names = []
    pairs = (("pat_engulf", "Bullish engulfing", "Bearish engulfing"), ("pat_hammer", "Hammer", "Shooting star"),
             ("pat_marubozu", "Bullish marubozu", "Bearish marubozu"), ("pat_3", "Three white soldiers", "Three black crows"),
             ("pat_star", "Morning star", "Evening star"))
    for col, pos, neg in pairs:
        if r[col] > 0:
            names.append({"name": pos, "side": "CALL"})
        elif r[col] < 0:
            names.append({"name": neg, "side": "PUT"})
    if r["pat_doji"]:
        names.append({"name": "Doji", "side": "-"})
    if r["pat_inside"]:
        names.append({"name": "Inside bar", "side": "-"})
    c = float(df["Close"].iloc[-1])
    lv = lambda col: round(float(c / (1 + r[col] / 100)), 1)
    levels = [{"name": n, "price": lv(col), "dist_pct": round(float(r[col]), 2)}
              for n, col in (("Yesterday high", "lv_pdh"), ("Yesterday low", "lv_pdl"), ("Yesterday close", "lv_pdc"),
                             ("Today open", "lv_open"), ("Pivot", "lv_pivot"), ("R1", "lv_r1"), ("S1", "lv_s1"),
                             ("Day average", "lv_dayavg"))]
    levels.sort(key=lambda x: abs(x["dist_pct"]))
    orb = {1: "above opening range (bullish)", -1: "below opening range (bearish)", 0: "inside opening range"}[int(r["lv_orb"])]
    return {"patterns": names, "levels": levels[:6], "orb": orb,
            "supertrend": "UP" if r["ind_st"] > 0 else "DOWN", "bb": round(float(r["ind_bb"]), 2),
            "macd": "rising" if r["ind_macd"] > 0 else "falling", "stoch": round(float(r["ind_stoch"]), 0)}


def m5_completed(df: pd.DataFrame, now: datetime | None = None, minutes: int = 5) -> pd.DataFrame:
    """Drop the candle that is still forming."""
    now = now or datetime.now(IST)
    return df[df.index + pd.Timedelta(minutes=minutes) <= now]


def m5_features(df: pd.DataFrame, vix: pd.DataFrame | None = None,
                bank: pd.DataFrame | None = None, glob: dict | None = None,
                ext: dict | None = None) -> pd.DataFrame:
    """One row per completed 5-min candle; uses only that candle and earlier ones."""
    c = df["Close"]
    day = pd.Series(df.index.date, index=df.index)
    g = c.groupby(day)
    f = pd.DataFrame(index=df.index)
    for k, n in (("r1", 1), ("r3", 3), ("r6", 6), ("r12", 12)):
        f[k] = (g.pct_change(n, fill_method=None) * 100).fillna(0.0)          # within the day: no overnight gap
    f["dist_e9"] = (c / ema(c, 9) - 1) * 100
    f["dist_e20"] = (c / ema(c, 20) - 1) * 100
    f["rsi"] = rsi(c, 14).fillna(50.0)
    hi = df["High"].groupby(day).cummax()
    lo = df["Low"].groupby(day).cummin()
    rng = (hi - lo).replace(0, np.nan)
    f["range_pos"] = ((c - lo) / rng).fillna(0.5)
    day_close = c.groupby(day).last()
    prev_close = day.map(day_close.shift(1))
    day_open = day.map(df["Open"].groupby(day).first())
    f["day_ret"] = ((c / prev_close - 1) * 100).fillna(0.0)
    f["gap"] = ((day_open / prev_close - 1) * 100).fillna(0.0)
    hl = (df["High"] - df["Low"]).replace(0, np.nan)
    f["body"] = ((c - df["Open"]) / hl).fillna(0.0)
    f["volat"] = f["r1"].rolling(12, min_periods=3).std().fillna(0.0)
    mins = (df.index.hour * 60 + df.index.minute - (9 * 60 + 15)) / 375.0
    f["tod"] = mins
    f["tod2"] = mins ** 2
    if vix is not None and len(vix):
        v = vix["Close"].reindex(df.index, method="ffill")
        f["vix_r6"] = (v.groupby(day).pct_change(6, fill_method=None) * 100).fillna(0.0)
    else:
        f["vix_r6"] = 0.0
    if bank is not None and len(bank):
        bc = bank["Close"].reindex(df.index, method="ffill")
        bg = bc.groupby(day)
        f["bn_r3"] = (bg.pct_change(3, fill_method=None) * 100).fillna(0.0)
        f["bn_r6"] = (bg.pct_change(6, fill_method=None) * 100).fillna(0.0)
        f["rel_r6"] = f["bn_r6"] - f["r6"]
    else:
        f["bn_r3"] = f["bn_r6"] = f["rel_r6"] = 0.0
    for col, key in M5_GLOBAL.items():          # 24-hour markets: value as of each Nifty candle
        g_df = (glob or {}).get(key)
        if g_df is not None and len(g_df):
            gc = g_df["Close"].sort_index()
            gc = gc[~gc.index.duplicated(keep="last")].reindex(df.index, method="ffill")
            f[col] = ((gc / gc.shift(6) - 1) * 100).fillna(0.0)
        else:
            f[col] = 0.0
    base = pd.concat([f[list(M5_FEATURES)], m5_patterns_levels(df)], axis=1)
    if ext is None:
        return base
    return pd.concat([base, m5_external_features(df, ext)], axis=1).replace([np.inf, -np.inf], 0.0).fillna(0.0)


def m5_targets(df: pd.DataFrame, horizon: int) -> pd.Series:
    """1 if the close `horizon` candles later (same day) is LOWER than this close, else 0.
    NaN where the horizon runs past the day's end."""
    c = df["Close"]
    day = pd.Series(df.index.date, index=df.index)
    fut = c.groupby(day).shift(-horizon)
    y = (fut < c).astype(float)
    y[fut.isna()] = np.nan
    return y


class LogitModel:
    """Plain L2-regularised logistic regression (numpy only), on standardised features."""

    def __init__(self, l2: float = 1.0):
        self.l2, self.mu, self.sd, self.w = l2, None, None, None

    def fit(self, X: np.ndarray, y: np.ndarray, iters: int = 25):
        self.mu, self.sd = X.mean(0), X.std(0)
        self.sd[self.sd == 0] = 1.0
        Z = np.c_[np.ones(len(X)), (X - self.mu) / self.sd]
        w = np.zeros(Z.shape[1])
        reg = np.eye(Z.shape[1]) * self.l2
        reg[0, 0] = 0.0
        for _ in range(iters):                                 # Newton / IRLS
            p = 1 / (1 + np.exp(-np.clip(Z @ w, -30, 30)))
            grad = Z.T @ (p - y) + reg @ w
            H = (Z * (p * (1 - p))[:, None]).T @ Z + reg
            step = np.linalg.solve(H, grad)
            w -= step
            if np.abs(step).max() < 1e-6:
                break
        self.w = w
        return self

    def z(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mu) / self.sd

    def predict(self, X: np.ndarray) -> np.ndarray:
        Z = np.c_[np.ones(len(X)), self.z(X)]
        return 1 / (1 + np.exp(-np.clip(Z @ self.w, -30, 30)))

    def drivers(self, x: np.ndarray, names: list[str], top: int = 4) -> list[tuple[str, float]]:
        """Which inputs push THIS reading towards 'down' (+) or 'up' (-), in log-odds."""
        contrib = self.w[1:] * self.z(x.reshape(1, -1))[0]
        order = np.argsort(-np.abs(contrib))[:top]
        return [(names[i], float(contrib[i])) for i in order]


def m5_folds(dates: np.ndarray, min_train_days: int | None = None, max_folds: int = 40):
    """Walk-forward test blocks: train on every earlier day, test on the next block of days.
    One day per block for short histories; bigger blocks for long ones (keeps it fast)."""
    uniq = np.array(sorted(set(dates)))
    pos = {d: i for i, d in enumerate(uniq)}
    di = np.array([pos[d] for d in dates])
    n = len(uniq)
    start = min_train_days if min_train_days is not None else (20 if n < 120 else 60)
    if n <= start:
        return di, []
    block = max(1, int(np.ceil((n - start) / max_folds)))
    return di, [(k, min(n, k + block)) for k in range(start, n, block)]


def m5_evaluate(F: pd.DataFrame, y: pd.Series, min_train_days: int | None = None,
                moves: pd.Series | None = None) -> dict:
    """Walk-forward: train on all earlier days, predict the next block of unseen days, repeat.
    Returns honest out-of-sample skill numbers."""
    ok = y.notna()
    F, y = F[ok], y[ok]
    X, Y = F.values, y.values
    MV = moves.reindex(F.index).values if moves is not None else None
    dates = np.array(F.index.date)
    di, folds = m5_folds(dates, min_train_days)
    preds, acts, mvs = [], [], []
    for k0, k1 in folds:
        tr, te = di < k0, (di >= k0) & (di < k1)
        if tr.sum() < 200 or te.sum() == 0:
            continue
        m = m5_fit(X[tr], Y[tr], di[tr])
        preds.append(m.predict(X[te]))
        acts.append(Y[te])
        if MV is not None:
            mvs.append(MV[te])
    if not preds:
        return {"n": 0}
    p, a = np.concatenate(preds), np.concatenate(acts)
    base = float(np.mean(y.values[: max(1, len(y) - len(a))]))        # down-rate known beforehand
    out = {"n": int(len(a)), "days": int(len(set(dates[-len(a):]))), "down_rate": float(a.mean()),
           "acc": float(((p >= 0.5) == (a == 1)).mean()),
           "acc_base": float(max(a.mean(), 1 - a.mean())),
           "brier": float(np.mean((p - a) ** 2)),
           "brier_base": float(np.mean((base - a) ** 2))}
    out["skill_pct"] = (1 - out["brier"] / out["brier_base"]) * 100 if out["brier_base"] else 0.0
    buckets = []
    for lo, hi in ((0.0, 0.45), (0.45, 0.55), (0.55, 1.01)):
        sel = (p >= lo) & (p < hi)
        if sel.sum():
            buckets.append({"range": f"{lo * 100:.0f}-{min(hi, 1) * 100:.0f}%", "n": int(sel.sum()),
                            "said": float(p[sel].mean()), "actual": float(a[sel].mean())})
    out["buckets"] = buckets
    out["cal"] = m5_calibrator(p, a)
    if mvs:
        out["signal"] = m5_signal_pnl(p, np.concatenate(mvs))
    return out


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def m5_calibrator(p: np.ndarray, a: np.ndarray) -> tuple[float, float]:
    """Fit actual ~ sigmoid(c0 + c1 * logit(p)) on OUT-OF-SAMPLE predictions. If the model
    has no skill, c1 comes out near 0 and every adjusted % sits near the real base rate."""
    m = LogitModel(l2=5.0).fit(_logit(p).reshape(-1, 1), a)
    c1 = max(0.0, float(m.w[1] / m.sd[0]))               # never flip the direction
    c0 = float(m.w[0] - m.w[1] * m.mu[0] / m.sd[0]) if c1 > 0 else float(_logit(a.mean()))
    return c0, c1


def m5_apply_cal(p: float, cal: tuple[float, float] | None) -> float:
    if not cal:
        return p
    c0, c1 = cal
    return float(1 / (1 + np.exp(-(c0 + c1 * _logit(p)))))


# ---- size of the next move (much more predictable than its direction) --------
def m5_size_frame(df: pd.DataFrame, F: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Inputs and target for 'how big is the next 5-min move' (absolute %, any direction)."""
    day = pd.Series(df.index.date, index=df.index)
    absr = F["r1"].abs()
    slot = pd.Series(df.index.strftime("%H:%M"), index=df.index)
    # average move at each time of day, from EARLIER days only
    slot_hist = absr.groupby(slot).transform(lambda x: x.shift(1).expanding().mean())
    X = pd.DataFrame({
        "recent": absr.groupby(day).transform(lambda x: x.rolling(12, min_periods=1).mean()),
        "last": absr,
        "slot_next": slot_hist.groupby(day).shift(-1),     # typical size of the NEXT slot
        "vix_abs": F["vix_r6"].abs(),
        "gap_abs": F["gap"].abs(),
    }, index=df.index)
    if pd.isna(X["slot_next"].iloc[-1]):                  # live row: next candle not here yet
        nxt = (df.index[-1] + pd.Timedelta(minutes=5)).strftime("%H:%M")
        earlier = (slot == nxt) & (day < day.iloc[-1])
        X.iloc[-1, X.columns.get_loc("slot_next")] = absr[earlier].mean() if earlier.any() else absr.mean()
    y = absr.groupby(day).shift(-1)
    return X, y


def m5_size_eval(X: pd.DataFrame, y: pd.Series, min_train_days: int | None = None) -> dict:
    """Walk-forward by day for the move-size forecast; also measures the 70 % band."""
    ok = X.notna().all(axis=1) & y.notna()
    X, y = X[ok], y[ok]
    di, folds = m5_folds(np.array(X.index.date), min_train_days)
    pr, ac, inb = [], [], []
    for k0, k1 in folds:
        tr, te = di < k0, (di >= k0) & (di < k1)
        if tr.sum() < 200 or te.sum() == 0:
            continue
        coef, q70 = _size_fit(X.values[tr], y.values[tr])
        pred = np.c_[np.ones(te.sum()), X.values[te]] @ coef
        pr.append(pred)
        ac.append(y.values[te])
        inb.append(y.values[te] <= q70 * pred)
    if not pr:
        return {"n": 0}
    p, a, b_ = np.concatenate(pr), np.concatenate(ac), np.concatenate(inb)
    naive = float(np.mean(y.values[: max(1, len(y) - len(a))]))
    return {"n": int(len(a)), "days": len(set(np.array(X.index.date)[-len(a):])), "corr": float(np.corrcoef(p, a)[0, 1]),
            "mae": float(np.mean(np.abs(p - a))), "mae_naive": float(np.mean(np.abs(naive - a))),
            "band_hit": float(b_.mean() * 100)}


def _size_fit(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    A = np.c_[np.ones(len(X)), X]
    coef = np.linalg.lstsq(A.T @ A + np.eye(A.shape[1]) * 1e-3, A.T @ y, rcond=None)[0]
    pred = np.maximum(A @ coef, 1e-4)
    q70 = float(np.quantile(y / pred, 0.70))
    return coef, q70


def m5_signal_pnl(p_down: np.ndarray, move_pts: np.ndarray, min_edge: float = 0.05,
                  delta: float = 0.5, cost_pts: float | None = None) -> dict:
    """What following the CALL/PUT lean would have made on UNSEEN days: an at-the-money option
    (about half of Nifty's move) bought whenever the chance was min_edge away from 50%, held 30 min."""
    cost = M5_OPTION_COST_PTS() if cost_pts is None else cost_pts
    ok = ~np.isnan(move_pts)
    p, mv = p_down[ok], move_pts[ok]
    sel = np.abs(p - 0.5) >= min_edge
    if sel.sum() == 0:
        return {"trades": 0}
    side = np.where(p[sel] < 0.5, 1.0, -1.0)                 # CALL when the model says up
    pts = delta * side * mv[sel] - cost
    return {"trades": int(sel.sum()), "win_pct": round(float(np.mean(pts > 0) * 100), 1),
            "avg_pts": round(float(pts.mean()), 2), "gross_pts": round(float((pts + cost).mean()), 2),
            "cost_pts": round(float(cost), 2)}


M5_GLOBAL_COLS = set(M5_GLOBAL)
M5_CORE = [c for c in M5_FEATURES if c not in M5_GLOBAL_COLS] + list(M5_PATTERN_FEATURES)
_M5_MODELS: dict = {}


def _m5_key(kind: str, h: int, F: pd.DataFrame) -> str:
    sig = hashlib.sha1(("|".join(F.columns) + f"|{len(F)}|{F.index[0]}").encode()).hexdigest()[:10]
    return f"{today_ist()}|{kind}|h{h}|{sig}"


def m5_eval_cached(kind: str, h: int, F: pd.DataFrame, y: pd.Series, moves: pd.Series | None = None) -> dict:
    """Walk-forward test, run once a day per model and saved to disk so restarts are instant."""
    path = HIST5_DIR / "eval_cache.json"
    key = _m5_key(kind, h, F)
    try:
        cache = json.loads(path.read_text()) if path.exists() else {}
    except Exception:
        cache = {}
    if key in cache and (moves is None or "signal" in cache[key]):
        ev = cache[key]
        ev["cal"] = tuple(ev["cal"]) if ev.get("cal") else None
        return ev
    ev = m5_evaluate(F, y, moves=moves)
    today = str(today_ist())
    cache = {k: v for k, v in cache.items() if k.startswith(today)}      # keep today's only
    cache[key] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in ev.items()}
    try:
        HIST5_DIR.mkdir(exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(cache, default=float))
        os.replace(tmp, path)
    except Exception as e:
        log.warning("Could not save model test results: %s", e)
    return ev


def m5_model_cached(kind: str, h: int, F: pd.DataFrame, y: pd.Series) -> LogitModel:
    key = _m5_key(kind, h, F)
    m = _M5_MODELS.get(key)
    if m is None:
        ok = y.notna().values
        m = m5_fit(F.values[ok], y.values[ok], np.array(F.index.date)[ok])
        for k in [k for k in _M5_MODELS if not k.startswith(str(today_ist()))]:
            del _M5_MODELS[k]
        _M5_MODELS[key] = m
    return m


def m5_verdict(ev: dict) -> str:
    if ev.get("n", 0) < 300:
        return "NOT ENOUGH HISTORY to judge - treat every % as a guess"
    s = ev["skill_pct"]
    if s < 0.5:
        return "NO REAL SKILL on unseen days - these % are about as good as a coin flip"
    if s < 2:
        return "SLIGHT skill on unseen days - small edge, often wrong"
    return "SOME skill on unseen days - still wrong often; never trade on it alone"


__all__ = [_k for _k in list(globals()) if not _k.startswith("__")]
