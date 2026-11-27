"""Technical indicators.

Part of the niftybot package - every module sees every name, exactly as when this
was one file (see niftybot/__init__.py)."""
from __future__ import annotations

from .config import *  # noqa: F401,F403
from .logs import *  # noqa: F401,F403


# ---------------------------------------------------------------------------
# INDICATORS (pure pandas, no TA-lib needed)
# ---------------------------------------------------------------------------


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    out = out.where(dn != 0, 100.0)               # only gains -> 100
    out = out.where((up != 0) | (dn != 0), 50.0)  # completely flat -> 50, not 100
    return out.fillna(50.0)                        # first candle has no change yet


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["Close"].shift()
    tr = pd.concat(
        [df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1
    ).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def adx(df: pd.DataFrame, n: int = 14) -> pd.Series:
    up = df["High"].diff()
    dn = -df["Low"].diff()
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    a = atr(df, n)
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / a
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1 / n, adjust=False).mean() / a
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean().fillna(0)


def macd(close: pd.Series, f: int = 12, s: int = 26, sig: int = 9):
    line = ema(close, f) - ema(close, s)
    signal = ema(line, sig)
    return line, signal, line - signal


def add_indicators(df: pd.DataFrame, nifty_close: pd.Series | None = None,
                   sf: StockFilters = CFG.stock) -> pd.DataFrame:
    df = df.copy()
    df["ema_fast"] = ema(df["Close"], sf.ema_fast)
    df["ema_mid"] = ema(df["Close"], sf.ema_mid)
    df["ema_slow"] = ema(df["Close"], sf.ema_slow)
    df["rsi"] = rsi(df["Close"], sf.rsi_period)
    df["adx"] = adx(df)
    df["atr_pct"] = atr(df) / df["Close"] * 100
    df["macd"], df["macd_sig"], df["macd_hist"] = macd(df["Close"])
    df["vol_avg"] = df["Volume"].rolling(20).mean().shift(1)
    df["prior_high"] = df["High"].rolling(sf.breakout_lookback).max().shift(1)
    df["turnover_cr"] = (df["Close"] * df["Volume"]).rolling(20).mean() / 1e7
    if nifty_close is not None:
        n = nifty_close.reindex(df.index).ffill()
        df["rs"] = (df["Close"].ffill().pct_change(sf.rs_days, fill_method=None)
                    - n.pct_change(sf.rs_days, fill_method=None)) * 100
    else:
        df["rs"] = np.nan
    return df


def bs_price(S: float, K: float, T: float, r: float, sigma: float, kind: str) -> float:
    """Black-Scholes premium; used only when NSE option prices are unavailable."""
    from math import log, sqrt, exp, erf
    N = lambda x: 0.5 * (1 + erf(x / sqrt(2)))
    if T <= 0 or sigma <= 0:
        return max(0.0, S - K) if kind == "CE" else max(0.0, K - S)
    d1 = (log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)
    if kind == "CE":
        return S * N(d1) - K * exp(-r * T) * N(d2)
    return K * exp(-r * T) * N(-d2) - S * N(-d1)


def implied_vol(price: float, S: float, K: float, T: float, r: float, kind: str) -> float | None:
    """The volatility at which Black-Scholes gives this market price (bisection); None if impossible."""
    if not price or price <= 0 or T <= 0 or S <= 0:
        return None
    intrinsic = max(0.0, S - K) if kind == "CE" else max(0.0, K - S)
    if price <= intrinsic:
        return None
    lo, hi = 0.005, 3.0
    if bs_price(S, K, T, r, hi, kind) < price:
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        if bs_price(S, K, T, r, mid, kind) < price:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


__all__ = [_k for _k in list(globals()) if not _k.startswith("__")]
