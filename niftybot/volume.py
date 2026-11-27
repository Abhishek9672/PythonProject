"""Price-volume action for Nifty. The index has no volume of its own, so volume comes from its
heaviest stocks, measured as rupee turnover (price x shares), which stays comparable across
stock splits and bonus issues.

Inputs built from it (all compare volume with the SAME time of day on the previous 20 days,
because volume is always high at the open and close):
    relative volume now / last 3 / last 6 candles / day so far, buying vs selling volume
    (turnover on up-moves minus down-moves), share of turnover above each stock's own VWAP,
    distance from VWAP, volume spike, move x volume, move per unit of volume (absorption),
    price-volume divergence.

`vol_test` answers one question honestly: do these inputs improve the 5-min, 30-min and
1-minute scalp predictions on days the models never saw, after real costs?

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
from .intraday_model import *  # noqa: F401,F403
from .history5m import *  # noqa: F401,F403
from .intraday_view import *  # noqa: F401,F403
from .news import *  # noqa: F401,F403
from .advisor import *  # noqa: F401,F403
from .overnight import *  # noqa: F401,F403
from .livefeed import *  # noqa: F401,F403
from .optionchain import *  # noqa: F401,F403
from .scalp import *  # noqa: F401,F403


VOL_DIR = BASE_DIR / "history_vol"
# 15 heaviest Nifty stocks (about 60% of the index). ISINs are a fallback - the current
# instrument keys come from Upstox's public instrument list when it can be reached.
VOL_BASKET = {"RELIANCE": "INE002A01018", "HDFCBANK": "INE040A01034", "ICICIBANK": "INE090A01021",
              "INFY": "INE009A01021", "BHARTIARTL": "INE397D01024", "LT": "INE018A01030", "ITC": "INE154A01025",
              "TCS": "INE467B01029", "AXISBANK": "INE238A01034", "KOTAKBANK": "INE237A01028",
              "SBIN": "INE062A01020", "M&M": "INE101A01026", "BAJFINANCE": "INE296A01032",
              "HINDUNILVR": "INE030A01027", "SUNPHARMA": "INE044A01036"}
UPSTOX_MASTER_URL = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"
VOL_FEATURES = {
    "v_rvol1": "volume of this candle vs same time on past 20 days (log)",
    "v_rvol3": "volume of last 3 candles vs normal (log)", "v_rvol6": "volume of last 6 candles vs normal (log)",
    "v_day": "volume so far today vs normal (log)",
    "v_flow1": "buying minus selling volume, this candle (-1..1)", "v_flow3": "buying minus selling volume, last 3",
    "v_flow6": "buying minus selling volume, last 6",
    "v_vwap_breadth": "share of turnover in stocks above their VWAP (-0.5..0.5)",
    "v_vwap_dist": "average distance of the heavyweights from their VWAP (%)",
    "v_spike": "volume spike (2.5x normal or more)", "v_move_x_vol": "Nifty move x relative volume",
    "v_absorb": "Nifty move per unit of volume (big volume, small move = absorption)",
    "v_diverge": "price move against volume trend (up on falling volume = negative)",
}


# ---------------------------------------------------------------- download
def upstox_equity_keys(symbols=None, getter=None) -> dict:
    """Trading symbol -> Upstox instrument key, from Upstox's public instrument list (cached a week).
    Falls back to the ISINs above."""
    symbols = list(symbols or VOL_BASKET)
    out = {s: "NSE_EQ|" + VOL_BASKET[s] for s in symbols if s in VOL_BASKET}
    cache = VOL_DIR / "upstox_keys.json"
    if cache.exists():
        try:
            c = json.loads(cache.read_text())
            if time.time() - c.get("t", 0) < 7 * 86400 and all(s in c["keys"] for s in symbols):
                return {s: c["keys"][s] for s in symbols}
        except Exception as e:
            log.warning("Upstox key cache unreadable (%s) - refreshing", e)
    try:
        if getter is not None:
            rows = getter(UPSTOX_MASTER_URL)
        else:
            import gzip
            import requests
            r = requests.get(UPSTOX_MASTER_URL, timeout=30)
            r.raise_for_status()
            rows = json.loads(gzip.decompress(r.content))
        found = {}
        for x in rows or []:
            if x.get("segment") == "NSE_EQ" and x.get("instrument_type") in ("EQ", None) \
                    and x.get("trading_symbol") in symbols and x.get("instrument_key"):
                found[x["trading_symbol"]] = x["instrument_key"]
        out.update(found)
        VOL_DIR.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({"t": time.time(), "keys": out}))
    except Exception as e:
        log.info("Upstox instrument list unavailable (%s) - using built-in ISINs", e)
    return out


def upstox_candles_v(key: str, start: date, end: date, getter=None, minutes: int = 5) -> pd.DataFrame:
    """Like upstox_candles_5m but keeps volume."""
    from urllib.parse import quote
    url = (f"https://api.upstox.com/v3/historical-candle/{quote(key, safe='')}/minutes/{int(minutes)}/"
           f"{end:%Y-%m-%d}/{start:%Y-%m-%d}")
    if getter is not None:
        js = getter(url)
    else:
        import requests
        headers = {"Accept": "application/json"}
        if os.getenv("UPSTOX_ACCESS_TOKEN"):
            headers["Authorization"] = "Bearer " + os.getenv("UPSTOX_ACCESS_TOKEN")
        r = requests.get(url, headers=headers, timeout=20)
        if r.status_code in (401, 403):
            raise PermissionError(f"Upstox wants a login (HTTP {r.status_code}) - set UPSTOX_ACCESS_TOKEN")
        r.raise_for_status()
        js = r.json()
    rows = ((js or {}).get("data") or {}).get("candles") or []
    cols = ["Open", "High", "Low", "Close", "Volume"]
    if not rows:
        return pd.DataFrame(columns=cols)
    d = pd.DataFrame([x[:6] for x in rows], columns=["t"] + cols)
    d.index = pd.to_datetime(d["t"], utc=True).dt.tz_convert(IST)
    return d[cols].astype(float).sort_index()


def vol_path(sym: str, minutes: int = 5) -> Path:
    return VOL_DIR / f"{''.join(ch if ch.isalnum() else '_' for ch in sym)}_{minutes}m.csv"


_VOL_MEM: dict = {}


def vol_load(sym: str, minutes: int = 5) -> pd.DataFrame | None:
    p = vol_path(sym, minutes)
    if not p.exists():
        return None
    st = p.stat()
    sig = (str(p), st.st_mtime_ns, st.st_size)
    hit = _VOL_MEM.get(sig)
    if hit is not None:
        return hit.copy()
    cdir = p.parent / ".fastcache"
    bpath = cdir / (p.stem + ".npz")
    cols = ["Open", "High", "Low", "Close", "Volume"]
    if bpath.exists():
        try:
            with np.load(bpath) as z:
                if int(z["mtime"]) == st.st_mtime_ns and int(z["size"]) == st.st_size:
                    idx = pd.DatetimeIndex(z["ts"], tz="UTC").tz_convert(IST)
                    out = pd.DataFrame(z["vals"], index=idx, columns=cols)
                    if len(_VOL_MEM) > 40:
                        _VOL_MEM.clear()
                    _VOL_MEM[sig] = out
                    return out.copy()
        except Exception as e:
            log.warning("Fast volume cache %s unreadable (%s) - reloading CSV", bpath.name, e)
    d = pd.read_csv(p, index_col=0)
    d.index = pd.to_datetime(d.index, utc=True).tz_convert(IST)
    out = d.astype(float)
    if len(out) >= 3000 and list(out.columns) == cols:
        try:
            cdir.mkdir(parents=True, exist_ok=True)
            tmp = cdir / f"{p.stem}.{os.getpid()}.tmp.npz"
            np.savez(tmp, mtime=st.st_mtime_ns, size=st.st_size,
                     ts=out.index.tz_convert("UTC").asi8, vals=out.to_numpy(np.float64))
            os.replace(tmp, bpath)
        except Exception as e:
            log.warning("Could not write fast volume cache %s: %s", bpath.name, e)
    if len(_VOL_MEM) > 40:
        _VOL_MEM.clear()
    _VOL_MEM[sig] = out
    return out.copy()


def vol_merge(sym: str, new: pd.DataFrame | None, minutes: int = 5) -> pd.DataFrame | None:
    old = vol_load(sym, minutes)
    parts = [x for x in (old, new) if x is not None and len(x)]
    if not parts:
        return old
    d = pd.concat(parts)
    d = d[~d.index.duplicated(keep="last")].sort_index()
    days = sorted(set(d.index.date))
    if len(days) > HIST5_MAX_DAYS:
        d = d[d.index.date >= days[-HIST5_MAX_DAYS]]
    VOL_DIR.mkdir(parents=True, exist_ok=True)
    tmp = vol_path(sym, minutes).with_suffix(".tmp")
    d.to_csv(tmp)
    os.replace(tmp, vol_path(sym, minutes))
    return d


def vol_backfill(years: float = 5.0, minutes: int = 5, getter=None, pause: float = 0.2,
                 progress=None, symbols=None) -> dict:
    """Month by month, the basket's candles with volume (Upstox, from Jan 2022). Skips months
    already saved, so it can be stopped and re-run."""
    progress = progress or (lambda m: None)
    keys = upstox_equity_keys(symbols, getter)
    end = today_ist()
    first = max(date(2022, 1, 1), end - timedelta(days=int(365 * years)))
    out = {}
    for n, (sym, key) in enumerate(keys.items(), 1):
        have = vol_load(sym, minutes)
        have_days = set(have.index.date) if have is not None else set()
        parts, t1 = [], end
        while t1 >= first:
            t0 = max(first, t1 - timedelta(days=28))
            wk = [t0 + timedelta(days=i) for i in range((t1 - t0).days + 1)]
            wk = [x for x in wk if x.weekday() < 5]
            saved = sum(x in have_days for x in wk) >= 0.8 * len(wk) if wk else True
            if not saved or t1 >= end - timedelta(days=3):          # months already saved are skipped
                try:
                    parts.append(upstox_candles_v(key, t0, t1, getter, minutes))
                except PermissionError:
                    raise
                except Exception as e:
                    log.info("volume %s %s..%s failed: %s", sym, t0, t1, e)
                if getter is None:
                    time.sleep(pause)
            t1 = t0 - timedelta(days=1)
        got = pd.concat([p for p in parts if len(p)]) if any(len(p) for p in parts) else None
        merged = vol_merge(sym, got, minutes)
        out[sym] = 0 if merged is None else len(set(merged.index.date))
        progress(f"{n}/{len(keys)} {sym}: {out[sym]} days")
    return out


def vol_basket(minutes: int = 5) -> dict:
    """Saved basket candles, regular session only."""
    out = {}
    for s in VOL_BASKET:
        d = vol_load(s, minutes)
        if d is not None and len(d):
            t = d.index.hour * 60 + d.index.minute
            out[s] = d[(t >= 555) & (t <= 929)]
    return out


# ---------------------------------------------------------------- features
def _within_day_roll(s: pd.Series, day: np.ndarray, n: int) -> pd.Series:
    return s.groupby(day).transform(lambda x: x.rolling(n, min_periods=1).sum())


def vol_features(nifty: pd.DataFrame, stocks: dict, lookback: int = 20, min_share: float = 0.6) -> pd.DataFrame:
    """Price-volume inputs on the Nifty candle index (same bar size as the stock candles).
    Each row uses only that candle and earlier ones; 'normal' volume is the average at the
    same time of day over the previous `lookback` days (never today)."""
    idx = nifty.index
    day = np.asarray(idx.date)
    out = pd.DataFrame(index=idx)
    if not stocks:
        for k in VOL_FEATURES:
            out[k] = 0.0
        out["v_ok"] = 0.0
        return out
    TO, SG, VW, AB = {}, {}, {}, {}
    for s, d in stocks.items():
        d = d[~d.index.duplicated(keep="last")]
        dd = pd.Series(d.index.date, index=d.index)
        c, v = d["Close"], d["Volume"].clip(lower=0)
        to = c * v
        prev = c.groupby(dd).shift(1)
        sg = np.sign((c - prev).fillna(c - d["Open"]))
        tp = (d["High"] + d["Low"] + c) / 3
        cv = v.groupby(dd).cumsum()
        vwap = (tp * v).groupby(dd).cumsum() / cv.replace(0, np.nan)
        TO[s], SG[s] = to.reindex(idx), (to * sg).reindex(idx)
        VW[s] = ((c / vwap - 1) * 100).reindex(idx)
        AB[s] = to.groupby(dd).cumsum().reindex(idx)
    TO, SG, VW, AB = (pd.DataFrame(x) for x in (TO, SG, VW, AB))
    present = TO.notna().sum(1)
    ok = present >= max(1, int(np.ceil(min_share * len(stocks))))
    T = TO.sum(1, min_count=1).where(ok)
    S = SG.sum(1, min_count=1).where(ok)
    # normal turnover at this time of day, previous `lookback` days only
    tod = idx.hour * 60 + idx.minute
    tbl = pd.DataFrame({"T": T.to_numpy(), "day": day, "tod": tod}).pivot_table(index="day", columns="tod", values="T",
                                                                             aggfunc="sum")
    norm = tbl.rolling(lookback, min_periods=5).mean().shift(1)
    E = pd.Series(norm.stack().reindex(pd.MultiIndex.from_arrays([day, tod])).to_numpy(), index=idx)
    E = E.where(E > 0)
    T3, T6 = _within_day_roll(T, day, 3), _within_day_roll(T, day, 6)
    E3, E6 = _within_day_roll(E, day, 3), _within_day_roll(E, day, 6)
    S3, S6 = _within_day_roll(S, day, 3), _within_day_roll(S, day, 6)
    rv1 = T / E
    lg = lambda x: np.log(x.clip(lower=0.05, upper=20))  # noqa: E731
    out["v_rvol1"], out["v_rvol3"], out["v_rvol6"] = lg(rv1), lg(T3 / E3), lg(T6 / E6)
    out["v_day"] = lg(T.groupby(day).cumsum() / E.groupby(day).cumsum())
    out["v_flow1"], out["v_flow3"], out["v_flow6"] = S / T, S3 / T3, S6 / T6
    w = AB.where(VW.notna())
    out["v_vwap_breadth"] = (w * (VW > 0)).sum(1) / w.sum(1) - 0.5
    out["v_vwap_dist"] = (w * VW).sum(1) / w.sum(1)
    out["v_spike"] = (rv1 >= 2.5).astype(float)
    nc = nifty["Close"]
    r1 = (nc / nc.groupby(day).shift(1) - 1) * 100
    r6 = (nc / nc.groupby(day).shift(6) - 1) * 100
    out["v_move_x_vol"] = r1 * out["v_rvol1"]
    out["v_absorb"] = (r1.abs() / rv1.clip(lower=0.2)).clip(upper=1.0)
    out["v_diverge"] = np.sign(r6) * out["v_rvol6"]
    out["v_ok"] = (ok & E.notna()).astype(float)
    out = out.replace([np.inf, -np.inf], np.nan)
    for k in VOL_FEATURES:
        out[k] = out[k].where(out["v_ok"] > 0).fillna(0.0).clip(-20, 20)
    return out


def vol_to_minutes(V: pd.DataFrame, idx1: pd.DatetimeIndex, bar: int = 5) -> pd.DataFrame:
    """Put bar-size volume inputs onto 1-minute rows: a bar's values are usable from the
    close of its last minute (so a 1-minute row never sees a bar that is still forming)."""
    right = V.copy()
    right.index = right.index + pd.Timedelta(minutes=bar - 1)
    right = right.reset_index().rename(columns={right.index.name or "index": "t"})
    left = pd.DataFrame({"t": idx1})
    right["t"] = right["t"].astype(left["t"].dtype)
    m = pd.merge_asof(left, right.sort_values("t"), on="t", direction="backward")
    m.index = idx1
    m = m.drop(columns="t")
    return m.fillna(0.0)


# ---------------------------------------------------------------- the test
def vt_walk(variants: dict, y: np.ndarray, moves: np.ndarray, dates: np.ndarray, cost: float,
            delta: float = 0.5, holdout_days: int = 120, folds: int = 24, min_train: int = 120,
            edges=(0.02, 0.04, 0.06, 0.08, 0.10), side_of=lambda p: np.where(p < 0.5, 1.0, -1.0),
            fast: bool = False) -> dict:
    """Same walk-forward days for every variant. Selection period: calibrate + choose the minimum
    edge. Untouched period (last `holdout_days` test days): scored once.
    y = 1 for 'down'. moves = Nifty points to the horizon (for the option P&L)."""
    di, fl = m5_folds(dates, min_train, folds)
    oos = {k: np.full(len(y), np.nan) for k in variants}
    for k0, k1 in fl:
        tr, te = di < k0, (di >= k0) & (di < k1)
        if tr.sum() < 500 or not te.any():
            continue
        for k, X in variants.items():
            if fast:                                   # 1-minute rows: fixed hold-back, every 2nd row
                rows = np.where(tr)[0][::2]
                m = LogitModel(l2=50.0).fit(X[rows], y[rows], iters=8)
            else:
                m = m5_fit(X[tr], y[tr], di[tr])
            oos[k][te] = m.predict(X[te])
    tested = ~np.isnan(next(iter(oos.values())))
    tdays = np.array(sorted(set(dates[tested])))
    hd = min(holdout_days, len(tdays) // 3)
    hold = tested & (dates >= tdays[-hd])
    sel = tested & ~hold
    base_rate = float(np.mean(y[sel])) if sel.any() else 0.5
    res = {}
    for k, p in oos.items():
        r = {}
        c0, c1 = m5_calibrator(p[sel], y[sel])
        cp = 1 / (1 + np.exp(-(c0 + c1 * _logit(np.nan_to_num(p, nan=0.5)))))
        best = None
        for e in edges:
            pick = sel & (np.abs(cp - 0.5) >= e)
            if pick.sum() < 50:
                continue
            pts = delta * side_of(cp[pick]) * moves[pick] - cost
            if best is None or pts.mean() > best[1]:
                best = (e, float(pts.mean()))
        for name, rows in (("selection", sel), ("untouched", hold)):
            a, q = y[rows], p[rows]
            brier, brier0 = float(np.mean((q - a) ** 2)), float(np.mean((base_rate - a) ** 2))
            st = {"days": int(len(set(dates[rows]))), "n": int(rows.sum()),
                  "acc": round(float(((q >= 0.5) == (a == 1)).mean() * 100), 2),
                  "skill_pct": round((1 - brier / brier0) * 100, 2) if brier0 else 0.0}
            if best is not None:
                pick = rows & (np.abs(cp - 0.5) >= best[0])
                if pick.any():
                    pts = delta * side_of(cp[pick]) * moves[pick] - cost
                    st.update(trades=int(pick.sum()), per_day=round(pick.sum() / max(1, st["days"]), 1),
                              win_pct=round(float((pts > 0).mean() * 100), 1), avg_pts=round(float(pts.mean()), 2))
            r[name] = st
        r["edge"] = best[0] if best else None
        res[k] = r
    return res


def vol_test(progress=None, cost: float | None = None, include_1m: bool = True) -> dict:
    """Do price-volume inputs help? 5-min next candle, 30 minutes, and the 1-minute scalp,
    each with and without volume, on the same unseen days, after costs."""
    progress = progress or (lambda m: None)
    cost = measured_option_cost() if cost is None else float(cost)
    stocks = vol_basket(5)
    if len(stocks) < 8:
        return {"ok": False, "reason": f"volume history for only {len(stocks)} of {len(VOL_BASKET)} stocks - "
                                       f"run: python nifty50_bot.py history-volume"}
    df = m5_clean_session(hist5_load(YF["nifty"]))
    vix, bank = m5_clean_session(hist5_load(YF["vix"])), m5_clean_session(hist5_load(YF["banknifty"]))
    progress("building 5-min inputs...")
    F = m5_features(df, vix, bank)
    F = F[[c for c in M5_CORE if c in F.columns]]
    V = vol_features(df, stocks)
    ok_rows = V["v_ok"].reindex(F.index).fillna(0).to_numpy() > 0
    out = {"ok": True, "cost_pts": round(cost, 2), "stocks": len(stocks),
           "vol_days": int(len(set(np.asarray(F.index.date)[ok_rows]))), "tests": {}}
    c = df["Close"]
    dd = pd.Series(df.index.date, index=df.index)
    for h, name in ((1, "next 5-min candle"), (6, "next 30 minutes")):
        y = m5_targets(df, h).reindex(F.index)
        mv = (c.groupby(dd).shift(-h) - c).reindex(F.index)
        rows = ok_rows & y.notna().to_numpy() & mv.notna().to_numpy()
        Xb = F.to_numpy(float)[rows]
        Xv = np.c_[Xb, V[list(VOL_FEATURES)].reindex(F.index).to_numpy(float)[rows]]
        progress(f"walk-forward test: {name} (with and without volume)...")
        out["tests"][name] = vt_walk({"without volume": Xb, "with volume": Xv}, y.to_numpy()[rows],
                                     mv.to_numpy()[rows], np.asarray(F.index.date)[rows], cost)
    if include_1m:
        d1 = s1_history(S1_SYMS["nifty"])
        if d1 is not None and len(d1):
            d1 = d1[np.isin(np.asarray(d1.index.date), np.asarray(sorted(set(np.asarray(F.index.date)[ok_rows]))))]
            if len(set(d1.index.date)) >= 200:
                progress("1-minute scalp without volume...")
                b1, v1 = s1_history(S1_SYMS["bank"]), s1_history(S1_SYMS["vix"])
                Mb = s1_train(d1, b1, v1, cost)
                progress("1-minute scalp with volume (5-min volume inputs, completed candles only)...")
                X1 = vol_to_minutes(V[list(VOL_FEATURES)], d1.index)
                Mv = s1_train(d1, b1, v1, cost, extra=X1)
                out["tests"]["1-minute scalp"] = {k: {"selection": M["report"]["selection"],
                                                      "untouched": M["report"]["holdout"],
                                                      "anyway": M["report"]["forced"],
                                                      "direction": M["report"]["direction"], "gate": M["gate"]}
                                                  for k, M in (("without volume", Mb), ("with volume", Mv))}
    out["verdict"] = vol_verdict(out)
    return out


def vol_test_1m(progress=None, cost: float | None = None, parts=("next 1 minute", "next 30 minutes", "1-minute scalp"),
                out: dict | None = None) -> dict:
    """Money flow minute by minute: the 15 heavyweights' 1-minute buying vs selling turnover,
    relative volume and VWAP position, tested on the next 1 minute, the next 30 minutes and the
    1-minute scalp - with and without, same unseen days, after costs."""
    progress = progress or (lambda m: None)
    cost = measured_option_cost() if cost is None else float(cost)
    stocks = vol_basket(1)
    if len(stocks) < 8:
        return {"ok": False, "reason": f"1-minute volume for only {len(stocks)} of {len(VOL_BASKET)} stocks - "
                                       f"run: python nifty50_bot.py history-volume --minutes 1"}
    d = s1_history(S1_SYMS["nifty"])
    if d is None or not len(d):
        return {"ok": False, "reason": "no 1-minute Nifty history - run: python nifty50_bot.py history-1m"}
    bank, vix = s1_history(S1_SYMS["bank"]), s1_history(S1_SYMS["vix"])
    progress("building 1-minute money-flow inputs...")
    V = vol_features(d, stocks)
    okd = sorted(set(np.asarray(d.index.date)[V["v_ok"].to_numpy() > 0]))
    keep = np.isin(np.asarray(d.index.date), np.asarray(okd))
    d, V = d[keep], V[keep]
    out = out if out is not None else {"ok": True, "cost_pts": round(cost, 2), "stocks": len(stocks),
                                       "vol_days": len(okd), "minutes": 1, "tests": {}}
    F, ex = s1_features(d, bank, vix)
    Xb, Xv = F.to_numpy(float), np.c_[F.to_numpy(float), V[list(VOL_FEATURES)].to_numpy(float)]
    c = d["Close"].to_numpy(float)
    day = _daycode(d.index)
    tmin = ex["tmin"].to_numpy()
    for h, name in ((1, "next 1 minute"), (30, "next 30 minutes")):
        if name not in parts:
            continue
        ch = _shift(c, day, -h)
        rows = ~np.isnan(ch) & (ch != c) & (tmin >= 5) & (tmin <= 355)
        y = (ch < c).astype(float)
        progress(f"walk-forward test: {name} (with and without money flow)...")
        out["tests"][name] = vt_walk({"without volume": Xb[rows], "with volume": Xv[rows]}, y[rows], (ch - c)[rows],
                                     np.asarray(d.index.date)[rows], cost, folds=12, fast=True)
    if "1-minute scalp" in parts:
        progress("1-minute scalp without money flow...")
        Mb = s1_train(d, bank, vix, cost)
        progress("1-minute scalp with money flow...")
        Mv = s1_train(d, bank, vix, cost, extra=V[list(VOL_FEATURES)])
        out["tests"]["1-minute scalp"] = {k: {"selection": M["report"]["selection"], "untouched": M["report"]["holdout"],
                                              "anyway": M["report"]["forced"], "direction": M["report"]["direction"],
                                              "gate": M["gate"]} for k, M in (("without volume", Mb), ("with volume", Mv))}
    out["verdict"] = vol_verdict(out)
    return out


def vol_verdict(R: dict) -> str:
    gains = []
    for name, t in R.get("tests", {}).items():
        if name == "1-minute scalp":
            a, b = t["without volume"]["untouched"], t["with volume"]["untouched"]
            if t["with volume"]["gate"]["ok"]:
                gains.append(f"{name}: edge proven with volume")
            continue
        a, b = t["without volume"]["untouched"], t["with volume"]["untouched"]
        sb, sa = t["with volume"]["selection"], t["without volume"]["selection"]
        s_ok = sb["skill_pct"] - sa["skill_pct"] >= 0.5 and sb.get("avg_pts", -1) > 0
        u_ok = b["skill_pct"] - a["skill_pct"] >= 0.5
        money = b.get("avg_pts") is not None and b["avg_pts"] > 0 and b.get("trades", 0) >= 50
        if s_ok and u_ok and money:
            gains.append(f"{name}: volume adds {b['skill_pct'] - a['skill_pct']:+.1f}% skill and "
                         f"{b['avg_pts']:+.2f} pts/trade after costs")
    if gains:
        return "VOLUME HELPS - " + "; ".join(gains)
    return ("VOLUME DOES NOT HELP ENOUGH - no test gained real skill on both the selection and untouched days "
            "with a profit after costs (needs +0.5% skill on both, and positive pts/trade after costs on both, "
            "with 50+ untouched trades)")


def vol_text(R: dict) -> str:
    if not R.get("ok"):
        return "VOLUME TEST: " + R.get("reason", "not run")
    L = [f"PRICE-VOLUME TEST  ({R.get('minutes', 5)}-minute candles, {R['stocks']} heavyweight stocks, "
         f"{R['vol_days']} days with volume, cost {R['cost_pts']} option pts per trade)"]
    for name, t in R["tests"].items():
        L.append(f"\n{name}")
        for k, r in t.items():
            for per in ("selection", "untouched"):
                s = r[per]
                if name == "1-minute scalp":
                    if per == "selection":
                        dr = r["direction"]
                        L.append(f"  {k:<15} next 1 min right {dr.get('acc', '-')}% (skill {dr.get('skill_pct', 0):+.2f}%)")
                    L.append(f"  {'':<15} {per:<10} " + (f"{s['trades']} trades, win {s['win_pct']}%, {s['avg_pts']:+.2f} pts/trade"
                                                       if s.get("trades") else "no trades"))
                    continue
                money = (f" | {s['trades']} trades ({s['per_day']}/day) win {s['win_pct']}% {s['avg_pts']:+.2f} pts/trade"
                         if s.get("trades") else " | no trades")
                L.append(f"  {k:<15} {per:<10} {s['days']:>4} days  right {s['acc']:.1f}%  skill {s['skill_pct']:+.2f}%{money}")
    L.append("\nVERDICT  " + R["verdict"])
    return "\n".join(L)


__all__ = [_k for _k in list(globals()) if not _k.startswith("__")]
