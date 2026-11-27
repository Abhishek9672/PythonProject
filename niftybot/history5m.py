"""5-minute history on disk; Upstox and Angel One downloads.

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


# ---- 5-min history kept on disk: grows every day from Yahoo; Angel One can backfill 2+ years ----
HIST5_DIR = BASE_DIR / "history_5m"
HIST5_MAX_DAYS = 2200                    # ~6 years; Upstox 5-min history starts Jan 2022
HIST1_DIR = BASE_DIR / "history_1m"     # 1-minute candles (scalping); same files, same limits


def hist5_path(sym: str, folder: Path | None = None) -> Path:
    return (folder or HIST5_DIR) / ("".join(ch if ch.isalnum() else "_" for ch in sym).strip("_") + ".csv")


_HIST_MEM: dict = {}


def hist5_load(sym: str, folder: Path | None = None) -> pd.DataFrame | None:
    p = hist5_path(sym, folder)
    if not p.exists():
        return None
    try:
        st = p.stat()
        sig = (str(p), st.st_mtime_ns, st.st_size)
        hit = _HIST_MEM.get(sig)
        if hit is not None:
            return hit.copy()
        cdir = p.parent / ".fastcache"
        bpath = cdir / (p.stem + ".npz")
        if bpath.exists():
            try:
                with np.load(bpath) as z:
                    if int(z["mtime"]) == st.st_mtime_ns and int(z["size"]) == st.st_size:
                        idx = pd.DatetimeIndex(z["ts"], tz="UTC").tz_convert(IST)
                        out = pd.DataFrame(z["vals"], index=idx, columns=["Open", "High", "Low", "Close"])
                        if len(_HIST_MEM) > 64:
                            _HIST_MEM.clear()
                        _HIST_MEM[sig] = out
                        return out.copy()
            except Exception as e:
                log.warning("Fast binary cache %s unreadable (%s) - reloading CSV", bpath.name, e)
        d = pd.read_csv(p, index_col=0)
        d.index = pd.to_datetime(d.index, utc=True).tz_convert(IST)
        out = d[["Open", "High", "Low", "Close"]].astype(float)
        if len(out) >= 5000:
            try:
                cdir.mkdir(parents=True, exist_ok=True)
                tmp = cdir / f"{p.stem}.{os.getpid()}.tmp.npz"
                np.savez(tmp, mtime=st.st_mtime_ns, size=st.st_size,
                         ts=out.index.tz_convert("UTC").asi8, vals=out.to_numpy(np.float64))
                os.replace(tmp, bpath)
            except Exception as e:
                log.warning("Could not write fast binary cache %s: %s", bpath.name, e)
        if len(_HIST_MEM) > 64:
            _HIST_MEM.clear()
        _HIST_MEM[sig] = out
        return out.copy()
    except Exception as e:
        log.warning("Could not read %s (%s) - ignoring it", p.name, e)
        return None


def hist5_merge(sym: str, new: pd.DataFrame | None, save: bool = True,
                folder: Path | None = None) -> pd.DataFrame | None:
    """Stored history + new candles (new wins on overlap); trimmed to HIST5_MAX_DAYS; saved atomically.
    folder: history_5m/ by default; history_1m/ for 1-minute candles."""
    folder = folder or HIST5_DIR
    old = hist5_load(sym, folder)
    parts = [x[["Open", "High", "Low", "Close"]] for x in (old, new) if x is not None and len(x)]
    if not parts:
        return None
    d = pd.concat(parts)
    d = d[~d.index.duplicated(keep="last")].sort_index()
    d = d[d.index >= d.index[-1] - pd.Timedelta(days=HIST5_MAX_DAYS)]
    if save:
        folder.mkdir(parents=True, exist_ok=True)
        tmp = hist5_path(sym, folder).with_suffix(".tmp")
        d.to_csv(tmp)
        os.replace(tmp, hist5_path(sym, folder))
    return d


def angel_totp(secret: str | None) -> str:
    """Current 6-digit code from ANGEL_TOTP_SECRET. Accepts spaces, lowercase and missing '=' padding."""
    import base64
    raw = "".join((secret or "").split()).upper().rstrip("=")
    if raw.isdigit() and len(raw) <= 8:
        raise RuntimeError("ANGEL_TOTP_SECRET looks like a 6-digit code. It must be the long secret "
                           "(letters A-Z and digits 2-7) shown when you enabled TOTP for SmartAPI.")
    padded = raw + "=" * (-len(raw) % 8)
    try:
        base64.b32decode(padded)
    except Exception:
        bad = sorted(set(ch for ch in raw if ch not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567"))
        raise RuntimeError("ANGEL_TOTP_SECRET is not a valid TOTP secret"
                           + (f" (it contains {''.join(bad)!r}, but only A-Z and 2-7 are allowed)" if bad else "")
                           + ". Copy the long secret shown when you enabled TOTP in SmartAPI, not the 6-digit code.")
    import pyotp
    return pyotp.TOTP(padded).now()


ANGEL_INDEX_TOKENS = {"^NSEI": "99926000", "^NSEBANK": "99926009", "^INDIAVIX": "99926017"}


class AngelData:
    """Market data only from Angel One SmartAPI (no orders, no static-IP needed).
    Uses the same environment variables as live trading."""

    def __init__(self):
        env0 = os.getenv("ANGEL_TOTP_SECRET")
        if env0:
            angel_totp(env0)                                  # raises a clear message for a bad secret
        from SmartApi import SmartConnect
        env = {k: os.getenv(k) for k in ("ANGEL_API_KEY", "ANGEL_CLIENT_CODE", "ANGEL_PIN", "ANGEL_TOTP_SECRET")}
        missing = [k for k, v in env.items() if not v]
        if missing:
            raise RuntimeError("set these environment variables first: " + ", ".join(missing))
        self.api = SmartConnect(api_key=env["ANGEL_API_KEY"])
        r = self.api.generateSession(env["ANGEL_CLIENT_CODE"], env["ANGEL_PIN"], angel_totp(env["ANGEL_TOTP_SECRET"]))
        if not r or not r.get("status"):
            raise RuntimeError(f"Angel One login failed: {(r or {}).get('message')}")
        self.api_key, self.client = env["ANGEL_API_KEY"], env["ANGEL_CLIENT_CODE"]
        self.jwt = (r.get("data") or {}).get("jwtToken")
        try:
            self.feed_token = self.api.getfeedToken()
        except Exception:
            self.feed_token = None

    @staticmethod
    def available() -> bool:
        return all(os.getenv(k) for k in ("ANGEL_API_KEY", "ANGEL_CLIENT_CODE", "ANGEL_PIN", "ANGEL_TOTP_SECRET"))

    def candles_5m(self, token: str, start: datetime, end: datetime, interval: str = "FIVE_MINUTE") -> pd.DataFrame:
        r = self.api.getCandleData({"exchange": "NSE", "symboltoken": token, "interval": interval,
                                    "fromdate": start.strftime("%Y-%m-%d %H:%M"), "todate": end.strftime("%Y-%m-%d %H:%M")})
        rows = (r or {}).get("data") or []
        if not rows:
            return pd.DataFrame(columns=["Open", "High", "Low", "Close"])
        d = pd.DataFrame(rows, columns=["t", "Open", "High", "Low", "Close", "Volume"])
        d.index = pd.to_datetime(d["t"], utc=True).dt.tz_convert(IST)
        return d[["Open", "High", "Low", "Close"]].astype(float)

    def ltp(self, token: str = "99926000", name: str = "Nifty 50") -> float:
        r = self.api.ltpData("NSE", name, token)
        if not r or not r.get("status"):
            raise RuntimeError(f"LTP failed: {r}")
        return float(r["data"]["ltp"])


def angel_backfill_5m(years: float = 2.0, chunk_days: int = 90, data: "AngelData" = None,
                      minutes: int = 5) -> dict:
    """Download years of 5-min (or 1-min) candles for Nifty, Bank Nifty and India VIX into history_5m/ (history_1m/)."""
    interval, folder = ("ONE_MINUTE", HIST1_DIR) if minutes == 1 else ("FIVE_MINUTE", HIST5_DIR)
    chunk_days = min(chunk_days, 30) if minutes == 1 else chunk_days      # SmartAPI: 30 days per 1-min request
    data = data or AngelData()
    end = datetime.now(IST)
    first = end - timedelta(days=int(365 * years))
    out = {}
    for sym, tok in ANGEL_INDEX_TOKENS.items():
        parts, t1 = [], end
        while t1 > first:
            t0 = max(first, t1 - timedelta(days=chunk_days))
            try:
                parts.append(data.candles_5m(tok, t0, t1) if minutes == 5 else data.candles_5m(tok, t0, t1, interval))
            except Exception as e:
                log.warning("Angel 5-min %s %s..%s failed: %s", sym, t0.date(), t1.date(), e)
            t1 = t0 - timedelta(minutes=minutes)
            time.sleep(0.4)                                  # stay under SmartAPI's rate limit
        got = pd.concat([p for p in parts if len(p)]) if any(len(p) for p in parts) else None
        merged = hist5_merge(sym, got, folder=folder)
        out[sym] = 0 if merged is None else len(set(merged.index.date))
    return out


UPSTOX_INDEX_KEYS = {"^NSEI": "NSE_INDEX|Nifty 50", "^NSEBANK": "NSE_INDEX|Nifty Bank",
                     "^INDIAVIX": "NSE_INDEX|India VIX"}


def upstox_candles_5m(key: str, start: date, end: date, getter=None, minutes: int = 5) -> pd.DataFrame:
    """One request (<= 1 month for 1- or 5-min) to Upstox's public historical-candle API (data from Jan 2022).
    Set UPSTOX_ACCESS_TOKEN if Upstox ever starts asking for a login."""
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
            raise PermissionError(f"Upstox wants a login (HTTP {r.status_code}) - set UPSTOX_ACCESS_TOKEN or use --source angel")
        r.raise_for_status()
        js = r.json()
    rows = ((js or {}).get("data") or {}).get("candles") or []
    if not rows:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close"])
    d = pd.DataFrame([x[:5] for x in rows], columns=["t", "Open", "High", "Low", "Close"])
    d.index = pd.to_datetime(d["t"], utc=True).dt.tz_convert(IST)
    return d[["Open", "High", "Low", "Close"]].astype(float).sort_index()


def upstox_backfill_5m(years: float = 2.0, getter=None, pause: float = 0.35, minutes: int = 5) -> dict:
    """Month-by-month download of Nifty, Bank Nifty and India VIX 5-min (or 1-min) candles."""
    folder = HIST1_DIR if minutes == 1 else HIST5_DIR
    end = today_ist()
    first = max(date(2022, 1, 1), end - timedelta(days=int(365 * years)))
    out = {}
    for sym, key in UPSTOX_INDEX_KEYS.items():
        parts, t1 = [], end
        while t1 >= first:
            t0 = max(first, t1 - timedelta(days=28))
            parts.append(upstox_candles_5m(key, t0, t1, getter, minutes))   # PermissionError stops everything
            t1 = t0 - timedelta(days=1)
            if getter is None:
                time.sleep(pause)
        got = pd.concat([p for p in parts if len(p)]) if any(len(p) for p in parts) else None
        merged = hist5_merge(sym, got, folder=folder)
        out[sym] = 0 if merged is None else len(set(merged.index.date))
    return out


def backfill_5m(years: float = 2.0, source: str = "auto", minutes: int = 5) -> tuple[str, dict]:
    """Try each source in turn: Upstox (no login usually needed), then Angel One (needs ANGEL_* keys).
    minutes=1 downloads 1-minute candles into history_1m/ instead."""
    errors = []
    for name in (["upstox", "angel"] if source == "auto" else [source]):
        try:
            if name == "upstox":
                got = upstox_backfill_5m(years) if minutes == 5 else upstox_backfill_5m(years, minutes=minutes)
            elif name == "angel":
                got = angel_backfill_5m(years) if minutes == 5 else angel_backfill_5m(years, minutes=minutes)
            else:
                raise ValueError(f"unknown source {name}")
            if any(got.values()):
                return name, got
            errors.append(f"{name}: no candles returned")
        except Exception as e:
            errors.append(f"{name}: {e}")
    raise RuntimeError("; ".join(errors))


_M5_SER: dict = {}


def m5_series(feed, sym: str, required: bool = False):
    """60 days once a day, then only the latest candles; a failed refresh keeps the last good copy
    (Yahoo throttles repeated 60-day downloads)."""
    hit = _M5_SER.get(sym)
    today = today_ist()
    try:
        if hit is None or hit[0] != today:
            d = feed.intraday(sym, "5m", "60d")
            d = hist5_merge(sym, d) if getattr(feed, "keep_history", True) else d
        else:
            new = feed.intraday(sym, "5m", "1d")
            d = pd.concat([hit[1], new])
            d = d[~d.index.duplicated(keep="last")].sort_index()
        _M5_SER[sym] = (today, d, time.time())
        return d
    except Exception as e:
        if hit is not None:
            log.info("5-min refresh failed for %s (%s) - using data from %.0f s ago", sym, e, time.time() - hit[2])
            return hit[1]
        disk = hist5_load(sym) if getattr(feed, "keep_history", True) else None
        if disk is not None and len(disk):
            log.info("Yahoo 5-min %s unavailable (%s) - using saved history", sym, e)
            _M5_SER[sym] = (today, disk, time.time())
            return disk
        if required:
            raise
        return None


def m5_clean_session(d: pd.DataFrame | None, min_candles: int = 60) -> pd.DataFrame | None:
    """Indian-market 5-min candles only from 9:15 to 3:25 (drops after-hours prints), and past days
    with too few candles (special sessions like Diwali Muhurat trading) are left out. Today is kept."""
    if d is None or not len(d):
        return d
    t = d.index.hour * 60 + d.index.minute
    d = d[(t >= 9 * 60 + 15) & (t <= 15 * 60 + 25)]
    days = pd.Series(d.index.date, index=d.index)
    n = days.map(days.value_counts())
    return d[(n >= min_candles) | (days == days.iloc[-1])]


def m5_load(feed: DataFeed):
    df = m5_clean_session(m5_series(feed, YF["nifty"], required=True))
    extra = {k: m5_series(feed, YF[k]) for k in ("vix", "banknifty", *M5_GLOBAL.values())}
    for k in ("vix", "banknifty"):
        extra[k] = m5_clean_session(extra[k])
    return df, extra


__all__ = [_k for _k in list(globals()) if not _k.startswith("__")]
