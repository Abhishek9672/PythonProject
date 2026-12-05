"""Market data from Yahoo Finance and NSE."""
from __future__ import annotations

import json
import logging
import sys
import time
from datetime import date, datetime, timedelta

import pandas as pd

from .config import (
    CFG,
    FII_HISTORY,
    HISTORICAL_SYMBOL_ALIASES,
    HOLIDAY_FILE,
    IST,
    RESULTS_FILE,
    today_ist,
)
from .logs import log

# ---------------------------------------------------------------------------
# DATA LAYER
# ---------------------------------------------------------------------------


LIVE_PRICES: dict = {}          # symbol -> (price, unix time), filled by the dashboard's live feed
LIVE_MAX_AGE = 20.0


class DataFeed:
    """Pulls data from Yahoo Finance and NSE. Results are cached per run."""

    def __init__(self, nse_equities: bool | None = None, quote_fn=None):
        try:
            import yfinance as yf  # noqa: F401
        except ImportError:
            sys.exit("yfinance is missing. Run:  pip install -r requirements.txt")
        self.yf = yf
        self.nse_equities = self.DEFAULT_NSE_EQUITIES if nse_equities is None else bool(nse_equities)
        self.quote_fn = quote_fn
        self._cache: dict[str, pd.DataFrame] = {}
        self.fresh: dict[str, dict] = {}     # per-source health: ok, checked, data_time, error
        self._pcr_open: tuple = (None, None)

    DEFAULT_NSE_EQUITIES: bool = True

    def mark(self, source: str, ok: bool, data_time=None, err=None):
        self.fresh[source] = {"ok": ok, "checked": datetime.now(IST).isoformat(timespec="seconds"),
                              "data_time": str(data_time) if data_time is not None else None,
                              "error": str(err)[:120] if err else None}

    @staticmethod
    def _retry(fn, *a, tries: int = 3, **k):
        """Bounded retries with exponential backoff (1 s, 2 s)."""
        err = None
        for i in range(tries):
            try:
                return fn(*a, **k)
            except Exception as e:
                err = e
                if i < tries - 1:
                    time.sleep(min(8, 2 ** i))
        raise err

    def history(self, symbol: str, period: str = "2y") -> pd.DataFrame:
        key = f"{symbol}:{period}"
        if key not in self._cache:
            try:
                df = self._retry(self.yf.Ticker(symbol).history, period=period, interval="1d", auto_adjust=True)
                if df.empty:
                    raise RuntimeError(f"No data for {symbol}")
            except Exception as e:
                self.mark(f"Yahoo daily {symbol}", False, err=e)
                raise
            self.mark(f"Yahoo daily {symbol}", True, df.index[-1])
            df.index = df.index.tz_localize(None)
            self._cache[key] = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        return self._cache[key]

    def stock(self, name: str, period: str = "2y") -> pd.DataFrame:
        last_err = None
        for cand in (name, *HISTORICAL_SYMBOL_ALIASES.get(name, ())):
            try:
                return self.history(f"{cand}.NS", period)
            except Exception as e:
                last_err = e
        raise last_err  # type: ignore[misc]

    def bulk_stocks(self, names: list[str], period: str = "2y") -> dict[str, pd.DataFrame]:
        tickers = [f"{n}.NS" for n in names]
        ylog = logging.getLogger("yfinance")
        old_level = ylog.level
        ylog.setLevel(logging.CRITICAL)          # one summary line below instead of Yahoo's noise
        try:
            raw = self._retry(self.yf.download, tickers, period=period, interval="1d", auto_adjust=True,
                              group_by="ticker", threads=True, progress=False)
        except Exception as e:
            self.mark("Yahoo Nifty 50 stocks", False, err=e)
            raise
        finally:
            ylog.setLevel(old_level)
        out, missing = {}, []
        for n, t in zip(names, tickers):
            try:
                df = raw[t][["Open", "High", "Low", "Close", "Volume"]].dropna()
            except KeyError:
                df = pd.DataFrame()
            if len(df) == 0 and (name_aliases := HISTORICAL_SYMBOL_ALIASES.get(n)):
                for alt in name_aliases:
                    try:
                        df = self.history(f"{alt}.NS", period)
                        if len(df) > 0:
                            break
                    except Exception as exc_alt:
                        log.debug("Historical alias %s.NS unavailable for %s: %s", alt, n, exc_alt)
                        continue
            if len(df) > 0:
                df.index = pd.to_datetime(df.index).tz_localize(None)
                out[n] = df
                self._cache[f"{t}:{period}"] = df
            else:
                missing.append(n)
        if missing:
            log.info("No Yahoo data for %s - left out", ", ".join(missing))
        self.mark("Yahoo Nifty 50 stocks", len(out) >= 0.8 * len(names),
                  max((d.index[-1] for d in out.values()), default=None),
                  None if len(out) >= 0.8 * len(names) else f"only {len(out)}/{len(names)} stocks")
        return out

    _eq_nse_cache: dict = {}
    _eq_nse_fail_until: dict = {}
    _eq_yf_cache: dict = {}
    _yahoo_delay_warned: set = set()

    def realtime_equity_price(self, name: str) -> float:
        """Equity quote preferring injected quote_fn, fresh LIVE_PRICES, or direct live NSE /api/quote-equity,
        before falling back to Yahoo Finance (with negative-cache backoff on NSE 403/timeouts)."""
        if self.quote_fn is not None:
            return float(self.quote_fn(name))
        lp = LIVE_PRICES.get(f"{name}.NS") or LIVE_PRICES.get(name)
        if lp and time.time() - lp[1] <= LIVE_MAX_AGE:
            return float(lp[0])
        now_t = time.time()
        if self.nse_equities and now_t >= float(self._eq_nse_fail_until.get(name, 0.0)):
            hit = self._eq_nse_cache.get(name)
            if hit and now_t - hit[1] <= 5.0:
                return float(hit[0])
            try:
                from urllib.parse import quote
                js = self.nse_json(f"/api/quote-equity?symbol={quote(name)}")
                px = float(((js or {}).get("priceInfo") or {}).get("lastPrice") or 0)
                if px > 0:
                    self._eq_nse_cache[name] = (px, time.time())
                    self._eq_nse_fail_until.pop(name, None)
                    return px
                self._eq_nse_fail_until[name] = time.time() + 300.0
            except Exception as e:
                self._eq_nse_fail_until[name] = time.time() + 300.0
                log.warning("Live NSE quote for %s unavailable (%s) - backing off 5m & using Yahoo quote",
                            name, e)
            if name not in self._yahoo_delay_warned:
                self._yahoo_delay_warned.add(name)
                log.warning("Paper quote for %s using Yahoo Finance fallback (can be up to 15 min delayed)", name)
        yf_hit = self._eq_yf_cache.get(name)
        if yf_hit and time.time() - yf_hit[1] <= 15.0:
            return float(yf_hit[0])
        fi = self.yf.Ticker(f"{name}.NS").fast_info
        px_yf = float(fi["last_price"])
        if px_yf > 0:
            self._eq_yf_cache[name] = (px_yf, time.time())
        return px_yf

    def last_price(self, name: str) -> float:
        return self.realtime_equity_price(name)

    def pct_change_last(self, symbol: str) -> float:
        df = self.history(symbol, "1mo")
        return float((df["Close"].iloc[-1] / df["Close"].iloc[-2] - 1) * 100)

    _intra: dict = {}
    _intra_fail_until: dict = {}

    def intraday(self, symbol: str, interval: str = "15m", period: str = "5d") -> pd.DataFrame:
        """Intraday candles in IST (cached 60 s; negative-cached 5m for unavailable non-NSE global tickers)."""
        key = (symbol, interval)
        now_t = time.time()
        hit = self._intra.get(key)
        if hit and now_t - hit[0] < 60:
            return hit[1]
        is_core_india = symbol.startswith("^NSE") or symbol.startswith("^INDIA") or symbol.endswith(".NS")
        fail_until = float(self._intra_fail_until.get(key, 0.0))
        if not is_core_india and now_t < fail_until:
            raise RuntimeError(f"No intraday data for {symbol} (cached backoff)")
        try:
            if is_core_india:
                df = self._retry(self.yf.Ticker(symbol).history, period=period, interval=interval, auto_adjust=True)
            else:
                df = self.yf.Ticker(symbol).history(period=period, interval=interval, auto_adjust=True)
            if df.empty:
                raise RuntimeError(f"No intraday data for {symbol}")
            self._intra_fail_until.pop(key, None)
        except Exception as e:
            if not is_core_india:
                self._intra_fail_until[key] = time.time() + 300.0
            self.mark(f"Yahoo {interval} {symbol}", False, err=e)
            raise
        idx = df.index if df.index.tz is not None else df.index.tz_localize("UTC")
        df.index = idx.tz_convert(IST)
        df = df[["Open", "High", "Low", "Close"]].dropna()
        self.mark(f"Yahoo {interval} {symbol}", True, df.index[-1])
        self._intra[key] = (time.time(), df)
        return df

    def spot(self, symbol: str) -> float:
        lp = LIVE_PRICES.get(symbol)                  # the dashboard's live price (NSE, every 1.5 s), if fresh
        if lp and time.time() - lp[1] <= LIVE_MAX_AGE:
            return float(lp[0])
        try:
            return float(self.yf.Ticker(symbol).fast_info["last_price"])
        except Exception:
            if lp and time.time() - lp[1] <= 120:     # Yahoo failed: a live price up to 2 minutes old
                return float(lp[0])
            raise

    # ---- NSE website (uses curl_cffi Chrome TLS to pass Akamai Bot Manager on macOS LibreSSL) --
    UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
          "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")
    _nse = None
    _nse_t = 0.0
    _nse_lock = __import__("threading").Lock()

    @classmethod
    def _new_nse_session(cls):
        try:
            from curl_cffi import requests as creq
        except ImportError:
            creq = None
        if creq is not None:
            s = creq.Session(impersonate="chrome")
            s.get("https://www.nseindia.com/option-chain", timeout=10)
            return s
        import requests

        s = requests.Session()
        s.headers.update({
            "User-Agent": cls.UA,
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "en-US,en;q=0.9",
            "Referer": "https://www.nseindia.com/option-chain",
        })
        s.get("https://www.nseindia.com/option-chain", timeout=10)
        return s

    def nse_json(self, path: str):
        err = None
        for attempt in range(2):
            with DataFeed._nse_lock:
                if DataFeed._nse is None or time.time() - DataFeed._nse_t > 240:
                    DataFeed._nse = self._new_nse_session()
                    DataFeed._nse_t = time.time()
                sess = DataFeed._nse
            try:
                r = sess.get("https://www.nseindia.com" + path, timeout=10)
                r.raise_for_status()
                return r.json()
            except Exception as e:
                err = e
                with DataFeed._nse_lock:
                    if DataFeed._nse is sess:
                        DataFeed._nse = None
                if attempt == 0:
                    time.sleep(0.4)
        raise err

    def nse_holidays(self) -> set[date] | None:
        """NSE equity trading holidays for this year (cached to a file)."""
        year = today_ist().year
        if HOLIDAY_FILE.exists():
            d = json.loads(HOLIDAY_FILE.read_text())
            if d.get("year") == year:
                return {date.fromisoformat(x) for x in d["dates"]}
        try:
            j = self.nse_json("/api/holiday-master?type=trading")
            rows = j.get("CM") or j.get("FO") or []
            days = sorted({datetime.strptime(r["tradingDate"], "%d-%b-%Y").date() for r in rows})
            if not days:
                raise ValueError("empty list")
            HOLIDAY_FILE.write_text(json.dumps({"year": year, "dates": [x.isoformat() for x in days]}))
            return set(days)
        except Exception as e:
            log.warning("NSE holiday list unavailable (%s) - will check Nifty data instead", e)
            return None

    def fii_dii(self) -> dict | None:
        """Latest FII and DII cash-market net (INR crore) from real NSE `/api/fiidiiTradeReact`, saved with `source='nse'`."""
        try:
            rows = self.nse_json("/api/fiidiiTradeReact")
            out: dict = {"source": "nse"}
            for r in rows:
                cat = str(r.get("category", "")).upper()
                net = float(str(r.get("netValue", "0")).replace(",", ""))
                if "DII" in cat:
                    out["dii"] = net
                elif "FII" in cat or "FPI" in cat:
                    out["fii"] = net
                if r.get("date"):
                    out["date"] = str(r.get("date")).strip()
            if "fii" not in out or "dii" not in out or not out.get("date"):
                raise ValueError("unexpected format")
        except Exception as e:
            log.warning("FII/DII data unavailable (%s)", e)
            self.mark("NSE FII/DII", False, err=e)
            return None
        for fmt in ("%d-%b-%Y", "%d-%m-%Y", "%Y-%m-%d"):
            try:
                out["date"] = datetime.strptime(str(out["date"]), fmt).strftime("%Y-%m-%d")
                break
            except ValueError:
                continue
        self.mark("NSE FII/DII", True, out.get("date"))
        from .scalp_pipeline import ensure_fii_dii_history

        ensure_fii_dii_history(
            path=FII_HISTORY,
            real_rows=[{"date": out["date"], "fii": out["fii"], "dii": out["dii"], "source": "nse"}],
        )
        hist = pd.read_csv(FII_HISTORY) if FII_HISTORY.exists() else pd.DataFrame(columns=["date", "fii", "dii", "source"])
        out["fii_5d"] = float(hist["fii"].tail(5).sum()) if len(hist) >= 3 else None
        out["fii_20d"] = float(hist["fii"].tail(20).sum()) if len(hist) >= 10 else None
        out["days_in_history"] = len(hist)
        return out

    def gift_nifty(self, prev_close: float | None = None) -> dict | None:
        """Fetch live GIFT Nifty / near-month Nifty futures quote for pre-open implied gap calculation."""
        try:
            js = self.nse_json("/api/marketStatus")
            for st in (js or {}).get("marketState") or []:
                mkt = str(st.get("market") or "").upper()
                idx_nm = str(st.get("index") or "").upper()
                if "GIFT" in mkt or "GIFT" in idx_nm:
                    px = float(str(st.get("last") or 0).replace(",", ""))
                    if px > 0:
                        ref = prev_close or float(str(st.get("previousClose") or 0).replace(",", "")) or None
                        gap = round((px / ref - 1.0) * 100.0, 2) if ref and ref > 0 else None
                        self.mark("GIFT Nifty", True, px)
                        return {"price": round(px, 2), "prev_close": ref, "gap_pct": gap, "source": "NSE GIFT Nifty"}
        except Exception as exc:
            log.debug("NSE marketStatus GIFT Nifty unavailable: %s", exc)
        return None

    def fii_index_futures_long_pct(self) -> tuple[float, date] | None:
        """FII long % in index futures (NSE participant-wise open interest)."""
        import io

        import requests
        today = datetime.now(IST).date()
        for i in range(8):
            d = today - timedelta(days=i)
            if d.weekday() >= 5:
                continue
            url = f"https://nsearchives.nseindia.com/content/nsccl/fao_participant_oi_{d:%d%m%Y}.csv"
            try:
                r = requests.get(url, headers={"User-Agent": self.UA}, timeout=10)
                if r.status_code != 200 or "Client Type" not in r.text:
                    continue
                lines = r.text.splitlines()
                start = next(k for k, ln in enumerate(lines) if "Client Type" in ln)
                df = pd.read_csv(io.StringIO("\n".join(lines[start:])))
                df.columns = [c.strip() for c in df.columns]
                row = df[df["Client Type"].astype(str).str.strip().str.upper() == "FII"].iloc[0]
                L = float(str(row["Future Index Long"]).replace(",", ""))
                S = float(str(row["Future Index Short"]).replace(",", ""))
                self.mark("NSE participant OI", True, d)
                return L / (L + S) * 100, d
            except Exception as exc_oi:
                log.debug("NSE participant OI fetch skipped for %s: %s", d, exc_oi)
                continue
        log.warning("FII futures positioning unavailable")
        self.mark("NSE participant OI", False, err="no file in last 8 days")
        return None

    _oc = None
    _oc_t = 0.0

    def option_chain(self) -> pd.DataFrame | None:
        """Nifty option chain from NSE (cached 60 s). Columns: expiry, strike, ce_ltp, ce_oi, pe_ltp, pe_oi."""
        if self._oc is not None and time.time() - self._oc_t < 60:
            return self._oc
        recs = None
        v3_err = None
        try:
            info = self.nse_json("/api/option-chain-contract-info?symbol=NIFTY")
            recs = []
            for e in (info or {}).get("expiryDates", [])[:3]:
                j = self.nse_json(f"/api/option-chain-v3?type=Indices&symbol=NIFTY&expiry={e}")
                recs += (j or {}).get("records", {}).get("data") or []
        except Exception as e:
            v3_err = e
        if not recs and (v3_err is None or "403" not in str(v3_err)):
            try:
                j = self.nse_json("/api/option-chain-indices?symbol=NIFTY")
                recs = (j or {}).get("records", {}).get("data") or None
            except Exception as e:
                v3_err = v3_err or e
        if not recs:
            log.warning("NSE option chain unavailable (%s) - using estimates", v3_err or "empty")
            self.mark("NSE option chain", False, err=v3_err or "empty")
            return None
        rows = []
        for d in recs:
            exp_s = d.get("expiryDate") or d.get("expiryDates")
            ce, pe = d.get("CE") or {}, d.get("PE") or {}

            def g(x, *keys):
                for k in keys:
                    if x.get(k) not in (None, "", "-"):
                        return float(x[k])
                return 0.0
            try:
                row = {"expiry": datetime.strptime(exp_s, "%d-%b-%Y").date(),
                       "strike": float(d["strikePrice"])}
                for side, x in (("ce", ce), ("pe", pe)):
                    row[f"{side}_ltp"] = g(x, "lastPrice")
                    row[f"{side}_oi"] = g(x, "openInterest")
                    row[f"{side}_vol"] = g(x, "totalTradedVolume")
                    row[f"{side}_bid"] = g(x, "bidprice", "bidPrice", "buyPrice1")
                    row[f"{side}_ask"] = g(x, "askPrice", "askprice", "sellPrice1")
                    row[f"{side}_chg_oi"] = g(x, "changeinOpenInterest", "changeInOpenInterest")
                    row[f"{side}_iv"] = g(x, "impliedVolatility", "iv")
                rows.append(row)
            except Exception as exc_oc:
                log.debug("Malformed NSE option-chain row skipped: %s", exc_oc)
                continue
        if not rows:
            return None
        self._oc, self._oc_t = pd.DataFrame(rows), time.time()
        self.mark("NSE option chain", True, datetime.now(IST).strftime("%H:%M"))
        return self._oc

    def pcr(self) -> float | None:
        oc = self.option_chain()
        if oc is None:
            return None
        near = oc[oc.expiry == oc.expiry.min()]
        p = float(near.pe_oi.sum() / near.ce_oi.sum()) if near.ce_oi.sum() > 0 else None
        if p is not None and self._pcr_open[0] != today_ist():
            self._pcr_open = (today_ist(), p)          # first reading of the day
        return p

    def pcr_change(self, p: float | None) -> float | None:
        return None if p is None or self._pcr_open[0] != today_ist() else p - self._pcr_open[1]

    def oi_change_summary(self) -> str | None:
        """Where option writers added positions today (near expiry, +/-5 strikes around ATM)."""
        oc = self.option_chain()
        if oc is None or "ce_chg_oi" not in oc:
            return None
        near = oc[oc.expiry == oc.expiry.min()]
        if near.empty:
            return None
        ce, pe = near.ce_chg_oi.sum(), near.pe_chg_oi.sum()
        kc = near.loc[near.ce_chg_oi.idxmax(), "strike"]
        kp = near.loc[near.pe_chg_oi.idxmax(), "strike"]
        return (f"today's OI change: calls {ce:+,.0f}, puts {pe:+,.0f}; most call writing {kc:.0f}, "
                f"most put writing {kp:.0f}")

    _bm: tuple = (None, None)

    def board_meetings(self) -> dict | None:
        """{SYMBOL: [dates]} of announced board meetings about financial results (NSE event
        calendar, cached for the day). None if NSE can't be read."""
        if self._bm[0] == today_ist():
            return self._bm[1]
        try:
            rows = self.nse_json("/api/event-calendar")
            out: dict[str, list] = {}
            for r in rows or []:
                if "result" not in str(r.get("purpose", "")).lower() and \
                        "result" not in str(r.get("bm_desc", "")).lower():
                    continue
                try:
                    d = datetime.strptime(str(r.get("date")), "%d-%b-%Y").date()
                except ValueError as exc_dt:
                    log.debug("Board meeting date parse skipped (%r): %s", r.get("date"), exc_dt)
                    continue
                out.setdefault(str(r.get("symbol", "")).upper(), []).append(d)
            self.mark("NSE results calendar", True, f"{sum(len(v) for v in out.values())} meetings")
        except Exception as e:
            log.warning("NSE results calendar unavailable (%s)", e)
            self.mark("NSE results calendar", False, err=e)
            out = None
        self._bm = (today_ist(), out)
        return out

    def results_soon(self, name: str, days: int) -> bool:
        """True if quarterly results are due within `days`. Sources, in order:
        your results_calendar.csv, NSE's board-meeting calendar, then Yahoo.
        If nothing can be confirmed, the stock is skipped (fail closed)."""
        today = today_ist()

        def near(ds):
            return any(0 <= (d - today).days <= days for d in ds)
        try:
            if RESULTS_FILE.exists():
                m = pd.read_csv(RESULTS_FILE, comment="#", dtype=str)
                ds = [datetime.strptime(x.strip(), "%Y-%m-%d").date()
                      for x in m[m["symbol"].str.strip().str.upper() == name.upper()]["date"]]
                if near(ds):
                    return True
        except Exception as e:
            log.warning("results_calendar.csv unreadable (%s)", e)
        bm = self.board_meetings()
        if bm is not None:                    # NSE lists every announced meeting
            return near(bm.get(name.upper(), []))
        try:
            cal = self.yf.Ticker(f"{name}.NS").calendar
            ds = [pd.Timestamp(d).date() for d in (cal.get("Earnings Date", []) if isinstance(cal, dict) else [])]
        except Exception:
            ds = []
        if ds:
            return near(ds)
        log.info("%s: no results calendar available - skipping to be safe", name)
        return CFG.stock.results_unknown_skip
