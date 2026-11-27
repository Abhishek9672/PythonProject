"""Live Nifty price: Angel One tick stream, else NSE, else Yahoo - pushed to the dashboard as it arrives.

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



def nse_index_last(js: dict, name: str = "NIFTY 50") -> float | None:
    """Last price of an index from NSE's /api/allIndices reply."""
    for row in (js or {}).get("data") or []:
        if str(row.get("index") or row.get("indexSymbol") or "").upper() == name:
            v = row.get("last")
            try:
                return float(str(v).replace(",", "")) if v is not None else None
            except ValueError:
                return None
    return None


class LiveFeed:
    """
    Keeps the latest Nifty price and calls on_tick(price, source, epoch_seconds) on every change.
      1. Angel One SmartAPI tick stream (real time) - when the ANGEL_* keys work
      2. NSE's own index API, every ~1.5 s           - no login
      3. Yahoo quote, every ~2 s                     - last resort
    The poller only runs while the stream is silent, so there is never double traffic.
    """
    NSE_EVERY, YAHOO_EVERY, STREAM_SILENT = 1.0, 1.5, 4.0

    def __init__(self, feed, on_tick, angel: "AngelData | None" = None, stop=None, on_extra=None):
        self.feed, self.on_tick, self.angel = feed, on_tick, angel
        self.on_extra = on_extra                     # Bank Nifty + India VIX from the same NSE reply
        self.extra: dict = {}
        self.stop = stop or STOP_REQUESTED
        self.last, self.last_t, self.source, self.stream_t = None, 0.0, None, 0.0
        self.nse_fail = 0
        self.yahoo_fail = 0
        self.total_errors = 0
        self.heartbeat_t = 0.0
        self.notes: list[str] = []

    def _rec_lat(self, ms: float):
        try:
            if "LATENCY" in globals():
                LATENCY.record("tick_to_server", ms)
        except Exception as e:
            log.warning("Tick latency record failed: %s", e)

    def _emit(self, price: float, source: str, ts: float | None = None, recv_ms: float | None = None):
        if not price or price <= 0:
            return
        now_t = time.time()
        self.last, self.last_t, self.source = float(price), ts or now_t, source
        if recv_ms is not None:
            self._rec_lat(recv_ms)
        elif ts is not None and 0.0 <= (now_t - ts) * 1000.0 <= 15000.0:
            self._rec_lat((now_t - ts) * 1000.0)
        self.on_tick(self.last, source, self.last_t)

    # -- 1. Angel One stream ---------------------------------------------------------
    def _stream(self):
        a = self.angel
        if a is None or not getattr(a, "jwt", None) or not getattr(a, "feed_token", None):
            return
        try:
            from SmartApi.smartWebSocketV2 import SmartWebSocketV2
        except Exception as e:
            self.notes.append(f"Angel stream unavailable ({e})")
            return
        while not self.stop.is_set():
            try:
                ws = SmartWebSocketV2(a.jwt, a.api_key, a.client, a.feed_token)

                def on_open(_ws):
                    toks = [ANGEL_INDEX_TOKENS[k] for k in ("^NSEI", "^NSEBANK", "^INDIAVIX") if k in ANGEL_INDEX_TOKENS]
                    ws.subscribe("nifty", 1, [{"exchangeType": 1, "tokens": toks}])

                def on_data(_ws, msg):
                    try:
                        tok = str(msg.get("token"))
                        px = float(msg["last_traded_price"]) / 100
                        now_t = time.time()
                        if tok == ANGEL_INDEX_TOKENS["^NSEI"]:
                            self.stream_t = now_t
                            self._emit(px, "Angel One live", now_t)
                        elif tok == ANGEL_INDEX_TOKENS.get("^NSEBANK"):
                            self.extra["bank"] = px
                            if self.on_extra:
                                self.on_extra(self.extra, now_t)
                        elif tok == ANGEL_INDEX_TOKENS.get("^INDIAVIX"):
                            self.extra["vix"] = px
                            if self.on_extra:
                                self.on_extra(self.extra, now_t)
                    except Exception as e:
                        log.warning("Malformed Angel WebSocket tick frame: %s", e)

                ws.on_open, ws.on_data = on_open, on_data
                ws.on_error = lambda *x: None
                ws.on_close = lambda *x: None
                ws.connect()                                   # blocks until the socket closes
            except Exception as e:
                log.info("Angel stream dropped (%s) - reconnecting in 5 s", e)
            self.stop.wait(5)

    # -- 2./3. polling while the stream is silent ------------------------------------
    def _poll_once(self) -> float:
        self.heartbeat_t = time.time()
        if self.nse_fail < 3:
            try:
                t0 = time.perf_counter()
                js = self.feed.nse_json("/api/allIndices")
                rtt_ms = (time.perf_counter() - t0) * 1000.0
                px = nse_index_last(js)
                if px:
                    self.nse_fail = 0
                    self.extra = {"bank": nse_index_last(js, "NIFTY BANK"), "vix": nse_index_last(js, "INDIA VIX")}
                    if self.on_extra:
                        try:
                            self.on_extra(self.extra, time.time())
                        except Exception as e:
                            log.warning("on_extra callback failed: %s", e)
                    self._emit(px, "NSE live", recv_ms=rtt_ms)
                    return self.NSE_EVERY
                self.nse_fail += 1
                self.total_errors += 1
            except Exception:
                self.nse_fail += 1
                self.total_errors += 1
        try:
            t0 = time.perf_counter()
            ypx = float(self.feed.spot(YF["nifty"]))
            rtt_ms = (time.perf_counter() - t0) * 1000.0
            self.yahoo_fail = 0
            self._emit(ypx, "Yahoo quote", recv_ms=rtt_ms)
        except Exception:
            self.yahoo_fail += 1
            self.total_errors += 1
        if self.nse_fail >= 3 and time.time() % 60 < self.YAHOO_EVERY:
            self.nse_fail = 2                                  # try NSE again about once a minute
        return self.YAHOO_EVERY

    def _poll(self):
        while not self.stop.is_set():
            wait = 1.0
            open_ = datetime.now(IST).weekday() < 5 and CFG.market_open <= datetime.now(IST).time() <= CFG.market_close
            if time.time() - self.stream_t > self.STREAM_SILENT and (open_ or self.last is None):
                wait = self._poll_once()
            elif not open_:
                wait = 30.0
            self.stop.wait(wait)

    def start(self):
        threading.Thread(target=self._stream, daemon=True, name="angel-stream").start()
        threading.Thread(target=self._poll, daemon=True, name="price-poll").start()
        return self


__all__ = [_k for _k in list(globals()) if not _k.startswith("__")]
