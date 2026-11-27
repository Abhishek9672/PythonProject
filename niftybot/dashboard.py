"""Local web dashboard server - ultra-low-latency SSE push (`TCP_NODELAY`), RAM/gzip wire caching,
live telemetry, and 1-click scalper & position desk APIs.

Part of the niftybot package - every module sees every name, exactly as when this
was one file (see niftybot/__init__.py)."""
from __future__ import annotations

import gzip
import socket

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
from .volume import *  # noqa: F401,F403
from .flow import *  # noqa: F401,F403
from .governance import *  # noqa: F401,F403
from .docgen import *  # noqa: F401,F403


# ---------------------------------------------------------------------------
# LOCAL DASHBOARD  (http://127.0.0.1:8050 - only this computer can open it)
# ---------------------------------------------------------------------------
DASH_HTML_FILE = WEB_DIR / "dashboard.html"
_DASH_START_T = time.time()
_DASH = {"version": 0, "struct": None, "error": None, "status": "starting", "live": None, "next": None,
         "overnight": None, "overnight_error": None, "bot": None, "history": None, "stale": False,
         "token": uuid.uuid4().hex}
_DASH_LOCK = threading.Lock()
_DASH_COND = threading.Condition()          # wakes the live (push) connections on every change
_SCALP_WAKE = threading.Event()             # dedicated zero-contention wakeup for the 1-min scalper thread
_TICK = {"price": None, "source": None, "t": 0.0, "seq": 0, "chg_tick": 0.0}
_TICK_SSE = ""
_DASH_JSON = json.dumps(_DASH, default=str, separators=(",", ":")).encode()
_DASH_JSON_GZ = gzip.compress(_DASH_JSON, compresslevel=5)
_DASH_SSE = "event: state\ndata: " + _DASH_JSON.decode() + "\n\n"
_HTML_CACHE: dict = {"mtime": -1, "raw": b"", "gz": b""}
_ACTIVE_SCALP: "ScalpEngine | None" = None
_ACTIVE_LIVEFEED: "LiveFeed | None" = None
_ACTIVE_CHAIN: "OptionChainWatch | None" = None
_ACTIVE_FLOW: "FlowWatch | None" = None
_WORKERS: dict[str, float] = {"dashboard": 0.0, "scalp": 0.0}
_INCIDENT_STATE: dict[str, bool] = {"degraded": False, "drift_shadow": False}
_METRICS = {"sse_clients": 0, "scalp_ms": 0.0, "ticks": 0, "pushes": 0, "client_resets": 0}
_BENIGN_NET_ERRS = (ConnectionResetError, BrokenPipeError, ConnectionAbortedError, TimeoutError, socket.timeout, EOFError)


def _is_benign_disconnect(exc: BaseException | None) -> bool:
    """True when a browser drops an idle HTTP/1.1 keep-alive or SSE socket (TCP RST / EPIPE)."""
    if exc is None:
        return False
    if isinstance(exc, _BENIGN_NET_ERRS):
        return True
    return isinstance(exc, OSError) and getattr(exc, "errno", None) in (32, 54, 57, 104)


def _html_bytes(accept_gzip: bool = False) -> tuple[bytes, bool]:
    """Serve dashboard.html from RAM, auto-reloading only when file mtime changes."""
    st = DASH_HTML_FILE.stat()
    if _HTML_CACHE["mtime"] != st.st_mtime_ns:
        raw = DASH_HTML_FILE.read_bytes()
        _HTML_CACHE.update(mtime=st.st_mtime_ns, raw=raw, gz=gzip.compress(raw, compresslevel=6))
    if accept_gzip and _HTML_CACHE["gz"]:
        return _HTML_CACHE["gz"], True
    return _HTML_CACHE["raw"], False


def _dash_set(**kw):
    """Publish a dashboard snapshot (pre-serialized once per version for all SSE & HTTP clients)."""
    global _DASH_JSON, _DASH_JSON_GZ, _DASH_SSE
    if kw.get("struct") is not None:
        pos = m5_pos_load()
        kw["struct"]["position"] = m5_pos_status(pos, kw["struct"]) if pos else None
    with _DASH_LOCK:
        _DASH.update(kw)
        _DASH["version"] += 1
        _DASH_JSON = json.dumps(_DASH, default=str, separators=(",", ":")).encode()
        _DASH_JSON_GZ = gzip.compress(_DASH_JSON, compresslevel=5) if len(_DASH_JSON) > 1024 else b""
        _DASH_SSE = "event: state\ndata: " + _DASH_JSON.decode() + "\n\n"
        _METRICS["pushes"] += 1
    with _DASH_COND:
        _DASH_COND.notify_all()


def _tick_set(price: float, source: str, ts: float | None = None):
    """A new live Nifty price: pushed to every open page at once."""
    global _TICK_SSE
    p_val = round(float(price), 2)
    now_ms = round(time.time() * 1000.0, 2)
    with _DASH_LOCK:
        prev = _TICK["price"]
        chg = round(p_val - prev, 2) if prev is not None else 0.0
        _TICK.update(price=p_val, source=source, t=ts or time.time(), seq=_TICK["seq"] + 1,
                     chg_tick=chg, sent_ms=now_ms)
        _TICK_SSE = "event: tick\ndata: " + json.dumps(_TICK, separators=(",", ":")) + "\n\n"
        _METRICS["ticks"] += 1
    _SCALP_WAKE.set()
    with _DASH_COND:
        _DASH_COND.notify_all()


_SCALP = {"seq": 0, "data": None}
_SCALP_JSON = b"null"
_SCALP_JSON_GZ = b""
_SCALP_SSE = ""


def _scalp_set(data: dict):
    """The 1-minute scalp reading - pre-encoded wire frame pushed on every tick."""
    global _SCALP_JSON, _SCALP_JSON_GZ, _SCALP_SSE
    sig = (data or {}).get("live") or (data or {}).get("signal") or {}
    if isinstance(sig, dict) and sig.get("latency_ms") is not None:
        _METRICS["scalp_ms"] = float(sig["latency_ms"])
    with _DASH_LOCK:
        _SCALP.update(data=data, seq=_SCALP["seq"] + 1)
        _SCALP_JSON = json.dumps(data, default=str, separators=(",", ":")).encode()
        _SCALP_JSON_GZ = gzip.compress(_SCALP_JSON, compresslevel=5) if len(_SCALP_JSON) > 1024 else b""
        _SCALP_SSE = "event: scalp\ndata: " + _SCALP_JSON.decode() + "\n\n"
        _METRICS["pushes"] += 1
    with _DASH_COND:
        _DASH_COND.notify_all()


def sse_scalp(last_s: int) -> tuple[list[str], int]:
    with _DASH_LOCK:
        if _SCALP["seq"] != last_s and _SCALP["data"] is not None:
            return [_SCALP_SSE], _SCALP["seq"]
    return [], last_s


def scalp_json(accept_gzip: bool = False) -> bytes | tuple[bytes, bool]:
    with _DASH_LOCK:
        if accept_gzip:
            return (_SCALP_JSON_GZ, True) if _SCALP_JSON_GZ else (_SCALP_JSON, False)
        return _SCALP_JSON


def tick_fresh(max_age: float = 10.0) -> tuple | None:
    with _DASH_LOCK:
        if _TICK["price"] and time.time() - _TICK["t"] <= max_age:
            return _TICK["price"], _TICK["source"]
    return None


def sse_events(last_v: int, last_seq: int) -> tuple[list[str], int, int]:
    """Server-Sent Events to send now (state when it changed, tick when it changed)."""
    out = []
    with _DASH_LOCK:
        if _DASH["version"] != last_v:
            out.append(_DASH_SSE)
            last_v = _DASH["version"]
        if _TICK["seq"] != last_seq and _TICK["price"]:
            out.append(_TICK_SSE)
            last_seq = _TICK["seq"]
    return out, last_v, last_seq


def dash_metrics() -> dict:
    with _DASH_LOCK:
        return {
            "uptime_s": round(time.time() - _DASH_START_T, 1),
            "sse_clients": _METRICS["sse_clients"],
            "client_resets": _METRICS["client_resets"],
            "scalp_ms": _METRICS["scalp_ms"],
            "latency_ms": LATENCY.snapshot(),
            "ticks": _METRICS["ticks"],
            "pushes": _METRICS["pushes"],
            "state_ver": _DASH["version"],
            "scalp_seq": _SCALP["seq"],
            "tick_seq": _TICK["seq"],
            "server_ts": time.time(),
            "sent_ms": round(time.time() * 1000.0, 2),
        }


def dash_telemetry(req: dict) -> tuple[int, dict]:
    """POST /api/telemetry - browser-measured SSE wire delivery & frame render latencies (ms)."""
    for ch in ("sse_delivery", "browser_render"):
        vals = req.get(ch)
        if isinstance(vals, list):
            for v in vals[:32]:
                try:
                    LATENCY.record(ch, float(v))
                except (TypeError, ValueError) as e:
                    log.warning("Ignored malformed %s telemetry sample %r: %s", ch, v, e)
        elif vals is not None:
            try:
                LATENCY.record(ch, float(vals))
            except (TypeError, ValueError) as e:
                log.warning("Ignored malformed %s telemetry value %r: %s", ch, vals, e)
    return 200, {"ok": True}


_M5_LAST_OPEN_TS: float = 0.0
_BOT_PROC = None


def read_bot_heartbeat() -> dict | None:
    try:
        if not BOT_HEARTBEAT_FILE.exists():
            return None
        return json.loads(BOT_HEARTBEAT_FILE.read_text())
    except Exception as e:
        log.warning("Could not read bot heartbeat %s: %s", BOT_HEARTBEAT_FILE, e)
        return None


def dash_health(now: datetime | None = None) -> tuple[int, dict]:
    """Incident-grade /health probe: HTTP 200 healthy/market_closed, HTTP 503 degraded during market hours."""
    now = now or datetime.now(IST)
    now_t = time.time()
    is_open = is_nse_trading_session(now)
    sc = _ACTIVE_SCALP
    lf = _ACTIVE_LIVEFEED
    oc_w = _ACTIVE_CHAIN or (sc.chain if sc else None)
    fl_w = _ACTIVE_FLOW or (sc.flow if sc else None)

    oc_pub = oc_w.public() if oc_w is not None else None
    fl_pub = fl_w.public() if fl_w is not None else None
    with _DASH_LOCK:
        t_ts = _TICK["t"] or (sc.last_tick_ts if sc else 0.0)
        t_src = _TICK["source"] or (sc.last_tick_src if sc else None)
        sse_n = _METRICS["sse_clients"]

    feed_g = s1_feed_gate(now, t_ts or None, t_src, oc_pub, fl_pub, enforce_chain=(oc_w is not None))
    drift_g = sc.drift.last_eval if sc is not None else {"ok": True, "shadow_active": False, "reasons": []}

    def _lag(ts_val: float) -> float | None:
        return round(max(0.0, now_t - ts_val), 1) if ts_val and ts_val > 0 else None

    bot_hb = read_bot_heartbeat()
    workers = {
        "dashboard_lag_s": _lag(_WORKERS.get("dashboard", 0.0)),
        "scalp_lag_s": _lag((sc.heartbeat_t if sc else 0.0) or _WORKERS.get("scalp", 0.0)),
        "livefeed_lag_s": _lag(lf.heartbeat_t if lf else 0.0),
        "option_chain_lag_s": _lag(oc_w.heartbeat_t if oc_w else 0.0),
        "order_bot_lag_s": _lag(float((bot_hb or {}).get("ts") or 0.0)),
        "order_bot_pid": (bot_hb or {}).get("pid"),
        "order_bot_status": (bot_hb or {}).get("status", "unstarted"),
    }
    feed_errors = {
        "nse_spot_consecutive": int(lf.nse_fail) if lf else 0,
        "yahoo_spot_consecutive": int(lf.yahoo_fail) if lf else 0,
        "spot_total_errors": int(lf.total_errors) if lf else 0,
        "option_chain_errors": int(getattr(oc_w, "error_count", 0)) if oc_w else 0,
        "flow_errors": dict(getattr(fl_w, "error", {}) or {}) if fl_w else {},
    }

    degraded_reasons = list(feed_g.get("reasons") or [])
    if is_open:
        if workers["dashboard_lag_s"] is not None and workers["dashboard_lag_s"] > 20.0:
            degraded_reasons.append(f"dashboard worker lag {workers['dashboard_lag_s']}s")
        if workers["scalp_lag_s"] is not None and workers["scalp_lag_s"] > 15.0:
            degraded_reasons.append(f"scalp worker lag {workers['scalp_lag_s']}s")
        if workers["order_bot_lag_s"] is not None and workers["order_bot_lag_s"] > 150.0:
            degraded_reasons.append(f"order bot watchdog lag {workers['order_bot_lag_s']}s")
    if drift_g.get("shadow_active"):
        degraded_reasons.append("model demoted to SHADOW due to live drift: " + "; ".join(drift_g.get("reasons") or []))

    degraded = len(degraded_reasons) > 0
    if degraded != _INCIDENT_STATE["degraded"]:
        _INCIDENT_STATE["degraded"] = degraded
        if degraded:
            log.warning("INCIDENT DEGRADED_MODE=ON reasons=%s", json.dumps(degraded_reasons))
        else:
            log.info("INCIDENT DEGRADED_MODE=CLEARED")

    status_str = "degraded" if degraded else ("healthy" if is_open else "market_closed")
    code = 503 if (degraded and is_open) else 200
    return code, {
        "status": status_str,
        "degraded": degraded,
        "market_open": is_open,
        "degraded_reasons": degraded_reasons,
        "config_id": s1_config_fingerprint(sc.M if sc else None),
        "mode": "LIVE" if IS_LIVE else "PAPER",
        "connections": {"sse_clients": sse_n, "client_resets": _METRICS["client_resets"]},
        "feeds": feed_g["feeds"],
        "feed_errors": feed_errors,
        "workers": {**workers, "watchdog_halted": bool(_BOT_WATCH_STATE.get("halted"))},
        "latency_ms": LATENCY.snapshot(),
        "drift": drift_g,
        "portfolio": portfolio_exposure(sc, day=now.date()),
        "uptime_s": round(now_t - _DASH_START_T, 1),
        "ts": now.isoformat(timespec="seconds"),
    }


def dash_position(req: dict, now: datetime | None = None, enforce_session: bool = True) -> tuple[int, dict]:
    """POST /api/position  {"action": "open", "side": "CALL"|"PUT"}  or  {"action": "close"}.
    Safety gates default ON: unified 09:20-15:10 IST session + holiday check, s1_feed_gate freshness,
    cooldown, and cross-process locked shared RISK_BUDGET."""
    global _M5_LAST_OPEN_TS
    with _DASH_LOCK:
        S = _DASH.get("struct")
        t_ts = _TICK["t"]
        t_src = _TICK["source"]
    if not S:
        return 409, {"error": "no reading yet"}
    nowh = next((h for h in S["horizons"] if h["key"] == "NOW"), {})
    price = nowh.get("price") or S["close"]
    if req.get("action") == "open":
        side = str(req.get("side", "")).upper()
        if side not in ("CALL", "PUT"):
            return 400, {"error": "side must be CALL or PUT"}
        enforce_gates = bool(enforce_session)
        cur_now = now or datetime.now(IST)
        try:
            lock_cm = cross_process_risk_lock()
        except RiskLockTimeoutError as e:
            return 409, {"error": str(e)}
        try:
            with lock_cm:
                if m5_pos_load():
                    return 409, {"error": "a paper position is already open - close it first"}
            if enforce_gates:
                in_session = is_nse_trading_session(cur_now, SCALP_ENTRY_START, SCALP_ENTRY_END)
                if not in_session:
                    s1_log_blocked({
                        "time": cur_now.strftime("%Y-%m-%d %H:%M:%S"), "bar": cur_now.strftime("%H:%M"),
                        "source": "m5_advisor", "side": side, "spot": price,
                        "primary_reason": "market closed, NSE holiday, or outside 09:20-15:10 IST window",
                        "all_reasons": "30-min paper entries blocked outside 09:20-15:10 IST NSE session",
                        "config_id": s1_config_fingerprint(_ACTIVE_SCALP.M if _ACTIVE_SCALP else None),
                    })
                    return 409, {"error": "market closed / holiday / outside 09:20-15:10 IST trading window"}
                sc = _ACTIVE_SCALP
                oc_w = _ACTIVE_CHAIN or (sc.chain if sc else None)
                fl_w = _ACTIVE_FLOW or (sc.flow if sc else None)
                spot_ts = t_ts or (sc.last_tick_ts if sc else None)
                spot_src = t_src or (sc.last_tick_src if sc else None)
                fg = s1_feed_gate(
                    cur_now,
                    spot_ts or None,
                    spot_src,
                    oc_w.public() if oc_w is not None else None,
                    fl_w.public() if fl_w is not None else None,
                    enforce_chain=(oc_w is not None),
                )
                if not fg["ok"]:
                    why = "; ".join(fg["reasons"]) or "data feed stale"
                    s1_log_blocked({
                        "time": cur_now.strftime("%Y-%m-%d %H:%M:%S"), "bar": cur_now.strftime("%H:%M"),
                        "source": "m5_advisor", "side": side, "spot": price,
                        "primary_reason": why, "all_reasons": why,
                        "config_id": s1_config_fingerprint(sc.M if sc else None),
                    })
                    return 409, {"error": f"blocked by stale feed: {why}"}
                cd_s = float(PROD_SCALP_CONFIG["manual_cooldown_s"])
                elapsed = cur_now.timestamp() - _M5_LAST_OPEN_TS
                if _M5_LAST_OPEN_TS > 0 and 0 <= elapsed < cd_s:
                    rem = int(math.ceil(cd_s - elapsed))
                    return 409, {"error": f"30-min ticket cooldown active ({rem}s remaining)"}
            h30 = next((h for h in S["horizons"] if h["key"] == "30 MIN"), {})
            size30_pts = float(h30.get("size_pts") or 30)
            stop_est = max(M5_POS_RULES["stop_x"] * size30_pts, M5_POS_RULES["min_stop"])
            lot = nifty_lot_size()
            prem_est = float(M5_OPTION_RULES["premium"])
            risk_1lot = (0.5 * stop_est + M5_OPTION_COST_PTS()) * lot
            cap = float(CFG.risk.capital)
            est_lots = max(1, min(
                int(cap * float(CFG.options.max_risk_pct) / 100.0 // max(risk_1lot, 1.0)),
                int(cap * float(CFG.options.max_premium_pct) / 100.0 // max(prem_est * lot, 1.0)),
            ))
            port_g = portfolio_risk_check(side, risk_1lot * est_lots, prem_est * lot * est_lots,
                                          _ACTIVE_SCALP, day=cur_now.date(), book="m5_advisor")
            if not port_g["ok"]:
                return 409, {"error": "; ".join(port_g["reasons"])}
            pd30 = h30.get("p_down")
            p_side = None if pd30 is None else (1 - pd30 if side == "CALL" else pd30)
            best = (S.get("option") or {}).get("lean")
            pos = m5_pos_open(side, price, size30_pts, now=cur_now,
                              p_side_entry=p_side, best_side=best, lots=est_lots, premium=prem_est)
            if enforce_gates:
                _M5_LAST_OPEN_TS = cur_now.timestamp()
                rebind(_M5_LAST_OPEN_TS=_M5_LAST_OPEN_TS)
        except RiskLockTimeoutError as e:
            return 409, {"error": str(e)}
        _dash_set(struct=dict(S))
        return 200, pos
    if req.get("action") == "close":
        row = m5_pos_close(price, str(req.get("reason") or "closed by you")[:60], now=now)
        _dash_set(struct=dict(S))
        return 200, row or {}
    return 400, {"error": "unknown action"}


def dash_scalp_action(req: dict) -> tuple[int, dict]:
    """POST /api/scalp/action - 1-click scalper desk controls."""
    if _ACTIVE_SCALP is None:
        return 409, {"error": "scalp engine is not running yet"}
    code, out = _ACTIVE_SCALP.action(req)
    if code == 200:
        _scalp_set(_ACTIVE_SCALP.state())
    return code, out


def dash_state_json(since: int | None = None, accept_gzip: bool = False) -> bytes | tuple[bytes, bool]:
    """Full state, or a tiny 'nothing changed' reply when the page already has this version."""
    with _DASH_LOCK:
        if since is not None and since == _DASH["version"]:
            tiny = json.dumps({"version": since, "same": True}).encode()
            return (tiny, False) if accept_gzip else tiny
        if accept_gzip:
            return (_DASH_JSON_GZ, True) if _DASH_JSON_GZ else (_DASH_JSON, False)
        return _DASH_JSON


DASH_LAST_FILE = BASE_DIR / "dashboard_last.json"


def dash_save_last():
    """Keep the latest reading on disk so a restart shows something useful immediately."""
    try:
        with _DASH_LOCK:
            keep = {k: _DASH.get(k) for k in ("struct", "overnight", "bot", "history")}
        tmp = DASH_LAST_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(keep, default=str))
        os.replace(tmp, DASH_LAST_FILE)
    except Exception as e:
        log.info("Could not save dashboard snapshot: %s", e)


def dash_load_last():
    try:
        d = json.loads(DASH_LAST_FILE.read_text())
    except Exception:
        return
    _dash_set(**{k: v for k, v in d.items() if v is not None}, stale=True,
              status="showing the last saved reading - updating...")


HISTORY_TRIES_FILE = BASE_DIR / "history_downloads.json"


def history_attempt_due(kind: str) -> bool:
    """Big history downloads are tried at most once a day (records the try)."""
    try:
        d = json.loads(HISTORY_TRIES_FILE.read_text())
    except Exception:
        d = {}
    if d.get(kind) == str(today_ist()):
        return False
    d[kind] = str(today_ist())
    try:
        HISTORY_TRIES_FILE.write_text(json.dumps(d))
    except Exception as e:
        log.warning("Could not save history attempt state to %s: %s", HISTORY_TRIES_FILE, e)
    return True


_PX_CACHE: dict = {}


def bot_summary(feed=None) -> dict:
    """What the paper trading bot is doing, read from its own files (works whoever runs it)."""
    st = State()
    out = {"realised_today": round(st.realised_today, 2), "realised_total": round(st.realised_total, 2),
           "trades_today": st.trades_today, "kill_switch": KILL_FILE.exists(), "risk_lock": RISK_LOCK_FILE.exists(),
           "positions": [], "options": [], "decisions": [], "trades": []}
    unreal = 0.0
    for sym, p in st.positions.items():
        px = None
        if feed is not None:
            hit = _PX_CACHE.get(sym)
            if hit and time.time() - hit[0] < 30:
                px = hit[1]
            else:
                try:
                    px = float(feed.spot(f"{sym}.NS"))
                    _PX_CACHE[sym] = (time.time(), px)
                except Exception:
                    px = hit[1] if hit else None
        u = (px - p.entry) * p.qty if px else None
        unreal += u or 0.0
        out["positions"].append({"symbol": sym, "qty": p.qty, "entry": round(p.entry, 2), "price": px,
                                 "stop": round(p.stop_loss, 2), "target": round(p.target, 2),
                                 "since": p.entry_date, "unrealised": None if u is None else round(u, 0)})
    for name, o in st.options.items():
        out["options"].append({"name": o.name, "qty": o.qty, "entry": round(o.entry, 2),
                               "stop": round(o.stop_loss, 2), "target": round(o.target, 2), "since": o.entry_date})
    out["unrealised"] = round(unreal, 0)
    if DECISIONS_FILE.exists():
        try:
            d = pd.read_csv(DECISIONS_FILE).tail(8)
            for _, r in d.iloc[::-1].iterrows():
                out["decisions"].append({"time": str(r.get("time", ""))[11:16], "date": str(r.get("time", ""))[:10],
                                         "score": str(r.get("score", "")), "regime": str(r.get("regime", "")),
                                         "confirmed": "" if pd.isna(r.get("confirmed")) else str(r.get("confirmed")),
                                         "outcome": str(r.get("outcome", ""))[:140]})
        except Exception as e:
            log.warning("Could not read recent decisions for bot summary: %s", e)
    if TRADE_LOG.exists():
        try:
            t = pd.read_csv(TRADE_LOG).tail(8)
            for _, r in t.iloc[::-1].iterrows():
                out["trades"].append({k: (None if pd.isna(r.get(k)) else r.get(k))
                                      for k in ("symbol", "asset", "qty", "entry", "exit", "exit_time", "reason", "pnl")})
        except Exception as e:
            log.warning("Could not read recent trades for bot summary: %s", e)
    return out


class LivePrice:
    """Nifty's latest price within a second or two: Angel One LTP if its keys are set,
    otherwise Yahoo's quote. Never raises - returns (price, source) or (None, reason)."""

    def __init__(self, feed):
        self.feed, self.angel, self.angel_err = feed, None, None
        if AngelData.available():
            try:
                self.angel = AngelData()
            except Exception as e:
                self.angel_err = str(e)[:80]
                log.warning("Angel One live price unavailable (%s) - using Yahoo", e)

    def get(self) -> tuple[float | None, str]:
        if self.angel is not None:
            try:
                return self.angel.ltp(), "Angel One live"
            except Exception as e:
                log.info("Angel LTP failed: %s", e)
        try:
            return float(self.feed.spot(YF["nifty"])), "Yahoo quote"
        except Exception as e:
            return None, f"no live price ({str(e)[:40]})"


def m5_refresh_now(feed, C: dict, now: datetime, live: tuple | None = None) -> dict | None:
    """Fast update between full readings: just the forming candle, from a live price if we have one."""
    nx = C["last"] + pd.Timedelta(minutes=5)
    if now >= (nx + pd.Timedelta(minutes=5)).to_pydatetime():
        return None
    C2 = dict(C)
    if live and live[0]:
        prev = C.get("forming")
        opn = prev[1] if prev and prev[0] == nx else C["close"]
        C2["forming"], C2["price_source"] = (nx, opn, float(live[0])), live[1]
        C2["now"] = now
        S = m5_struct(C2)
        S["time"] = now.strftime("%H:%M:%S")
        return S
    feed._intra.pop((YF["nifty"], "5m"), None)
    raw = feed.intraday(YF["nifty"], "5m", "1d")
    if nx not in raw.index:
        return None
    fc = raw.loc[nx]
    C2["now"], C2["forming"] = now, (nx, float(fc.Open), float(fc.Close))
    td = raw[(raw.index.date == C["last"].date()) & (raw.index <= nx)]
    C2["today"] = [{"t": t.strftime("%H:%M"), "o": round(float(r.Open), 2), "h": round(float(r.High), 2),
                    "l": round(float(r.Low), 2), "c": round(float(r.Close), 2)} for t, r in td.iterrows()]
    return m5_struct(C2)


def dashboard_step(feed, st: dict, now: datetime | None = None):
    """One tick of the dashboard worker. `st` keeps cache / last slot / last reading between ticks."""
    _WORKERS["dashboard"] = time.time()
    now = now or datetime.now(IST)
    is_open = is_nse_trading_session(now, CFG.market_open, CFG.market_close)
    slot = ((now.hour * 60 + now.minute) // 5) * 5
    due = st.get("first", True) or (is_open and now.time() >= dtime(9, 20) and slot != st.get("slot")
                                    and now.second >= 20)
    status = "market open" if is_open else "market closed"
    if st.get("market_status") != status:
        st["market_status"] = status
        _dash_set(status=status, next=None if not is_open else _DASH.get("next"))
    if due:
        st.update(first=False, slot=slot)
        try:
            feed._intra.clear()
            _, row = m5_report(feed, now, st.setdefault("cache", {}))
            st["C"] = row.get("_C")
            if is_open:
                m5_log(m5_log_row(row))
            live = m5_live_record(m5_completed(m5_load(feed)[0], now))
            nxt = f"{(slot + 5) // 60:02d}:{(slot + 5) % 60:02d}:20" if is_open else None
            _dash_set(struct=row["struct"], error=None, status=status, live=live, next=nxt, stale=False)
        except Exception as e:
            log.warning("Dashboard reading failed: %s", e)
            _dash_set(error=str(e)[:300], status=status)
    elif (getattr(feed, "history", None) and now.weekday() < 5 and dtime(9, 30) <= now.time() <= dtime(15, 35)
          and time.time() - st.get("on_t", 0) >= 900):
        st["on_t"] = time.time()
        try:
            O = overnight_analysis(feed, now, KNOWN_HOLIDAYS, st.setdefault("on_cache", {}))
            _dash_set(overnight=O, overnight_error=None)
        except Exception as e:
            log.warning("Overnight analysis failed: %s", e)
            _dash_set(overnight_error=str(e)[:200])
    elif is_open and st.get("C") and time.time() - st.get("light", 0) >= st.get("fast_sec", 3):
        st["light"] = time.time()
        try:
            lp = st.get("live")
            S = m5_refresh_now(feed, st["C"], now, tick_fresh() or (lp.get() if lp else None))
            if S:
                _dash_set(struct=S, status=status)
        except Exception as e:
            log.warning("Fast 5-min refresh failed: %s", e)


def _bot_lock_held(live: bool = False) -> bool:
    """Non-destructively probe whether another OS process holds the paper/live bot flock."""
    path = LOCK_FILE.with_name("bot_live.lock" if live else LOCK_FILE.name)
    if not path.exists():
        return False
    try:
        import fcntl
        fd = os.open(path, os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
            return False
        except OSError:
            return True
        finally:
            os.close(fd)
    except Exception as e:
        log.warning("Could not probe bot lock %s: %s", path, e)
        return False


BOT_STARTUP_GRACE_S = 120.0
BOT_MAX_RESTARTS = 3
BOT_RESTART_WINDOW_S = 300.0
_BOT_WATCH_STATE: dict = {"pid": None, "spawned_ts": 0.0, "restarts": [], "halted": False}


def reset_bot_watchdog_state():
    """Reset supervisor restart history and grace tracking (used on fresh startup and in unit tests)."""
    _BOT_WATCH_STATE.update(pid=None, spawned_ts=0.0, restarts=[], halted=False)


def resume_bot_watchdog(respawn_fn=None) -> dict:
    """Clear a halted watchdog circuit-breaker and respawn the isolated paper bot if needed."""
    global _BOT_PROC
    allow_spawn = respawn_fn is not None or _ACTIVE_LIVEFEED is not None or _BOT_PROC is not None
    use_respawn = respawn_fn or spawn_bot_process
    _BOT_WATCH_STATE.update(restarts=[], halted=False)
    try:
        ExecDB().event("-", "WATCHDOG_RESUMED", "manual watchdog resume requested")
    except Exception as e:
        log.warning("Could not record WATCHDOG_RESUMED event: %s", e)
    spawned_pid = None
    if allow_spawn and (_BOT_PROC is None or _BOT_PROC.poll() is not None) and not _bot_lock_held(live=False):
        _BOT_PROC = use_respawn()
        if _BOT_PROC is not None:
            spawned_pid = _BOT_PROC.pid
            _BOT_WATCH_STATE["pid"] = spawned_pid
            _BOT_WATCH_STATE["spawned_ts"] = time.time()
            _dash_set(bot_owner=f"isolated subprocess (pid {spawned_pid}, watchdog resumed)", stale=False)
    else:
        _dash_set(bot_owner="watchdog resumed", stale=False)
    return {"ok": True, "halted": False, "pid": spawned_pid or (_BOT_PROC.pid if _BOT_PROC else None)}


def handle_bot_watchdog_tick(hb: dict | None, now_ist: datetime, bot_proc=None,
                             alert_fn=None, respawn_fn=None) -> dict:
    """PID-matched supervisor watchdog with 120s startup grace and 3-restarts-in-5-minutes circuit breaker."""
    alert_fn = alert_fn or Alerter()
    respawn_fn = respawn_fn or spawn_bot_process
    now_ep = now_ist.timestamp()
    action = "ok"
    new_proc = bot_proc

    if bot_proc is not None and _BOT_WATCH_STATE.get("pid") != bot_proc.pid:
        _BOT_WATCH_STATE["pid"] = bot_proc.pid
        _BOT_WATCH_STATE["spawned_ts"] = now_ep

    def _try_respawn(reason_tag: str):
        recent = [t for t in _BOT_WATCH_STATE["restarts"] if 0.0 <= (now_ep - t) <= BOT_RESTART_WINDOW_S]
        _BOT_WATCH_STATE["restarts"] = recent
        if _BOT_WATCH_STATE["halted"] or len(recent) >= BOT_MAX_RESTARTS:
            if not _BOT_WATCH_STATE["halted"]:
                _BOT_WATCH_STATE["halted"] = True
                msg_halt = (f"WATCHDOG HALTED: order bot restarted {len(recent)} times in "
                            f"{int(BOT_RESTART_WINDOW_S // 60)} minutes ({reason_tag}) - auto-respawn stopped")
                alert_fn(msg_halt, "CRITICAL")
                try:
                    ExecDB().event("-", "WATCHDOG_HALTED", f"restarts={len(recent)} reason={reason_tag}")
                except Exception as e:
                    log.warning("Could not record watchdog halt event: %s", e)
                _dash_set(bot_owner="HALTED by watchdog (3 restarts in 5m)", stale=True)
            return None, True
        _BOT_WATCH_STATE["restarts"].append(now_ep)
        spawned = respawn_fn()
        if spawned is not None:
            _BOT_WATCH_STATE["pid"] = spawned.pid
            _BOT_WATCH_STATE["spawned_ts"] = now_ep
        return spawned, False

    if bot_proc is not None and bot_proc.poll() is not None and not STOP_REQUESTED.is_set():
        rc_exit = bot_proc.returncode
        if not _BOT_WATCH_STATE["halted"]:
            alert_fn(f"WATCHDOG: paper order bot subprocess (pid={bot_proc.pid}) exited (code={rc_exit}) - restarting",
                     "WARNING")
        if not _bot_lock_held(live=False):
            new_proc, halted_now = _try_respawn(f"exited_rc_{rc_exit}")
            if halted_now:
                return {"action": "halted_restart_limit", "proc": None}
            if new_proc is not None:
                _dash_set(bot_owner=f"isolated subprocess (pid {new_proc.pid}, restarted)")
                action = "restarted_exited"
                return {"action": action, "proc": new_proc}

    if is_nse_trading_session(now_ist, CFG.market_open, CFG.market_close):
        running_child = new_proc is not None and new_proc.poll() is None
        proc_age = max(0.0, now_ep - float(_BOT_WATCH_STATE.get("spawned_ts") or now_ep)) if running_child else None

        # 1) Never judge a running child process from a stale heartbeat written by a DIFFERENT PID
        if running_child and (not hb or hb.get("pid") != new_proc.pid):
            if proc_age is not None and proc_age < BOT_STARTUP_GRACE_S:
                return {"action": "starting_grace" if action == "ok" else action, "proc": new_proc}
            msg_init = f"WATCHDOG CRITICAL: order bot subprocess (pid={new_proc.pid}) wrote no matching heartbeat after {proc_age:.0f}s"
            alert_fn(msg_init, "CRITICAL")
            return {"action": "alerted_uninitialized", "proc": new_proc}

        if hb:
            hb_status = str(hb.get("status") or "")
            hb_started = float(hb.get("started_ts") or hb.get("ts") or 0.0)
            # 2) Respect 120s startup grace while startup_checks() runs
            if hb_status == "starting" and (now_ep - hb_started) < BOT_STARTUP_GRACE_S:
                return {"action": "starting_grace" if action == "ok" else action, "proc": new_proc}

            lag = now_ep - float(hb.get("ts") or 0.0)
            if lag > 150.0:
                pid = hb.get("pid")
                mode = hb.get("mode", "PAPER")
                msg = f"WATCHDOG CRITICAL: order bot (pid={pid}, mode={mode}) heartbeat stalled for {lag:.0f}s"
                alert_fn(msg, "CRITICAL")
                try:
                    ExecDB().event("-", "WATCHDOG_STALE_HEARTBEAT", f"pid={pid} mode={mode} lag={lag:.0f}s")
                except Exception as e:
                    log.warning("Could not record watchdog audit event: %s", e)
                _dash_set(bot_owner=f"STALLED ({lag:.0f}s lag, pid {pid}) - watchdog intervening", stale=True)
                action = "alerted_stale"
                if running_child and pid == new_proc.pid and mode == "PAPER" and lag > 180.0:
                    try:
                        new_proc.terminate()
                        try:
                            new_proc.wait(timeout=3)
                        except Exception:
                            new_proc.kill()
                    except Exception as e:
                        log.warning("Watchdog kill of hung paper bot pid=%s failed: %s", new_proc.pid, e)
                    resp, halted_now = _try_respawn("hung_heartbeat")
                    new_proc = resp
                    if halted_now:
                        action = "halted_restart_limit"
                    elif new_proc is not None:
                        _dash_set(bot_owner=f"isolated subprocess (pid {new_proc.pid}, respawned after hang)")
                        action = "respawned_hung"
    return {"action": action, "proc": new_proc}


def spawn_bot_process() -> subprocess.Popen | None:
    """Spawn the paper order bot in its own isolated OS process so a dashboard hang can never stall exits."""
    entry_script = ROOT_DIR / "nifty50_bot.py"
    if not entry_script.exists():
        return None
    try:
        proc = subprocess.Popen(
            [sys.executable, str(entry_script), "run"],
            cwd=str(ROOT_DIR),
            stdin=subprocess.DEVNULL,
        )
        _BOT_WATCH_STATE["pid"] = proc.pid
        _BOT_WATCH_STATE["spawned_ts"] = time.time()
        log.info("Spawned isolated paper order bot subprocess (pid=%d)", proc.pid)
        return proc
    except Exception as e:
        log.warning("Could not spawn isolated bot subprocess (%s)", e)
        return None


def run_dashboard(port: int = 8050, open_browser: bool = True):
    global _ACTIVE_SCALP, _ACTIVE_LIVEFEED, _ACTIVE_CHAIN, _ACTIVE_FLOW, _BOT_PROC
    from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
    import webbrowser
    if not DASH_HTML_FILE.exists():
        sys.exit(f"{DASH_HTML_FILE} is missing - it belongs in the web/ folder")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self):
            super().setup()
            try:
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except Exception as e:
                log.debug("TCP_NODELAY failed on client socket: %s", e)

        def handle(self):
            try:
                super().handle()
            except BaseException as e:
                if _is_benign_disconnect(e):
                    with _DASH_LOCK:
                        _METRICS["client_resets"] += 1
                    self.close_connection = True
                else:
                    raise

        def log_message(self, *a):
            pass

        def _wants_gzip(self) -> bool:
            return "gzip" in (self.headers.get("Accept-Encoding") or "")

        def _send(self, code: int, body: bytes, ctype: str, is_gzip: bool = False):
            try:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'unsafe-inline'; "
                                 "script-src 'unsafe-inline'; connect-src 'self'; img-src 'self' data:")
                if is_gzip:
                    self.send_header("Content-Encoding", "gzip")
                    self.send_header("Vary", "Accept-Encoding")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except BaseException as e:
                if _is_benign_disconnect(e):
                    with _DASH_LOCK:
                        _METRICS["client_resets"] += 1
                    self.close_connection = True
                else:
                    raise

        def do_POST(self):
            p = self.path.split("?")[0]
            if p not in ("/api/position", "/api/scalp/action", "/api/telemetry", "/api/watchdog/resume"):
                return self._send(404, b"not found", "text/plain")
            if self.headers.get("X-Token") != _DASH["token"]:          # only our own page can post
                return self._send(403, b"forbidden", "text/plain")
            try:
                n = min(int(self.headers.get("Content-Length") or 0), 2000)
                req = json.loads(self.rfile.read(n) or b"{}")
                if p == "/api/position":
                    code, out = dash_position(req, enforce_session=True)
                elif p == "/api/telemetry":
                    code, out = dash_telemetry(req)
                elif p == "/api/watchdog/resume":
                    code, out = 200, resume_bot_watchdog()
                else:
                    code, out = dash_scalp_action(req)
            except Exception as e:
                code, out = 400, {"error": str(e)[:200]}
            self._send(code, json.dumps(out, default=str).encode(), "application/json")

        def _stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            with _DASH_LOCK:
                _METRICS["sse_clients"] += 1
            last_v, last_seq, last_s, last_ping = -1, -1, -1, time.time()
            try:
                self.wfile.write(b"retry: 1000\n\n")
                self.wfile.flush()
                while not STOP_REQUESTED.is_set():
                    out, last_v, last_seq = sse_events(last_v, last_seq)
                    sc, last_s = sse_scalp(last_s)
                    if sc:
                        out += sc
                    if out:
                        self.wfile.write("".join(out).encode())
                        self.wfile.flush()
                        last_ping = time.time()
                    elif time.time() - last_ping > 12:
                        ping = f"event: ping\ndata: {json.dumps(dash_metrics(), separators=(',', ':'))}\n\n"
                        self.wfile.write(ping.encode())
                        self.wfile.flush()
                        last_ping = time.time()
                    with _DASH_COND:
                        _DASH_COND.wait(timeout=1.0)
            except (BrokenPipeError, ConnectionResetError, OSError) as e:
                log.debug("SSE stream client disconnected: %s", e)
            finally:
                with _DASH_LOCK:
                    _METRICS["sse_clients"] = max(0, _METRICS["sse_clients"] - 1)

        def do_GET(self):
            p = self.path.split("?")[0]
            if p == "/api/stream":
                return self._stream()
            gz = self._wants_gzip()
            if p in ("/", "/index.html"):
                body, is_gz = _html_bytes(gz)
                self._send(200, body, "text/html; charset=utf-8", is_gz)
            elif p == "/api/scalp":
                body, is_gz = scalp_json(accept_gzip=gz)
                self._send(200, body, "application/json", is_gz)
            elif p == "/api/metrics":
                self._send(200, json.dumps(dash_metrics(), separators=(",", ":")).encode(), "application/json")
            elif p == "/health":
                h_code, h_obj = dash_health()
                self._send(h_code, json.dumps(h_obj, default=str, separators=(",", ":")).encode(), "application/json")
            elif p == "/api/reconcile":
                self._send(200, json.dumps(s1_reconcile(), default=str, separators=(",", ":")).encode(), "application/json")
            elif p == "/api/state":
                since = None
                if "?v=" in self.path:
                    try:
                        since = int(self.path.split("?v=")[1].split("&")[0])
                    except ValueError as e:
                        log.warning("Invalid ?v= query parameter on /api/state (%r): %s", self.path, e)
                body, is_gz = dash_state_json(since, accept_gzip=gz)
                self._send(200, body, "application/json", is_gz)
            else:
                self._send(404, b"not found", "text/plain")

    class DashboardServer(ThreadingHTTPServer):
        request_queue_size = 64
        allow_reuse_address = True

        def handle_error(self, request, client_address):
            exc = sys.exc_info()[1]
            if _is_benign_disconnect(exc):
                with _DASH_LOCK:
                    _METRICS["client_resets"] += 1
                return
            super().handle_error(request, client_address)

    srv = DashboardServer(("127.0.0.1", port), Handler)         # this computer only
    srv.daemon_threads = True
    feed = DataFeed()
    dash_load_last()

    # 1) Isolated paper trading bot subprocess + heartbeat watchdog (unless 9:05 auto-start already runs it)
    if not _bot_lock_held(live=False):
        _BOT_PROC = spawn_bot_process()
        if _BOT_PROC is not None:
            _dash_set(bot_owner=f"isolated subprocess (pid {_BOT_PROC.pid}) + watchdog")
        elif try_acquire_lock(live=False):
            threading.Thread(target=lambda: Bot(live=False).run(auto=False), daemon=True, name="bot-fallback").start()
            _dash_set(bot_owner="running inside dashboard (fallback)")
        else:
            _dash_set(bot_owner="already running separately (auto-start) - shown here")
    else:
        _dash_set(bot_owner="already running separately (auto-start) - monitored via heartbeat")

    def bot_watchdog_thread():
        """Supervisor watchdog monitoring the isolated order-bot process & its heartbeat file."""
        global _BOT_PROC
        alerter = Alerter()
        while not STOP_REQUESTED.wait(10.0):
            res = handle_bot_watchdog_tick(read_bot_heartbeat(), datetime.now(IST),
                                           bot_proc=_BOT_PROC, alert_fn=alerter)
            _BOT_PROC = res["proc"]

    threading.Thread(target=bot_watchdog_thread, daemon=True, name="bot-supervisor").start()

    # 2) history: 5-min topped up to ~5 years, then 1-min (scalping) - in the background, once a day
    scalp = ScalpEngine(feed, publish=_scalp_set, enforce_prod=True)
    _ACTIVE_SCALP = scalp

    def history_thread():
        h = hist5_load(YF["nifty"])
        days = 0 if h is None else len(set(h.index.date))
        _dash_set(history={"status": "ok" if days else "no history yet", "days": days})
        if days < 1000 and history_attempt_due("5m"):
            _dash_set(history={"status": "downloading 5 years of 5-min history...", "days": days})
            try:
                src, got = backfill_5m(5.0)
                _M5_SER.clear()
                days = got.get(YF["nifty"], days)
                _dash_set(history={"status": f"ok (from {src})", "days": days})
            except Exception as e:
                _dash_set(history={"status": f"download failed: {str(e)[:120]}" if not days else "ok", "days": days,
                                   "note": f"5-year download failed: {str(e)[:120]}"})
        if s1_days() < 200 and history_attempt_due("1m"):
            scalp.status = "downloading 5 years of 1-minute history (a few minutes)..."
            _scalp_set(scalp.state())
            try:
                backfill_5m(5.0, minutes=1)
            except Exception as e:
                scalp.dl_error = f"1-minute download failed: {str(e)[:120]}"
                log.warning("1-minute history download failed: %s", e)
        scalp.load_tails()
        scalp.train()
    threading.Thread(target=history_thread, daemon=True).start()

    # 3) option chain every minute (cost, IV, Greeks, PCR, OI, Max Pain)
    chain = OptionChainWatch(DataFeed(), spot=lambda: (tick_fresh() or (None,))[0],
                             on_update=lambda S: _scalp_set(scalp.state())).start()
    _ACTIVE_CHAIN = chain
    scalp.chain = chain
    scalp.view30 = lambda: ((_DASH.get("struct") or {}).get("option") or {}).get("lean")
    # 4) money flow every 5 s: all 50 stocks + futures/options orderflow
    scalp.flow = FlowWatch(DataFeed(), on_update=lambda: _scalp_set(scalp.state()), chain=chain).start()
    _ACTIVE_FLOW = scalp.flow

    def scalp_thread():
        """Dedicated scalp loop woken directly by _SCALP_WAKE on every tick."""
        last_seq = -1
        last_idle = 0.0
        last_close = today_ist() if datetime.now(IST).time() >= dtime(15, 36) else None
        while not STOP_REQUESTED.is_set():
            _SCALP_WAKE.wait(timeout=1.0)
            _SCALP_WAKE.clear()
            _WORKERS["scalp"] = time.time()
            with _DASH_LOCK:
                seq = _TICK["seq"]
            now_t = time.time()
            if seq == last_seq and now_t - last_idle < 5.0:
                continue
            last_seq, last_idle = seq, now_t
            now = datetime.now(IST)
            try:
                _scalp_set(scalp.step(now))
            except Exception as e:
                log.info("Scalp step failed: %s", e)
            if now.time() >= dtime(15, 36) and last_close != now.date() and (scalp.M or {}).get("ok"):
                last_close = now.date()
                scalp.load_tails()
                scalp.train()
    threading.Thread(target=scalp_thread, daemon=True, name="scalp").start()

    def worker():
        st = {"live": LivePrice(feed), "fast_sec": 3}
        lp = st["live"]

        def on_tick(p, src, t):
            LIVE_PRICES[YF["nifty"]] = (p, t or time.time())
            scalp.on_tick(p, src, t)
            _tick_set(p, src, t)

        def on_extra(e, t):
            for k, sym in (("bank", YF["banknifty"]), ("vix", YF["vix"])):
                if e.get(k):
                    LIVE_PRICES[sym] = (e[k], t or time.time())
            scalp.on_tick(None, "", t, e)
        _ACTIVE_LIVEFEED = LiveFeed(DataFeed(), on_tick, angel=lp.angel, on_extra=on_extra).start()
        print("Live price: " + ("Angel One tick stream (real time)" if lp.angel else
                                "NSE every ~1.0 s, Yahoo as backup" + (f" - Angel One not used: {lp.angel_err}" if lp.angel_err else
                                                                     " - set the ANGEL_* keys for tick-by-tick prices")))
        while not STOP_REQUESTED.is_set():
            dashboard_step(feed, st)
            if time.time() - st.get("bot_t", 0) >= 8:
                st["bot_t"] = time.time()
                try:
                    _dash_set(bot=bot_summary(feed), stale=False if st.get("C") else _DASH.get("stale"))
                except Exception as e:
                    log.info("Bot summary failed: %s", e)
            if time.time() - st.get("save_t", 0) >= 60:
                st["save_t"] = time.time()
                dash_save_last()
            STOP_REQUESTED.wait(1)

    threading.Thread(target=worker, daemon=True).start()
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{port}"
    print(f"Dashboard running at {url}  - press Ctrl+C to stop.\n"
          f"  paper bot: {_DASH.get('bot_owner')} | 1-min pro scalper, money flow, 5-min view, Greeks, overnight, news\n"
          f"  ultra-low-latency SSE push active")
    if open_browser:
        webbrowser.open(url)
    while not STOP_REQUESTED.wait(0.5):
        pass
    if _BOT_PROC is not None and _BOT_PROC.poll() is None:
        try:
            _BOT_PROC.terminate()
            _BOT_PROC.wait(timeout=5)
        except Exception as e:
            log.warning("Could not cleanly terminate bot subprocess (pid=%s): %s", _BOT_PROC.pid, e)
    srv.shutdown()
    srv.server_close()


def m5_watch(feed: DataFeed, detail: bool = False):
    """Print a fresh reading after every 5-min candle closes, until the market closes."""
    cache: dict = {}
    last_done = None
    print("Watching Nifty 5-min candles. Ctrl+C to stop.")
    while not STOP_REQUESTED.is_set():
        now = datetime.now(IST)
        if now.weekday() >= 5 or now.time() > CFG.market_close:
            print("Market closed.")
            return
        mins = now.hour * 60 + now.minute
        slot = (mins // 5) * 5
        if now.time() >= dtime(9, 20) and slot != last_done and now.second >= 20:
            try:
                feed._intra.clear()
                text, row = m5_report(feed, now, cache, detail=detail)
                print(text)
                m5_log(m5_log_row(row))
                rec = m5_live_record(m5_completed(m5_load(feed)[0], now))
                print(f"NEXT READING after {(slot + 5) // 60:02d}:{(slot + 5) % 60:02d}")
                if rec:
                    print(rec)
                last_done = slot
            except Exception as e:
                print(f"  5-min reading failed: {e}")
                last_done = slot
        time.sleep(1)


__all__ = [_k for _k in list(globals()) if not _k.startswith("__")]
