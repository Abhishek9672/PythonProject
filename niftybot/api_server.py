"""FastAPI + Pydantic + APScheduler + DuckDB/Parquet ASGI server for the NIFTY 50 Terminal.

Wraps the core trading, scalping, reconciliation, and health functions behind typed FastAPI
routes, streams low-latency SSE frames (`/api/stream`), and serves the compiled React+TS+Vite
4-workspace frontend (`frontend/dist/index.html`)."""
from __future__ import annotations

import argparse
import asyncio
import hmac
import json
import logging
import subprocess
import threading
import time
import urllib.parse
import webbrowser
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional, Sequence

import uvicorn
from fastapi import FastAPI, Header, Query, Request, Response
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import config as _cfg
from .lakehouse import LAKEHOUSE
from .scheduler import TradingScheduler
from .schemas import (
    AngelCredentialsRequest,
    BarPointSchema,
    DayLockSettingsRequest,
    ExecutionModeSwitchRequest,
    HealthResponse,
    LakehouseSummaryResponse,
    PositionActionRequest,
    ScalpActionRequest,
    TelemetryRequest,
    WatchdogResumeResponse,
)

log = logging.getLogger("niftybot.api_server")

FRONTEND_DIST_DIR = Path(_cfg.ROOT_DIR) / "frontend" / "dist"
BOT_STOP_TIMEOUT_S = 30.0
DEFAULT_ALLOWED_HOSTS: tuple[str, ...] = ("127.0.0.1", "localhost", "::1", "ip-172-31-27-16.tail3dc429.ts.net")


def _nb() -> Any:
    import nifty50_bot as nb
    return nb


def _verify_csrf_token(x_token: Optional[str]) -> bool:
    nb = _nb()
    expected = str((nb._DASH or {}).get("token") or "")
    return bool(x_token and expected and hmac.compare_digest(str(x_token), expected))


def _verify_same_origin(request: Request, allowed_hosts: Sequence[str]) -> bool:
    """Reject cross-origin browser POSTs when an Origin header is present."""
    origin = request.headers.get("origin")
    if not origin:
        return True
    if origin.strip().lower() == "null":
        return False
    parsed = urllib.parse.urlparse(origin)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    if "*" not in allowed_hosts and parsed.hostname not in allowed_hosts:
        return False
    req_host = (request.headers.get("host") or "").strip()
    if req_host and ":" in req_host and parsed.port is not None:
        if parsed.netloc.lower() != req_host.lower():
            return False
    return True


def _start_live_runtime(spawn_worker: bool = True, live: bool = False, broker: str = "angel") -> TradingScheduler:
    """Start background market feeds, ScalpEngine (paper or live), isolated Bot worker, and APScheduler jobs."""
    nb = _nb()
    use_live = bool(live or nb.IS_LIVE)
    live_adapter = None
    if use_live:
        from .live_scalp import create_live_scalp_adapter
        from .worker_service import verify_live_worker_authorization

        verify_live_worker_authorization(live=True, auto=False)
        from .angel_mode import live_evidence_check

        ev_ok, ev = live_evidence_check(None, max_age_s=0.0)
        if not ev_ok:
            raise PermissionError(f"Live scalping refused - no proven forward edge yet: {ev.get('why')}")
        nb.use_live_files()
        live_adapter = create_live_scalp_adapter(broker_name=broker)

    feed = nb.DataFeed()
    nb.dash_load_last()

    if spawn_worker and not use_live:
        if not nb._bot_lock_held(live=False):
            nb._BOT_PROC = nb.spawn_bot_process()
            if nb._BOT_PROC is not None:
                nb._dash_set(bot_owner=f"isolated subprocess (pid {nb._BOT_PROC.pid}) + APScheduler watchdog")
            elif nb.try_acquire_lock(live=False):
                threading.Thread(
                    target=lambda: nb.Bot(live=False).run(auto=False),
                    daemon=True,
                    name="bot-fallback",
                ).start()
                nb._dash_set(bot_owner="running inside API process (fallback)")
            else:
                nb._dash_set(bot_owner="running in external worker service")
        else:
            nb._dash_set(bot_owner="running in external worker service - monitored via heartbeat")
    elif use_live:
        nb._dash_set(bot_owner=f"LIVE scalper ({broker.upper()} NFO INTRADAY + SL-L)")

    scalp = nb.ScalpEngine(feed, publish=nb._scalp_set, enforce_prod=True, live_adapter=live_adapter)
    nb._ACTIVE_SCALP = scalp
    if not _cfg.is_test_runner():
        scalp.day_lock.start()    # day profit lock + real-money loss cap, checked every 3 s
    if not use_live:
        pm_file = _cfg.BASE_DIR / "practice_mode.json"
        paper_lots = 5
        if pm_file.exists():
            try:
                pm_js = json.loads(pm_file.read_text())
                if pm_js.get("mode") in ("discovery", "trend"):
                    nb.S1_PRACTICE["mode"] = str(pm_js["mode"])
                else:
                    nb.S1_PRACTICE["mode"] = "discovery"
                if "on" in pm_js:
                    nb.S1_PRACTICE["on"] = bool(pm_js["on"])
                if int(pm_js.get("paper_lots") or 0) > 0:
                    paper_lots = int(pm_js["paper_lots"])
            except Exception:
                nb.S1_PRACTICE["mode"] = "discovery"
        else:
            nb.S1_PRACTICE["on"] = True
            nb.S1_PRACTICE["mode"] = "discovery"
            try:
                pm_file.write_text(json.dumps({"on": True, "mode": "discovery", "paper_lots": paper_lots}))
            except Exception as exc:
                log.warning("_start_live_runtime: ignored error: %s", exc)
        if not _cfg.is_test_runner():
            nb.S1_PRACTICE["paper_lots"] = paper_lots
            nb.CFG.risk.capital = max(float(nb.CFG.risk.capital), 100_000.0 * paper_lots)
    if live_adapter is None:
        try:
            from .angel_mode import restore_execution_mode_state

            log.info("Execution mode restored: %s", restore_execution_mode_state(scalp, nb.S1_PRACTICE))
        except Exception as exc_mode:
            log.warning("Could not restore execution mode (%s) - staying in paper", exc_mode)
    if live_adapter is not None:
        try:
            rec_st = scalp.reconcile_live_startup()
            log.info("Live scalp startup reconciliation: %s", rec_st)
        except Exception as exc_rec:
            log.error("CRITICAL: Live scalp startup reconciliation failed (%s) — arming RISK_LOCK", exc_rec)
            nb.RISK_LOCK_FILE.write_text(json.dumps({"reason": f"live scalp startup reconcile failed: {exc_rec}"}))
            nb.Alerter()(f"CRITICAL: Live scalp startup broker reconciliation failed: {exc_rec}", "CRITICAL")

    st_worker: Dict[str, Any] = {"live": nb.LivePrice(feed), "bot_t": 0.0, "fast_sec": 1, "_async_due": True}
    lp = st_worker["live"]

    def _wake_scalp(*_a: Any) -> None:
        nb._SCALP_WAKE.set()
        if (scalp.M or {}).get("ok"):
            nb._scalp_set(scalp.state())

    chain = nb.OptionChainWatch(
        nb.DataFeed(),
        spot=lambda: (nb.tick_fresh() or (None,))[0],
        on_update=_wake_scalp,
        angel=lp.angel,
    ).start()
    scalp.chain = chain
    nb._ACTIVE_CHAIN = chain
    scalp.view30 = lambda: ((nb._DASH.get("struct") or {}).get("option") or {}).get("lean")
    scalp.struct_fn = lambda: nb._DASH.get("struct")

    flow = nb.FlowWatch(
        nb.DataFeed(),
        on_update=_wake_scalp,
        chain=chain,
    )
    flow.angel = lp.angel
    flow.start()
    scalp.flow = flow
    nb._ACTIVE_FLOW = flow

    def _fresh_chain_spot() -> Optional[float]:
        last_oc = chain.last
        if last_oc and not last_oc.get("cached") and (time.time() - float(last_oc.get("t") or 0.0)) <= 8.0:
            sp = last_oc.get("spot")
            return float(sp) if sp else None
        return None

    def _on_tick(p: float, src: str, t: Optional[float]) -> None:
        ts_use = t or time.time()
        nb.LIVE_PRICES[nb.YF["nifty"]] = (p, ts_use)
        scalp.on_tick(p, src, ts_use)
        nb._tick_set(p, src, ts_use)
        nb._SCALP_WAKE.set()

    def _on_extra(e: Dict[str, Any], t: Optional[float]) -> None:
        ts_use = t or time.time()
        for k, sym in (("bank", nb.YF["banknifty"]), ("vix", nb.YF["vix"])):
            if e.get(k):
                nb.LIVE_PRICES[sym] = (e[k], ts_use)
        scalp.on_tick(None, "", ts_use, e)
        nb._SCALP_WAKE.set()

    nb._ACTIVE_LIVEFEED = nb.LiveFeed(
        nb.DataFeed(), _on_tick, angel=lp.angel, on_extra=_on_extra, chain_spot_fn=_fresh_chain_spot
    ).start()

    def _history_and_train() -> None:
        h5 = nb.hist5_load(nb.YF["nifty"])
        days = 0 if h5 is None else len(set(h5.index.date))
        nb._dash_set(history={"status": "ok" if days else "no history yet", "days": days})
        if days < 1000 and nb.history_attempt_due("5m"):
            nb._dash_set(history={"status": "downloading 5 years of 5-min history...", "days": days})
            try:
                src_5m, got_5m = nb.backfill_5m(5.0)
                nb._M5_SER.clear()
                days = got_5m.get(nb.YF["nifty"], days)
                nb._dash_set(history={"status": f"ok (from {src_5m})", "days": days})
            except Exception as exc:
                nb._dash_set(history={
                    "status": f"download failed: {str(exc)[:120]}" if not days else "ok",
                    "days": days,
                    "note": f"5-year download failed: {str(exc)[:120]}",
                })
        if nb.s1_days() < 200 and nb.history_attempt_due("1m"):
            scalp.status = "downloading 5 years of 1-minute history (a few minutes)..."
            nb._scalp_set(scalp.state())
            try:
                nb.backfill_5m(5.0, minutes=1)
            except Exception as exc:
                scalp.dl_error = f"1-minute download failed: {str(exc)[:120]}"
                log.warning("1-minute history download failed: %s", exc)
        scalp.load_tails()
        scalp.train()
        LAKEHOUSE.sync_all(force=False)

    threading.Thread(target=_history_and_train, daemon=True, name="scalp-init").start()

    def _scalp_loop() -> None:
        last_sig: Any = None
        last_idle = 0.0
        last_close = nb.today_ist() if datetime.now(_cfg.IST).time() >= nb.dtime(15, 36) else None
        while not nb.STOP_REQUESTED.is_set():
            nb._SCALP_WAKE.wait(timeout=0.25)
            nb._SCALP_WAKE.clear()
            if nb.STOP_REQUESTED.is_set():
                break
            nb._WORKERS["scalp"] = time.time()
            with nb._DASH_LOCK:
                seq = nb._TICK["seq"]
            oc_t = round(float((chain.last or {}).get("t") or 0.0), 2)
            fl_t = round(float((getattr(flow, "last", None) or {}).get("t") or 0.0), 2)
            cur_sig = (seq, oc_t, fl_t)
            now_t = time.time()
            if cur_sig == last_sig and now_t - last_idle < 1.0:
                continue
            last_sig, last_idle = cur_sig, now_t
            now_ist = datetime.now(_cfg.IST)
            try:
                nb._scalp_set(scalp.step(now_ist))
            except Exception as exc:
                log.info("Scalp step failed: %s", exc)
            if now_ist.time() >= nb.dtime(15, 36) and last_close != now_ist.date() and (scalp.M or {}).get("ok"):
                last_close = now_ist.date()
                scalp.load_tails()
                scalp.train()

    threading.Thread(target=_scalp_loop, daemon=True, name="scalp-1m-loop").start()

    alerter = nb.Alerter()

    def _step_job() -> None:
        nb.dashboard_step(feed, st_worker)

    def _watchdog_job() -> None:
        res = nb.handle_bot_watchdog_tick(
            nb.read_bot_heartbeat(),
            datetime.now(_cfg.IST),
            bot_proc=nb._BOT_PROC,
            alert_fn=alerter,
        )
        nb._BOT_PROC = res["proc"]
        try:
            nb._dash_set(bot=nb.bot_summary(feed))
        except Exception as exc:
            log.warning("Bot summary refresh failed: %s", exc)

    sched = TradingScheduler()
    # When spawn_worker=False (external worker service running), let the worker own periodic Parquet sync
    sched.configure_dashboard_jobs(
        step_fn=_step_job,
        watchdog_fn=_watchdog_job,
        save_fn=nb.dash_save_last,
        enable_parquet_sync=spawn_worker,
    )
    sched.start()
    return sched


def create_app(
    start_workers: bool = False,
    spawn_worker: bool = True,
    allowed_hosts: Optional[Sequence[str]] = None,
    live: bool = False,
    broker: str = "angel",
) -> FastAPI:
    """Create the FastAPI ASGI application with TrustedHost DNS-rebinding protection."""
    sched_holder: Dict[str, Optional[TradingScheduler]] = {"sched": None}

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if start_workers:
            sched_holder["sched"] = _start_live_runtime(spawn_worker=spawn_worker, live=live, broker=broker)
        try:
            yield
        finally:
            nb = _nb()
            if sched_holder["sched"] is not None:
                sched_holder["sched"].shutdown()
            if start_workers:
                nb.STOP_REQUESTED.set()
                proc: Optional[subprocess.Popen[bytes]] = getattr(nb, "_BOT_PROC", None)
                if proc is not None and proc.poll() is None:
                    try:
                        proc.terminate()
                        proc.wait(timeout=BOT_STOP_TIMEOUT_S)
                    except Exception:
                        proc.kill()

    app = FastAPI(
        title="NIFTY 50 Pro Trading & Scalping API",
        version="3.1.0",
        lifespan=lifespan,
    )
    hosts = list(allowed_hosts) if allowed_hosts is not None else list(DEFAULT_ALLOWED_HOSTS)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts)

    assets_dir = FRONTEND_DIST_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.middleware("http")
    async def security_headers(request: Request, call_next: Any) -> Response:
        resp: Response = await call_next(request)
        resp.headers["X-Content-Type-Options"] = "nosniff"
        if request.url.path.startswith("/api/") or request.url.path == "/health":
            resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.get("/health", response_model=HealthResponse)
    def get_health() -> JSONResponse:
        nb = _nb()
        code, payload = nb.dash_health()
        payload["stack"] = "fastapi+pydantic+apscheduler+duckdb+parquet"
        if sched_holder["sched"] is not None:
            payload["scheduler"] = sched_holder["sched"].status()
        return JSONResponse(status_code=code, content=json.loads(json.dumps(payload, default=str)))

    @app.get("/api/state")
    def get_state(request: Request, v: Optional[int] = Query(default=None)) -> Response:
        nb = _nb()
        wants_gz = "gzip" in (request.headers.get("accept-encoding") or "")
        res_st = nb.dash_state_json(since=v, accept_gzip=wants_gz)
        body, is_gz = res_st if isinstance(res_st, tuple) else (res_st, False)
        headers = {"Content-Encoding": "gzip", "Vary": "Accept-Encoding"} if is_gz else {}
        return Response(content=body, media_type="application/json", headers=headers)

    @app.get("/api/scalp")
    def get_scalp(request: Request) -> Response:
        nb = _nb()
        wants_gz = "gzip" in (request.headers.get("accept-encoding") or "")
        res_sc = nb.scalp_json(accept_gzip=wants_gz)
        body, is_gz = res_sc if isinstance(res_sc, tuple) else (res_sc, False)
        headers = {"Content-Encoding": "gzip", "Vary": "Accept-Encoding"} if is_gz else {}
        return Response(content=body, media_type="application/json", headers=headers)

    @app.get("/api/metrics")
    def get_metrics() -> Dict[str, Any]:
        nb = _nb()
        out: Dict[str, Any] = dict(nb.dash_metrics())
        if sched_holder["sched"] is not None:
            out["scheduler"] = sched_holder["sched"].status()
        return out

    @app.get("/api/reconcile")
    def get_reconcile(day: Optional[str] = Query(default=None)) -> JSONResponse:
        nb = _nb()
        d_obj = None
        if day:
            try:
                d_obj = datetime.strptime(day, "%Y-%m-%d").date()
            except ValueError:
                return JSONResponse(
                    status_code=422,
                    content={"error": "invalid day format; expected YYYY-MM-DD"},
                )
        rep = nb.s1_reconcile(day=d_obj)
        return JSONResponse(content=json.loads(json.dumps(rep, default=str)))

    @app.get("/api/mac-readiness")
    def get_mac_readiness() -> JSONResponse:
        from .mac_guard import check_mac_live_readiness

        rep = check_mac_live_readiness()
        return JSONResponse(content=json.loads(json.dumps(rep, default=str)))

    @app.get("/api/lakehouse", response_model=LakehouseSummaryResponse)
    def get_lakehouse() -> Dict[str, Any]:
        return LAKEHOUSE.summary()

    @app.get("/api/bars", response_model=List[BarPointSchema])
    def get_bars(
        tf: str = Query(default="5m", pattern="^(1m|5m|15m)$"),
        limit: int = Query(default=180, ge=10, le=600),
    ) -> List[Dict[str, Any]]:
        return LAKEHOUSE.query_bars(tf=tf, limit=limit)

    @app.get("/api/analytics/performance")
    def get_performance_analytics(days: int = Query(default=30, ge=0, le=365)) -> JSONResponse:
        from .analytics import build_performance_analytics

        rep = build_performance_analytics(days=days)
        return JSONResponse(content=json.loads(json.dumps(rep, default=str)))

    @app.get("/api/stocks/intraday")
    def get_stock_movers() -> JSONResponse:
        from .stock_movers import movers_report

        return JSONResponse(content=json.loads(json.dumps(movers_report(), default=str)))

    @app.post("/api/scalp/action")
    def post_scalp_action(
        request: Request,
        req: ScalpActionRequest,
        x_token: Optional[str] = Header(default=None, alias="X-Token"),
    ) -> JSONResponse:
        if not _verify_same_origin(request, hosts) or not _verify_csrf_token(x_token):
            return JSONResponse(status_code=403, content={"error": "forbidden"})
        nb = _nb()
        code, out = nb.dash_scalp_action(req.model_dump(exclude_none=True))
        return JSONResponse(status_code=code, content=json.loads(json.dumps(out, default=str)))

    @app.post("/api/position")
    def post_position(
        request: Request,
        req: PositionActionRequest,
        x_token: Optional[str] = Header(default=None, alias="X-Token"),
    ) -> JSONResponse:
        if not _verify_same_origin(request, hosts) or not _verify_csrf_token(x_token):
            return JSONResponse(status_code=403, content={"error": "forbidden"})
        nb = _nb()
        code, out = nb.dash_position(req.model_dump(exclude_none=True), enforce_session=True)
        return JSONResponse(status_code=code, content=json.loads(json.dumps(out, default=str)))

    @app.post("/api/telemetry")
    def post_telemetry(
        request: Request,
        req: TelemetryRequest,
        x_token: Optional[str] = Header(default=None, alias="X-Token"),
    ) -> JSONResponse:
        if not _verify_same_origin(request, hosts) or not _verify_csrf_token(x_token):
            return JSONResponse(status_code=403, content={"error": "forbidden"})
        nb = _nb()
        code, out = nb.dash_telemetry(req.model_dump(exclude_none=True))
        return JSONResponse(status_code=code, content=out)

    @app.post("/api/watchdog/resume", response_model=WatchdogResumeResponse)
    def post_watchdog_resume(
        request: Request,
        x_token: Optional[str] = Header(default=None, alias="X-Token"),
    ) -> Any:
        if not _verify_same_origin(request, hosts) or not _verify_csrf_token(x_token):
            return JSONResponse(status_code=403, content={"error": "forbidden"})
        nb = _nb()
        return nb.resume_bot_watchdog()

    @app.get("/api/angel/status")
    def get_angel_status() -> JSONResponse:
        from .angel_mode import get_angel_execution_status

        nb = _nb()
        return JSONResponse(content=get_angel_execution_status(getattr(nb, "_ACTIVE_SCALP", None)))

    @app.post("/api/angel/test")
    def post_angel_test(
        request: Request,
        req: AngelCredentialsRequest,
        x_token: Optional[str] = Header(default=None, alias="X-Token"),
    ) -> JSONResponse:
        if not _verify_same_origin(request, hosts) or not _verify_csrf_token(x_token):
            return JSONResponse(status_code=403, content={"error": "forbidden"})
        from .angel_mode import get_angel_execution_status, save_angel_credentials, verify_angel_smartapi_session

        nb = _nb()
        saved = save_angel_credentials(
            api_key=req.api_key,
            client_code=req.client_code,
            pin=req.pin,
            totp_secret=req.totp_secret,
            static_ip=req.static_ip,
        )
        if saved.get("error"):
            return JSONResponse(status_code=400, content={"ok": False, "error": saved["error"]})
        ok, res = verify_angel_smartapi_session(wire_feeds=True)
        sc = getattr(nb, "_ACTIVE_SCALP", None)
        if sc is not None and (sc.M or {}).get("ok"):
            nb._scalp_set(sc.state())
        return JSONResponse(
            status_code=200 if ok else 400,
            content={**res, "execution": get_angel_execution_status(sc)},
        )

    @app.post("/api/angel/mode")
    def post_angel_mode(
        request: Request,
        req: ExecutionModeSwitchRequest,
        x_token: Optional[str] = Header(default=None, alias="X-Token"),
    ) -> JSONResponse:
        if not _verify_same_origin(request, hosts) or not _verify_csrf_token(x_token):
            return JSONResponse(status_code=403, content={"error": "forbidden"})
        from .angel_mode import switch_execution_mode

        nb = _nb()
        sc = getattr(nb, "_ACTIVE_SCALP", None)
        code, out = switch_execution_mode(
            target_mode=req.mode,
            scalp_engine=sc,
            practice_cfg=nb.S1_PRACTICE,
            live_lots=req.live_lots,
            mirror_practice=req.mirror_practice,
            confirm_live=req.confirm_live,
            allow_pilot_override=req.allow_pilot_override,
        )
        if sc is not None:
            sc.invalidate_today()
            nb._scalp_set(sc.state())
        return JSONResponse(status_code=code, content=json.loads(json.dumps(out, default=str)))

    @app.get("/api/day_lock")
    def get_day_lock() -> JSONResponse:
        nb = _nb()
        sc = getattr(nb, "_ACTIVE_SCALP", None)
        if sc is None:
            return JSONResponse(status_code=503, content={"error": "scalper not running"})
        return JSONResponse(content=json.loads(json.dumps(sc.day_lock.public(), default=str)))

    @app.post("/api/day_lock/settings")
    def post_day_lock_settings(
        request: Request,
        req: DayLockSettingsRequest,
        x_token: Optional[str] = Header(default=None, alias="X-Token"),
    ) -> JSONResponse:
        if not _verify_same_origin(request, hosts) or not _verify_csrf_token(x_token):
            return JSONResponse(status_code=403, content={"error": "forbidden"})
        from .day_lock import check_new_settings, save_settings, settings_change_blocked
        from .day_lock_engine import DayLockMonitor

        nb = _nb()
        new = req.model_dump(exclude_none=True)
        sc = getattr(nb, "_ACTIVE_SCALP", None)
        why = check_new_settings(new)
        if why:
            return JSONResponse(status_code=400, content={"ok": False, "error": why})
        if sc is not None:
            why = settings_change_blocked(new, sc.day_lock.settings, sc.day_lock.has_open_live_position())
            if why:
                return JSONResponse(status_code=409, content={"ok": False, "error": why})
        saved = save_settings(DayLockMonitor._settings_file(), new)
        if sc is not None:
            sc.day_lock.tick()
            nb._scalp_set(sc.state())
        return JSONResponse(content={"ok": True, "settings": saved})

    @app.post("/api/day_lock/resume")
    def post_day_lock_resume(
        request: Request,
        x_token: Optional[str] = Header(default=None, alias="X-Token"),
    ) -> JSONResponse:
        if not _verify_same_origin(request, hosts) or not _verify_csrf_token(x_token):
            return JSONResponse(status_code=403, content={"error": "forbidden"})
        nb = _nb()
        sc = getattr(nb, "_ACTIVE_SCALP", None)
        if sc is None:
            return JSONResponse(status_code=503, content={"error": "scalper not running"})
        out = sc.day_lock.resume()
        nb._scalp_set(sc.state())
        return JSONResponse(content=json.loads(json.dumps(out, default=str)))

    @app.get("/api/stream")
    async def stream_sse(request: Request) -> StreamingResponse:
        nb = _nb()

        async def event_gen() -> AsyncIterator[str]:
            with nb._DASH_LOCK:
                nb._METRICS["sse_clients"] += 1
            last_v, last_seq, last_s = -1, -1, -1
            last_ping = time.time()
            try:
                yield "retry: 1000\n\n"
                while not nb.STOP_REQUESTED.is_set():
                    if await request.is_disconnected():
                        break
                    out, last_v, last_seq = nb.sse_events(last_v, last_seq)
                    sc_ev, last_s = nb.sse_scalp(last_s)
                    if sc_ev:
                        out.extend(sc_ev)
                    if out:
                        yield "".join(out)
                        last_ping = time.time()
                    elif time.time() - last_ping > 12.0:
                        ping_payload = json.dumps(nb.dash_metrics(), separators=(",", ":"))
                        yield f"event: ping\ndata: {ping_payload}\n\n"
                        last_ping = time.time()
                    await asyncio.sleep(0.04)
            finally:
                with nb._DASH_LOCK:
                    nb._METRICS["sse_clients"] = max(0, nb._METRICS["sse_clients"] - 1)

        return StreamingResponse(
            event_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    @app.get("/", response_model=None)
    @app.get("/index.html", response_model=None)
    def serve_spa() -> Response:
        dist_index = FRONTEND_DIST_DIR / "index.html"
        if dist_index.exists():
            return FileResponse(str(dist_index), media_type="text/html")
        nb = _nb()
        raw, _ = nb._html_bytes(accept_gzip=False)
        return HTMLResponse(content=raw.decode("utf-8"))

    return app


def run_fastapi_server(
    host: str = "127.0.0.1",
    port: int = 8050,
    open_browser: bool = True,
    spawn_worker: bool = True,
    live: bool = False,
    broker: str = "angel",
) -> None:
    """Launch the production FastAPI + Uvicorn + APScheduler + DuckDB terminal server."""
    url = f"http://{host}:{port}"
    ui_mode = "React+TS+Vite 4-Workspace SPA" if (FRONTEND_DIST_DIR / "index.html").exists() else "HTML Canvas fallback"
    print(f"FastAPI Terminal running at {url}  ({ui_mode}, {'LIVE' if live else 'PAPER'}) - press Ctrl+C to stop.")
    print("  stack: FastAPI + Pydantic v2 + APScheduler + DuckDB/Parquet + SSE")
    if open_browser:
        threading.Timer(0.9, lambda: webbrowser.open(url)).start()
    app = create_app(start_workers=True, spawn_worker=spawn_worker, live=live, broker=broker)
    uvicorn.run(app, host=host, port=port, log_level="warning", access_log=False)


def main() -> None:
    ap = argparse.ArgumentParser(description="NIFTY 50 FastAPI Terminal Server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8050)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--no-worker", action="store_true", help="Do not spawn paper bot subprocess (run separately)")
    ap.add_argument("--live", action="store_true", help="Connect live NFO option broker adapter (requires confirm-live + Mac readiness)")
    ap.add_argument("--broker", choices=["angel", "zerodha"], default="angel")
    args = ap.parse_args()
    run_fastapi_server(
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
        spawn_worker=not args.no_worker,
        live=args.live,
        broker=args.broker,
    )


__all__ = ["FRONTEND_DIST_DIR", "create_app", "main", "run_fastapi_server"]

if __name__ == "__main__":
    main()
