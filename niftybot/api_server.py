"""FastAPI + Pydantic + APScheduler + DuckDB/Parquet ASGI server for the NIFTY 50 Terminal.

Wraps the core trading, scalping, reconciliation, and health functions behind typed FastAPI
routes, streams low-latency SSE frames (`/api/stream`), and serves the compiled React+TS+Vite
4-workspace frontend (`frontend/dist`) with automatic fallback to `web/dashboard.html`."""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import subprocess
import threading
import time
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
    BarPointSchema,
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
DEFAULT_ALLOWED_HOSTS: tuple[str, ...] = ("127.0.0.1", "localhost", "::1")


def _nb() -> Any:
    import nifty50_bot as nb
    return nb


def _verify_csrf_token(x_token: Optional[str]) -> bool:
    nb = _nb()
    expected = str((nb._DASH or {}).get("token") or "")
    return bool(x_token and expected and x_token == expected)


def _start_live_runtime(spawn_worker: bool = True) -> TradingScheduler:
    """Start background market feeds, 1m ScalpEngine, isolated Bot worker, and APScheduler jobs."""
    nb = _nb()
    feed = nb.DataFeed()
    nb.dash_load_last()

    if spawn_worker:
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

    scalp = nb.ScalpEngine(feed, publish=nb._scalp_set, enforce_prod=True)
    nb._ACTIVE_SCALP = scalp

    chain = nb.OptionChainWatch(
        feed,
        on_update=lambda c: nb._scalp_set(scalp.state()) if (scalp.M or {}).get("ok") else None,
    )
    scalp.chain = chain
    nb._ACTIVE_CHAIN = chain
    chain.start()

    flow = nb.FlowWatch(
        feed,
        chain,
        on_update=lambda f: nb._scalp_set(scalp.state()) if (scalp.M or {}).get("ok") else None,
    )
    scalp.flow = flow
    nb._ACTIVE_FLOW = flow
    scalp.view30 = lambda: ((nb._DASH.get("struct") or {}).get("option") or {}).get("lean")
    flow.start()

    livefeed = nb.LiveFeed(
        feed,
        on_tick=lambda p, src, ts, ex: (scalp.on_tick(p, src, ts, ex), nb._tick_set(p, src, ts)),
    )
    nb._ACTIVE_LIVEFEED = livefeed
    livefeed.start()

    def _history_and_train() -> None:
        h5 = nb.hist5_load(nb.YF["nifty"])
        days = 0 if h5 is None else len(set(h5.index.date))
        nb._dash_set(history={"status": "ok" if days else "no history yet", "days": days})
        scalp.load_tails()
        scalp.train()
        LAKEHOUSE.sync_all(force=False)

    threading.Thread(target=_history_and_train, daemon=True, name="scalp-init").start()

    def _scalp_loop() -> None:
        while not nb.STOP_REQUESTED.is_set():
            nb._WORKERS["scalp"] = time.time()
            nb._SCALP_WAKE.wait(timeout=1.0)
            nb._SCALP_WAKE.clear()
            if nb.STOP_REQUESTED.is_set():
                break
            nb._scalp_set(scalp.step())

    threading.Thread(target=_scalp_loop, daemon=True, name="scalp-1m-loop").start()

    st_worker: Dict[str, Any] = {"live": nb.LivePrice(feed), "bot_t": 0.0}
    alerter = nb.Alerter()

    def _step_job() -> None:
        nb.dashboard_step(feed, st_worker)
        if time.time() - float(st_worker.get("bot_t") or 0.0) >= 10.0:
            st_worker["bot_t"] = time.time()
            try:
                nb._dash_set(bot=nb.bot_summary(feed))
            except Exception as exc:
                log.warning("Bot summary refresh failed: %s", exc)

    def _watchdog_job() -> None:
        res = nb.handle_bot_watchdog_tick(
            nb.read_bot_heartbeat(),
            datetime.now(_cfg.IST),
            bot_proc=nb._BOT_PROC,
            alert_fn=alerter,
        )
        nb._BOT_PROC = res["proc"]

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
) -> FastAPI:
    """Create the FastAPI ASGI application with TrustedHost DNS-rebinding protection."""
    sched_holder: Dict[str, Optional[TradingScheduler]] = {"sched": None}

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if start_workers:
            sched_holder["sched"] = _start_live_runtime(spawn_worker=spawn_worker)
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
        body, is_gz = nb.dash_state_json(since=v, accept_gzip=wants_gz)
        headers = {"Content-Encoding": "gzip", "Vary": "Accept-Encoding"} if is_gz else {}
        return Response(content=body, media_type="application/json", headers=headers)

    @app.get("/api/scalp")
    def get_scalp(request: Request) -> Response:
        nb = _nb()
        wants_gz = "gzip" in (request.headers.get("accept-encoding") or "")
        body, is_gz = nb.scalp_json(accept_gzip=wants_gz)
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
        d_obj = datetime.strptime(day, "%Y-%m-%d").date() if day else None
        rep = nb.s1_reconcile(day=d_obj)
        return JSONResponse(content=json.loads(json.dumps(rep, default=str)))

    @app.get("/api/lakehouse", response_model=LakehouseSummaryResponse)
    def get_lakehouse() -> Dict[str, Any]:
        return LAKEHOUSE.summary()

    @app.get("/api/bars", response_model=List[BarPointSchema])
    def get_bars(
        tf: str = Query(default="1m", pattern="^(1m|5m)$"),
        limit: int = Query(default=180, ge=10, le=600),
    ) -> List[Dict[str, Any]]:
        return LAKEHOUSE.query_bars(tf=tf, limit=limit)

    @app.post("/api/scalp/action")
    def post_scalp_action(
        req: ScalpActionRequest,
        x_token: Optional[str] = Header(default=None, alias="X-Token"),
    ) -> JSONResponse:
        if not _verify_csrf_token(x_token):
            return JSONResponse(status_code=403, content={"error": "forbidden"})
        nb = _nb()
        if req.action == "resume_watchdog":
            return JSONResponse(status_code=200, content=nb.resume_bot_watchdog())
        code, out = nb.dash_scalp_action(req.model_dump(exclude_none=True))
        return JSONResponse(status_code=code, content=json.loads(json.dumps(out, default=str)))

    @app.post("/api/position")
    def post_position(
        req: PositionActionRequest,
        x_token: Optional[str] = Header(default=None, alias="X-Token"),
    ) -> JSONResponse:
        if not _verify_csrf_token(x_token):
            return JSONResponse(status_code=403, content={"error": "forbidden"})
        nb = _nb()
        code, out = nb.dash_position(req.model_dump(exclude_none=True), enforce_session=True)
        return JSONResponse(status_code=code, content=json.loads(json.dumps(out, default=str)))

    @app.post("/api/telemetry")
    def post_telemetry(
        req: TelemetryRequest,
        x_token: Optional[str] = Header(default=None, alias="X-Token"),
    ) -> JSONResponse:
        if not _verify_csrf_token(x_token):
            return JSONResponse(status_code=403, content={"error": "forbidden"})
        nb = _nb()
        code, out = nb.dash_telemetry(req.model_dump(exclude_none=True))
        return JSONResponse(status_code=code, content=out)

    @app.post("/api/watchdog/resume", response_model=WatchdogResumeResponse)
    def post_watchdog_resume(
        x_token: Optional[str] = Header(default=None, alias="X-Token"),
    ) -> Any:
        if not _verify_csrf_token(x_token):
            return JSONResponse(status_code=403, content={"error": "forbidden"})
        nb = _nb()
        return nb.resume_bot_watchdog()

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
                    await asyncio.sleep(0.12)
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

    @app.get("/legacy", response_model=None)
    def serve_legacy_html() -> HTMLResponse:
        nb = _nb()
        raw, _ = nb._html_bytes(accept_gzip=False)
        return HTMLResponse(content=raw.decode("utf-8"))

    return app


def run_fastapi_server(
    host: str = "127.0.0.1",
    port: int = 8050,
    open_browser: bool = True,
    spawn_worker: bool = True,
) -> None:
    """Launch the production FastAPI + Uvicorn + APScheduler + DuckDB terminal server."""
    url = f"http://{host}:{port}"
    ui_mode = "React+TS+Vite 4-Workspace SPA" if (FRONTEND_DIST_DIR / "index.html").exists() else "HTML Canvas fallback"
    print(f"FastAPI Terminal running at {url}  ({ui_mode}) - press Ctrl+C to stop.")
    print("  stack: FastAPI + Pydantic v2 + APScheduler + DuckDB/Parquet + SSE")
    if open_browser:
        threading.Timer(0.9, lambda: webbrowser.open(url)).start()
    app = create_app(start_workers=True, spawn_worker=spawn_worker)
    uvicorn.run(app, host=host, port=port, log_level="warning", access_log=False)


def main() -> None:
    ap = argparse.ArgumentParser(description="NIFTY 50 FastAPI Terminal Server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8050)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--no-worker", action="store_true", help="Do not spawn paper bot subprocess (run separately)")
    args = ap.parse_args()
    run_fastapi_server(
        host=args.host,
        port=args.port,
        open_browser=not args.no_browser,
        spawn_worker=not args.no_worker,
    )


__all__ = ["FRONTEND_DIST_DIR", "create_app", "main", "run_fastapi_server"]

if __name__ == "__main__":
    main()
