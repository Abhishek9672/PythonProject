"""Angel One real-time order updates (wss://tns.angelone.in/smart-order-update).

`OrderUpdateStream` keeps one reconnecting WebSocket per live broker session and caches the latest status of every
order it hears about, so order confirmation no longer depends only on polling the full order book.

Safety rules:
- A cached status is used only when it is ORDER_TERMINAL_STATES (complete / rejected / cancelled) or younger than `fresh_s`;
  otherwise callers fall back to the REST order book. A stream gap can therefore never hide a fill.
- A ORDER_TERMINAL_STATES status is never overwritten by a later non-terminal message (out-of-order delivery).
- The stream never logs in by itself: on reconnect it reads the broker's current session tokens, so a re-login by
  the trading thread is picked up automatically.
"""
from __future__ import annotations

import json
import threading
import time
from typing import Any, Callable

from .logs import log

ORDER_TERMINAL_STATES = ("complete", "rejected", "cancelled")


class OrderUpdateStream:
    URL = "wss://tns.angelone.in/smart-order-update"
    PING_INTERVAL_S = 10
    MAX_CACHE = 5000

    def __init__(
        self,
        headers_fn: Callable[[], dict],
        ws_factory: Callable[..., Any] | None = None,
        clock: Callable[[], float] = time.time,
        max_backoff_s: float = 30.0,
        silence_limit_s: float = 35.0,
    ) -> None:
        self._headers_fn = headers_fn
        self._ws_factory = ws_factory
        self._clock = clock
        self._max_backoff_s = max(1.0, float(max_backoff_s))
        self._silence_limit_s = float(silence_limit_s)
        self._cache: dict[str, dict] = {}
        self._tags: dict[str, str] = {}
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._ws: Any = None
        self.connected = False
        self.last_msg_t = 0.0
        self.connects = 0
        self.last_error = ""

    # ---- lifecycle -----------------------------------------------------------------------------------------
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="angel-order-updates")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        ws = self._ws
        if ws is not None:
            try:
                ws.close()
            except Exception as exc:
                log.debug("Order-update socket close: %s", exc)
        self.connected = False

    def _factory(self) -> Callable[..., Any]:
        if self._ws_factory is not None:
            return self._ws_factory
        import websocket  # websocket-client

        return websocket.WebSocketApp

    def _run(self) -> None:
        backoff = 1.0
        while not self._stop.is_set():
            opened_before = self.connects
            try:
                ws_kw: dict[str, Any] = {
                    "header": self._headers_fn(),
                    "on_open": self._on_open,
                    "on_message": self._on_message,
                    "on_error": self._on_error,
                    "on_close": self._on_close,
                }
                import inspect as _insp_ws

                if "on_pong" in _insp_ws.signature(self._factory()).parameters:
                    ws_kw["on_pong"] = self._on_pong
                ws = self._factory()(self.URL, **ws_kw)
                self._ws = ws
                ws.run_forever(ping_interval=self.PING_INTERVAL_S, ping_payload="ping", ping_timeout=8)
            except Exception as exc:
                self.last_error = str(exc)[:200]
                log.warning("[LIVE] Order-update stream error: %s", exc)
            self.connected = False
            if self._stop.is_set():
                break
            if self.connects > opened_before:
                backoff = 1.0          # it did connect: start the reconnect ladder again
            self._stop.wait(backoff)
            backoff = min(self._max_backoff_s, backoff * 2.0)

    # ---- websocket callbacks -------------------------------------------------------------------------------
    def _on_open(self, ws: Any) -> None:
        self.connected = True
        self.connects += 1
        self.last_msg_t = self._clock()
        log.info("[LIVE] Angel order-update stream connected")
        if hasattr(ws, "send"):
            threading.Thread(target=self._text_ping_loop, args=(ws,), daemon=True, name="angel-order-ping").start()

    def _text_ping_loop(self, ws: Any) -> None:
        """Angel One TNS order stream expects a text 'ping' every ~10s and replies with 'pong'."""
        while not self._stop.wait(self.PING_INTERVAL_S):
            if not self.connected or self._ws is not ws:
                break
            try:
                ws.send("ping")
            except Exception:
                break

    def _on_pong(self, _ws: Any, *_a: Any) -> None:
        self.last_msg_t = self._clock()

    def _on_error(self, _ws: Any, error: Any) -> None:
        self.last_error = str(error)[:200]
        log.warning("[LIVE] Angel order-update stream: %s", error)

    def _on_close(self, _ws: Any, *_a: Any) -> None:
        self.connected = False

    def _on_message(self, _ws: Any, message: Any) -> None:
        self.last_msg_t = self._clock()
        if isinstance(message, (bytes, bytearray)):
            try:
                message = message.decode("utf-8")
            except Exception as exc:
                log.debug("Order-update stream: undecodable frame ignored (%s)", exc)
                return
        text = str(message or "").strip("\x00 \n\r\t")
        if not text or text in ("pong", "ping"):
            return
        try:
            data = json.loads(text)
        except ValueError:
            log.debug("Order-update stream: non-JSON message ignored")
            return
        self.ingest(data)

    # ---- cache ---------------------------------------------------------------------------------------------
    def ingest(self, data: dict) -> None:
        od = (data or {}).get("orderData") or {}
        oid = str(od.get("orderid") or "").strip()
        if not oid:
            return                                  # AB00 connection ack or heartbeat
        tag_s = str(od.get("ordertag") or "")
        try:
            rec: dict[str, Any] = {
                "order_id": oid,
                "status": str(od.get("status") or od.get("orderstatus") or "").strip().lower(),
                "filled_qty": int(float(od.get("filledshares") or 0)),
                "avg_price": float(od.get("averageprice") or 0.0),
                "trigger_price": float(od.get("triggerprice") or 0.0),
                "limit_price": float(od.get("price") or 0.0),
                "text": str(od.get("text") or ""),
                "tag": tag_s,
                "t": self._clock(),
            }
        except (TypeError, ValueError) as exc:
            log.warning("Order-update stream: malformed orderData for %s (%s)", oid, exc)
            return
        with self._cond:
            prev = self._cache.get(oid)
            if prev and prev["status"] in ORDER_TERMINAL_STATES and rec["status"] not in ORDER_TERMINAL_STATES:
                return                              # never un-finish an order on an out-of-order message
            self._cache[oid] = rec
            if tag_s:
                self._tags[tag_s] = oid
            if len(self._cache) > self.MAX_CACHE:
                for old in sorted(self._cache, key=lambda k: self._cache[k]["t"])[: len(self._cache) - self.MAX_CACHE]:
                    self._cache.pop(old, None)
            self._cond.notify_all()

    def healthy(self) -> bool:
        return bool(self.connected and (self._clock() - self.last_msg_t) <= self._silence_limit_s)

    def get(self, order_id: str, fresh_s: float = 2.0) -> dict | None:
        """Cached status when it can be trusted (terminal, or fresh while the stream is healthy), else None."""
        with self._cond:
            rec = self._cache.get(str(order_id))
            if rec is None:
                return None
            if rec["status"] in ORDER_TERMINAL_STATES or (self.healthy() and self._clock() - rec["t"] <= fresh_s):
                return dict(rec)
        return None

    def order_for_tag(self, tag: str) -> str | None:
        with self._cond:
            return self._tags.get(str(tag))

    def wait(self, order_id: str, timeout: float) -> dict | None:
        """Block up to `timeout` s for a terminal status of `order_id` (returns early when it arrives)."""
        oid = str(order_id)
        with self._cond:
            self._cond.wait_for(lambda: (self._cache.get(oid) or {}).get("status") in ORDER_TERMINAL_STATES, timeout=max(0.0, timeout))
            rec = self._cache.get(oid)
            return dict(rec) if rec else None

    def status(self) -> dict:
        return {
            "connected": self.connected,
            "healthy": self.healthy(),
            "connects": self.connects,
            "cached_orders": len(self._cache),
            "last_msg_age_s": round(self._clock() - self.last_msg_t, 1) if self.last_msg_t else None,
            "last_error": self.last_error,
        }


__all__ = ["ORDER_TERMINAL_STATES", "OrderUpdateStream"]
