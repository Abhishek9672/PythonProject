"""Paper, Angel One and Zerodha brokers."""
from __future__ import annotations

import os
import sys
import time
from datetime import datetime, timedelta
from datetime import time as dtime
from typing import TYPE_CHECKING, Any

import pandas as pd

from .config import CFG, IST, today_ist, trade_costs
from .execdb import ExecDB, HoldingsUnavailable, OrderStatusUnknown, PendingExit
from .logs import log
from .sizing import load_instruments

if TYPE_CHECKING:
    from .state import Position

# Live option scalps: no new entries from 15:00 IST and a hard flat-by of 15:10 IST, so the bot always exits
# before the broker's own intraday auto square-off window (never selling a position the broker already closed).
LIVE_ENTRY_CUTOFF = dtime(15, 0)
LIVE_HARD_EXIT = dtime(15, 10)


# ---------------------------------------------------------------------------
# BROKERS
# ---------------------------------------------------------------------------


class PaperBroker:
    """Simulated fills at the given price. Safe default."""
    live = False

    def place_exit_orders(self, pos: "Position"):
        return None

    def cancel_exit_orders(self, pos: "Position"):
        pass

    def exit_triggered(self, pos: "Position") -> bool:
        return False

    def ensure_session(self):
        pass

    def holdings(self):
        return None   # paper: nothing to reconcile

    def open_orders(self):
        return []

    def exit_protection_ok(self, pos) -> bool:
        return True

    def external_sells(self, symbol, known):
        return []

    def active_gtts(self):
        return []

    def today_positions(self):
        return None

    def available_funds(self):
        return None

    def gtt_states(self, pos):
        return []

    def place_option_entry(
        self,
        tradingsymbol: str,
        token: str,
        qty: int,
        limit_price: float | None = None,
        product: str = "INTRADAY",
        tag: str | None = None,
    ) -> dict | None:
        return None

    def place_option_exit(
        self,
        tradingsymbol: str,
        token: str,
        qty: int,
        limit_price: float | None = None,
        product: str = "INTRADAY",
        tag: str | None = None,
    ) -> dict | None:
        return None

    def place_option_sl_limit(
        self,
        tradingsymbol: str,
        token: str,
        qty: int,
        entry_premium: float,
        max_loss_rs: float = 2000.0,
        peak_net_rs: float = 0.0,
        stop_premium: float | None = None,
        current_option_ltp: float | None = None,
        product: str = "INTRADAY",
        tag: str | None = None,
    ) -> dict | None:
        return None

    def modify_option_sl_limit(
        self,
        order_id: str,
        tradingsymbol: str,
        token: str,
        qty: int,
        entry_premium: float,
        peak_net_rs: float,
        current_trigger: float | None = None,
        max_loss_rs: float = 2000.0,
        stop_premium: float | None = None,
        current_option_ltp: float | None = None,
        product: str = "INTRADAY",
    ) -> dict | None:
        return None

    def cancel_option_sl_limit(self, order_id: str) -> bool:
        return False

    TRIGGERED = ()
    ARMED = ()


class LiveOrders:
    """
    Shared live order lifecycle: intent recorded first, idempotent submit
    (a lost response is found in the order book instead of re-sending),
    confirmed fills, partial fills, throttling.
    Brokers implement: _submit, _status, _cancel, _find, _tick.
    """
    _last_call = 0.0

    def _throttle(self):
        wait = 0.25 - (time.time() - self._last_call)   # <= 4 order calls/second
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.time()

    WORKING = ("open", "trigger pending", "open pending", "validation pending", "modify pending",
               "put order req received", "after market order req received", "cancel pending")

    def _tick(self, p: float, symbol: str | None = None) -> float:
        raise NotImplementedError

    def _submit(self, symbol: str, side: str, qty: int, otype: str, limit: float, tag: str | None = None) -> str:
        raise NotImplementedError

    def _status(self, boid: str) -> tuple[str, int, float, str]:
        raise NotImplementedError

    def _cancel(self, boid: str) -> None:
        raise NotImplementedError

    def _find(self, symbol: str, side: str, qty: int, known: set, tag: str | None = None) -> str | None:
        raise NotImplementedError

    def place_and_confirm(self, db: "ExecDB", oid: str, symbol: str, side: str, qty: int,
                          expected: float) -> dict:
        otype = "LIMIT" if side == "BUY" else "MARKET"
        limit = self._tick(expected * 1.003) if side == "BUY" else 0.0
        db.update(oid, status="SUBMITTED", limit_price=limit)
        boid, known = None, db.known_broker_ids()
        tag = (db.get(oid) or {}).get("tag") or oid
        for attempt in range(3):
            try:
                self._throttle()
                boid = self._submit(symbol, side, qty, otype, limit, tag)
                break
            except Exception as e:
                db.event(oid, "SUBMIT_ERROR", e)
                # Did it reach the broker anyway? Look in the order book a few times.
                found, book_ok = None, False
                for _ in range(3):
                    time.sleep(2)
                    try:
                        found = self._find(symbol, side, qty, known, tag)
                        book_ok = True
                    except Exception as e2:
                        db.event(oid, "ORDERBOOK_ERROR", e2)
                        continue
                    if found:
                        break
                if found:
                    boid = found
                    db.event(oid, "ADOPTED_EXISTING_ORDER", found)
                    break
                if not book_ok:   # outcome unknown -> NEVER resubmit
                    db.update(oid, status="UNKNOWN",
                              note="submit failed and order book unreachable - not resubmitted")
                    raise OrderStatusUnknown(f"{side} {symbol}: status unknown - check the broker app") from e
                time.sleep(2 ** attempt)   # book reachable and order absent -> safe to retry
        if not boid:
            db.update(oid, status="FAILED", note="not accepted after 3 attempts (verified absent)")
            raise RuntimeError(f"{side} {symbol}: order could not be submitted")
        db.update(oid, broker_order_id=boid, status="OPEN")
        log.info("[LIVE] %s %s x%d sent (broker id %s)", side, symbol, qty, boid)

        last, misses = None, 0
        for _ in range(30 if side == "BUY" else 15):
            try:
                st, filled, avg, text = self._status(boid)
                misses = 0
            except Exception as e:
                misses += 1
                db.event(oid, "STATUS_ERROR", e)
                if misses >= 5:
                    db.update(oid, status="UNKNOWN", note=f"status unreadable: {e}")
                    raise OrderStatusUnknown(f"{side} {symbol}: status unknown - check the broker app") from e
                time.sleep(2)
                continue
            if st == "complete":
                db.update(oid, status="COMPLETE", filled_qty=filled or qty, avg_price=avg,
                          tracked_qty=filled or qty)
                return {"order_id": oid, "broker_order_id": boid, "qty": filled or qty, "price": avg}
            if st in ("rejected", "cancelled"):
                db.update(oid, status=st.upper(), filled_qty=filled, avg_price=avg, note=text)
                if filled:
                    return {"order_id": oid, "broker_order_id": boid, "qty": filled, "price": avg}
                raise RuntimeError(f"{side} {symbol} {st}: {text}")
            if filled and (filled, avg) != last:
                db.update(oid, status="PARTIALLY_FILLED", filled_qty=filled, avg_price=avg)
                last = (filled, avg)
            time.sleep(2)
        if side == "SELL":   # market sell still working - never send a second one
            raise PendingExit(boid)
        # BUY not done in 60 s: request cancel and CONFIRM it before treating it as cancelled
        db.update(oid, status="CANCEL_PENDING", note="not filled in 60s - cancel requested")
        try:
            self._cancel(boid)
        except Exception as e:
            db.event(oid, "CANCEL_ERROR", e)
        filled, avg = 0, 0.0
        for _ in range(5):
            time.sleep(2)
            try:
                st, filled, avg, text = self._status(boid)
            except Exception as e_st:
                db.event(oid, "STATUS_ERROR", e_st)
                continue
            if st in ("cancelled", "complete", "rejected"):
                final = {"cancelled": "CANCELLED", "complete": "COMPLETE", "rejected": "REJECTED"}[st]
                db.update(oid, status=final, filled_qty=filled or (qty if st == "complete" else 0),
                          avg_price=avg)
                got = filled or (qty if st == "complete" else 0)
                if got:
                    if got < qty:
                        log.warning("[LIVE] %s partially filled: %d of %d", symbol, got, qty)
                    return {"order_id": oid, "broker_order_id": boid, "qty": got, "price": avg}
                raise RuntimeError(f"Buy {symbol} not filled in 60s - cancelled (confirmed)")
        # cancel not confirmed: stays CANCEL_PENDING (blocks new orders until resolved)
        db.update(oid, filled_qty=filled, avg_price=avg)
        if filled:
            return {"order_id": oid, "broker_order_id": boid, "qty": filled, "price": avg,
                    "cancel_pending": True}
        raise OrderStatusUnknown(f"Buy {symbol}: cancel not confirmed yet - will keep checking")


from .angel_apps import (  # noqa: E402 - several SmartAPI apps, IP-matched order placement
    cached_order_book,
    check_static_ip,
    modify_option_entry_price,
    parse_angel_apps,
    place_order_with_reason,
    select_app_for_ip,
)


class AngelOneBroker(LiveOrders):
    """
    Real orders via Angel One SmartAPI (delivery product).

    Login is automatic every day using your TOTP secret, so no manual token step.
    Needs these environment variables:
        ANGEL_API_KEY       - from https://smartapi.angelbroking.com (create an app)
        ANGEL_CLIENT_CODE   - your Angel One client ID
        ANGEL_PIN           - your 4-digit login PIN
        ANGEL_TOTP_SECRET   - the secret shown when you enable TOTP for SmartAPI

    Angel One GTTs have a single trigger, so after each buy the bot places
    TWO sell GTTs (stop loss below, target above) and cancels the other
    one as soon as either fires. The bot's own 1-minute price check is a backup.
    """
    live = True

    def __init__(self, allow_raise: bool = False):
        self._allow_raise = bool(allow_raise)
        try:
            import pyotp
            from SmartApi import SmartConnect
        except ImportError as exc:
            self._fail("Angel One libraries missing. Run: pip install smartapi-python pyotp", exc)
        self._SmartConnect, self._pyotp = SmartConnect, pyotp
        env = {k: os.getenv(k) for k in
               ("ANGEL_API_KEY", "ANGEL_CLIENT_CODE", "ANGEL_PIN", "ANGEL_TOTP_SECRET")}
        self.app_name = ""
        if parse_angel_apps():
            self._select_app_for_ip(env)       # several SmartAPI apps: use the one registered for this IP
        missing = [k for k, v in env.items() if not v]
        if missing:
            self._fail("Missing Angel One credentials: " + ", ".join(missing))
        self.env = env
        self.order_stream: Any = None
        self.check_static_ip(allow_raise=self._allow_raise)
        self.tokens = self._load_tokens()
        self.login()

    def _select_app_for_ip(self, env: dict, ip: str | None = None, fatal: bool = True) -> bool:
        return select_app_for_ip(self, env, ip, fatal)

    def _fail(self, msg: str, exc: Exception | None = None):
        if getattr(self, "_allow_raise", False):
            raise RuntimeError(msg) from exc
        sys.exit(msg)

    @staticmethod
    def check_static_ip(allow_raise: bool = False):
        """Since 1-Apr-2026 Angel One accepts API orders only from your registered static IP."""
        check_static_ip(allow_raise)

    # ---- session ------------------------------------------------------------
    def login(self):
        from .history5m import angel_totp

        self.api = self._SmartConnect(api_key=self.env["ANGEL_API_KEY"])
        try:
            totp = angel_totp(self.env["ANGEL_TOTP_SECRET"])
        except RuntimeError as e:
            self._fail(str(e), e)
        data = self.api.generateSession(self.env["ANGEL_CLIENT_CODE"], self.env["ANGEL_PIN"], totp)
        if not data or not data.get("status"):
            self._fail(f"Angel One login failed: {data.get('message') if data else 'no response'}")
        self.login_day = today_ist()
        log.info("[LIVE] Logged in to Angel One as %s", self.env["ANGEL_CLIENT_CODE"])
        st = getattr(self, "order_stream", None)
        if st is not None and getattr(st, "_ws", None) is not None and getattr(st, "connected", False):
            try:
                st._ws.close()  # reconnect loop picks up the fresh JWT automatically
            except Exception as exc_ws:
                log.debug("Order stream socket cycle on re-login: %s", exc_ws)

    def ensure_session(self):
        """Angel sessions expire daily - log in again on a new day."""
        if today_ist() != self.login_day:
            self.login()

    # ---- symbols ------------------------------------------------------------
    def _load_tokens(self) -> dict[str, dict]:
        eq = (load_instruments() or {}).get("eq") or {}
        if not eq:
            self._fail("Could not load Angel One instrument list - cannot trade live safely.")
        return eq

    def _sym(self, symbol: str) -> tuple[str, str]:
        if symbol not in self.tokens:
            raise RuntimeError(f"{symbol} not found in Angel One instrument list")
        return f"{symbol}-EQ", self.tokens[symbol]["token"]

    def _tick(self, p: float, symbol: str | None = None) -> float:
        t = (self.tokens.get(symbol) or {}).get("tick", 0.05) if symbol else 0.05
        return round(round(p / t) * t, 2)

    # Calls that create or change orders. These are NEVER re-sent automatically: the first call may have
    # reached the exchange even though it raised, and a blind retry can double the order.
    MUTATING_CALLS = frozenset({"placeOrder", "modifyOrder", "cancelOrder",
                                "gttCreateRule", "gttModifyRule", "gttCancelRule"})
    _SESSION_ERR = ("invalid token", "token expired", "invalid session", "session expired",
                    "unauthor", "ag8001", "ag8002", "ag8003")

    def _api(self, fn, *a):
        """Call SmartAPI. On a session error log in again; retry read-only calls once, but re-raise for
        order-changing calls so the caller verifies the order book instead of sending a duplicate."""
        if hasattr(self, "_throttle") and callable(self._throttle):
            self._throttle()
        try:
            return fn(*a)
        except Exception as e:
            if not any(w in str(e).lower() for w in self._SESSION_ERR):
                raise
            log.warning("Angel session problem (%s) - logging in again", e)
            self.login()
            name = getattr(fn, "__name__", "")
            if name in self.MUTATING_CALLS:
                raise RuntimeError(f"Angel session expired during {name}; logged in again but NOT re-sent - "
                                   "verify the order book before retrying") from e
            return getattr(self.api, name)(*a)

    def _place_order(self, params: dict, what: str) -> str:
        return place_order_with_reason(self, params, what)

    # ---- market data --------------------------------------------------------
    def ltp(self, symbol: str) -> float:
        ts, tok = self._sym(symbol)
        r = self._api(self.api.ltpData, "NSE", ts, tok)
        if not r or not r.get("status"):
            raise RuntimeError(f"LTP {symbol} failed: {r}")
        return float(r["data"]["ltp"])

    # ---- orders -------------------------------------------------------------
    def _order(self, symbol, side, qty, order_type, price=0.0, tag: str | None = None) -> str:
        ts, tok = self._sym(symbol)
        params = {"variety": "NORMAL", "tradingsymbol": ts, "symboltoken": tok,
                  "transactiontype": side, "exchange": "NSE", "ordertype": order_type,
                  "producttype": "DELIVERY", "duration": "DAY",
                  "price": str(price if order_type == "LIMIT" else 0),
                  "squareoff": "0", "stoploss": "0", "quantity": str(qty)}
        if tag:
            params["ordertag"] = tag[:12]      # Angel limit reported as 15-20 chars
        oid = self._place_order(params, f"{params.get('transactiontype', '')} {params.get('tradingsymbol', '')} ({params.get('ordertype', '')})")
        if not oid:
            raise RuntimeError(f"{side} {symbol} rejected by Angel One")
        return str(oid)

    def _book(self) -> list[dict]:
        return cached_order_book(self)

    def _order_status(self, oid: str) -> dict | None:
        for o in self._book():
            if str(o.get("orderid")) == oid:
                return o
        return None

    # primitives for LiveOrders
    def _submit(self, symbol, side, qty, otype, limit, tag=None):
        return self._order(symbol, side, qty, otype, self._tick(limit, symbol) if limit else 0, tag)

    def _status(self, boid):
        o = self._order_status(boid) or {}
        return (str(o.get("status", "")).lower(), int(float(o.get("filledshares") or 0)),
                float(o.get("averageprice") or 0), o.get("text", ""))

    def _cancel(self, boid):
        self._api(self.api.cancelOrder, boid, "NORMAL")

    def _find(self, symbol, side, qty, known, tag=None):
        """Find OUR order after a lost response: by unique tag; symbol/side/qty only if tags absent."""
        ts, _ = self._sym(symbol)
        book = self._book()
        if tag:
            for o in book:
                if str(o.get("ordertag") or "") == tag[:12]:
                    return str(o["orderid"])
            if any(o.get("ordertag") for o in book):
                return None                     # tags work and ours isn't there -> not placed
            log.warning("Order book has no tags - falling back to symbol/side/qty matching")
        for o in reversed(book):
            if (o.get("tradingsymbol") == ts and o.get("transactiontype") == side
                    and int(float(o.get("quantity") or 0)) == qty and str(o.get("orderid")) not in known):
                return str(o["orderid"])
        return None

    def open_orders(self) -> list[dict]:
        return [{"id": str(o.get("orderid")), "symbol": str(o.get("tradingsymbol", "")).replace("-EQ", ""),
                 "side": o.get("transactiontype"), "qty": o.get("quantity"), "status": o.get("status")}
                for o in self._book()
                if str(o.get("status", "")).lower() not in ("complete", "rejected", "cancelled")]

    def external_sells(self, symbol: str, known: set) -> list[dict]:
        """Today's SELL orders for `symbol` the bot did not send (GTT-triggered or manual)."""
        ts, _ = self._sym(symbol)
        return [{"id": str(o.get("orderid")), "status": str(o.get("status", "")).lower(),
                 "filled": int(float(o.get("filledshares") or 0)), "avg": float(o.get("averageprice") or 0)}
                for o in self._book()
                if o.get("tradingsymbol") == ts and o.get("transactiontype") == "SELL"
                and str(o.get("orderid")) not in known]

    def active_gtts(self) -> list[dict]:
        r = self._api(self.api.gttLists, ["NEW", "ACTIVE"], 1, 100) or {}
        rows = r.get("data") if isinstance(r, dict) else r
        return [{"id": str(g.get("id")), "symbol": str(g.get("tradingsymbol", "")).replace("-EQ", "")}
                for g in (rows or [])]

    def last_sell_price(self, symbol) -> float | None:
        ts, _ = self._sym(symbol)
        for o in reversed(self._book()):
            if o.get("tradingsymbol") == ts and o.get("transactiontype") == "SELL" \
                    and str(o.get("status", "")).lower() == "complete":
                return float(o.get("averageprice") or 0) or None
        return None

    def holdings(self) -> dict[str, int]:
        """Settled + T1 holdings. Raises instead of guessing when the answer is unusable."""
        r = self._api(self.api.holding)
        if not r or not r.get("status"):
            raise HoldingsUnavailable(f"holdings call failed: {(r or {}).get('message')}")
        if r.get("data") is None:
            raise HoldingsUnavailable("holdings returned no data")
        out = {}
        for h in r["data"]:
            sym = str(h.get("tradingsymbol", "")).replace("-EQ", "")
            out[sym] = int(float(h.get("quantity") or 0)) + int(float(h.get("t1quantity") or 0))
        return out

    def today_positions(self) -> dict[str, int]:
        """Today's DELIVERY net quantity per stock (same-day buys show here, not in holdings)."""
        r = self._api(self.api.position)
        if not r or not r.get("status"):
            raise HoldingsUnavailable(f"positions call failed: {(r or {}).get('message')}")
        out: dict[str, int] = {}
        for p in r.get("data") or []:
            if str(p.get("producttype", "")).upper() == "DELIVERY" and str(p.get("exchange", "NSE")) == "NSE":
                sym = str(p.get("tradingsymbol", "")).replace("-EQ", "")
                out[sym] = out.get(sym, 0) + int(float(p.get("netqty") or 0))
        return out

    def available_funds(self) -> float:
        r = self._api(self.api.rmsLimit)
        d = (r or {}).get("data") or {}
        if not r or not r.get("status") or d.get("availablecash") is None:
            raise RuntimeError(f"funds unavailable: {(r or {}).get('message')}")
        return float(d["availablecash"])

    def daily_candles(self, symbol: str, days: int = 450) -> pd.DataFrame:
        """Daily OHLCV from Angel One (used to double-check Yahoo-based signals in live mode)."""
        _, tok = self._sym(symbol)
        end = datetime.now(IST)
        r = self._api(self.api.getCandleData, {
            "exchange": "NSE", "symboltoken": tok, "interval": "ONE_DAY",
            "fromdate": (end - timedelta(days=days)).strftime("%Y-%m-%d 09:15"),
            "todate": end.strftime("%Y-%m-%d %H:%M")})
        rows = (r or {}).get("data") or []
        if not rows:
            raise RuntimeError(f"no broker candles for {symbol}")
        df = pd.DataFrame(rows, columns=["t", "Open", "High", "Low", "Close", "Volume"])
        df.index = pd.to_datetime(df["t"]).dt.tz_localize(None).dt.normalize()
        return df[["Open", "High", "Low", "Close", "Volume"]].astype(float)

    @staticmethod
    def _gtt_ids(pos: "Position") -> list[str]:
        g = pos.gtt_id
        if isinstance(g, (list, tuple)):
            return [str(x) for x in g]
        return [str(g)] if g else []

    def gtt_states(self, pos: "Position") -> list[str]:
        return [self._gtt_status(r) for r in self._gtt_ids(pos)]

    # ---- GTT exits ----------------------------------------------------------
    def _sl_limit(self, stop_loss: float) -> float:
        buf = max(0.5, float(getattr(CFG.safety, "sl_gtt_buffer_pct", 2.5)))
        return stop_loss * (1.0 - buf / 100.0)

    def _gtt(self, symbol, qty, trigger, limit) -> str:
        ts, tok = self._sym(symbol)
        rid = self.api.gttCreateRule({
            "tradingsymbol": ts, "symboltoken": tok, "exchange": "NSE",
            "producttype": "DELIVERY", "transactiontype": "SELL",
            "price": self._tick(limit, symbol), "qty": qty, "disclosedqty": qty,
            "triggerprice": self._tick(trigger, symbol), "timeperiod": 365})
        if not rid:
            raise RuntimeError(f"GTT for {symbol} @ {trigger} was not created")
        return str(rid)

    def _gtt_modify(self, rid: str, symbol: str, qty: int, trigger: float, limit: float) -> str:
        ts, tok = self._sym(symbol)
        out = self.api.gttModifyRule({
            "id": str(rid), "tradingsymbol": ts, "symboltoken": tok, "exchange": "NSE",
            "price": self._tick(limit, symbol), "qty": qty, "disclosedqty": qty,
            "triggerprice": self._tick(trigger, symbol), "timeperiod": 365})
        if not out:
            raise RuntimeError(f"GTT modify {rid} for {symbol} @ {trigger} failed")
        return str(out)

    def place_exit_orders(self, pos: "Position"):
        ids = []
        try:
            # stop loss: trigger at SL, limit sl_gtt_buffer_pct (2.5%) below so gap-downs still fill
            ids.append(self._gtt(pos.symbol, pos.qty, pos.stop_loss, self._sl_limit(pos.stop_loss)))
            ids.append(self._gtt(pos.symbol, pos.qty, pos.target, pos.target))
            log.info("[LIVE] GTTs %s for %s: SL %.2f (lim %.2f) / TGT %.2f",
                     ids, pos.symbol, pos.stop_loss, self._sl_limit(pos.stop_loss), pos.target)
        except Exception as e:
            log.error("GTT setup for %s failed (%s) - bot's own price check will "
                      "handle exits while it runs", pos.symbol, e)
        return ids

    def modify_exit_orders(self, pos: "Position") -> list[str] | None:
        """Atomically update existing [SL, TGT] GTT rules in place via SmartAPI gttModifyRule,
        eliminating any unprotected window when moving stop-loss to break-even."""
        ids = list(pos.gtt_id) if isinstance(pos.gtt_id, (list, tuple)) else []
        if len(ids) != 2 or not hasattr(self.api, "gttModifyRule"):
            return None
        try:
            if not all(self._gtt_status(r) in ("NEW", "ACTIVE") for r in ids):
                return None
            sl_id = self._gtt_modify(str(ids[0]), pos.symbol, pos.qty, pos.stop_loss, self._sl_limit(pos.stop_loss))
            tg_id = self._gtt_modify(str(ids[1]), pos.symbol, pos.qty, pos.target, pos.target)
            out_ids = [sl_id, tg_id]
            log.info("[LIVE] Modified GTTs %s in-place for %s: SL %.2f / TGT %.2f",
                     out_ids, pos.symbol, pos.stop_loss, pos.target)
            return out_ids
        except Exception as e:
            log.warning("In-place gttModifyRule for %s failed (%s) - falling back to place-before-cancel", pos.symbol, e)
            return None

    def exit_protection_ok(self, pos: "Position") -> bool:
        ids = self._gtt_ids(pos)
        try:
            return len(ids) == 2 and all(self._gtt_status(r) in ("NEW", "ACTIVE") for r in ids)
        except Exception:
            return False

    def _gtt_status(self, rid: str) -> str:
        r = self.api.gttDetails(rid)
        return str(((r or {}).get("data") or {}).get("status", "")).upper()

    TRIGGERED = ("SENTTOEXCHANGE", "TRIGGERED", "EXECUTED")
    ARMED = ("NEW", "ACTIVE")

    def exit_triggered(self, pos: "Position") -> bool:
        for rid in self._gtt_ids(pos):
            try:
                if self._gtt_status(rid) in self.TRIGGERED:
                    return True
            except Exception as e:
                log.warning("GTT status %s failed: %s", rid, e)
        return False

    def cancel_exit_orders(self, pos: "Position") -> list[str]:
        _, tok = self._sym(pos.symbol)
        failed: list[str] = []
        for rid_s in self._gtt_ids(pos):
            try:
                st = self._gtt_status(rid_s)
                if st in ("NEW", "ACTIVE"):
                    self.api.gttCancelRule({"id": rid_s, "symboltoken": tok, "exchange": "NSE"})
                    st_after = self._gtt_status(rid_s)
                    if st_after in ("NEW", "ACTIVE"):
                        log.error("[LIVE] GTT %s for %s remained %s after cancel request", rid_s, pos.symbol, st_after)
                        failed.append(rid_s)
                    else:
                        log.info("[LIVE] Cancelled GTT %s for %s (status=%s)", rid_s, pos.symbol, st_after)
            except Exception as e:
                log.error("Could not cancel GTT %s for %s: %s", rid_s, pos.symbol, e)
                failed.append(rid_s)
        return failed

    # ---- NFO option INTRADAY entry, exchange-resting STOPLOSS_LIMIT (SL-L) & startup reconcile ----
    def place_option_entry(
        self,
        tradingsymbol: str,
        token: str,
        qty: int,
        limit_price: float | None = None,
        product: str = "INTRADAY",
        tag: str | None = None,
    ) -> dict:
        """Points 20 & 21: Buy an NFO option strictly with `INTRADAY` product type so Angel One's
        15:15-15:20 auto square-off acts as the final safety net if the Mac fails mid-trade."""
        if str(product).upper() != "INTRADAY":
            raise ValueError(
                f"Refused option product {product!r}: live option scalps must use INTRADAY for broker auto square-off."
            )
        otype = "LIMIT" if (limit_price and limit_price > 0) else "MARKET"
        px_str = f"{round(round(float(limit_price) / 0.05) * 0.05, 2):.2f}" if otype == "LIMIT" and limit_price else "0"
        params = {
            "variety": "NORMAL",
            "tradingsymbol": tradingsymbol,
            "symboltoken": str(token),
            "transactiontype": "BUY",
            "exchange": "NFO",
            "ordertype": otype,
            "producttype": "INTRADAY",
            "duration": "DAY",
            "price": px_str,
            "squareoff": "0",
            "stoploss": "0",
            "quantity": str(int(qty)),
        }
        if tag:
            params["ordertag"] = tag[:12]
        self._throttle()
        oid = self._place_order(params, f"{params.get('transactiontype', '')} {params.get('tradingsymbol', '')} ({params.get('ordertype', '')})")
        if not oid:
            raise RuntimeError(f"NFO BUY {tradingsymbol} rejected by Angel One")
        log.info("[LIVE] Placed NFO INTRADAY BUY %s for %s x%d (%s)", oid, tradingsymbol, int(qty), otype)
        return {"order_id": str(oid), "tradingsymbol": tradingsymbol, "token": str(token), "qty": int(qty), "product": "INTRADAY"}

    def place_option_exit(
        self,
        tradingsymbol: str,
        token: str,
        qty: int,
        limit_price: float | None = None,
        product: str = "INTRADAY",
        tag: str | None = None,
    ) -> dict:
        """Sell an open NFO INTRADAY option position (default MARKET so exits execute before SL cancel)."""
        if str(product).upper() != "INTRADAY":
            raise ValueError(f"Refused exit product {product!r}: live option scalps must use INTRADAY.")
        otype = "LIMIT" if (limit_price and limit_price > 0) else "MARKET"
        px_str = f"{round(round(float(limit_price) / 0.05) * 0.05, 2):.2f}" if otype == "LIMIT" and limit_price else "0"
        params = {
            "variety": "NORMAL",
            "tradingsymbol": tradingsymbol,
            "symboltoken": str(token),
            "transactiontype": "SELL",
            "exchange": "NFO",
            "ordertype": otype,
            "producttype": "INTRADAY",
            "duration": "DAY",
            "price": px_str,
            "squareoff": "0",
            "stoploss": "0",
            "quantity": str(int(qty)),
        }
        if tag:
            params["ordertag"] = tag[:12]
        self._throttle()
        oid = self._place_order(params, f"{params.get('transactiontype', '')} {params.get('tradingsymbol', '')} ({params.get('ordertype', '')})")
        if not oid:
            raise RuntimeError(f"NFO SELL {tradingsymbol} rejected by Angel One")
        log.info("[LIVE] Placed NFO INTRADAY SELL %s for %s x%d (%s)", oid, tradingsymbol, int(qty), otype)
        return {"order_id": str(oid), "tradingsymbol": tradingsymbol, "token": str(token), "qty": int(qty), "product": "INTRADAY"}

    def place_option_target(
        self,
        tradingsymbol: str,
        token: str,
        qty: int,
        limit_price: float,
        product: str = "INTRADAY",
        tag: str | None = None,
    ) -> dict:
        """Place a resting NFO INTRADAY LIMIT SELL target order at Angel One."""
        return self.place_option_exit(
            tradingsymbol=tradingsymbol, token=token, qty=qty, limit_price=limit_price, product=product, tag=tag,
        )

    # ---- real-time order updates (WebSocket) with REST fallback ------------------------------------------------
    def _stream_headers(self) -> dict:
        tok = str(getattr(self.api, "access_token", "") or "")
        feed = ""
        try:
            feed = str(self.api.getfeedToken() or "")
        except Exception as exc:
            log.debug("feed token unavailable for order stream: %s", exc)
        return {
            "Authorization": tok if tok.startswith("Bearer ") else f"Bearer {tok}",
            "x-api-key": str(self.env.get("ANGEL_API_KEY") or ""),
            "x-client-code": str(self.env.get("ANGEL_CLIENT_CODE") or ""),
            "x-feed-token": feed,
        }

    def start_order_stream(self) -> None:
        """Subscribe to Angel's order-update WebSocket (one connection; Angel allows 3 per client code)."""
        from .order_updates import OrderUpdateStream

        if self.order_stream is None:
            self.order_stream = OrderUpdateStream(self._stream_headers)
        self.order_stream.start()

    def stop_order_stream(self) -> None:
        if self.order_stream is not None:
            self.order_stream.stop()

    def wait_for_order_update(self, order_id: str, timeout: float) -> None:
        """Sleep up to `timeout`, waking early when the stream reports a terminal status for `order_id`."""
        st = self.order_stream
        if st is not None and st.healthy():
            st.wait(str(order_id), timeout)
        else:
            time.sleep(timeout)

    def nfo_order_status(self, order_id: str) -> dict:
        """Return normalized status/fill snapshot for an NFO entry, exit, or STOPLOSS_LIMIT order.
        Uses the order-update stream when its answer is trustworthy, else the REST order book."""
        cached = self.order_stream.get(str(order_id)) if self.order_stream is not None else None
        if cached is not None:
            return {k: cached[k] for k in ("order_id", "status", "filled_qty", "avg_price", "trigger_price",
                                           "limit_price", "text")}
        o = self._order_status(str(order_id)) or {}
        return {
            "order_id": str(order_id),
            "status": str(o.get("status") or "").lower(),
            "filled_qty": int(float(o.get("filledshares") or 0)),
            "avg_price": float(o.get("averageprice") or 0.0),
            "trigger_price": float(o.get("triggerprice") or 0.0),
            "limit_price": float(o.get("price") or 0.0),
            "text": str(o.get("text") or ""),
        }

    def flatten_nfo_intraday_position(
        self,
        tradingsymbol: str,
        token: str,
        qty: int,
        product: str = "INTRADAY",
    ) -> str:
        """Emergency / kill-switch flatten for an open NFO INTRADAY option position."""
        res = self.place_option_exit(tradingsymbol=tradingsymbol, token=token, qty=qty, product=product)
        log.warning("[LIVE] Emergency flattened NFO INTRADAY %s x%d (order %s)", tradingsymbol, int(qty), res["order_id"])
        return str(res["order_id"])

    def nfo_intraday_positions(self) -> list[dict]:
        """Point 22: Read open NFO INTRADAY positions from Angel One on startup/reconcile.
        Raises `HoldingsUnavailable` if the broker cannot answer — never assumes 'no position'."""
        r = self._api(self.api.position)
        if not r or not r.get("status"):
            raise HoldingsUnavailable(f"NFO positions call failed: {(r or {}).get('message')}")
        out: list[dict] = []
        for p in r.get("data") or []:
            exch = str(p.get("exchange", "")).upper()
            prod = str(p.get("producttype", "")).upper()
            net_q = int(float(p.get("netqty") or 0))
            if exch == "NFO" and prod in ("INTRADAY", "MIS") and net_q != 0:
                out.append({
                    "tradingsymbol": str(p.get("tradingsymbol") or ""),
                    "token": str(p.get("symboltoken") or ""),
                    "qty": net_q,
                    "avg_price": float(p.get("buyavgprice") or p.get("avgnetprice") or p.get("ltp") or 0.0),
                    "ltp": float(p.get("ltp") or 0.0),
                    "product": prod,
                })
        return out

    def nfo_day_pnl(self) -> dict:
        """Today's NFO intraday P&L for the whole account, from Angel's position book (closed and open rows).
        Covers trades from any machine on this account. Gross of charges; raises if the broker cannot answer."""
        r = self._api(self.api.position)
        if not r or not r.get("status"):
            raise HoldingsUnavailable(f"NFO positions call failed: {(r or {}).get('message')}")
        gross = turnover = 0.0
        open_qty = 0
        for p in r.get("data") or []:
            if str(p.get("exchange", "")).upper() != "NFO" or str(p.get("producttype", "")).upper() not in ("INTRADAY", "MIS"):
                continue
            buy_amt = float(p.get("buyamount") or 0.0)
            sell_amt = float(p.get("sellamount") or 0.0)
            net_q = int(float(p.get("netqty") or 0))
            ltp = float(p.get("ltp") or 0.0)
            gross += sell_amt - buy_amt + net_q * ltp
            turnover += buy_amt + sell_amt
            open_qty += abs(net_q)
        orders = sum(1 for o in self._book()
                     if str(o.get("exchange", "")).upper() == "NFO" and str(o.get("status", "")).lower() == "complete")
        return {"gross_rs": round(gross, 2), "turnover_rs": round(turnover, 2), "orders": orders, "open_qty": open_qty}

    def open_nfo_sl_orders(self) -> list[dict]:
        """Point 22: Return working NFO SELL stop-loss (`STOPLOSS_LIMIT` / `STOPLOSS_MARKET`) orders at Angel One."""
        out: list[dict] = []
        for o in self._book():
            st = str(o.get("status", "")).lower()
            if st in ("complete", "rejected", "cancelled"):
                continue
            if str(o.get("exchange", "")).upper() == "NFO" and str(o.get("transactiontype", "")).upper() == "SELL":
                otype = str(o.get("ordertype", "")).upper()
                if "STOP" in otype or otype in ("SL", "SL-M"):
                    out.append({
                        "id": str(o.get("orderid") or ""),
                        "tradingsymbol": str(o.get("tradingsymbol") or ""),
                        "token": str(o.get("symboltoken") or ""),
                        "qty": int(float(o.get("quantity") or 0)),
                        "trigger_price": float(o.get("triggerprice") or 0.0),
                        "limit_price": float(o.get("price") or 0.0),
                        "status": st,
                    })
        return out

    def place_option_sl_limit(
        self,
        tradingsymbol: str,
        token: str,
        qty: int,
        entry_premium: float,
        max_loss_rs: float = 2000.0,
        peak_net_rs: float = 0.0,
        stop_premium: float | None = None,
        current_option_ltp: float | None = None,
        product: str = "INTRADAY",
        tag: str | None = None,
    ) -> dict:
        """Place an exchange-resting NFO STOPLOSS_LIMIT (SL-L) protective exit order via SmartAPI."""
        if str(product).upper() != "INTRADAY":
            raise ValueError(
                f"Refused SL product {product!r}: live NFO option stops must use INTRADAY for broker auto square-off."
            )
        spec = build_option_sl_limit_order(
            entry_premium=entry_premium,
            qty=qty,
            max_loss_rs=max_loss_rs,
            peak_net_rs=peak_net_rs,
            stop_premium=stop_premium,
            current_option_ltp=current_option_ltp,
        )
        params = {
            "variety": "STOPLOSS",
            "tradingsymbol": tradingsymbol,
            "symboltoken": str(token),
            "transactiontype": "SELL",
            "exchange": "NFO",
            "ordertype": "STOPLOSS_LIMIT",
            "producttype": product,
            "duration": "DAY",
            "price": f"{spec['limit_price']:.2f}",
            "triggerprice": f"{spec['trigger_price']:.2f}",
            "squareoff": "0",
            "stoploss": "0",
            "quantity": str(spec["qty"]),
        }
        if tag:
            params["ordertag"] = tag[:12]
        self._throttle()
        oid = self._place_order(params, f"{params.get('transactiontype', '')} {params.get('tradingsymbol', '')} ({params.get('ordertype', '')})")
        if not oid:
            raise RuntimeError(f"NFO SL-L {tradingsymbol} rejected by Angel One")
        log.info(
            "[LIVE] Placed NFO SL-L %s for %s x%d: trigger %.2f / limit %.2f",
            oid, tradingsymbol, spec["qty"], spec["trigger_price"], spec["limit_price"],
        )
        return {**spec, "order_id": str(oid), "tradingsymbol": tradingsymbol, "product": product}

    def modify_option_sl_limit(
        self,
        order_id: str,
        tradingsymbol: str,
        token: str,
        qty: int,
        entry_premium: float,
        peak_net_rs: float,
        current_trigger: float | None = None,
        max_loss_rs: float = 2000.0,
        stop_premium: float | None = None,
        current_option_ltp: float | None = None,
        product: str = "INTRADAY",
    ) -> dict | None:
        """Ratchet an existing NFO STOPLOSS_LIMIT order upward to track the bot's live ATR trail."""
        if str(product).upper() != "INTRADAY":
            raise ValueError(f"Refused modify SL product {product!r}: expected INTRADAY")
        spec = build_option_sl_limit_order(
            entry_premium=entry_premium,
            qty=qty,
            max_loss_rs=max_loss_rs,
            peak_net_rs=peak_net_rs,
            stop_premium=stop_premium,
            current_option_ltp=current_option_ltp,
        )
        if current_trigger is not None and spec["trigger_price"] <= round(float(current_trigger), 2):
            return None
        params = {
            "variety": "STOPLOSS",
            "orderid": str(order_id),
            "ordertype": "STOPLOSS_LIMIT",
            "producttype": product,
            "duration": "DAY",
            "price": f"{spec['limit_price']:.2f}",
            "triggerprice": f"{spec['trigger_price']:.2f}",
            "quantity": str(spec["qty"]),
            "tradingsymbol": tradingsymbol,
            "exchange": "NFO",
            "symboltoken": str(token),
        }
        self._throttle()
        out = self._api(self.api.modifyOrder, params)
        if not out or (isinstance(out, dict) and out.get("status") is False):   # 1.4.0 returns the raw reply
            raise RuntimeError(f"NFO SL-L modify {order_id} for {tradingsymbol} failed: {(out or {}).get('message') if isinstance(out, dict) else out}")
        log.info(
            "[LIVE] Ratcheted NFO SL-L %s for %s: trigger %.2f / limit %.2f",
            order_id, tradingsymbol, spec["trigger_price"], spec["limit_price"],
        )
        return {**spec, "order_id": str(order_id), "tradingsymbol": tradingsymbol, "product": product}

    def modify_option_entry(self, order_id: str, tradingsymbol: str, token: str, qty: int, limit_price: float,
                            product: str = "INTRADAY") -> dict:
        return modify_option_entry_price(self, order_id, tradingsymbol, token, qty, limit_price, product)

    def cancel_option_sl_limit(self, order_id: str) -> bool:
        """Cancel a resting NFO STOPLOSS_LIMIT order using the required STOPLOSS variety."""
        self._throttle()
        self._api(self.api.cancelOrder, str(order_id), "STOPLOSS")
        log.info("[LIVE] Cancelled NFO SL-L %s (variety=STOPLOSS)", order_id)
        return True

    def find_order_by_tag(self, tag: str) -> str | None:
        """Order id carrying our unique tag in today's order book (raises if the book cannot be read)."""
        if self.order_stream is not None:
            hit = self.order_stream.order_for_tag(str(tag)[:12])
            if hit:
                return hit
        for o in cached_order_book(self, fresh=True):
            if str(o.get("ordertag") or "") == str(tag)[:12]:
                return str(o.get("orderid"))
        return None

    def option_ltp(self, tradingsymbol: str, token: str) -> float:
        r = self._api(self.api.ltpData, "NFO", tradingsymbol, str(token))
        if not r or not r.get("status"):
            raise RuntimeError(f"NFO LTP {tradingsymbol} failed: {(r or {}).get('message')}")
        return float(r["data"]["ltp"])

    def nifty_spot(self) -> float:
        r = self._api(self.api.ltpData, "NSE", "Nifty 50", "99926000")
        if not r or not r.get("status"):
            raise RuntimeError(f"Nifty LTP failed: {(r or {}).get('message')}")
        return float(r["data"]["ltp"])


def spot_stop_to_option_premium(pos: dict, tick: float = 0.05) -> float:
    """Convert the bot's live Nifty spot stop (`pos['stop']`, including 1R breakeven & 40->30->20% ATR trail)
    into an NFO option trigger premium price."""
    raw_entry = float(pos.get("premium") or 0.0)
    if raw_entry <= 0:
        raise ValueError("position has no entry premium - refusing to invent one for a live stop")
    entry_prem = max(tick * 2, raw_entry)
    entry_spot = float(pos.get("entry") or 0.0)
    stop_spot = float(pos.get("stop") or entry_spot)
    sg = int(pos.get("sg") or (1 if str(pos.get("side") or "CALL").upper() == "CALL" else -1))
    delta = max(0.15, min(0.90, float(pos.get("delta") or 0.5)))
    stop_move_pts = sg * (stop_spot - entry_spot)
    raw_prem = entry_prem + delta * stop_move_pts
    live_bid = pos.get("live_opt_bid")
    if live_bid is not None and float(live_bid) > tick * 3:
        bid_f = float(live_bid)
        cushion = max(2.0, round(bid_f * 0.035, 2)) if raw_prem > entry_prem else tick * 2
        raw_prem = min(raw_prem, max(tick * 2, bid_f - cushion))
    return round(round(max(tick * 2, raw_prem) / tick) * tick, 2)


def spot_target_to_option_premium(pos: dict, tick: float = 0.05) -> float:
    """Convert `pos['target']` (Nifty spot target) into an NFO option LIMIT SELL target premium."""
    raw_entry = float(pos.get("premium") or 0.0)
    if raw_entry <= 0:
        raise ValueError("position has no entry premium - refusing to invent a target")
    entry_spot = float(pos.get("entry") or 0.0)
    target_spot = float(pos.get("target") or entry_spot)
    sg = int(pos.get("sg") or (1 if str(pos.get("side") or "CALL").upper() == "CALL" else -1))
    delta = max(0.15, min(0.90, float(pos.get("delta") or 0.5)))
    tgt_move_pts = max(tick * 2, sg * (target_spot - entry_spot))
    raw_prem = raw_entry + delta * tgt_move_pts
    return round(round(max(raw_entry + tick * 4, raw_prem) / tick) * tick, 2)


def build_option_sl_limit_order(
    entry_premium: float,
    qty: int,
    max_loss_rs: float = 2000.0,
    peak_net_rs: float = 0.0,
    trail_arm_rs: float = 2150.0,
    trail_step_rs: float = 2000.0,
    collar_pct: float = 3.0,
    tick: float = 0.05,
    stop_premium: float | None = None,
    current_option_ltp: float | None = None,
) -> dict:
    """Compute exchange-resting STOPLOSS_LIMIT (SL-L) trigger & protective limit price for live NFO options.
    Tracks `stop_premium` (derived from the bot's ATR trail `pos['stop']`) directly above or below `entry_premium`,
    with a fallback to `peak_net_rs >= trail_arm_rs` when `stop_premium` is omitted."""
    if qty <= 0 or entry_premium <= 0:
        raise ValueError("entry_premium and qty must be positive")
    rt_cost_per_unit = trade_costs("option", entry_premium * qty, entry_premium * qty) / qty
    base_stop_prem = entry_premium - (max_loss_rs / qty) + rt_cost_per_unit
    if stop_premium is not None and stop_premium > 0:
        raw_trigger = max(base_stop_prem, float(stop_premium))
    elif peak_net_rs >= trail_arm_rs:
        locked_net_rs = peak_net_rs - trail_step_rs
        trail_stop_prem = entry_premium + (locked_net_rs / qty) + rt_cost_per_unit
        raw_trigger = max(base_stop_prem, trail_stop_prem)
    else:
        raw_trigger = base_stop_prem
    if current_option_ltp is not None and float(current_option_ltp) > tick * 3:
        ltp_f = float(current_option_ltp)
        cushion = max(2.0, round(ltp_f * 0.035, 2)) if raw_trigger > entry_premium else tick * 2
        raw_trigger = min(raw_trigger, max(tick * 2, ltp_f - cushion))
    trigger = max(tick * 2, round(round(raw_trigger / tick) * tick, 2))
    raw_limit = trigger * (1.0 - collar_pct / 100.0)
    limit = max(tick, round(round(min(trigger - tick, raw_limit) / tick) * tick, 2))
    is_trailed = bool(
        (stop_premium is not None and trigger > round(entry_premium, 2))
        or peak_net_rs >= trail_arm_rs
    )
    return {
        "order_type": "STOPLOSS_LIMIT",
        "exchange": "NFO",
        "side": "SELL",
        "qty": int(qty),
        "trigger_price": trigger,
        "limit_price": limit,
        "trailed": is_trailed,
    }


class ZerodhaBroker(LiveOrders):
    """
    Real orders via Zerodha Kite Connect (delivery / CNC).
    After every buy, a GTT OCO order is placed at the broker so the 10 % target
    and 5 % stop loss stay active even if this script or your PC stops.
    Needs env vars KITE_API_KEY and KITE_ACCESS_TOKEN (regenerate daily).
    """
    live = True

    def __init__(self):
        try:
            from kiteconnect import KiteConnect
        except ImportError:
            sys.exit("kiteconnect is missing. Run:  pip install kiteconnect")
        key, tok = os.getenv("KITE_API_KEY"), os.getenv("KITE_ACCESS_TOKEN")
        if not key or not tok:
            sys.exit("Set KITE_API_KEY and KITE_ACCESS_TOKEN environment variables.")
        self.k = KiteConnect(api_key=key)
        self.k.set_access_token(tok)
        self.k.profile()  # fails fast if token is invalid

    def _tick(self, p: float, symbol: str | None = None) -> float:
        return round(round(p / 0.05) * 0.05, 2)

    def ltp(self, symbol: str) -> float:
        return float(self.k.ltp(f"NSE:{symbol}")[f"NSE:{symbol}"]["last_price"])

    TRIGGERED = ("TRIGGERED",)
    ARMED = ("ACTIVE",)

    def _submit(self, symbol, side, qty, otype, limit, tag=None):
        kw = {"price": self._tick(limit)} if otype == "LIMIT" else {}
        if tag:
            kw["tag"] = tag[:8]                # Kite tags: up to 8 alphanumeric characters
        return str(self.k.place_order(variety="regular", exchange="NSE", tradingsymbol=symbol,
                                      transaction_type=side, quantity=qty, product="CNC",
                                      order_type=otype, validity="DAY", **kw))

    def _status(self, boid):
        o = self.k.order_history(boid)[-1]
        return (str(o["status"]).lower(), int(o.get("filled_quantity") or 0),
                float(o.get("average_price") or 0), o.get("status_message") or "")

    def _cancel(self, boid):
        self.k.cancel_order("regular", boid)

    def _find(self, symbol, side, qty, known, tag=None):
        orders = self.k.orders()
        if tag:
            for o in orders:
                if str(o.get("tag") or "") == tag[:8]:
                    return str(o["order_id"])
            return None
        for o in reversed(orders):
            if (o["tradingsymbol"] == symbol and o["transaction_type"] == side
                    and int(o["quantity"]) == qty and str(o["order_id"]) not in known):
                return str(o["order_id"])
        return None

    def today_positions(self) -> dict[str, int]:
        return {p["tradingsymbol"]: int(p.get("quantity", 0))
                for p in self.k.positions()["net"] if p.get("product") == "CNC"}

    def available_funds(self) -> float:
        return float(self.k.margins("equity")["available"]["live_balance"])

    def daily_candles(self, symbol: str, days: int = 450):
        raise RuntimeError("Zerodha historical data needs a separate subscription - not used")

    def open_orders(self) -> list[dict]:
        return [{"id": str(o["order_id"]), "symbol": o["tradingsymbol"], "side": o["transaction_type"],
                 "qty": o["quantity"], "status": o["status"]}
                for o in self.k.orders() if o["status"] not in ("COMPLETE", "REJECTED", "CANCELLED")]

    def external_sells(self, symbol: str, known: set) -> list[dict]:
        return [{"id": str(o["order_id"]), "status": str(o["status"]).lower(),
                 "filled": int(o.get("filled_quantity") or 0), "avg": float(o.get("average_price") or 0)}
                for o in self.k.orders()
                if o["tradingsymbol"] == symbol and o["transaction_type"] == "SELL"
                and str(o["order_id"]) not in known]

    def active_gtts(self) -> list[dict]:
        return [{"id": str(g["id"]), "symbol": (g.get("condition") or {}).get("tradingsymbol", "")}
                for g in self.k.get_gtts() if g.get("status") == "active"]

    def last_sell_price(self, symbol) -> float | None:
        for o in reversed(self.k.orders()):
            if o["tradingsymbol"] == symbol and o["transaction_type"] == "SELL" and o["status"] == "COMPLETE":
                return float(o["average_price"])
        return None

    def exit_protection_ok(self, pos: "Position") -> bool:
        try:
            return bool(pos.gtt_id) and self.k.get_gtt(pos.gtt_id).get("status") == "active"
        except Exception:
            return False

    def holdings(self) -> dict[str, int]:
        rows = self.k.holdings()
        if rows is None:
            raise HoldingsUnavailable("holdings returned no data")
        return {h["tradingsymbol"]: int(h.get("quantity", 0)) + int(h.get("t1_quantity", 0)) for h in rows}

    def place_exit_orders(self, pos: "Position"):
        try:
            return self._place_oco(pos)
        except Exception as e:
            log.error("GTT setup for %s failed: %s", pos.symbol, e)
            return None

    def _place_oco(self, pos: "Position"):
        last = self.ltp(pos.symbol)
        sl, tg = self._tick(pos.stop_loss), self._tick(pos.target)
        sl_buf = 1.0 - max(0.5, float(getattr(CFG.safety, "sl_gtt_buffer_pct", 2.5))) / 100.0
        gid = self.k.place_gtt(
            trigger_type=self.k.GTT_TYPE_OCO, tradingsymbol=pos.symbol, exchange="NSE",
            trigger_values=[sl, tg], last_price=last,
            orders=[
                {"transaction_type": "SELL", "quantity": pos.qty, "product": "CNC",
                 "order_type": "LIMIT", "price": self._tick(sl * sl_buf)},
                {"transaction_type": "SELL", "quantity": pos.qty, "product": "CNC",
                 "order_type": "LIMIT", "price": tg},
            ])
        gid = gid.get("trigger_id", gid) if isinstance(gid, dict) else gid
        log.info("[LIVE] GTT OCO %s for %s: SL %.2f (lim %.2f) / TGT %.2f",
                 gid, pos.symbol, sl, self._tick(sl * sl_buf), tg)
        return gid

    def ensure_session(self):
        pass

    def exit_triggered(self, pos: "Position") -> bool:
        if not pos.gtt_id:
            return False
        try:
            return self.k.get_gtt(pos.gtt_id).get("status") == "triggered"
        except Exception:
            return False

    def gtt_states(self, pos: "Position") -> list[str]:
        if not pos.gtt_id:
            return []
        st = str(self.k.get_gtt(pos.gtt_id).get("status", "")).upper()
        return [st]

    def cancel_exit_orders(self, pos: "Position") -> list[str]:
        if not pos.gtt_id:
            return []
        gid = str(pos.gtt_id)
        try:
            if str(self.k.get_gtt(pos.gtt_id).get("status", "")).lower() == "active":
                self.k.delete_gtt(pos.gtt_id)
                st_after = str(self.k.get_gtt(pos.gtt_id).get("status", "")).lower()
                if st_after == "active":
                    log.error("[LIVE] Zerodha GTT %s for %s still active after delete_gtt", gid, pos.symbol)
                    return [gid]
        except Exception as e:
            log.error("Could not delete GTT %s for %s: %s", gid, pos.symbol, e)
            return [gid]
        return []

    def find_order_by_tag(self, tag: str) -> str | None:
        for o in self.k.orders():
            if str(o.get("tag") or "") == str(tag)[:8]:
                return str(o["order_id"])
        return None

    def option_ltp(self, tradingsymbol: str, token: str = "") -> float:
        key = f"NFO:{tradingsymbol}"
        return float(self.k.ltp(key)[key]["last_price"])

    def nifty_spot(self) -> float:
        return float(self.k.ltp("NSE:NIFTY 50")["NSE:NIFTY 50"]["last_price"])

    def nfo_intraday_positions(self) -> list[dict]:
        """Point 22: Read open NFO MIS intraday positions from Zerodha Kite Connect."""
        rows = (self.k.positions() or {}).get("net")
        if rows is None:
            raise HoldingsUnavailable("Kite positions returned no data")
        out: list[dict] = []
        for p in rows:
            if str(p.get("exchange", "")).upper() == "NFO" and str(p.get("product", "")).upper() == "MIS":
                q = int(p.get("quantity") or 0)
                if q != 0:
                    out.append({
                        "tradingsymbol": str(p.get("tradingsymbol") or ""),
                        "token": str(p.get("instrument_token") or ""),
                        "qty": q,
                        "avg_price": float(p.get("average_price") or p.get("last_price") or 0.0),
                        "ltp": float(p.get("last_price") or 0.0),
                        "product": "MIS",
                    })
        return out

    def nfo_day_pnl(self) -> dict:
        """Today's NFO MIS P&L for the whole account from Kite positions (gross of charges)."""
        rows = (self.k.positions() or {}).get("net")
        if rows is None:
            raise HoldingsUnavailable("Kite positions returned no data")
        gross = turnover = 0.0
        open_qty = 0
        for p in rows:
            if str(p.get("exchange", "")).upper() != "NFO" or str(p.get("product", "")).upper() != "MIS":
                continue
            buy_v, sell_v = float(p.get("buy_value") or 0.0), float(p.get("sell_value") or 0.0)
            q = int(p.get("quantity") or 0)
            gross += sell_v - buy_v + q * float(p.get("last_price") or 0.0)
            turnover += buy_v + sell_v
            open_qty += abs(q)
        orders = sum(1 for o in (self.k.orders() or [])
                     if str(o.get("exchange", "")).upper() == "NFO" and str(o.get("status", "")).upper() == "COMPLETE")
        return {"gross_rs": round(gross, 2), "turnover_rs": round(turnover, 2), "orders": orders, "open_qty": open_qty}

    def open_nfo_sl_orders(self) -> list[dict]:
        """Point 22: Return working NFO SELL SL orders on Zerodha Kite Connect."""
        out: list[dict] = []
        for o in self.k.orders():
            st = str(o.get("status", "")).upper()
            if st in ("COMPLETE", "REJECTED", "CANCELLED"):
                continue
            if str(o.get("exchange", "")).upper() == "NFO" and str(o.get("transaction_type", "")).upper() == "SELL":
                if str(o.get("order_type", "")).upper() in ("SL", "SL-M"):
                    out.append({
                        "id": str(o.get("order_id") or ""),
                        "tradingsymbol": str(o.get("tradingsymbol") or ""),
                        "token": "",
                        "qty": int(o.get("quantity") or 0),
                        "trigger_price": float(o.get("trigger_price") or 0.0),
                        "limit_price": float(o.get("price") or 0.0),
                        "status": st.lower(),
                    })
        return out

    def place_option_entry(
        self,
        tradingsymbol: str,
        token: str = "",
        qty: int = 0,
        limit_price: float | None = None,
        product: str = "MIS",
        tag: str | None = None,
    ) -> dict:
        """Buy an NFO option strictly with MIS product type so Kite's auto square-off acts as the final safety net."""
        if str(product).upper() not in ("MIS", "INTRADAY"):
            raise ValueError(f"Refused Kite option product {product!r}: must use MIS for auto square-off")
        otype = "LIMIT" if (limit_price and limit_price > 0) else "MARKET"
        kw: dict[str, Any] = {}
        if otype == "LIMIT" and limit_price:
            kw["price"] = self._tick(float(limit_price))
        if tag:
            kw["tag"] = tag[:8]
        self._throttle()
        oid = self.k.place_order(
            variety="regular",
            exchange="NFO",
            tradingsymbol=tradingsymbol,
            transaction_type="BUY",
            quantity=int(qty),
            product="MIS",
            order_type=otype,
            validity="DAY",
            **kw,
        )
        log.info("[LIVE] Placed Kite NFO MIS BUY %s for %s x%d (%s)", oid, tradingsymbol, int(qty), otype)
        return {"order_id": str(oid), "tradingsymbol": tradingsymbol, "token": str(token), "qty": int(qty), "product": "MIS"}

    def place_option_exit(
        self,
        tradingsymbol: str,
        token: str = "",
        qty: int = 0,
        limit_price: float | None = None,
        product: str = "MIS",
        tag: str | None = None,
    ) -> dict:
        """Sell an open NFO MIS option position via Zerodha Kite Connect."""
        if str(product).upper() not in ("MIS", "INTRADAY"):
            raise ValueError(f"Refused Kite exit product {product!r}: must use MIS")
        otype = "LIMIT" if (limit_price and limit_price > 0) else "MARKET"
        kw: dict[str, Any] = {}
        if otype == "LIMIT" and limit_price:
            kw["price"] = self._tick(float(limit_price))
        if tag:
            kw["tag"] = tag[:8]
        self._throttle()
        oid = self.k.place_order(
            variety="regular",
            exchange="NFO",
            tradingsymbol=tradingsymbol,
            transaction_type="SELL",
            quantity=int(qty),
            product="MIS",
            order_type=otype,
            validity="DAY",
            **kw,
        )
        log.info("[LIVE] Placed Kite NFO MIS SELL %s for %s x%d (%s)", oid, tradingsymbol, int(qty), otype)
        return {"order_id": str(oid), "tradingsymbol": tradingsymbol, "token": str(token), "qty": int(qty), "product": "MIS"}

    def place_option_target(
        self,
        tradingsymbol: str,
        token: str = "",
        qty: int = 0,
        limit_price: float = 0.0,
        product: str = "MIS",
        tag: str | None = None,
    ) -> dict:
        """Place a resting Kite NFO MIS LIMIT SELL target order."""
        return self.place_option_exit(
            tradingsymbol=tradingsymbol, token=token, qty=qty, limit_price=limit_price, product=product, tag=tag,
        )

    def flatten_nfo_intraday_position(
        self,
        tradingsymbol: str,
        token: str = "",
        qty: int = 0,
        product: str = "MIS",
    ) -> str:
        res = self.place_option_exit(tradingsymbol=tradingsymbol, token=token, qty=qty, product=product)
        return str(res["order_id"])

    def nfo_order_status(self, order_id: str) -> dict:
        hist = self.k.order_history(str(order_id)) or []
        o = hist[-1] if hist else {}
        return {
            "order_id": str(order_id),
            "status": str(o.get("status") or "").lower(),
            "filled_qty": int(o.get("filled_quantity") or 0),
            "avg_price": float(o.get("average_price") or 0.0),
            "trigger_price": float(o.get("trigger_price") or 0.0),
            "limit_price": float(o.get("price") or 0.0),
            "text": str(o.get("status_message") or ""),
        }

    def place_option_sl_limit(
        self,
        tradingsymbol: str,
        token: str = "",
        qty: int = 0,
        entry_premium: float = 0.0,
        max_loss_rs: float = 2000.0,
        peak_net_rs: float = 0.0,
        stop_premium: float | None = None,
        current_option_ltp: float | None = None,
        product: str = "MIS",
        tag: str | None = None,
    ) -> dict:
        """Place an exchange-resting NFO SL (`STOPLOSS_LIMIT`) exit order via Zerodha Kite Connect."""
        if str(product).upper() not in ("MIS", "INTRADAY"):
            raise ValueError(f"Refused Kite option SL product {product!r}: must use MIS for auto square-off")
        spec = build_option_sl_limit_order(
            entry_premium=entry_premium,
            qty=qty,
            max_loss_rs=max_loss_rs,
            peak_net_rs=peak_net_rs,
            stop_premium=stop_premium,
            current_option_ltp=current_option_ltp,
        )
        kw = {"tag": tag[:8]} if tag else {}
        self._throttle()
        oid = self.k.place_order(
            variety="regular",
            exchange="NFO",
            tradingsymbol=tradingsymbol,
            transaction_type="SELL",
            quantity=spec["qty"],
            product="MIS",
            order_type="SL",
            price=spec["limit_price"],
            trigger_price=spec["trigger_price"],
            validity="DAY",
            **kw,
        )
        log.info(
            "[LIVE] Placed Kite NFO SL-L %s for %s x%d: trigger %.2f / limit %.2f",
            oid, tradingsymbol, spec["qty"], spec["trigger_price"], spec["limit_price"],
        )
        return {**spec, "order_id": str(oid), "tradingsymbol": tradingsymbol, "product": "MIS"}

    def modify_option_sl_limit(
        self,
        order_id: str,
        tradingsymbol: str,
        token: str = "",
        qty: int = 0,
        entry_premium: float = 0.0,
        peak_net_rs: float = 0.0,
        current_trigger: float | None = None,
        max_loss_rs: float = 2000.0,
        stop_premium: float | None = None,
        current_option_ltp: float | None = None,
        product: str = "MIS",
    ) -> dict | None:
        """Ratchet an existing Kite NFO SL (`STOPLOSS_LIMIT`) order upward once profit trail arms."""
        spec = build_option_sl_limit_order(
            entry_premium=entry_premium,
            qty=qty,
            max_loss_rs=max_loss_rs,
            peak_net_rs=peak_net_rs,
            stop_premium=stop_premium,
            current_option_ltp=current_option_ltp,
        )
        if current_trigger is not None and spec["trigger_price"] <= round(float(current_trigger), 2):
            return None
        self._throttle()
        self.k.modify_order(
            variety="regular",
            order_id=str(order_id),
            quantity=spec["qty"],
            order_type="SL",
            price=spec["limit_price"],
            trigger_price=spec["trigger_price"],
            validity="DAY",
        )
        log.info(
            "[LIVE] Ratcheted Kite NFO SL-L %s for %s: trigger %.2f / limit %.2f",
            order_id, tradingsymbol, spec["trigger_price"], spec["limit_price"],
        )
        return {**spec, "order_id": str(order_id), "tradingsymbol": tradingsymbol, "product": product}

    def cancel_option_sl_limit(self, order_id: str) -> bool:
        """Cancel a resting Kite NFO SL (`STOPLOSS_LIMIT`) order."""
        self._throttle()
        self.k.cancel_order("regular", str(order_id))
        log.info("[LIVE] Cancelled Kite NFO SL-L %s", order_id)
        return True


# The live option-scalp order manager lives in `live_scalp.py`. These names are forwarded lazily so older
# imports (`from niftybot.brokers import LiveScalpProtectionAdapter`) keep working without a circular import.
_MOVED_TO_LIVE_SCALP = frozenset({
    "LiveScalpProtectionAdapter", "anchor_reconciled_spot", "create_live_scalp_adapter", "resolve_nfo_option_contract",
})


def __getattr__(name: str) -> Any:
    if name in _MOVED_TO_LIVE_SCALP:
        from . import live_scalp

        return getattr(live_scalp, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
