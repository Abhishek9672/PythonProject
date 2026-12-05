"""Paper, Angel One and Zerodha brokers."""
from __future__ import annotations

import os
import sys
import time
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

import pandas as pd

from .config import CFG, IST, today_ist, trade_costs
from .execdb import ExecDB, HoldingsUnavailable, OrderStatusUnknown, PendingExit
from .logs import log
from .sizing import load_instruments

if TYPE_CHECKING:
    from .state import Position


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
            except Exception:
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
        missing = [k for k, v in env.items() if not v]
        if missing:
            self._fail("Missing Angel One credentials: " + ", ".join(missing))
        self.env = env
        self.check_static_ip(allow_raise=self._allow_raise)
        self.tokens = self._load_tokens()
        self.login()

    def _fail(self, msg: str, exc: Exception | None = None):
        if getattr(self, "_allow_raise", False):
            raise RuntimeError(msg) from exc
        sys.exit(msg)

    @staticmethod
    def check_static_ip(allow_raise: bool = False):
        """Since 1-Apr-2026 Angel One accepts API orders only from your registered static IP."""
        import requests
        try:
            ip = requests.get("https://api.ipify.org", timeout=10).text.strip()
        except Exception as e:
            log.warning("Could not check public IP (%s)", e)
            return
        want = os.getenv("ANGEL_STATIC_IP")
        allowed_ips = [x.strip() for x in (want or "").split(",") if x.strip()]
        if not allowed_ips:
            log.warning("[LIVE] Public IP is %s. Angel One rejects API orders unless this is the "
                        "static IP registered in your SmartAPI app. Set ANGEL_STATIC_IP to enforce.", ip)
        elif ip not in allowed_ips:
            msg = f"Public IP {ip} is not your registered static IP {want}. Angel One would reject orders - not starting."
            if allow_raise:
                raise RuntimeError(msg)
            sys.exit(msg)
        else:
            log.info("[LIVE] Static IP check passed (%s)", ip)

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

    def _api(self, fn, *a):
        """Call SmartAPI; on a session/token error log in again once and retry."""
        try:
            return fn(*a)
        except Exception as e:
            if any(w in str(e).lower() for w in ("token", "session", "unauthor", "invalid")):
                log.warning("Angel session problem (%s) - logging in again", e)
                self.login()
                return getattr(self.api, fn.__name__)(*a)
            raise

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
        oid = self._api(self.api.placeOrder, params)
        if not oid:
            raise RuntimeError(f"{side} {symbol} rejected by Angel One")
        return str(oid)

    def _book(self) -> list[dict]:
        return (self._api(self.api.orderBook) or {}).get("data") or []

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
        oid = self._api(self.api.placeOrder, params)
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
        oid = self._api(self.api.placeOrder, params)
        if not oid:
            raise RuntimeError(f"NFO SELL {tradingsymbol} rejected by Angel One")
        log.info("[LIVE] Placed NFO INTRADAY SELL %s for %s x%d (%s)", oid, tradingsymbol, int(qty), otype)
        return {"order_id": str(oid), "tradingsymbol": tradingsymbol, "token": str(token), "qty": int(qty), "product": "INTRADAY"}

    def nfo_order_status(self, order_id: str) -> dict:
        """Return normalized status/fill snapshot for an NFO entry, exit, or STOPLOSS_LIMIT order."""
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
        oid = self._api(self.api.placeOrder, params)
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
        if not out:
            raise RuntimeError(f"NFO SL-L modify {order_id} for {tradingsymbol} failed")
        log.info(
            "[LIVE] Ratcheted NFO SL-L %s for %s: trigger %.2f / limit %.2f",
            order_id, tradingsymbol, spec["trigger_price"], spec["limit_price"],
        )
        return {**spec, "order_id": str(order_id), "tradingsymbol": tradingsymbol, "product": product}

    def cancel_option_sl_limit(self, order_id: str) -> bool:
        """Cancel a resting NFO STOPLOSS_LIMIT order using the required STOPLOSS variety."""
        self._throttle()
        self._api(self.api.cancelOrder, str(order_id), "STOPLOSS")
        log.info("[LIVE] Cancelled NFO SL-L %s (variety=STOPLOSS)", order_id)
        return True


def spot_stop_to_option_premium(pos: dict, tick: float = 0.05) -> float:
    """Convert the bot's live Nifty spot stop (`pos['stop']`, including 1R breakeven & 40->30->20% ATR trail)
    into an NFO option trigger premium price."""
    entry_prem = max(tick * 2, float(pos.get("premium") or 100.0))
    entry_spot = float(pos.get("entry") or 0.0)
    stop_spot = float(pos.get("stop") or entry_spot)
    sg = int(pos.get("sg") or (1 if str(pos.get("side") or "CALL").upper() == "CALL" else -1))
    delta = max(0.15, min(0.90, float(pos.get("delta") or 0.5)))
    stop_move_pts = sg * (stop_spot - entry_spot)
    raw_prem = entry_prem + delta * stop_move_pts
    live_bid = pos.get("live_opt_bid")
    if live_bid is not None and float(live_bid) > tick * 3:
        raw_prem = min(raw_prem, float(live_bid) - tick * 2)
    return round(round(max(tick * 2, raw_prem) / tick) * tick, 2)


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
        raw_trigger = min(raw_trigger, float(current_option_ltp) - tick * 2)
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


def resolve_nfo_option_contract(
    pos: dict,
    now: datetime | None = None,
    instruments: list[dict] | None = None,
) -> dict | None:
    """Resolve the active NIFTY NFO OPTIDX contract (`tradingsymbol`, `token`, `lot_size`, `strike`, `expiry`)
    for a CALL (`CE`) or PUT (`PE`) scalp, automatically rolling past 0-DTE after 14:00 IST."""
    from datetime import date as _date
    from datetime import time as _dtime

    now_dt = now or datetime.now(IST)
    ref_day = now_dt.date()
    side = str(pos.get("side") or "CALL").upper()
    want_kind = "CE" if side == "CALL" else "PE"
    spot = float(pos.get("entry") or 0.0)
    want_strike = float(pos.get("entry_strike") or (round(spot / 50.0) * 50.0 if spot > 0 else 0.0))
    if want_strike <= 0:
        return None

    rows: list[dict] = list(instruments) if instruments is not None else []
    if not rows:
        cached = load_instruments() or {}
        if isinstance(cached.get("nfo_nifty_opt"), list) and cached["nfo_nifty_opt"]:
            rows = list(cached["nfo_nifty_opt"])
        else:
            from .scalp_pipeline import _load_nfo_nifty_instruments

            rows = _load_nfo_nifty_instruments()
    if not rows:
        return None

    cands: list[tuple[_date, float, str, str, int]] = []
    for r in rows:
        if str(r.get("instrumenttype", "OPTIDX")).upper() != "OPTIDX":
            continue
        sym = str(r.get("symbol") or r.get("tradingsymbol") or "").strip()
        if not sym.upper().endswith(want_kind):
            continue
        tok = str(r.get("token") or "").strip()
        exp_raw = str(r.get("expiry") or "").strip()
        exp_d: _date | None = None
        for fmt in ("%d%b%Y", "%d-%b-%Y", "%Y-%m-%d"):
            try:
                exp_d = datetime.strptime(exp_raw.title() if fmt == "%d%b%Y" else exp_raw, fmt).date()
                break
            except ValueError:
                continue
        if exp_d is None or exp_d < ref_day:
            continue
        if exp_d == ref_day and now_dt.time() >= _dtime(14, 0):
            continue  # Point 8 / 0-DTE rule: roll to next weekly expiry after 14:00 IST
        try:
            raw_k = float(r.get("strike") or 0.0)
            strike = raw_k / 100.0 if raw_k > 200000 else raw_k
        except (TypeError, ValueError):
            continue
        lot_sz = int(float(r.get("lotsize") or r.get("lot_size") or 65))
        if tok and strike > 0:
            cands.append((exp_d, strike, sym, tok, lot_sz))

    if not cands:
        return None
    nearest_exp = min(c[0] for c in cands)
    exp_cands = [c for c in cands if c[0] == nearest_exp]
    best = min(exp_cands, key=lambda c: abs(c[1] - want_strike))
    if abs(best[1] - want_strike) > 150.0:
        return None
    return {
        "tradingsymbol": best[2],
        "token": best[3],
        "lot_size": best[4],
        "strike": int(round(best[1])),
        "expiry": best[0].isoformat(),
        "option_type": want_kind,
    }


class LiveScalpProtectionAdapter:
    """Wires live NFO `INTRADAY`/`MIS` option BUY entry, exchange-resting `STOPLOSS_LIMIT` (`SL-L`) placement,
    ATR-trail (`pos['stop']` -> premium) SL ratcheting, skipped-SL collar market sweep, and SELL-first confirmed
    exits (preventing naked short options), gated by `verify_live_worker_authorization`."""

    def __init__(
        self,
        broker: Any,
        contract_resolver: Any = None,
        pilot_max_lots: int = 1,
        auth_check_fn: Any = None,
        db_factory: Any = None,
        retry_cooldown_s: float = 5.0,
        min_ratchet_pts: float = 0.50,
        sl_breach_grace_s: float = 3.0,
        confirm_attempts: int = 12,
        confirm_poll_s: float = 0.5,
        clock_fn: Any = None,
        sleep_fn: Any = None,
    ) -> None:
        if not getattr(broker, "live", False):
            raise PermissionError("LiveScalpProtectionAdapter requires a live broker instance")
        if auth_check_fn is not None:
            auth_check_fn()
        else:
            from .worker_service import verify_live_worker_authorization

            verify_live_worker_authorization(live=True, auto=False, broker=broker)
        self.broker = broker
        self.contract_resolver = contract_resolver or resolve_nfo_option_contract
        self.pilot_max_lots = max(1, int(pilot_max_lots))
        self.db_factory = db_factory or ExecDB
        self.retry_cooldown_s = max(0.0, float(retry_cooldown_s))
        self.min_ratchet_pts = max(0.05, float(min_ratchet_pts))
        self.sl_breach_grace_s = max(0.5, float(sl_breach_grace_s))
        self.confirm_attempts = max(1, int(confirm_attempts))
        self.confirm_poll_s = max(0.0, float(confirm_poll_s))
        self._clock = clock_fn or time.monotonic
        self._sleep = sleep_fn or time.sleep

    def _product_type(self) -> str:
        return "MIS" if type(self.broker).__name__ == "ZerodhaBroker" else "INTRADAY"

    def cap_lots(self, requested_lots: int) -> int:
        return min(int(requested_lots), self.pilot_max_lots)

    def _audit(self, event_name: str, detail: dict) -> None:
        import json as _json

        with self.db_factory() as db:
            db.event("-", event_name, _json.dumps(detail, default=str))

    def _order_status(self, order_id: str) -> dict | None:
        if not order_id:
            return None
        if hasattr(self.broker, "nfo_order_status"):
            try:
                st = self.broker.nfo_order_status(str(order_id))
                if isinstance(st, dict):
                    return st
            except Exception as exc:
                log.warning("Could not read NFO order status for %s: %s", order_id, exc)
                return None
        return None

    def _confirm_order_fill(
        self,
        order_id: str,
        expected_qty: int,
        side: str = "SELL",
        cancel_on_timeout: bool = False,
    ) -> dict:
        """Poll `nfo_order_status` until `complete` (or `rejected`/`cancelled`).
        If the broker is a minimal unit-test stub without `nfo_order_status`, treats synchronous acceptance as filled."""
        if not hasattr(self.broker, "nfo_order_status"):
            return {"ok": True, "order_id": str(order_id), "status": "complete", "filled_qty": int(expected_qty), "avg_price": 0.0}
        last_st: dict = {"order_id": str(order_id), "status": "open", "filled_qty": 0, "avg_price": 0.0, "text": ""}
        for idx_p in range(self.confirm_attempts):
            info = self._order_status(str(order_id))
            if info is not None:
                last_st = info
                st = str(info.get("status") or "").lower()
                filled = int(info.get("filled_qty") or 0)
                avg_px = float(info.get("avg_price") or 0.0)
                if st == "complete" or (expected_qty > 0 and filled >= expected_qty):
                    return {
                        "ok": True,
                        "order_id": str(order_id),
                        "status": "complete",
                        "filled_qty": filled or int(expected_qty),
                        "avg_price": avg_px,
                    }
                if st in ("rejected", "cancelled"):
                    return {
                        "ok": filled > 0,
                        "order_id": str(order_id),
                        "status": st,
                        "filled_qty": filled,
                        "avg_price": avg_px,
                        "error": str(info.get("text") or st),
                    }
            if idx_p + 1 < self.confirm_attempts and self.confirm_poll_s > 0:
                self._sleep(self.confirm_poll_s)

        if cancel_on_timeout and side == "BUY":
            try:
                if hasattr(self.broker, "_cancel"):
                    self.broker._cancel(str(order_id))
            except Exception as exc_c:
                log.warning("Could not cancel timed-out NFO BUY %s: %s", order_id, exc_c)
            after = self._order_status(str(order_id)) or last_st
            got = int(after.get("filled_qty") or (expected_qty if str(after.get("status")).lower() == "complete" else 0))
            return {
                "ok": got > 0,
                "order_id": str(order_id),
                "status": str(after.get("status") or "cancelled"),
                "filled_qty": got,
                "avg_price": float(after.get("avg_price") or 0.0),
                "error": "NFO BUY timed out before filling",
            }
        return {
            "ok": False,
            "order_id": str(order_id),
            "status": str(last_st.get("status") or "pending"),
            "filled_qty": int(last_st.get("filled_qty") or 0),
            "avg_price": float(last_st.get("avg_price") or 0.0),
            "error": f"NFO {side} {order_id} not confirmed within {self.confirm_attempts} checks",
        }

    def on_open(self, pos: dict) -> dict | None:
        contract = self.contract_resolver(pos)
        if not contract:
            pos["sl_unprotected"] = True
            pos["sl_emergency_exit_required"] = True
            pos["sl_fail_count"] = int(pos.get("sl_fail_count") or 0) + 1
            pos["sl_next_retry_at"] = self._clock() + self.retry_cooldown_s
            if not pos.get("reconciled_from_broker") and not pos.get("live_opened") and hasattr(self.broker, "place_option_entry"):
                pos["live_entry_rejected"] = True
                pos["live_entry_error"] = "no active NIFTY NFO option contract resolved"
            log.error("[LIVE] CRITICAL: Live scalp contract resolver returned no NFO symbol/token")
            return None
        tsym = str(contract["tradingsymbol"])
        tok = str(contract.get("token") or "")
        lot_sz = int(contract.get("lot_size") or 65)
        qty = int(pos["lots"]) * lot_sz
        entry_prem = float(pos["premium"])
        prod = self._product_type()

        # Point 5: Place and confirm the live NFO INTRADAY/MIS option BUY order before arming SL-L
        if not pos.get("reconciled_from_broker") and not pos.get("live_opened") and hasattr(self.broker, "place_option_entry"):
            lim_buy = round(round(entry_prem * 1.01 / 0.05) * 0.05, 2) if entry_prem > 0 else None
            try:
                ent = self.broker.place_option_entry(
                    tradingsymbol=tsym,
                    token=tok,
                    qty=qty,
                    limit_price=lim_buy,
                    product=prod,
                    tag=f"scb-{int(time.time()) % 100000}",
                )
            except Exception as exc_ent:
                pos["live_entry_rejected"] = True
                pos["live_entry_error"] = f"NFO BUY failed: {exc_ent}"
                self._audit("LIVE_SCALP_ENTRY_REJECTED", {"tradingsymbol": tsym, "qty": qty, "error": str(exc_ent)[:160]})
                return None
            if not ent or not ent.get("order_id"):
                pos["live_entry_rejected"] = True
                pos["live_entry_error"] = "broker returned no entry order_id"
                return None
            conf_buy = self._confirm_order_fill(str(ent["order_id"]), qty, side="BUY", cancel_on_timeout=True)
            filled_q = int(conf_buy.get("filled_qty") or 0)
            if not conf_buy.get("ok") or filled_q <= 0:
                pos["live_entry_rejected"] = True
                pos["live_entry_error"] = str(conf_buy.get("error") or "NFO BUY did not fill")
                self._audit("LIVE_SCALP_ENTRY_UNFILLED", {"tradingsymbol": tsym, "order_id": ent["order_id"], **conf_buy})
                return None
            qty = filled_q
            pos["lots"] = max(1, qty // max(1, lot_sz))
            if float(conf_buy.get("avg_price") or 0.0) > 0:
                entry_prem = round(float(conf_buy["avg_price"]), 2)
                pos["premium"] = entry_prem
                pos["used"] = round(entry_prem * qty, 0)
            pos["live_opened"] = True
            pos["entry_order_id"] = str(ent["order_id"])
            pos["live_tradingsymbol"] = tsym
            pos["live_token"] = tok
            pos["live_qty"] = qty
            pos["lot_size"] = lot_sz
            self._audit("LIVE_SCALP_ENTRY_CONFIRMED", {
                "order_id": ent["order_id"],
                "tradingsymbol": tsym,
                "qty": qty,
                "avg_price": entry_prem,
                "product": prod,
            })

        atr_stop_prem = spot_stop_to_option_premium(pos)
        sl_kwargs: dict[str, Any] = {
            "tradingsymbol": tsym,
            "token": tok,
            "qty": qty,
            "entry_premium": entry_prem,
            "max_loss_rs": 2000.0,
            "peak_net_rs": float(pos.get("peak_net_rs") or 0.0),
        }
        import inspect as _insp

        sig_params = _insp.signature(self.broker.place_option_sl_limit).parameters
        has_var_kw = any(p.kind == _insp.Parameter.VAR_KEYWORD for p in sig_params.values())
        if has_var_kw or "stop_premium" in sig_params:
            sl_kwargs["stop_premium"] = atr_stop_prem
        if (has_var_kw or "current_option_ltp" in sig_params) and pos.get("live_opt_bid") is not None:
            sl_kwargs["current_option_ltp"] = float(pos["live_opt_bid"])
        try:
            res = self.broker.place_option_sl_limit(**sl_kwargs)
        except Exception as exc:
            pos["sl_unprotected"] = True
            pos["sl_fail_count"] = int(pos.get("sl_fail_count") or 0) + 1
            pos["sl_next_retry_at"] = self._clock() + self.retry_cooldown_s
            if pos["sl_fail_count"] >= 2:
                pos["sl_emergency_exit_required"] = True
            log.error("[LIVE] CRITICAL: NFO SL-L placement failed for %s (%s) - retrying after %.1fs",
                      tsym, exc, self.retry_cooldown_s)
            self._audit("LIVE_SCALP_SL_FAILED", {
                "tradingsymbol": tsym, "attempt": pos["sl_fail_count"], "error": str(exc)[:160],
                "emergency_exit_required": bool(pos.get("sl_emergency_exit_required")),
            })
            return None
        if res:
            pos["sl_unprotected"] = False
            pos.pop("sl_next_retry_at", None)
            pos["sl_order_id"] = res["order_id"]
            pos["sl_tradingsymbol"] = tsym
            pos["sl_token"] = tok
            pos["sl_qty"] = qty
            pos["sl_trigger"] = res["trigger_price"]
            pos["sl_limit"] = res.get("limit_price")
            self._audit("LIVE_SCALP_SL_PLACED", res)
        return res

    def on_tick_ratchet(self, pos: dict) -> dict | None:
        """Point 7: Ratchet broker SL-L directly to the bot's current `pos['stop']` converted to an option premium."""
        oid = pos.get("sl_order_id")
        if not oid:
            return None
        peak_rs = float(pos.get("peak_net_rs") or 0.0)
        sg = int(pos.get("sg") or (1 if str(pos.get("side") or "CALL").upper() == "CALL" else -1))
        init_stop = float(pos.get("init_stop", pos.get("stop", 0.0)))
        cur_stop = float(pos.get("stop", init_stop))
        stop_moved = sg * (cur_stop - init_stop) > 0.01
        if not (pos.get("trailed") or stop_moved or peak_rs >= 2150.0):
            return None
        qty = int(pos.get("sl_qty") or pos.get("live_qty") or (int(pos.get("lots") or 1) * 65))
        entry_prem = float(pos["premium"])
        stop_prem = spot_stop_to_option_premium(pos)
        live_ltp = float(pos["live_opt_bid"]) if pos.get("live_opt_bid") is not None else None
        cur_trig = pos.get("sl_trigger")
        last_req = float(pos.get("sl_last_requested_trigger") or cur_trig or 0.0)
        preview = build_option_sl_limit_order(
            entry_premium=entry_prem,
            qty=qty,
            max_loss_rs=2000.0,
            peak_net_rs=peak_rs,
            stop_premium=stop_prem,
            current_option_ltp=live_ltp,
        )
        if cur_trig is not None and (preview["trigger_price"] - max(float(cur_trig), last_req)) < self.min_ratchet_pts:
            return None
        import inspect as _insp

        mod_params = _insp.signature(self.broker.modify_option_sl_limit).parameters
        mod_var_kw = any(p.kind == _insp.Parameter.VAR_KEYWORD for p in mod_params.values())
        mod_kw: dict[str, Any] = {
            "order_id": str(oid),
            "tradingsymbol": str(pos.get("sl_tradingsymbol") or pos.get("live_tradingsymbol") or ""),
            "token": str(pos.get("sl_token") or pos.get("live_token") or ""),
            "qty": qty,
            "entry_premium": entry_prem,
            "peak_net_rs": peak_rs,
            "current_trigger": cur_trig,
        }
        if mod_var_kw or "stop_premium" in mod_params:
            mod_kw["stop_premium"] = stop_prem
        if (mod_var_kw or "current_option_ltp" in mod_params) and live_ltp is not None:
            mod_kw["current_option_ltp"] = live_ltp
        try:
            res = self.broker.modify_option_sl_limit(**mod_kw)
        except Exception as exc:
            log.warning("NFO SL-L ratchet modify failed for %s: %s", oid, exc)
            return None
        if res:
            pos["sl_trigger"] = res["trigger_price"]
            pos["sl_last_requested_trigger"] = max(float(res["trigger_price"]), float(preview["trigger_price"]))
            if res.get("limit_price") is not None:
                pos["sl_limit"] = res["limit_price"]
            self._audit("LIVE_SCALP_SL_RATCHETED", res)
        return res

    def check_sl_execution_and_gap(self, pos: dict) -> dict | None:
        """Point 8: Detect broker SL-L execution OR fast-gap collar skip (trigger hit, order open/unfilled past
        `sl_breach_grace_s` or gapped below `sl_limit`), cancelling the stuck SL-L and sweeping with a MARKET SELL."""
        oid = pos.get("sl_order_id")
        if not oid or not hasattr(self.broker, "nfo_order_status"):
            return None
        now_m = self._clock()
        live_bid = float(pos["live_opt_bid"]) if pos.get("live_opt_bid") is not None else None
        sl_trig = float(pos.get("sl_trigger") or 0.0)
        sl_lim = float(pos.get("sl_limit") or (sl_trig * 0.97 if sl_trig > 0 else 0.0))
        near_trig = live_bid is not None and sl_trig > 0 and live_bid <= sl_trig
        last_poll = float(pos.get("_sl_last_poll_t") or 0.0)
        if not near_trig and not pos.get("sl_triggered_at") and (now_m - last_poll) < 1.0:
            return None
        pos["_sl_last_poll_t"] = now_m
        info = self._order_status(str(oid))
        if info is None:
            return None

        st = str(info.get("status") or "").lower()
        filled_q = int(info.get("filled_qty") or 0)
        total_q = int(pos.get("sl_qty") or pos.get("live_qty") or (int(pos.get("lots") or 1) * 65))
        avg_px = float(info.get("avg_price") or 0.0)

        if st == "complete" or (total_q > 0 and filled_q >= total_q):
            pos["sl_filled_at_broker"] = True
            pos["sl_fill_price"] = avg_px or sl_trig
            self._audit("LIVE_SCALP_SL_FILLED_AT_BROKER", {"order_id": str(oid), "avg_price": pos["sl_fill_price"], "qty": total_q})
            return {"action": "sl_filled", "avg_price": pos["sl_fill_price"], "qty": total_q}

        # On NSE/Angel/Zerodha, SL-L sits in 'trigger pending' until trigger hits, then becomes 'open'
        triggered = (st == "open") or (near_trig and st in ("open", "trigger pending"))
        if not triggered:
            pos.pop("sl_triggered_at", None)
            return None

        trig_t = float(pos.setdefault("sl_triggered_at", now_m))
        gapped_below_limit = live_bid is not None and sl_lim > 0 and live_bid < sl_lim
        elapsed = now_m - trig_t
        if not gapped_below_limit and elapsed < self.sl_breach_grace_s:
            return None

        # Trigger hit and limit skipped / timed out -> cancel SL-L, verify filled qty, send MARKET SELL for remainder
        try:
            self.broker.cancel_option_sl_limit(str(oid))
        except Exception as exc_c:
            log.warning("Cancel of skipped SL-L %s raised (%s) - checking status before market exit", oid, exc_c)
        after = self._order_status(str(oid)) or info
        st_after = str(after.get("status") or "").lower()
        filled_after = int(after.get("filled_qty") or 0)
        if st_after == "complete" or (total_q > 0 and filled_after >= total_q):
            pos["sl_filled_at_broker"] = True
            pos["sl_fill_price"] = float(after.get("avg_price") or avg_px or sl_trig)
            return {"action": "sl_filled_on_cancel_race", "avg_price": pos["sl_fill_price"], "qty": total_q}

        rem_qty = max(0, total_q - filled_after)
        if rem_qty <= 0:
            pos["sl_filled_at_broker"] = True
            pos["sl_fill_price"] = float(after.get("avg_price") or sl_trig)
            return {"action": "sl_filled", "avg_price": pos["sl_fill_price"], "qty": total_q}

        tsym = str(pos.get("sl_tradingsymbol") or pos.get("live_tradingsymbol") or "")
        tok = str(pos.get("sl_token") or pos.get("live_token") or "")
        prod = self._product_type()
        if hasattr(self.broker, "place_option_exit"):
            ex_ord = self.broker.place_option_exit(tradingsymbol=tsym, token=tok, qty=rem_qty, product=prod, tag="slgap-mkt")
            ex_oid = str(ex_ord["order_id"])
        else:
            ex_oid = str(self.broker.flatten_nfo_intraday_position(tsym, tok, rem_qty, product=prod))
        conf = self._confirm_order_fill(ex_oid, rem_qty, side="SELL")
        mkt_avg = float(conf.get("avg_price") or live_bid or sl_lim or entry_prem_fallback(pos))
        pos["sl_skipped_market_filled"] = True
        pos["sl_fill_price"] = mkt_avg
        pos.pop("sl_order_id", None)
        self._audit("LIVE_SCALP_SL_SKIPPED_MARKET_EXIT", {
            "sl_order_id": str(oid),
            "market_order_id": ex_oid,
            "rem_qty": rem_qty,
            "avg_price": mkt_avg,
            "gapped_below_limit": gapped_below_limit,
            "elapsed_s": round(elapsed, 2),
        })
        return {"action": "sl_skipped_market_exit", "order_id": ex_oid, "avg_price": mkt_avg, "qty": rem_qty}

    def sync_live_protection(self, pos: dict) -> dict | None:
        """Ensure live option scalp has a resting NFO SL-L, sweep with market exit if SL-L collar is skipped,
        and ratchet SL-L upward to track `pos['stop']`."""
        if pos.get("sl_unprotected") and not pos.get("sl_order_id"):
            if self._clock() < float(pos.get("sl_next_retry_at") or 0.0):
                return None
            return self.on_open(pos)
        gap_res = self.check_sl_execution_and_gap(pos)
        if gap_res is not None:
            return gap_res
        return self.on_tick_ratchet(pos)

    def on_partial_close(self, pos: dict, booked_lots: int) -> dict | None:
        """Execute a live 50% staged partial SELL first, confirm fill, and reduce resting SL-L qty."""
        if booked_lots <= 0:
            return None
        lot_sz = int(pos.get("lot_size") or 65)
        sell_qty = int(booked_lots) * lot_sz
        tsym = str(pos.get("sl_tradingsymbol") or pos.get("live_tradingsymbol") or "")
        tok = str(pos.get("sl_token") or pos.get("live_token") or "")
        if not tsym or not hasattr(self.broker, "place_option_exit"):
            return None
        prod = self._product_type()
        ex_ord = self.broker.place_option_exit(tradingsymbol=tsym, token=tok, qty=sell_qty, product=prod, tag="sc-part50")
        conf = self._confirm_order_fill(str(ex_ord["order_id"]), sell_qty, side="SELL")
        if not conf.get("ok"):
            return {"ok": False, "error": conf.get("error", "partial sell unconfirmed")}
        rem_qty = max(0, int(pos.get("sl_qty") or (int(pos.get("lots") or 1) * lot_sz + sell_qty)) - int(conf["filled_qty"]))
        pos["sl_qty"] = rem_qty
        pos["live_qty"] = rem_qty
        oid = pos.get("sl_order_id")
        if oid and rem_qty > 0:
            try:
                self.broker.modify_option_sl_limit(
                    order_id=str(oid),
                    tradingsymbol=tsym,
                    token=tok,
                    qty=rem_qty,
                    entry_premium=float(pos["premium"]),
                    peak_net_rs=float(pos.get("peak_net_rs") or 0.0),
                    stop_premium=spot_stop_to_option_premium(pos),
                )
            except Exception as exc_m:
                log.warning("Could not resize SL-L %s to %d after partial exit: %s", oid, rem_qty, exc_m)
        self._audit("LIVE_SCALP_PARTIAL_EXIT", {"order_id": ex_ord["order_id"], "sold_qty": conf["filled_qty"], "rem_qty": rem_qty})
        return {"ok": True, "avg_price": conf.get("avg_price"), "sold_qty": conf["filled_qty"], "rem_qty": rem_qty}

    def reconcile_on_startup(self, paper: Any, now: datetime | None = None, lot_size: int = 65) -> dict:
        """Point 22: Reconcile live NFO INTRADAY/MIS option positions and working SL-L orders from the broker
        before running any new entries. Never assumes 'no position' when the broker cannot answer."""
        from .governance import s1_write_open_pos

        now_dt = now or datetime.now(IST)
        if not hasattr(self.broker, "nfo_intraday_positions"):
            raise HoldingsUnavailable("Broker adapter does not expose nfo_intraday_positions()")
        open_positions = [p for p in self.broker.nfo_intraday_positions() if int(p.get("qty") or 0) > 0]
        sl_orders = self.broker.open_nfo_sl_orders() if hasattr(self.broker, "open_nfo_sl_orders") else []

        if not open_positions:
            if getattr(paper, "pos", None) is not None and (paper.pos.get("sl_order_id") or paper.pos.get("live_opened")):
                old_sym = str(paper.pos.get("sl_tradingsymbol") or paper.pos.get("live_tradingsymbol") or paper.pos.get("side") or "")
                paper.pos = None
                s1_write_open_pos(None, unrealised_rs=0.0)
                self._audit("LIVE_SCALP_RECONCILED_FLAT", {"closed_at_broker": old_sym, "ts": now_dt.isoformat()})
                return {"ok": True, "action": "cleared_closed_at_broker", "symbol": old_sym}
            self._audit("LIVE_SCALP_RECONCILED_OK", {"open": 0, "ts": now_dt.isoformat()})
            return {"ok": True, "action": "flat", "open": 0}

        bp = open_positions[0]
        tsym = str(bp["tradingsymbol"])
        tok = str(bp.get("token") or "")
        qty = int(bp["qty"])
        lots = max(1, qty // max(1, int(lot_size)))
        side = "PUT" if tsym.upper().endswith("PE") else "CALL"
        sg = 1 if side == "CALL" else -1
        avg_prem = float(bp.get("avg_price") or bp.get("ltp") or 100.0)

        if getattr(paper, "pos", None) is None or str(paper.pos.get("side")) != side:
            spot_est = 25000.0
            paper.pos = {
                "kind": "signal",
                "side": side,
                "sg": sg,
                "entry_time": now_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "entry_bar": now_dt.strftime("%H:%M"),
                "entry": spot_est,
                "target": round(spot_est + sg * 45.0, 2),
                "stop": round(spot_est - sg * 25.0, 2),
                "init_stop": round(spot_est - sg * 25.0, 2),
                "target_pts": 45.0,
                "stop_pts": 25.0,
                "atr_pts": 15.0,
                "tf_min": 5,
                "exit_by": now_dt.replace(hour=15, minute=20, second=0, microsecond=0).strftime("%Y-%m-%d %H:%M:%S"),
                "hard_exit_by": now_dt.replace(hour=15, minute=20, second=0, microsecond=0).strftime("%Y-%m-%d %H:%M:%S"),
                "cost": 2.0,
                "regime": "RECONCILED",
                "delta": 0.5,
                "ev": 0.0,
                "lots": lots,
                "lot_size": lot_size,
                "premium": round(avg_prem, 2),
                "used": round(avg_prem * qty, 0),
                "risk_rs": min(2000.0, round(avg_prem * qty, 0)),
                "valid": 1,
                "mfe_pts": 0.0,
                "mae_pts": 0.0,
                "peak_opt_pts": 0.0,
                "peak_net_rs": 0.0,
                "trailed": False,
                "rupee_trailed": False,
                "auto_partial_done": False,
                "reconciled_from_broker": True,
                "live_opened": True,
                "live_tradingsymbol": tsym,
                "live_token": tok,
                "live_qty": qty,
            }
        else:
            paper.pos["lots"] = lots
            paper.pos["live_opened"] = True
            paper.pos["live_tradingsymbol"] = tsym
            paper.pos["live_token"] = tok
            paper.pos["live_qty"] = qty

        matching_sl = [o for o in sl_orders if str(o.get("tradingsymbol")) == tsym]
        if matching_sl:
            sl0 = matching_sl[0]
            paper.pos["sl_unprotected"] = False
            paper.pos["sl_order_id"] = str(sl0["id"])
            paper.pos["sl_tradingsymbol"] = tsym
            paper.pos["sl_token"] = tok
            paper.pos["sl_qty"] = qty
            paper.pos["sl_trigger"] = float(sl0.get("trigger_price") or 0.0)
            paper.pos["sl_limit"] = float(sl0.get("limit_price") or 0.0)
            self.sync_live_protection(paper.pos)
            sl_action = "reattached_existing_sl"
        else:
            old_res = self.contract_resolver

            def _reconcile_contract(_p: dict) -> dict:
                return {"tradingsymbol": tsym, "token": tok, "lot_size": lot_size}

            self.contract_resolver = _reconcile_contract
            try:
                placed = self.on_open(paper.pos)
            finally:
                self.contract_resolver = old_res
            sl_action = "placed_missing_sl" if placed else "sl_placement_failed"

        s1_write_open_pos(dict(paper.pos), unrealised_rs=0.0)
        res_out = {
            "ok": sl_action != "sl_placement_failed",
            "action": sl_action,
            "tradingsymbol": tsym,
            "qty": qty,
            "lots": lots,
            "sl_order_id": paper.pos.get("sl_order_id"),
            "sl_trigger": paper.pos.get("sl_trigger"),
        }
        self._audit("LIVE_SCALP_STARTUP_RECONCILED", res_out)
        return res_out

    def on_close(self, pos: dict, reason: str = "exit") -> dict:
        """Point 6: Safe live option exit sequence:
        1) If broker SL-L already filled, NEVER send another SELL (prevents naked short options).
        2) Otherwise send MARKET SELL first and confirm the fill.
        3) Only AFTER confirming the SELL fill, cancel the resting SL-L (ignoring cancel errors if SL already closed,
           never sending a second SELL)."""
        if pos.get("sl_filled_at_broker") or pos.get("sl_skipped_market_filled"):
            return {
                "ok": True,
                "action": "already_closed_at_broker",
                "avg_price": pos.get("sl_fill_price"),
            }

        oid = pos.get("sl_order_id")
        tsym = str(pos.get("sl_tradingsymbol") or pos.get("live_tradingsymbol") or "")
        tok = str(pos.get("sl_token") or pos.get("live_token") or "")
        lot_sz = int(pos.get("lot_size") or 65)
        total_qty = int(pos.get("sl_qty") or pos.get("live_qty") or (int(pos.get("lots") or 1) * lot_sz))
        sl_partial_filled = 0

        if oid:
            sl_info = self._order_status(str(oid))
            if sl_info is not None:
                st_sl = str(sl_info.get("status") or "").lower()
                filled_sl = int(sl_info.get("filled_qty") or 0)
                if st_sl == "complete" or (total_qty > 0 and filled_sl >= total_qty):
                    avg_sl = float(sl_info.get("avg_price") or pos.get("sl_trigger") or 0.0)
                    pos["sl_filled_at_broker"] = True
                    pos["sl_fill_price"] = avg_sl
                    self._audit("LIVE_SCALP_EXIT_ALREADY_FILLED_BY_SL", {
                        "sl_order_id": str(oid), "avg_price": avg_sl, "qty": filled_sl or total_qty, "reason": reason,
                    })
                    return {"ok": True, "action": "already_filled_by_sl", "avg_price": avg_sl}
                sl_partial_filled = max(0, filled_sl)

        rem_qty = max(0, total_qty - sl_partial_filled)
        has_live_exit = hasattr(self.broker, "place_option_exit") or hasattr(self.broker, "flatten_nfo_intraday_position")
        exit_avg_price: float | None = None
        exit_order_id: str | None = None

        if rem_qty > 0 and tsym and has_live_exit:
            prod = self._product_type()
            try:
                if hasattr(self.broker, "place_option_exit"):
                    ex_res = self.broker.place_option_exit(
                        tradingsymbol=tsym, token=tok, qty=rem_qty, product=prod, tag="sc-exit"
                    )
                    exit_order_id = str(ex_res["order_id"])
                else:
                    exit_order_id = str(self.broker.flatten_nfo_intraday_position(tsym, tok, rem_qty, product=prod))
                conf = self._confirm_order_fill(exit_order_id, rem_qty, side="SELL")
            except Exception as exc_sell:
                # Did the resting SL-L fill at the exact instant our SELL was rejected?
                if oid:
                    sl_race = self._order_status(str(oid))
                    if sl_race and (
                        str(sl_race.get("status") or "").lower() == "complete"
                        or int(sl_race.get("filled_qty") or 0) >= total_qty
                    ):
                        avg_race = float(sl_race.get("avg_price") or pos.get("sl_trigger") or 0.0)
                        pos["sl_filled_at_broker"] = True
                        pos["sl_fill_price"] = avg_race
                        self._audit("LIVE_SCALP_EXIT_RACE_FILLED_BY_SL", {"sl_order_id": str(oid), "avg_price": avg_race})
                        return {"ok": True, "action": "already_filled_by_sl", "avg_price": avg_race}
                    err_low = str(exc_sell).lower()
                    if any(w in err_low for w in ("margin", "insufficient", "blocked", "open order")):
                        # Broker blocked closing SELL due to resting SL-L margin lock -> cancel SL, verify NOT filled, then SELL
                        try:
                            self.broker.cancel_option_sl_limit(str(oid))
                        except Exception:
                            pass
                        after_cancel = self._order_status(str(oid))
                        if after_cancel and (
                            str(after_cancel.get("status") or "").lower() == "complete"
                            or int(after_cancel.get("filled_qty") or 0) >= total_qty
                        ):
                            avg_ac = float(after_cancel.get("avg_price") or pos.get("sl_trigger") or 0.0)
                            pos["sl_filled_at_broker"] = True
                            pos["sl_fill_price"] = avg_ac
                            return {"ok": True, "action": "already_filled_by_sl", "avg_price": avg_ac}
                        rem_after = max(0, total_qty - int((after_cancel or {}).get("filled_qty") or 0))
                        oid = None
                        if rem_after > 0:
                            if hasattr(self.broker, "place_option_exit"):
                                ex_res2 = self.broker.place_option_exit(tradingsymbol=tsym, token=tok, qty=rem_after, product=prod, tag="sc-exit2")
                                exit_order_id = str(ex_res2["order_id"])
                            else:
                                exit_order_id = str(self.broker.flatten_nfo_intraday_position(tsym, tok, rem_after, product=prod))
                            conf = self._confirm_order_fill(exit_order_id, rem_after, side="SELL")
                        else:
                            conf = {"ok": True, "filled_qty": 0, "avg_price": 0.0}
                    else:
                        log.error("[LIVE] CRITICAL: NFO SELL exit failed for %s (%s) — keeping resting SL-L active!", tsym, exc_sell)
                        self._audit("LIVE_SCALP_EXIT_FAILED", {"tradingsymbol": tsym, "reason": reason, "error": str(exc_sell)[:160]})
                        return {"ok": False, "action": "sell_failed_sl_kept", "error": str(exc_sell)}
                else:
                    log.error("[LIVE] CRITICAL: NFO SELL exit failed for %s (%s)", tsym, exc_sell)
                    self._audit("LIVE_SCALP_EXIT_FAILED", {"tradingsymbol": tsym, "reason": reason, "error": str(exc_sell)[:160]})
                    return {"ok": False, "action": "sell_failed", "error": str(exc_sell)}

            if not conf.get("ok"):
                # Check if SL-L filled while our SELL was rejected/cancelled
                if oid:
                    sl_chk = self._order_status(str(oid))
                    if sl_chk and (
                        str(sl_chk.get("status") or "").lower() == "complete"
                        or int(sl_chk.get("filled_qty") or 0) >= total_qty
                    ):
                        avg_chk = float(sl_chk.get("avg_price") or pos.get("sl_trigger") or 0.0)
                        pos["sl_filled_at_broker"] = True
                        pos["sl_fill_price"] = avg_chk
                        return {"ok": True, "action": "already_filled_by_sl", "avg_price": avg_chk}
                log.error("[LIVE] CRITICAL: NFO SELL %s unconfirmed (%s) — keeping resting SL-L active!", exit_order_id, conf)
                self._audit("LIVE_SCALP_EXIT_UNCONFIRMED", {"tradingsymbol": tsym, **conf})
                return {"ok": False, "action": "sell_unconfirmed", "error": str(conf.get("error") or "unconfirmed")}

            if float(conf.get("avg_price") or 0.0) > 0:
                exit_avg_price = float(conf["avg_price"])
            self._audit("LIVE_SCALP_EXIT_CONFIRMED", {
                "order_id": exit_order_id, "tradingsymbol": tsym, "qty": conf.get("filled_qty", rem_qty),
                "avg_price": exit_avg_price, "reason": reason,
            })

        # Step 3: Cancel resting SL-L AFTER SELL fill is confirmed (never send another SELL if cancel fails!)
        if oid:
            try:
                if hasattr(self.broker, "cancel_option_sl_limit"):
                    self.broker.cancel_option_sl_limit(str(oid))
                elif hasattr(self.broker, "_cancel"):
                    self.broker._cancel(str(oid))
                self._audit("LIVE_SCALP_SL_CANCELLED", {"order_id": str(oid)})
            except Exception as exc:
                sl_post = self._order_status(str(oid))
                post_st = str((sl_post or {}).get("status") or "").lower()
                log.warning(
                    "Resting NFO SL-L %s cancel after confirmed exit returned (%s, sl_status=%s) — NOT selling again",
                    oid, exc, post_st or "unknown",
                )
                self._audit("LIVE_SCALP_SL_CANCEL_AFTER_EXIT_SKIPPED", {
                    "order_id": str(oid), "sl_status": post_st, "note": str(exc)[:140],
                })

        return {"ok": True, "action": "sold_and_cancelled_sl", "order_id": exit_order_id, "avg_price": exit_avg_price}


def entry_prem_fallback(pos: dict) -> float:
    return max(0.10, float(pos.get("premium") or 50.0))


def create_live_scalp_adapter(
    broker_name: str = "angel",
    broker: Any = None,
    pilot_max_lots: int = 1,
    auth_check_fn: Any = None,
    allow_raise: bool = False,
) -> LiveScalpProtectionAdapter:
    """Instantiate a live broker (`AngelOneBroker` or `ZerodhaBroker`) and wrap it in `LiveScalpProtectionAdapter`."""
    brk = broker
    if brk is None:
        brk = ZerodhaBroker() if str(broker_name).lower() == "zerodha" else AngelOneBroker(allow_raise=allow_raise)
    return LiveScalpProtectionAdapter(
        broker=brk,
        contract_resolver=resolve_nfo_option_contract,
        pilot_max_lots=pilot_max_lots,
        auth_check_fn=auth_check_fn,
    )
