"""Angel One SmartAPI apps & order placement helpers (split out of brokers.py).

* Several SmartAPI apps: `ANGEL_APPS="Name=API_KEY@ip1,ip2;Name2=API_KEY2@ip3"` in .env. Angel only accepts orders
  from the IPs registered on the app whose API key placed them, so the broker logs in with the app matching the
  current public IP, and switches app (re-sending once) when Angel refuses an order with "not a registered IP".
* `place_order_with_reason` keeps Angel's own rejection message (smartapi-python 1.4.0 hides it).
"""
from __future__ import annotations

import os
import sys
from typing import Any

from .logs import log


def parse_angel_apps(raw: str | None = None) -> list[dict]:
    """`ANGEL_APPS="NiftyScalpDesk=KEY1@136.226.251.15,136.226.251.5;NiftyScalpDesk2=KEY3@167.103.5.67,136.226.230.95"`
    -> [{"name", "api_key", "ips"}]. One entry per SmartAPI app; each app only accepts orders from its own IPs."""
    apps: list[dict] = []
    for chunk in str(raw if raw is not None else os.getenv("ANGEL_APPS") or "").split(";"):
        chunk = chunk.strip()
        if not chunk or "=" not in chunk or "@" not in chunk:
            continue
        name, rest = chunk.split("=", 1)
        key, ips = rest.split("@", 1)
        ip_list = [x.strip() for x in ips.split(",") if x.strip()]
        if name.strip() and key.strip() and ip_list:
            apps.append({"name": name.strip(), "api_key": key.strip(), "ips": ip_list})
    return apps


def angel_app_for_ip(ip: str, apps: list[dict] | None = None) -> dict | None:
    """The SmartAPI app whose registered Primary/Secondary IP is `ip` (None when no app has it)."""
    for app in (parse_angel_apps() if apps is None else apps):
        if ip in app["ips"]:
            return app
    return None


def current_public_ip(timeout: float = 10.0) -> str:
    import requests

    return requests.get("https://api.ipify.org", timeout=timeout).text.strip()


def select_app_for_ip(self: Any, env: dict, ip: str | None = None, fatal: bool = True) -> bool:
    """Pick the SmartAPI app (API key) whose registered IPs include our current public IP.
    Returns True when the API key changed. Fails closed when no app has this IP."""
    apps = parse_angel_apps()
    try:
        ip = ip or current_public_ip()
    except Exception as e:
        msg_ip = f"Could not verify your public IP ({e}) - not starting live trading (fail closed)."
        if fatal:
            self._fail(msg_ip, e)
        log.error("[LIVE] %s", msg_ip)
        return False
    app = angel_app_for_ip(ip, apps)
    if app is None:
        listing = "; ".join(f"{a['name']}: {', '.join(a['ips'])}" for a in apps)
        msg_no = (f"Public IP {ip} is not registered on any SmartAPI app ({listing}). "
                  "Add it to an app on smartapi.angelone.in - Angel One would reject every order.")
        if fatal:
            self._fail(msg_no)
        log.error("[LIVE] %s", msg_no)
        return False
    changed = env.get("ANGEL_API_KEY") != app["api_key"]
    env["ANGEL_API_KEY"] = app["api_key"]
    os.environ["ANGEL_API_KEY"] = app["api_key"]   # other Angel clients (history, checks) use the same app
    self.app_name, self.app_ip = app["name"], ip
    log.info("[LIVE] Using SmartAPI app %s for public IP %s", app["name"], ip)
    return changed


def place_order_with_reason(self: Any, params: dict, what: str) -> str:
    """placeOrder that keeps Angel's own rejection message. Older smartapi-python does
    `response['data']['orderid']` and, when Angel rejects (data == ""), fails with the useless
    'string indices must be integers'. Here the full response is read and the real reason raised.
    The local function is named `placeOrder`, so `_api` treats it as order-changing and never re-sends it."""
    api = self.api
    if not callable(getattr(api, "_postRequest", None)):
        oid = self._api(api.placeOrder, params)
        if not oid:
            raise RuntimeError(f"{what} rejected by Angel One")
        return str(oid)

    def placeOrder(p: dict):  # noqa: N802 - name must match MUTATING_CALLS
        return api._postRequest("api.order.place", {k: v for k, v in p.items() if v is not None})

    res = self._api(placeOrder, params)
    data = res.get("data") if isinstance(res, dict) else None
    oid = data.get("orderid") if isinstance(data, dict) else None
    msg0 = str((res.get("message") if isinstance(res, dict) else "") or "").lower()
    if not oid and "registered ip" in msg0 and parse_angel_apps() and not getattr(self, "_ip_retrying", False):
        # Angel refused BEFORE creating any order (IP check), so one re-send through the right app is safe.
        try:
            self._ip_retrying = True
            if select_app_for_ip(self, self.env, fatal=False):
                log.warning("[LIVE] Public IP changed - switched to SmartAPI app %s, re-sending %s once",
                            self.app_name, what)
                self.login()
                api = self.api
                res = self._api(placeOrder, params)
                data = res.get("data") if isinstance(res, dict) else None
                oid = data.get("orderid") if isinstance(data, dict) else None
        except Exception as exc_sw:
            log.error("[LIVE] Could not switch SmartAPI app after IP rejection: %s", exc_sw)
        finally:
            self._ip_retrying = False
    if not oid:
        msg = (res.get("message") if isinstance(res, dict) else None) or str(res)[:160]
        code = res.get("errorcode") if isinstance(res, dict) else ""
        log.error("[LIVE] Angel One rejected %s: %s [%s]", what, msg, code)
        raise RuntimeError(f"{what} rejected by Angel One: {msg}" + (f" [{code}]" if code else ""))
    return str(oid)


def check_static_ip(allow_raise: bool = False):
    """Since 1-Apr-2026 Angel One accepts API orders only from your registered static IP."""
    import requests
    want = os.getenv("ANGEL_STATIC_IP")
    allowed_ips = [x.strip() for x in (want or "").split(",") if x.strip()]
    for app in parse_angel_apps():                      # every SmartAPI app's registered IPs count too
        allowed_ips += [x for x in app["ips"] if x not in allowed_ips]
    want = ",".join(allowed_ips) if allowed_ips else want

    def _refuse(msg: str):
        if allow_raise:
            raise RuntimeError(msg)
        sys.exit(msg)

    if not allowed_ips:
        _refuse("ANGEL_STATIC_IP is not set. Set your SmartAPI static IP (or 'any' to skip local IP lock).")
    if any(x.lower() in ("any", "*", "0.0.0.0") for x in allowed_ips):
        log.info("[LIVE] Local static IP lock disabled (ANGEL_STATIC_IP=%s) — Angel One still checks app IP.", want)
        return
    try:
        ip = requests.get("https://api.ipify.org", timeout=10).text.strip()
    except Exception as e:
        _refuse(f"Could not verify your public IP ({e}) - not starting live trading (fail closed).")
        return
    if ip not in allowed_ips:
        msg = f"Public IP {ip} is not your registered static IP {want}. Angel One would reject orders - not starting."
        if allow_raise:
            raise RuntimeError(msg)
        sys.exit(msg)
    else:
        log.info("[LIVE] Static IP check passed (%s)", ip)


BOOK_MIN_INTERVAL_S = 1.1     # Angel allows ~1 order-book call per second ("exceeding access rate" above that)
BOOK_STALE_OK_S = 5.0         # on a rate-limit refusal, a book up to this old is reused instead of failing


def cached_order_book(self: Any, fresh: bool = False) -> list[dict]:
    """Order book shared by every status lookup within ~1 s, so fill/cancel polling never exceeds Angel's
    rate limit. A rate-limit refusal falls back to the last book if it is only a few seconds old.
    `fresh=True` (tag lookups that decide whether an order exists) never uses an old copy: it waits out the
    1 s spacing, reads the book, and raises if Angel cannot answer."""
    import time as _t

    now = _t.time()
    cache = getattr(self, "_book_cache", None)
    if cache is not None and now - cache[0] < BOOK_MIN_INTERVAL_S:
        if not fresh:
            return cache[1]
        _t.sleep(BOOK_MIN_INTERVAL_S - (now - cache[0]))
    try:
        r = self._api(self.api.orderBook)
    except Exception as exc:
        if (not fresh and "access rate" in str(exc).lower() and cache is not None
                and _t.time() - cache[0] < BOOK_STALE_OK_S):
            log.info("[LIVE] Order book rate-limited - reusing the %.1fs-old copy", _t.time() - cache[0])
            return cache[1]
        raise
    if not r or not r.get("status"):
        if fresh:
            raise RuntimeError(f"order book unavailable: {(r or {}).get('message')}")
        return []
    data = r.get("data") or []
    self._book_cache = (_t.time(), data)
    return data


def modify_option_entry_price(self: Any, order_id: str, tradingsymbol: str, token: str, qty: int,
                              limit_price: float, product: str = "INTRADAY") -> dict:
    """Raise the limit of a still-working NFO entry BUY (same order, so it can never become two BUYs)."""
    px = round(round(float(limit_price) / 0.05) * 0.05, 2)
    params = {
        "variety": "NORMAL", "orderid": str(order_id), "ordertype": "LIMIT", "producttype": product,
        "duration": "DAY", "price": f"{px:.2f}", "quantity": str(int(qty)), "tradingsymbol": tradingsymbol,
        "exchange": "NFO", "symboltoken": str(token),
    }
    self._throttle()
    out = self._api(self.api.modifyOrder, params)
    if not out or (isinstance(out, dict) and out.get("status") is False):
        msg = (out or {}).get("message") if isinstance(out, dict) else out
        raise RuntimeError(f"NFO BUY modify {order_id} for {tradingsymbol} refused by Angel One: {msg}")
    log.info("[LIVE] Re-priced NFO BUY %s for %s x%d to %.2f", order_id, tradingsymbol, int(qty), px)
    return {"order_id": str(order_id), "limit_price": px}


# Entry BUY limits: start from Angel's live option price (the paper premium can lag a few seconds) plus a small
# buffer; if still unfilled, the same order is raised once to the cap. Never more than the cap above paper.
ENTRY_BUF_PCT, ENTRY_BUF_MIN = 1.5, 2.5
ENTRY_CAP_PCT, ENTRY_CAP_MIN = 4.0, 6.0


def entry_limit_prices(paper_prem: float, ltp: float | None = None) -> tuple[float | None, float | None]:
    if not paper_prem or paper_prem <= 0:
        return None, None
    base = paper_prem
    if ltp and paper_prem * 0.85 <= ltp <= paper_prem * 1.15:      # ignore an obviously wrong quote
        base = max(paper_prem, ltp)
    cap = paper_prem + max(ENTRY_CAP_MIN, paper_prem * ENTRY_CAP_PCT / 100.0)
    first = min(base + max(ENTRY_BUF_MIN, base * ENTRY_BUF_PCT / 100.0), cap)

    def _tick(x: float) -> float:
        return round(round(x / 0.05) * 0.05, 2)

    return _tick(first), _tick(cap)


def latest_unused_sell_fill(broker: Any, tsym: str, used: set, entry_oid: str = "") -> float | None:
    """A position was found already flat at the broker (its stop filled while the order status could not be read):
    take the real exit price from today's order book - the latest completed SELL of this contract that no earlier
    trade has already claimed. Returns None when the book cannot be read or has no such order."""
    book_fn = getattr(broker, "_book", None)
    if not callable(book_fn):
        return None
    try:
        rows = list(book_fn() or [])
    except Exception as exc:
        log.warning("[LIVE] Order book unreadable for %s exit price: %s", tsym, exc)
        return None
    sells = [o for o in rows
             if str(o.get("tradingsymbol") or "") == tsym and str(o.get("transactiontype") or "").upper() == "SELL"
             and str(o.get("status") or "").lower() == "complete" and str(o.get("orderid") or "") not in used
             and str(o.get("orderid") or "") != entry_oid and float(o.get("averageprice") or 0) > 0]
    if not sells:
        return None
    o = sells[-1]
    used.add(str(o.get("orderid")))
    log.info("[LIVE] %s was already flat at Angel - exit fill %s @ %s (order %s)", tsym, o.get("filledshares"),
             o.get("averageprice"), o.get("orderid"))
    return float(o["averageprice"])
