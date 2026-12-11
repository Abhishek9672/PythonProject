"""Live NIFTY option-scalp order manager (Angel One / Zerodha NFO INTRADAY).

`LiveScalpProtectionAdapter` owns every real order for a scalp position: confirmed entry, exchange-resting
SL-L stop, stop ratchet, safe exits (cancel-stop-first, net-quantity cap, never re-sending a working SELL),
partial exits and startup reconciliation. Broker classes themselves live in `brokers.py`.
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from datetime import datetime
from typing import Any

from .angel_apps import entry_limit_prices, latest_unused_sell_fill
from .brokers import (
    LIVE_ENTRY_CUTOFF,
    LIVE_HARD_EXIT,
    AngelOneBroker,
    ZerodhaBroker,
    build_option_sl_limit_order,
    spot_stop_to_option_premium,
    spot_target_to_option_premium,
)
from .config import IST, trade_costs
from .execdb import ExecDB, HoldingsUnavailable
from .logs import log
from .sizing import load_instruments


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
    """Live NFO `INTRADAY`/`MIS` option scalp order manager.

    Safety rules this class enforces (each one fixes a real-money failure mode):
    1. One position, one writer: every broker action for a position runs under `self._lock`, so the tick thread
       and the scheduler thread can never both cancel the stop or both send a SELL.
    2. Exits cancel the resting SL-L FIRST and confirm the cancel, then SELL. A SELL is never sent while a stop
       for the same quantity is still working (that is how a long option turns into a naked short).
    3. Every SELL is capped at the broker's live net quantity for that contract (`_safe_sell_qty`).
    4. A SELL that is still working is remembered (`exit_pending_order_id`) and polled; it is never re-sent.
    5. Entries carry a unique order tag. If the placement call errors, the order book is searched for the tag
       before deciding the order did not reach the exchange; an unknown outcome keeps the position on watch.
    6. The practice (8-playbook) stream is mirrored to real orders only when `mirror_practice` is on; mirrored
       entries must still pass the live safety gates and the day profit lock in `ScalpEngine`.
    """

    TERMINAL = ("complete", "rejected", "cancelled")

    def __init__(
        self,
        broker: Any,
        contract_resolver: Any = None,
        pilot_max_lots: int = 1,
        auth_check_fn: Any = None,
        db_factory: Any = None,
        retry_cooldown_s: float = 5.0,
        min_ratchet_pts: float = 1.50,
        sl_breach_grace_s: float = 3.0,
        confirm_attempts: int = 12,
        confirm_poll_s: float = 0.5,
        clock_fn: Any = None,
        sleep_fn: Any = None,
        max_exit_failures: int = 3,
        quote_poll_s: float = 2.0,
        mirror_practice: bool = False,
        broker_target_orders: bool = False,
    ) -> None:
        if not getattr(broker, "live", False):
            raise PermissionError("LiveScalpProtectionAdapter requires a live broker instance")
        if auth_check_fn is not None:
            import inspect as _insp_a

            if len(_insp_a.signature(auth_check_fn).parameters) >= 1:
                auth_check_fn(broker)
            else:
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
        self.max_exit_failures = max(1, int(max_exit_failures))
        self.quote_poll_s = max(0.2, float(quote_poll_s))
        self._clock = clock_fn or time.monotonic
        self._sleep = sleep_fn or time.sleep
        self._lock = threading.RLock()
        self._cash_cache: tuple[float, float | None] = (-1e9, None)
        self._mirror_practice = bool(mirror_practice)
        # Off by default (10-Dec): Angel has no OCO for two plain SELLs - the target SELL on top of the SL-L SELL
        # is rejected (sell qty > holding) and, if margin ever allowed it, both could fill (short). The bot exits
        # at target itself; only the SL-L rests at the exchange.
        self.broker_target_orders = bool(broker_target_orders)
        self._active_live_pos: dict[str, Any] | None = None

    # ---- configuration --------------------------------------------------------------------------
    @property
    def mirror_practice(self) -> bool:
        """Whether 8-playbook auto-trades (`practice` stream) also route 1-lot NFO INTRADAY orders to Angel One."""
        return bool(self._mirror_practice)

    @mirror_practice.setter
    def mirror_practice(self, value: Any) -> None:
        self._mirror_practice = bool(value)

    def has_active_live_position(self, exclude_pos: dict[str, Any] | None = None) -> bool:
        """Cross-book 1-position mutex: True when another live NFO position is already open or resolving."""
        with self._lock:
            cur = self._active_live_pos
            if cur is None or cur is exclude_pos:
                return False
            if cur.get("live_closed"):
                self._active_live_pos = None
                return False
            if cur.get("live_opened") or cur.get("live_entry_unknown") or cur.get("sl_order_id"):
                return True
            self._active_live_pos = None
            return False

    def _product_type(self) -> str:
        return "MIS" if type(self.broker).__name__ == "ZerodhaBroker" else "INTRADAY"

    def cap_lots(self, requested_lots: int) -> int:
        return max(0, min(int(requested_lots), self.pilot_max_lots))

    def live_capital(self) -> float | None:
        """Real capital for live sizing = broker's available cash (cached 60 s).
        Keeps the last known good cash up to 5 min on transient rate-limit/network errors;
        returns 0.0 when no recent good funds reading exists (fail closed)."""
        if not hasattr(self.broker, "available_funds"):
            return None
        now_m = self._clock()
        prev_t, prev_cash = self._cash_cache
        if now_m - prev_t < 60.0 and prev_cash is not None:
            return prev_cash
        try:
            cash = max(0.0, float(self.broker.available_funds()))
            self._cash_cache = (now_m, cash)
            return cash
        except Exception as exc:
            if prev_cash is not None and prev_cash > 0.0 and (now_m - prev_t) < 300.0:
                log.warning("[LIVE] Broker funds transient error (%s) - reusing cached Rs %.0f", exc, prev_cash)
                return prev_cash
            log.warning("[LIVE] Broker funds unavailable (%s) - new live entries blocked", exc)
            self._cash_cache = (now_m, 0.0)
            return 0.0

    def day_pnl(self, settings: dict, max_age_s: float = 3.0) -> dict:
        """Account-wide real net P&L for today (broker position book, minus estimated charges), cached briefly.
        On a broker error the last good reading is returned with its age, so callers can fail closed."""
        from .day_lock import estimate_charges

        now_m = time.monotonic()
        cache = getattr(self, "_pnl_cache", None)
        if cache is not None and now_m - cache["_t"] < max_age_s:
            return {**cache, "age_s": round(now_m - cache["_t"], 1)}
        if not hasattr(self.broker, "nfo_day_pnl"):
            return {"ok": False, "error": "broker cannot report day P&L"}
        try:
            raw = self.broker.nfo_day_pnl()
        except Exception as exc:
            log.warning("[LIVE] Day P&L unavailable: %s", exc)
            if cache is not None:
                return {**cache, "ok": False, "error": str(exc)[:120], "age_s": round(now_m - cache["_t"], 1)}
            return {"ok": False, "error": str(exc)[:120]}
        charges = estimate_charges(int(raw.get("orders") or 0), float(raw.get("turnover_rs") or 0.0), settings)
        out = {**raw, "ok": True, "charges_rs": charges, "net_rs": round(float(raw["gross_rs"]) - charges, 2),
               "source": "broker", "_t": now_m}
        self._pnl_cache = out
        return {**out, "age_s": 0.0}

    @staticmethod
    def entry_block_reason(now: datetime) -> str | None:
        """Live entries stop at 15:00 IST so every live trade can be flat by the 15:10 live hard exit,
        well before the broker's own intraday auto square-off."""
        if now.time() >= LIVE_ENTRY_CUTOFF:
            return f"live entries closed after {LIVE_ENTRY_CUTOFF.strftime('%H:%M')} IST (live hard exit {LIVE_HARD_EXIT.strftime('%H:%M')})"
        return None

    @staticmethod
    def _lot(pos: dict) -> int:
        lot = int(pos.get("lot_size") or 0)
        if lot > 0:
            return lot
        from .sizing import nifty_lot_size

        return int(nifty_lot_size())

    def _live_qty(self, pos: dict) -> int:
        q = int(pos.get("live_qty") or pos.get("sl_qty") or 0)
        return q if q > 0 else self._live_lots(pos) * self._lot(pos)

    @staticmethod
    def _live_lots(pos: dict) -> int:
        """Angel lots: `live_lots` (UI-selected, mirrored practice) when set, else the position's own lots."""
        return max(1, int(pos.get("live_lots") or pos.get("lots") or 1))

    @staticmethod
    def _max_loss_rs(pos: dict) -> float:
        """Broker-stop rupee budget, taken from the same config caps that size the position."""
        from .governance import PROD_SCALP_CONFIG

        key = "tf5m_max_position_loss_rs" if int(pos.get("tf_min") or 1) >= 5 else "max_position_loss_rs"
        cap = float(PROD_SCALP_CONFIG[key])
        if str(pos.get("regime") or "").upper() == "VOLATILE":
            cap = max(1000.0, round(cap * 0.60, 2))
        if pos.get("live_lots"):
            # Mirrored practice: Angel lots differ from paper lots. Budget per lot, never tighter than the paper
            # stop's planned per-lot risk (+15%), so the exchange stop sits at the same spot level as the paper stop.
            n_live = max(1, int(pos.get("live_lots") or 1))
            per_lot_plan = float(pos.get("risk_rs") or 0.0) / max(1, int(pos.get("lots") or 1))
            return round(max(cap, per_lot_plan * 1.15) * n_live, 2)
        return cap

    @staticmethod
    def _new_tag() -> str:
        # 8 lowercase hex chars: unique, alphanumeric, fits Kite (8) and Angel (<= 12) tag limits.
        return uuid.uuid4().hex[:8]

    def _audit(self, event_name: str, detail: dict) -> None:
        import json as _json

        try:
            with self.db_factory() as db:
                db.event("-", event_name, _json.dumps(detail, default=str))
        except Exception as exc:  # the audit trail must never break order handling
            log.error("[LIVE] Could not write audit event %s: %s (%s)", event_name, exc, detail)

    # ---- broker reads ------------------------------------------------------------------------------
    def _order_status(self, order_id: str) -> dict | None:
        if not order_id or not hasattr(self.broker, "nfo_order_status"):
            return None
        try:
            st = self.broker.nfo_order_status(str(order_id))
            return st if isinstance(st, dict) else None
        except Exception as exc:
            log.warning("Could not read NFO order status for %s: %s", order_id, exc)
            return None

    def _find_by_tag(self, tag: str, tries: int = 3) -> tuple[bool, str | None]:
        """Return (lookup_ok, order_id). lookup_ok=False means the order book could not be read."""
        if not tag or not hasattr(self.broker, "find_order_by_tag"):
            return False, None
        for i in range(max(1, tries)):
            try:
                return True, self.broker.find_order_by_tag(tag)
            except Exception as exc:
                log.warning("[LIVE] Order book lookup for tag %s failed (%s)", tag, exc)
                if i + 1 < tries:
                    self._sleep(1.0)
        return False, None

    def _broker_net_qty(self, tsym: str) -> int | None:
        """Broker net quantity for one contract (None only for test doubles without a positions call).
        Raises `HoldingsUnavailable` when a real broker cannot answer."""
        if not hasattr(self.broker, "nfo_intraday_positions"):
            return None
        rows = self.broker.nfo_intraday_positions()
        return sum(int(r.get("qty") or 0) for r in rows if str(r.get("tradingsymbol") or "") == tsym)

    def _refresh_quote(self, pos: dict) -> None:
        """Poll the broker's LTP for the held contract (throttled) so stop logic uses a real option price,
        not only the modelled premium or a 60-90 s old NSE chain snapshot."""
        tsym = str(pos.get("live_tradingsymbol") or pos.get("sl_tradingsymbol") or "")
        if not tsym or not hasattr(self.broker, "option_ltp"):
            return
        now_m = self._clock()
        if now_m - float(pos.get("_quote_t") or -1e9) < self.quote_poll_s:
            return
        pos["_quote_t"] = now_m
        try:
            ltp = float(self.broker.option_ltp(tsym, str(pos.get("live_token") or pos.get("sl_token") or "")))
        except Exception as exc:
            log.debug("Option LTP for %s unavailable: %s", tsym, exc)
            return
        if ltp > 0:
            pos["live_opt_ltp"] = round(ltp, 2)
            pos["live_opt_ltp_wall"] = time.time()   # wall-clock stamp: P&L uses it only while fresh
            pos["live_opt_bid"] = round(ltp, 2)
            qty = self._live_qty(pos)
            entry = float(pos.get("premium") or 0.0)
            if entry > 0:
                cost = trade_costs("option", entry * qty, ltp * qty)
                pos["live_real_rs"] = round((ltp - entry) * qty - cost, 0)

    def _wait_for(self, order_id: str) -> None:
        """Pause between status checks; wakes early on a streamed order update when the broker offers one."""
        if self.confirm_poll_s <= 0:
            return
        waiter = getattr(self.broker, "wait_for_order_update", None)
        if callable(waiter):
            waiter(str(order_id), self.confirm_poll_s)
        else:
            self._sleep(self.confirm_poll_s)

    def close(self) -> None:
        """Release broker resources (order-update stream) when this adapter is detached."""
        stopper = getattr(self.broker, "stop_order_stream", None)
        if callable(stopper):
            try:
                stopper()
            except Exception as exc:
                log.warning("[LIVE] Could not stop order-update stream: %s", exc)

    def _confirm_order_fill(
        self,
        order_id: str,
        expected_qty: int,
        side: str = "SELL",
        cancel_on_timeout: bool = False,
        attempts: int | None = None,
    ) -> dict:
        """Poll the order until complete / rejected / cancelled. On timeout optionally cancel and re-read.
        `status` in the result is the broker's last known status; callers must treat any status outside
        TERMINAL as 'still working'. Test doubles without `nfo_order_status` are treated as filled."""
        if not hasattr(self.broker, "nfo_order_status"):
            return {"ok": True, "order_id": str(order_id), "status": "complete", "filled_qty": int(expected_qty), "avg_price": 0.0}
        last_st: dict = {"order_id": str(order_id), "status": "unknown", "filled_qty": 0, "avg_price": 0.0, "text": ""}

        def _verdict(info: dict) -> dict | None:
            st = str(info.get("status") or "").lower()
            filled = int(info.get("filled_qty") or 0)
            avg_px = float(info.get("avg_price") or 0.0)
            if st == "complete" or (expected_qty > 0 and filled >= expected_qty):
                return {"ok": True, "order_id": str(order_id), "status": "complete",
                        "filled_qty": filled or int(expected_qty), "avg_price": avg_px}
            if st in ("rejected", "cancelled"):
                return {"ok": filled > 0, "order_id": str(order_id), "status": st, "filled_qty": filled,
                        "avg_price": avg_px, "error": str(info.get("text") or st)}
            return None

        n_att = max(1, int(attempts or self.confirm_attempts))
        for idx_p in range(n_att):
            info = self._order_status(str(order_id))
            if info is not None:
                last_st = info
                v = _verdict(info)
                if v is not None:
                    return v
            if idx_p + 1 < n_att:
                self._wait_for(str(order_id))

        if cancel_on_timeout:
            try:
                if hasattr(self.broker, "_cancel"):
                    self.broker._cancel(str(order_id))
            except Exception as exc_c:
                log.warning("Could not cancel timed-out NFO %s %s: %s", side, order_id, exc_c)
            for _ in range(max(3, self.confirm_attempts // 2)):
                info = self._order_status(str(order_id))
                if info is not None:
                    last_st = info
                    v = _verdict(info)
                    if v is not None:
                        v.setdefault("error", f"NFO {side} timed out and was cancelled")
                        return v
                self._wait_for(str(order_id))
        return {
            "ok": False,
            "order_id": str(order_id),
            "status": str(last_st.get("status") or "unknown").lower(),
            "filled_qty": int(last_st.get("filled_qty") or 0),
            "avg_price": float(last_st.get("avg_price") or 0.0),
            "error": f"NFO {side} {order_id} not confirmed within {self.confirm_attempts} checks",
        }

    # ---- stop-loss placement ---------------------------------------------------------------------------------
    def _place_sl(self, pos: dict, tsym: str, tok: str, qty: int, entry_prem: float) -> dict | None:
        """Place the exchange-resting SL-L for `qty`. On failure, flag the position unprotected and schedule a retry;
        after two failures `sl_emergency_exit_required` asks the engine to flatten."""
        import inspect as _insp

        sl_kwargs: dict[str, Any] = {
            "tradingsymbol": tsym,
            "token": tok,
            "qty": int(qty),
            "entry_premium": float(entry_prem),
            "max_loss_rs": self._max_loss_rs(pos),
            "peak_net_rs": float(pos.get("peak_net_rs") or 0.0),
        }
        try:
            stop_prem = spot_stop_to_option_premium(pos)
        except ValueError:
            stop_prem = None
        sig_params = _insp.signature(self.broker.place_option_sl_limit).parameters
        has_var_kw = any(p.kind == _insp.Parameter.VAR_KEYWORD for p in sig_params.values())
        if stop_prem is not None and (has_var_kw or "stop_premium" in sig_params):
            sl_kwargs["stop_premium"] = stop_prem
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
            pos["sl_qty"] = int(qty)
            pos["sl_trigger"] = res["trigger_price"]
            pos["sl_limit"] = res.get("limit_price")
            pos.pop("sl_triggered_at", None)
            self._audit("LIVE_SCALP_SL_PLACED", res)
        return res

    def _rearm_sl(self, pos: dict, qty: int | None = None) -> dict | None:
        tsym = str(pos.get("live_tradingsymbol") or pos.get("sl_tradingsymbol") or "")
        tok = str(pos.get("live_token") or pos.get("sl_token") or "")
        q = int(qty if qty is not None else self._live_qty(pos))
        if not tsym or q <= 0 or pos.get("sl_order_id"):
            return None
        log.warning("[LIVE] Re-arming broker SL-L for %s x%d after an exit did not complete", tsym, q)
        return self._place_sl(pos, tsym, tok, q, float(pos.get("premium") or 0.0))

    def _place_target(self, pos: dict, tsym: str, tok: str, qty: int) -> dict | None:
        """Optionally place a resting LIMIT SELL target order at the broker (never fails entry if margin-blocked)."""
        if not self.broker_target_orders or pos.get("target_order_id") or not hasattr(self.broker, "place_option_target"):
            return None
        try:
            tgt_prem = spot_target_to_option_premium(pos)
        except ValueError:
            return None
        try:
            res = self.broker.place_option_target(
                tradingsymbol=tsym, token=tok, qty=int(qty), limit_price=tgt_prem,
                product=self._product_type(), tag=self._new_tag(),
            )
            oid = str((res or {}).get("order_id") or "")
            if oid:
                pos["target_order_id"] = oid
                pos["target_limit"] = tgt_prem
                self._audit("LIVE_SCALP_TARGET_PLACED", {"order_id": oid, "tradingsymbol": tsym, "qty": qty, "limit_price": tgt_prem})
            return res
        except Exception as exc:
            log.warning("[LIVE] Broker target LIMIT order not placed for %s (using bot tick target): %s", tsym, exc)
            self._audit("LIVE_SCALP_TARGET_SKIPPED", {"tradingsymbol": tsym, "limit_price": tgt_prem, "error": str(exc)[:160]})
            return None

    # ---- entry ----------------------------------------------------------------------------------------------
    def on_open(self, pos: dict) -> dict | None:
        with self._lock:
            return self._on_open_locked(pos)

    def _mark_entry_unknown(self, pos: dict, why: str) -> None:
        pos["live_entry_unknown"] = True
        pos["sl_unprotected"] = True
        pos["live_entry_error"] = why
        pos["_entry_check_t"] = self._clock()
        self._active_live_pos = pos
        log.error("[LIVE] CRITICAL: live entry outcome unknown (%s) - watching broker for the fill", why)
        self._audit("LIVE_SCALP_ENTRY_UNKNOWN", {
            "tradingsymbol": pos.get("live_tradingsymbol"), "tag": pos.get("live_entry_tag"),
            "order_id": pos.get("entry_order_id"), "why": why[:160],
        })

    def _adopt_fill(self, pos: dict, qty: int, avg: float, order_id: str) -> None:
        lot_sz = self._lot(pos)
        if pos.get("live_lots"):
            pos["live_lots"] = max(1, qty // max(1, lot_sz))   # paper keeps its own lots
        else:
            pos["lots"] = max(1, qty // max(1, lot_sz))
        if avg > 0:
            pos["premium"] = round(avg, 2)
            pos["used"] = round(avg * qty, 0)
        pos["live_opened"] = True
        pos["live_qty"] = int(qty)
        pos["entry_order_id"] = str(order_id or pos.get("entry_order_id") or "")
        pos.pop("live_entry_unknown", None)
        self._active_live_pos = pos
        self._audit("LIVE_SCALP_ENTRY_CONFIRMED", {
            "order_id": pos["entry_order_id"], "tradingsymbol": pos.get("live_tradingsymbol"), "qty": qty,
            "avg_price": pos.get("premium"), "product": self._product_type(),
        })

    def _on_open_locked(self, pos: dict) -> dict | None:
        if pos.get("live_closed"):
            return None
        if not (pos.get("live_opened") or pos.get("reconciled_from_broker")) and self.has_active_live_position(exclude_pos=pos):
            pos["live_entry_rejected"] = True
            pos["live_entry_error"] = "another live NFO position is already open (1-position mutex)"
            self._audit("LIVE_SCALP_ENTRY_MUTEX_SKIP", {"kind": pos.get("kind"), "side": pos.get("side")})
            return None
        held = str(pos.get("live_tradingsymbol") or "")
        contract: dict[str, Any] | None
        if held and (pos.get("live_opened") or pos.get("reconciled_from_broker")):
            contract = {"tradingsymbol": held, "token": pos.get("live_token") or "", "lot_size": pos.get("lot_size") or 0}
        else:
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
        if int(contract.get("lot_size") or 0) > 0:
            pos["lot_size"] = int(contract["lot_size"])
        lot_sz = self._lot(pos)
        already_open = bool(pos.get("live_opened") or pos.get("reconciled_from_broker"))
        if (not already_open and not pos.get("live_lots") and str(pos.get("regime") or "").upper() == "VOLATILE"
                and int(pos.get("lots") or 1) > 1):
            pos["lots"] = max(1, int(pos["lots"]) // 2)
        qty = self._live_qty(pos) if already_open else self._live_lots(pos) * lot_sz
        entry_prem = float(pos["premium"])
        prod = self._product_type()
        pos["live_tradingsymbol"] = tsym
        pos["live_token"] = tok

        if not pos.get("reconciled_from_broker") and not pos.get("live_opened") and hasattr(self.broker, "place_option_entry"):
            lim_buy, lim_max = self._entry_limits(tsym, tok, entry_prem)
            tag = self._new_tag()
            pos["live_entry_tag"] = tag
            ent_oid: str | None = None
            try:
                ent = self.broker.place_option_entry(
                    tradingsymbol=tsym, token=tok, qty=qty, limit_price=lim_buy, product=prod, tag=tag,
                )
                ent_oid = str((ent or {}).get("order_id") or "") or None
            except Exception as exc_ent:
                # The call failed - but did the order reach the exchange? Look for our tag before deciding.
                lookup_ok, found = self._find_by_tag(tag)
                if found:
                    ent_oid = found
                    self._audit("LIVE_SCALP_ENTRY_ADOPTED_AFTER_ERROR", {"tag": tag, "order_id": found, "error": str(exc_ent)[:160]})
                elif lookup_ok or not hasattr(self.broker, "find_order_by_tag"):
                    pos["live_entry_rejected"] = True
                    pos["live_entry_error"] = f"NFO BUY failed: {exc_ent}"
                    self._audit("LIVE_SCALP_ENTRY_REJECTED", {"tradingsymbol": tsym, "qty": qty, "error": str(exc_ent)[:160]})
                    return None
                else:
                    self._mark_entry_unknown(pos, f"BUY call failed and order book unreadable: {exc_ent}")
                    return None
            if not ent_oid:
                pos["live_entry_rejected"] = True
                pos["live_entry_error"] = "broker returned no entry order_id"
                return None
            pos["entry_order_id"] = ent_oid
            can_reprice = bool(lim_buy and lim_max and lim_max > lim_buy and hasattr(self.broker, "modify_option_entry"))
            conf_buy = self._confirm_order_fill(ent_oid, qty, side="BUY", cancel_on_timeout=not can_reprice,
                                                attempts=max(4, self.confirm_attempts // 2) if can_reprice else None)
            if can_reprice and int(conf_buy.get("filled_qty") or 0) < qty and conf_buy.get("status") not in ("rejected", "cancelled"):
                # Not filled yet: raise the SAME order's limit once (capped near the paper price), then cancel if still open
                try:
                    self.broker.modify_option_entry(order_id=ent_oid, tradingsymbol=tsym, token=tok, qty=qty,
                                                    limit_price=lim_max, product=prod)
                    self._audit("LIVE_SCALP_ENTRY_REPRICED", {"order_id": ent_oid, "from": lim_buy, "to": lim_max})
                except Exception as exc_mod:
                    log.warning("[LIVE] Could not re-price entry BUY %s (%s) - waiting at %.2f", ent_oid, exc_mod, lim_buy)
                conf_buy = self._confirm_order_fill(ent_oid, qty, side="BUY", cancel_on_timeout=True)
            filled_q = int(conf_buy.get("filled_qty") or 0)
            if filled_q <= 0 or not conf_buy.get("ok"):
                if str(conf_buy.get("status")) in ("rejected", "cancelled") and filled_q <= 0:
                    pos["live_entry_rejected"] = True
                    pos["live_entry_error"] = str(conf_buy.get("error") or "NFO BUY did not fill")
                    self._audit("LIVE_SCALP_ENTRY_UNFILLED", {"tradingsymbol": tsym, **conf_buy})
                    return None
                if filled_q <= 0:
                    # cancel not confirmed: the BUY may still fill later - never drop it silently
                    self._mark_entry_unknown(pos, str(conf_buy.get("error") or "BUY cancel not confirmed"))
                    return None
            self._adopt_fill(pos, filled_q, float(conf_buy.get("avg_price") or 0.0), ent_oid)
            qty = filled_q
            entry_prem = float(pos["premium"])

        sl_res = self._place_sl(pos, tsym, tok, qty, entry_prem)
        if sl_res is not None:
            self._place_target(pos, tsym, tok, qty)
        return sl_res

    def _entry_limits(self, tsym: str, tok: str, paper_prem: float) -> tuple[float | None, float | None]:
        """(first limit, max limit) for an entry BUY - see `entry_limit_prices`."""
        ltp = None
        if paper_prem > 0 and hasattr(self.broker, "option_ltp"):
            try:
                ltp = float(self.broker.option_ltp(tsym, tok))
            except Exception as exc_q:
                log.info("[LIVE] Option LTP for entry limit unavailable (%s) - using paper premium", exc_q)
        return entry_limit_prices(paper_prem, ltp)

    def _resolve_unknown_entry(self, pos: dict) -> dict | None:
        """Settle an entry whose outcome was unknown: adopt it if the broker shows the fill, drop it if not."""
        now_m = self._clock()
        if now_m - float(pos.get("_entry_check_t") or -1e9) < 2.0:
            return None
        pos["_entry_check_t"] = now_m
        tsym = str(pos.get("live_tradingsymbol") or "")
        oid = str(pos.get("entry_order_id") or "")
        if not oid and pos.get("live_entry_tag"):
            ok_lookup, found = self._find_by_tag(str(pos["live_entry_tag"]), tries=1)
            if not ok_lookup:
                return None
            if found:
                oid = pos["entry_order_id"] = found
        if oid:
            info = self._order_status(oid)
            if info is None:
                return None
            st = str(info.get("status") or "").lower()
            filled = int(info.get("filled_qty") or 0)
            if st not in self.TERMINAL:
                try:
                    if hasattr(self.broker, "_cancel"):
                        self.broker._cancel(oid)
                except Exception as exc:
                    log.warning("[LIVE] Cancel of unknown-state BUY %s failed: %s", oid, exc)
                return None
            if filled > 0:
                self._adopt_fill(pos, filled, float(info.get("avg_price") or 0.0), oid)
                return self._place_sl(pos, tsym, str(pos.get("live_token") or ""), filled, float(pos["premium"]))
        else:
            try:
                net = self._broker_net_qty(tsym)
            except Exception as exc:
                log.warning("[LIVE] Unknown entry %s: broker positions unreadable (%s) - will retry", tsym, exc)
                return None
            if net and net > 0:
                self._adopt_fill(pos, int(net), 0.0, "")
                return self._place_sl(pos, tsym, str(pos.get("live_token") or ""), int(net), float(pos["premium"]))
        pos.pop("live_entry_unknown", None)
        pos["live_entry_rejected"] = True
        pos["live_closed"] = True
        pos["sl_unprotected"] = False
        if self._active_live_pos is pos:
            self._active_live_pos = None
        self._audit("LIVE_SCALP_ENTRY_RESOLVED_ABSENT", {"tradingsymbol": tsym, "order_id": oid, "tag": pos.get("live_entry_tag")})
        return {"action": "entry_absent"}

    # ---- protection while open -------------------------------------------------------------------------------
    def on_tick_ratchet(self, pos: dict) -> dict | None:
        """Ratchet the broker SL-L to the bot's current `pos['stop']` converted to an option premium (only upward)."""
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
        qty = self._live_qty(pos)
        entry_prem = float(pos["premium"])
        stop_prem = spot_stop_to_option_premium(pos)
        live_ltp = float(pos["live_opt_bid"]) if pos.get("live_opt_bid") is not None else None
        cur_trig = pos.get("sl_trigger")
        last_req = float(pos.get("sl_last_requested_trigger") or cur_trig or 0.0)
        max_loss = self._max_loss_rs(pos)
        preview = build_option_sl_limit_order(
            entry_premium=entry_prem, qty=qty, max_loss_rs=max_loss, peak_net_rs=peak_rs,
            stop_premium=stop_prem, current_option_ltp=live_ltp,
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
        if mod_var_kw or "max_loss_rs" in mod_params:
            mod_kw["max_loss_rs"] = max_loss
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
        """Detect a broker SL-L fill, or a stop whose trigger hit but whose limit was skipped by a fast gap.
        A skipped stop is exited through the same safe path as any exit: cancel + confirm, net-qty cap, SELL."""
        with self._lock:
            oid = pos.get("sl_order_id")
            if not oid or not hasattr(self.broker, "nfo_order_status") or pos.get("live_closed"):
                return None
            now_m = self._clock()
            live_bid = float(pos["live_opt_bid"]) if pos.get("live_opt_bid") is not None else None
            sl_trig = float(pos.get("sl_trigger") or 0.0)
            sl_lim = float(pos.get("sl_limit") or (sl_trig * 0.97 if sl_trig > 0 else 0.0))
            near_trig = live_bid is not None and sl_trig > 0 and live_bid <= sl_trig
            last_poll = float(pos.get("_sl_last_poll_t") or 0.0)
            if not near_trig and not pos.get("sl_triggered_at") and (now_m - last_poll) < 3.0:
                return None
            pos["_sl_last_poll_t"] = now_m
            total_q = self._live_qty(pos)
            tgt_oid = pos.get("target_order_id")
            if tgt_oid:
                t_info = self._order_status(str(tgt_oid))
                if t_info is not None:
                    t_st = str(t_info.get("status") or "").lower()
                    t_fill = int(t_info.get("filled_qty") or 0)
                    if t_st == "complete" or (total_q > 0 and t_fill >= total_q):
                        avg_t = float(t_info.get("avg_price") or pos.get("target_limit") or 0.0)
                        self._cancel_sl_confirmed(pos, total_q)
                        self._mark_closed(pos, "target_filled_at_broker", avg_t)
                        self._audit("LIVE_SCALP_TARGET_FILLED_AT_BROKER", {"order_id": str(tgt_oid), "avg_price": avg_t, "qty": total_q})
                        return {"action": "target_filled", "avg_price": avg_t, "qty": total_q}
                    if t_st in ("cancelled", "rejected"):
                        pos.pop("target_order_id", None)
            info = self._order_status(str(oid))
            if info is None:
                return None
            st = str(info.get("status") or "").lower()
            filled_q = int(info.get("filled_qty") or 0)
            if st == "complete" or (total_q > 0 and filled_q >= total_q):
                avg = float(info.get("avg_price") or 0.0) or sl_trig
                if pos.get("target_order_id"):
                    self._cancel_order_confirmed(pos, "target_order_id", total_q, variety_sl=False)
                self._mark_closed(pos, "sl_filled_at_broker", avg)
                self._audit("LIVE_SCALP_SL_FILLED_AT_BROKER", {"order_id": str(oid), "avg_price": avg, "qty": total_q})
                return {"action": "sl_filled", "avg_price": avg, "qty": total_q}
            # SL-L sits in 'trigger pending' until the trigger hits, then becomes 'open'
            triggered = (st == "open") or (near_trig and st in ("open", "trigger pending"))
            if not triggered:
                pos.pop("sl_triggered_at", None)
                return None
            trig_t = float(pos.setdefault("sl_triggered_at", now_m))
            gapped_below_limit = live_bid is not None and sl_lim > 0 and live_bid < sl_lim
            elapsed = now_m - trig_t
            if not gapped_below_limit and elapsed < self.sl_breach_grace_s:
                return None
            res = self._exit_locked(pos, "sl_gap_sweep")
            if not res.get("ok"):
                return None
            if res.get("action") == "already_filled_by_sl":
                return {"action": "sl_filled_on_cancel_race", "avg_price": res.get("avg_price"), "qty": total_q}
            self._audit("LIVE_SCALP_SL_SKIPPED_MARKET_EXIT", {
                "sl_order_id": str(oid), "market_order_id": res.get("order_id"), "avg_price": res.get("avg_price"),
                "gapped_below_limit": gapped_below_limit, "elapsed_s": round(elapsed, 2),
            })
            return {"action": "sl_skipped_market_exit", "order_id": res.get("order_id"),
                    "avg_price": res.get("avg_price"), "qty": res.get("qty")}

    def sync_live_protection(self, pos: dict) -> dict | None:
        """Per-tick upkeep. Non-blocking: if another thread is already working this position, skip this tick."""
        if not self._lock.acquire(blocking=False):
            return None
        try:
            if pos.get("live_closed"):
                return None
            if pos.get("live_entry_unknown"):
                return self._resolve_unknown_entry(pos)
            if pos.get("exit_pending_order_id") or pos.get("exit_pending_tag"):
                return self._exit_locked(pos, str(pos.get("exit_reason") or "pending_exit"))
            self._refresh_quote(pos)
            if pos.get("sl_unprotected") and not pos.get("sl_order_id"):
                if self._clock() < float(pos.get("sl_next_retry_at") or 0.0):
                    return None
                return self._on_open_locked(pos)
            gap_res = self.check_sl_execution_and_gap(pos)
            if gap_res is not None:
                return gap_res
            return self.on_tick_ratchet(pos)
        finally:
            self._lock.release()

    # ---- exits ----------------------------------------------------------------------------------------------
    def _used_oids_file(self) -> Any:
        from . import config as _c

        return _c.BASE_DIR / f"live_used_exit_orders_{_c.today_ist()}.json"

    def _load_used_exit_oids(self) -> set[str]:
        """Exit orders already matched to a trade today. Saved to disk so a restart cannot match the same SELL twice."""
        cur = getattr(self, "_used_exit_oids", None)
        if cur is not None:
            return cur
        used: set[str] = set()
        try:
            f = self._used_oids_file()
            if f.exists():
                used = {str(x) for x in json.loads(f.read_text())}
        except Exception as exc:
            log.warning("[LIVE] Could not read used exit orders: %s", exc)
        self._used_exit_oids = used
        return used

    def _save_used_exit_oids(self) -> None:
        try:
            f = self._used_oids_file()
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps(sorted(self._load_used_exit_oids())))
            os.replace(tmp, f)
        except Exception as exc:
            log.warning("[LIVE] Could not save used exit orders: %s", exc)

    def _broker_exit_fill(self, pos: dict, tsym: str, qty: int) -> float | None:  # real exit price when already flat
        """Real exit price for a position found already flat at the broker.
        First the position's own SL-L order (by id), then the latest unclaimed completed SELL of the contract."""
        used = self._load_used_exit_oids()
        sl_oid = str(pos.get("sl_order_id") or pos.get("_last_sl_order_id") or "")
        if sl_oid and sl_oid not in used:
            try:
                o = self._order_status(sl_oid) or {}
            except Exception:
                o = {}
            if str(o.get("status") or "").lower() == "complete" and float(o.get("averageprice") or o.get("avg_price") or 0) > 0:
                used.add(sl_oid)
                self._save_used_exit_oids()
                return float(o.get("averageprice") or o.get("avg_price"))
        px = latest_unused_sell_fill(self.broker, tsym, used, str(pos.get("entry_order_id") or ""))
        if px is not None:
            self._save_used_exit_oids()
        else:
            pos["live_exit_price_unknown"] = True
            log.error("[LIVE] %s closed at the broker but no exit fill was found - trade saved at the paper price; "
                      "check the Angel trade book", tsym)
            self._audit("LIVE_SCALP_EXIT_PRICE_UNKNOWN", {"tradingsymbol": tsym, "sl_order_id": sl_oid})
        return px

    def _mark_closed(self, pos: dict, how: str, avg: float | None) -> None:
        pos["live_closed"] = True
        if pos.get("sl_order_id"):
            pos["_last_sl_order_id"] = pos.get("sl_order_id")
        pos.pop("exit_pending_order_id", None)
        pos.pop("exit_pending_tag", None)
        pos.pop("sl_order_id", None)
        pos.pop("target_order_id", None)
        if self._active_live_pos is pos:
            self._active_live_pos = None
        if how == "sl_filled_at_broker":
            pos["sl_filled_at_broker"] = True
        else:
            pos["sl_skipped_market_filled"] = True   # engine flag: "closed at broker, settle the paper book"
        pos["sl_fill_price"] = avg if avg else pos.get("sl_fill_price")
        pos["live_exit_avg"] = pos["sl_fill_price"]

    def _cancel_order_confirmed(self, pos: dict, key: str, total_qty: int, variety_sl: bool = True) -> tuple[str, dict | None]:
        """Cancel a resting broker order (`sl_order_id` or `target_order_id`) and CONFIRM the cancel."""
        oid = pos.get(key)
        if not oid:
            return "none", None
        info = self._order_status(str(oid))
        if info is not None:
            st = str(info.get("status") or "").lower()
            if st == "complete" or (total_qty > 0 and int(info.get("filled_qty") or 0) >= total_qty):
                return "filled", info
            if st in ("cancelled", "rejected"):
                pos.pop(key, None)
                return "cancelled", info
        try:
            if variety_sl and hasattr(self.broker, "cancel_option_sl_limit"):
                self.broker.cancel_option_sl_limit(str(oid))
            elif hasattr(self.broker, "_cancel"):
                self.broker._cancel(str(oid))
        except Exception as exc:
            log.warning("[LIVE] Cancel of %s %s raised (%s) - reading its status", key, oid, exc)
        if not hasattr(self.broker, "nfo_order_status"):
            pos.pop(key, None)   # test double: cannot read status, accept the cancel
            return "cancelled", None
        for i in range(self.confirm_attempts):
            info = self._order_status(str(oid))
            if info is not None:
                st = str(info.get("status") or "").lower()
                if st == "complete" or (total_qty > 0 and int(info.get("filled_qty") or 0) >= total_qty):
                    return "filled", info
                if st in ("cancelled", "rejected"):
                    pos.pop(key, None)
                    ev = "LIVE_SCALP_SL_CANCELLED" if variety_sl else "LIVE_SCALP_TARGET_CANCELLED"
                    self._audit(ev, {"order_id": str(oid), "filled_qty": info.get("filled_qty")})
                    return "cancelled", info
            if i + 1 < self.confirm_attempts:
                self._wait_for(str(oid))
        return "pending", info

    def _cancel_sl_confirmed(self, pos: dict, total_qty: int) -> tuple[str, dict | None]:
        """Cancel the resting SL-L and CONFIRM the cancel. Returns ('none'|'filled'|'cancelled'|'pending', info)."""
        return self._cancel_order_confirmed(pos, "sl_order_id", total_qty, variety_sl=True)

    def _safe_sell_qty(self, tsym: str, wanted: int) -> int:
        """Never sell more than the broker says we hold (raises if a real broker cannot answer)."""
        net = self._broker_net_qty(tsym)
        return int(wanted) if net is None else max(0, min(int(wanted), int(net)))

    def _poll_pending_exit(self, pos: dict) -> dict | None:
        """Handle a SELL sent earlier. Returns a final/pending result, or None to allow a fresh attempt."""
        now_m = self._clock()
        oid = str(pos.get("exit_pending_order_id") or "")
        if not oid and pos.get("exit_pending_tag"):
            ok_lookup, found = self._find_by_tag(str(pos["exit_pending_tag"]), tries=1)
            if not ok_lookup:
                return {"ok": False, "action": "sell_pending", "error": "order book unreadable - SELL outcome unknown"}
            if not found:
                pos.pop("exit_pending_tag", None)   # verified absent: safe to try again
                return None
            oid = pos["exit_pending_order_id"] = found
        if now_m - float(pos.get("_exit_poll_t") or -1e9) < 1.0:
            return {"ok": False, "action": "sell_pending", "order_id": oid, "error": "exit SELL still working"}
        pos["_exit_poll_t"] = now_m
        info = self._order_status(oid)
        if info is None:
            return {"ok": False, "action": "sell_pending", "order_id": oid, "error": "exit SELL status unreadable"}
        st = str(info.get("status") or "").lower()
        filled = int(info.get("filled_qty") or 0)
        want = int(pos.get("exit_pending_qty") or self._live_qty(pos))
        if st == "complete" or filled >= want:
            avg = float(info.get("avg_price") or 0.0) or None
            self._mark_closed(pos, "sold", avg)
            self._audit("LIVE_SCALP_EXIT_CONFIRMED", {"order_id": oid, "qty": filled or want, "avg_price": avg, "late": True})
            return {"ok": True, "action": "sold_and_cancelled_sl", "order_id": oid, "avg_price": avg, "qty": filled or want}
        if st in ("rejected", "cancelled"):
            pos.pop("exit_pending_order_id", None)
            if filled > 0:
                pos["live_qty"] = max(0, self._live_qty(pos) - filled)
            pos["exit_fail_count"] = int(pos.get("exit_fail_count") or 0) + 1
            return None
        return {"ok": False, "action": "sell_pending", "order_id": oid, "error": f"exit SELL {st or 'working'}"}

    def _exit_locked(self, pos: dict, reason: str) -> dict:
        if pos.get("live_closed") or pos.get("sl_filled_at_broker") or pos.get("sl_skipped_market_filled"):
            return {"ok": True, "action": "already_closed_at_broker", "avg_price": pos.get("sl_fill_price")}
        if pos.get("live_entry_unknown"):
            # The BUY's fate is not known yet: settle it first; never sell against a position we cannot see.
            pos["_entry_check_t"] = -1e9
            self._resolve_unknown_entry(pos)
            if pos.get("live_entry_unknown"):
                return {"ok": False, "action": "entry_unresolved", "error": "live BUY outcome still unknown - exit deferred"}
            if pos.get("live_closed"):
                return {"ok": True, "action": "no_live_position", "avg_price": None}
        tsym = str(pos.get("sl_tradingsymbol") or pos.get("live_tradingsymbol") or "")
        tok = str(pos.get("sl_token") or pos.get("live_token") or "")
        pos["exit_reason"] = reason

        # 1) A SELL from an earlier attempt: poll it, never send a second one while it may still fill.
        if pos.get("exit_pending_order_id") or pos.get("exit_pending_tag"):
            pend = self._poll_pending_exit(pos)
            if pend is not None:
                return pend
        if int(pos.get("exit_fail_count") or 0) >= self.max_exit_failures:
            if not pos.get("_exit_blocked_alerted"):
                pos["_exit_blocked_alerted"] = True
                log.error("[LIVE] CRITICAL: %d exit SELLs for %s failed - auto-exit stopped, broker SL-L kept. "
                          "Close it in the Angel One app.", pos["exit_fail_count"], tsym)
                self._audit("LIVE_SCALP_EXIT_BLOCKED", {"tradingsymbol": tsym, "failures": pos["exit_fail_count"]})
            self._rearm_sl(pos)
            return {"ok": False, "action": "exit_blocked", "error": "repeated exit failures - manual action needed"}

        total_qty = self._live_qty(pos)
        # 2) Cancel resting SL-L AND resting Target LIMIT first and confirm both. If either filled, we are flat - no SELL.
        tgt_state, tgt_info = self._cancel_order_confirmed(pos, "target_order_id", total_qty, variety_sl=False)
        if tgt_state == "filled":
            avg_t = float((tgt_info or {}).get("avg_price") or pos.get("target_limit") or 0.0)
            self._cancel_sl_confirmed(pos, total_qty)
            self._mark_closed(pos, "target_filled_at_broker", avg_t)
            self._audit("LIVE_SCALP_EXIT_ALREADY_FILLED_BY_TARGET", {"avg_price": avg_t, "reason": reason})
            return {"ok": True, "action": "already_filled_by_target", "avg_price": avg_t}
        if tgt_state == "pending":
            return {"ok": False, "action": "target_cancel_unconfirmed",
                    "error": "broker target LIMIT cancel not confirmed - no SELL sent"}
        sl_state, sl_info = self._cancel_sl_confirmed(pos, total_qty)
        if sl_state == "filled":
            avg = float((sl_info or {}).get("avg_price") or pos.get("sl_trigger") or 0.0)
            self._mark_closed(pos, "sl_filled_at_broker", avg)
            self._audit("LIVE_SCALP_EXIT_ALREADY_FILLED_BY_SL", {"avg_price": avg, "reason": reason})
            return {"ok": True, "action": "already_filled_by_sl", "avg_price": avg}
        if sl_state == "pending":
            return {"ok": False, "action": "sl_cancel_unconfirmed",
                    "error": "broker SL-L cancel not confirmed - no SELL sent (stop still protects the position)"}
        sl_filled = int((sl_info or {}).get("filled_qty") or 0) if sl_state == "cancelled" else 0
        tgt_filled = int((tgt_info or {}).get("filled_qty") or 0) if tgt_state == "cancelled" else 0
        wanted = max(0, total_qty - sl_filled - tgt_filled)

        # 3) Cap the SELL at the broker's real net quantity.
        try:
            sell_qty = self._safe_sell_qty(tsym, wanted)
        except Exception as exc:
            log.error("[LIVE] Exit for %s deferred: broker positions unreadable (%s) - SL-L re-armed", tsym, exc)
            self._rearm_sl(pos, wanted)
            return {"ok": False, "action": "positions_unavailable", "error": f"broker positions unreadable ({exc}) - SL-L re-armed"}
        if sell_qty <= 0:
            flat_avg = float((sl_info or {}).get("avg_price") or 0.0) or self._broker_exit_fill(pos, tsym, total_qty)
            self._mark_closed(pos, "sold", flat_avg or None)
            self._audit("LIVE_SCALP_EXIT_FLAT_AT_BROKER", {"tradingsymbol": tsym, "reason": reason, "avg_price": flat_avg or None})
            return {"ok": True, "action": "flat_at_broker", "avg_price": pos.get("sl_fill_price")}
        has_exit = hasattr(self.broker, "place_option_exit") or hasattr(self.broker, "flatten_nfo_intraday_position")
        if not tsym or not has_exit:
            self._rearm_sl(pos, sell_qty)
            return {"ok": False, "action": "no_exit_route", "error": "broker cannot place an exit order"}

        # 4) SELL. Remember the order (or its tag) BEFORE confirming, so it is never re-sent.
        tag = self._new_tag()
        prod = self._product_type()
        pos["exit_pending_tag"] = tag
        pos["exit_pending_qty"] = sell_qty
        try:
            if hasattr(self.broker, "place_option_exit"):
                ex_res = self.broker.place_option_exit(tradingsymbol=tsym, token=tok, qty=sell_qty, product=prod, tag=tag)
                ex_oid = str((ex_res or {}).get("order_id") or "")
            else:
                ex_oid = str(self.broker.flatten_nfo_intraday_position(tsym, tok, sell_qty, product=prod) or "")
        except Exception as exc_sell:
            ok_lookup, found = self._find_by_tag(tag)
            if found:
                ex_oid = found
            elif ok_lookup or not hasattr(self.broker, "find_order_by_tag"):
                pos.pop("exit_pending_tag", None)
                pos["exit_fail_count"] = int(pos.get("exit_fail_count") or 0) + 1
                self._rearm_sl(pos, sell_qty)
                log.error("[LIVE] CRITICAL: NFO SELL exit failed for %s (%s) - SL-L re-armed", tsym, exc_sell)
                self._audit("LIVE_SCALP_EXIT_FAILED", {"tradingsymbol": tsym, "reason": reason, "error": str(exc_sell)[:160]})
                return {"ok": False, "action": "sell_failed_sl_rearmed", "error": str(exc_sell)}
            else:
                return {"ok": False, "action": "sell_pending", "error": f"SELL outcome unknown ({exc_sell}); tag {tag} on watch"}
        if not ex_oid:
            pos.pop("exit_pending_tag", None)
            pos["exit_fail_count"] = int(pos.get("exit_fail_count") or 0) + 1
            self._rearm_sl(pos, sell_qty)
            return {"ok": False, "action": "sell_failed_sl_rearmed", "error": "broker returned no exit order id"}
        pos.pop("exit_pending_tag", None)
        pos["exit_pending_order_id"] = ex_oid
        conf = self._confirm_order_fill(ex_oid, sell_qty, side="SELL")
        st = str(conf.get("status") or "").lower()
        if st == "complete":
            avg_px: float | None = float(conf.get("avg_price") or 0.0) or None
            self._mark_closed(pos, "sold", avg_px)
            self._audit("LIVE_SCALP_EXIT_CONFIRMED", {"order_id": ex_oid, "tradingsymbol": tsym, "qty": conf.get("filled_qty"),
                                                      "avg_price": avg_px, "reason": reason})
            return {"ok": True, "action": "sold_and_cancelled_sl", "order_id": ex_oid, "avg_price": avg_px, "qty": sell_qty}
        if st in ("rejected", "cancelled"):
            filled = int(conf.get("filled_qty") or 0)
            pos.pop("exit_pending_order_id", None)
            pos["exit_fail_count"] = int(pos.get("exit_fail_count") or 0) + 1
            pos["live_qty"] = max(0, self._live_qty(pos) - filled)
            self._rearm_sl(pos)
            self._audit("LIVE_SCALP_EXIT_UNCONFIRMED", {"tradingsymbol": tsym, **conf})
            return {"ok": False, "action": "sell_rejected_sl_rearmed", "error": str(conf.get("error") or st)}
        log.error("[LIVE] NFO SELL %s still working (%s) - will poll it, never re-send", ex_oid, st)
        self._audit("LIVE_SCALP_EXIT_PENDING", {"tradingsymbol": tsym, **conf})
        return {"ok": False, "action": "sell_pending", "order_id": ex_oid, "error": str(conf.get("error") or "SELL working")}

    def on_close(self, pos: dict, reason: str = "exit") -> dict:
        """Safe live exit: (1) poll any earlier SELL, (2) cancel + confirm the SL-L, (3) cap at broker net qty,
        (4) SELL and remember the order. Blocks until any other thread finishes with this position."""
        with self._lock:
            return self._exit_locked(pos, reason)

    def on_partial_close(self, pos: dict, booked_lots: int) -> dict | None:
        """Staged partial exit: shrink the resting SL-L FIRST, then SELL the booked lots (capped at net qty).
        If the partial SELL does not fully fill, the stop is restored to whatever is still held."""
        with self._lock:
            if booked_lots <= 0 or pos.get("live_closed") or pos.get("exit_pending_order_id") or pos.get("exit_pending_tag"):
                return None
            lot_sz = self._lot(pos)
            total = self._live_qty(pos)
            sell_qty = int(booked_lots) * lot_sz
            rem_qty = total - sell_qty
            tsym = str(pos.get("sl_tradingsymbol") or pos.get("live_tradingsymbol") or "")
            tok = str(pos.get("sl_token") or pos.get("live_token") or "")
            if rem_qty <= 0 or not tsym or not hasattr(self.broker, "place_option_exit"):
                return None
            oid = pos.get("sl_order_id")

            def _resize_sl(q: int) -> bool:
                if not oid:
                    return True
                try:
                    self.broker.modify_option_sl_limit(
                        order_id=str(oid), tradingsymbol=tsym, token=tok, qty=int(q),
                        entry_premium=float(pos["premium"]), peak_net_rs=float(pos.get("peak_net_rs") or 0.0),
                        stop_premium=spot_stop_to_option_premium(pos), max_loss_rs=self._max_loss_rs(pos),
                    )
                    pos["sl_qty"] = int(q)
                    return True
                except Exception as exc_m:
                    log.warning("Could not resize SL-L %s to %d: %s", oid, q, exc_m)
                    return False

            if pos.get("target_order_id"):
                t_st, _ = self._cancel_order_confirmed(pos, "target_order_id", total, variety_sl=False)
                if t_st in ("filled", "pending"):
                    return {"ok": False, "error": f"target order {t_st} - partial SELL skipped"}
            if not _resize_sl(rem_qty):
                pos["live_partial_skipped"] = True
                self._audit("LIVE_SCALP_PARTIAL_SKIPPED", {"tradingsymbol": tsym, "why": "SL-L resize failed"})
                return {"ok": False, "error": "SL-L resize failed - partial SELL skipped (full stop still resting)"}
            try:
                net = self._broker_net_qty(tsym)
            except Exception as exc:
                log.warning("[LIVE] Partial exit for %s skipped: positions unreadable (%s)", tsym, exc)
                _resize_sl(total)
                return {"ok": False, "error": f"positions unreadable ({exc}) - partial skipped"}
            if net is not None:
                sell_qty = max(0, min(sell_qty, int(net) - rem_qty))
            if sell_qty <= 0:
                _resize_sl(total if net is None else max(0, int(net)))
                return {"ok": False, "error": "broker net quantity too small for a partial exit"}
            prod = self._product_type()
            try:
                ex_ord = self.broker.place_option_exit(tradingsymbol=tsym, token=tok, qty=sell_qty, product=prod, tag=self._new_tag())
            except Exception as exc_s:
                log.warning("[LIVE] Partial SELL for %s failed (%s) - full stop restored", tsym, exc_s)
                _resize_sl(total)
                return {"ok": False, "error": f"partial SELL failed: {exc_s}"}
            conf = self._confirm_order_fill(str(ex_ord["order_id"]), sell_qty, side="SELL", cancel_on_timeout=True)
            sold = int(conf.get("filled_qty") or 0) if str(conf.get("status")) in self.TERMINAL else 0
            if str(conf.get("status")) not in self.TERMINAL:
                # partial SELL still working after cancel request: track it like an exit so it is never re-sent
                pos["exit_pending_order_id"] = str(ex_ord["order_id"])
                pos["exit_pending_qty"] = sell_qty
                return {"ok": False, "error": "partial SELL still working - tracked as pending"}
            left = total - sold
            pos["live_qty"] = left
            if sold < sell_qty:
                _resize_sl(left)
            if left > 0:
                self._place_target(pos, tsym, tok, left)
            self._audit("LIVE_SCALP_PARTIAL_EXIT", {"order_id": ex_ord["order_id"], "sold_qty": sold, "rem_qty": left})
            return {"ok": sold > 0, "avg_price": conf.get("avg_price"), "sold_qty": sold, "rem_qty": left}

    # ---- startup reconciliation -----------------------------------------------------------------------------
    def _index_spot(self, spot_fn: Any = None) -> float | None:
        for fn in (spot_fn, getattr(self.broker, "nifty_spot", None)):
            if fn is None:
                continue
            try:
                v = float(fn() or 0.0)
                if v > 0:
                    return v
            except Exception as exc:
                log.warning("[LIVE] Nifty spot lookup failed during reconcile: %s", exc)
        return None

    def reconcile_on_startup(self, paper: Any, now: datetime | None = None, lot_size: int = 0,
                             spot_fn: Any = None) -> dict:
        """Reconcile broker NFO intraday positions and working SL-L orders before any new entry.
        Never assumes 'flat' when the broker cannot answer. Refuses (raises -> RISK_LOCK) on a short option
        position or on more than one open contract, which the bot cannot safely manage on its own."""
        with self._lock:
            return self._reconcile_locked(paper, now, lot_size, spot_fn)

    def _reconcile_locked(self, paper: Any, now: datetime | None, lot_size: int, spot_fn: Any) -> dict:
        from .governance import s1_write_open_pos

        now_dt = now or datetime.now(IST)
        if not hasattr(self.broker, "nfo_intraday_positions"):
            raise HoldingsUnavailable("Broker adapter does not expose nfo_intraday_positions()")
        all_pos = list(self.broker.nfo_intraday_positions())
        shorts = [p for p in all_pos if int(p.get("qty") or 0) < 0]
        open_positions = [p for p in all_pos if int(p.get("qty") or 0) > 0]
        sl_orders = self.broker.open_nfo_sl_orders() if hasattr(self.broker, "open_nfo_sl_orders") else []
        if shorts:
            detail = ", ".join(f"{p.get('tradingsymbol')} x{p.get('qty')}" for p in shorts)
            self._audit("LIVE_SCALP_RECONCILE_SHORT_FOUND", {"positions": detail})
            raise RuntimeError(f"SHORT option position(s) at broker: {detail} - close them in the broker app before live trading")
        if len(open_positions) > 1:
            detail = ", ".join(f"{p.get('tradingsymbol')} x{p.get('qty')}" for p in open_positions)
            self._audit("LIVE_SCALP_RECONCILE_MULTI", {"positions": detail})
            raise RuntimeError(f"{len(open_positions)} open option positions at broker ({detail}) - bot manages one; resolve manually")

        if not open_positions:
            self._active_live_pos = None
            if getattr(paper, "pos", None) is not None and (paper.pos.get("sl_order_id") or paper.pos.get("live_opened")):
                # Closed at the broker while the bot was down: keep the position so the engine writes its trade row
                # at the real exit price (SL-L order or latest unclaimed SELL). Dropping it hid the loss from the
                # P&L, the loss cap and the day profit lock.
                old_sym = str(paper.pos.get("sl_tradingsymbol") or paper.pos.get("live_tradingsymbol") or paper.pos.get("side") or "")
                px = self._broker_exit_fill(paper.pos, old_sym, self._live_qty(paper.pos))
                self._mark_closed(paper.pos, "sl_filled_at_broker", px)
                self._audit("LIVE_SCALP_RECONCILED_FLAT", {"closed_at_broker": old_sym, "avg_price": px, "ts": now_dt.isoformat()})
                return {"ok": True, "action": "closed_at_broker_settle", "symbol": old_sym, "avg_price": px}
            self._audit("LIVE_SCALP_RECONCILED_OK", {"open": 0, "ts": now_dt.isoformat()})
            return {"ok": True, "action": "flat", "open": 0}

        bp = open_positions[0]
        tsym = str(bp["tradingsymbol"])
        tok = str(bp.get("token") or "")
        qty = int(bp["qty"])
        lot_sz = int(lot_size) if int(lot_size or 0) > 0 else self._lot({})
        lots = max(1, qty // max(1, lot_sz))
        side = "PUT" if tsym.upper().endswith("PE") else "CALL"
        sg = 1 if side == "CALL" else -1
        avg_prem = float(bp.get("avg_price") or bp.get("ltp") or 0.0)
        if avg_prem <= 0:
            raise RuntimeError(f"Broker position {tsym} has no average price - cannot rebuild protection safely")

        same_book = getattr(paper, "pos", None) is not None and str(paper.pos.get("side")) == side \
            and str(paper.pos.get("live_tradingsymbol") or tsym) == tsym
        if not same_book:
            spot = self._index_spot(spot_fn)
            hard_exit = now_dt.replace(hour=LIVE_HARD_EXIT.hour, minute=LIVE_HARD_EXIT.minute, second=0, microsecond=0)
            ref = spot if spot else 0.0
            paper.pos = {
                "kind": "signal", "side": side, "sg": sg,
                "entry_time": now_dt.strftime("%Y-%m-%d %H:%M:%S"), "entry_bar": now_dt.strftime("%H:%M"),
                "entry": ref, "target": round(ref + sg * 45.0, 2), "stop": round(ref - sg * 25.0, 2),
                "init_stop": round(ref - sg * 25.0, 2), "target_pts": 45.0, "stop_pts": 25.0, "atr_pts": 15.0,
                "tf_min": 5, "exit_by": hard_exit.strftime("%Y-%m-%d %H:%M:%S"),
                "hard_exit_by": hard_exit.strftime("%Y-%m-%d %H:%M:%S"),
                "cost": 2.0, "regime": "RECONCILED", "delta": 0.5, "ev": 0.0,
                "lots": lots, "lot_size": lot_sz, "premium": round(avg_prem, 2), "used": round(avg_prem * qty, 0),
                "risk_rs": min(self._max_loss_rs({"tf_min": 5}), round(avg_prem * qty, 0)),
                "valid": 1, "mfe_pts": 0.0, "mae_pts": 0.0, "peak_opt_pts": 0.0, "peak_net_rs": 0.0,
                "trailed": False, "rupee_trailed": False, "auto_partial_done": False,
                "reconciled_from_broker": True, "live_opened": True,
                "live_tradingsymbol": tsym, "live_token": tok, "live_qty": qty,
            }
            if not spot:
                # Spot unknown now: anchor stop/target to the first real tick (see anchor_reconciled_spot).
                paper.pos["spot_anchor_pending"] = True
        else:
            paper.pos.update(lots=lots, lot_size=lot_sz, live_opened=True, live_tradingsymbol=tsym,
                             live_token=tok, live_qty=qty)

        matching_sl = [o for o in sl_orders if str(o.get("tradingsymbol")) == tsym]
        if matching_sl and int(matching_sl[0].get("qty") or qty) < qty:
            # The stop covers only part of the position: replace it with one for the full quantity.
            short_sl = matching_sl[0]
            try:
                cancelled = bool(self.broker.cancel_option_sl_limit(str(short_sl["id"])))
            except Exception as exc_c:
                cancelled = False
                log.error("[LIVE] Could not cancel partial SL %s (%s) - keeping it", short_sl.get("id"), exc_c)
            if cancelled:
                self._audit("LIVE_SCALP_RECONCILE_PARTIAL_SL", {"tradingsymbol": tsym, "sl_qty": short_sl.get("qty"), "qty": qty})
                matching_sl = []
        if matching_sl:
            sl0 = matching_sl[0]
            paper.pos.update(
                sl_unprotected=False, sl_order_id=str(sl0["id"]), sl_tradingsymbol=tsym, sl_token=tok,
                sl_qty=min(qty, int(sl0.get("qty") or qty)), sl_trigger=float(sl0.get("trigger_price") or 0.0),
                sl_limit=float(sl0.get("limit_price") or 0.0),
            )
            sl_action = "reattached_existing_sl"
        else:
            placed = self._place_sl(paper.pos, tsym, tok, qty, float(paper.pos["premium"]))
            sl_action = "placed_missing_sl" if placed else "sl_placement_failed"

        s1_write_open_pos(dict(paper.pos), unrealised_rs=0.0)
        self._active_live_pos = paper.pos
        res_out = {
            "ok": sl_action != "sl_placement_failed", "action": sl_action, "tradingsymbol": tsym, "qty": qty,
            "lots": lots, "sl_order_id": paper.pos.get("sl_order_id"), "sl_trigger": paper.pos.get("sl_trigger"),
            "spot_anchor_pending": bool(paper.pos.get("spot_anchor_pending")),
        }
        self._audit("LIVE_SCALP_STARTUP_RECONCILED", res_out)
        return res_out


def summarize_playbook_learning(
    trades_df: Any = None,
    now: datetime | None = None,
    window: int = 40,
) -> dict[str, Any]:
    """Compute rolling 1-lot net expectancy (`rs / lots`) per 8-playbook `trigger` and for the midday chop window
    (`12:00-13:45` IST) so Angel One 1-lot real auto-trades favour proven setups while Paper Lab keeps learning."""
    import pandas as pd

    now_dt = now or datetime.now(IST)
    today_s = str(now_dt.date())
    playbooks: dict[str, dict[str, Any]] = {}
    midday_info: dict[str, Any] = {"trades": 0, "win_pct": 0.0, "avg_rs_1lot": 0.0, "net_rs_1lot": 0.0, "guarded": False}
    if trades_df is None or getattr(trades_df, "empty", True):
        return {"trades_analyzed": 0, "playbooks": playbooks, "midday": midday_info}

    work = trades_df.tail(max(10, int(window))).copy()
    if "rs" not in work.columns:
        return {"trades_analyzed": 0, "playbooks": playbooks, "midday": midday_info}

    rs_s = pd.to_numeric(work["rs"], errors="coerce").fillna(0.0)
    lots_s = (
        pd.to_numeric(work["lots"], errors="coerce").fillna(1.0).clip(lower=1.0)
        if "lots" in work.columns
        else pd.Series(1.0, index=work.index)
    )
    work["_rs_1lot"] = rs_s / lots_s
    work["_et"] = work["entry_time"].astype(str) if "entry_time" in work.columns else ""
    work["_xt"] = work["exit_time"].astype(str) if "exit_time" in work.columns else ""
    work["_hhmm"] = work["_et"].str[11:16]

    mid = work[(work["_hhmm"] >= "12:00") & (work["_hhmm"] < "13:45")]
    if len(mid):
        m_vals = mid["_rs_1lot"]
        m_avg = float(m_vals.mean())
        m_win = float((m_vals > 0).mean() * 100.0)
        midday_info = {
            "trades": int(len(mid)),
            "win_pct": round(m_win, 1),
            "avg_rs_1lot": round(m_avg, 0),
            "net_rs_1lot": round(float(m_vals.sum()), 0),
            "guarded": bool(len(mid) >= 5 and m_avg < -50.0),
        }

    if "trigger" in work.columns:
        trig_s = work["trigger"].fillna("").astype(str).str.strip()
        for trig in sorted({x for x in trig_s if x}):
            sub = work[trig_s == trig]
            vals = sub["_rs_1lot"]
            n_tr = int(len(vals))
            if n_tr <= 0:
                continue
            avg_1 = float(vals.mean())
            win_p = float((vals > 0).mean() * 100.0)
            consec_l = 0
            for v in vals.iloc[::-1]:
                if float(v) >= 0:
                    break
                consec_l += 1
            sub_today = sub[sub["_et"].str[:10] == today_s]
            today_consec_l = 0
            last_loss_ts = ""
            for idx_r in sub_today.index[::-1]:
                if float(sub_today.loc[idx_r, "_rs_1lot"]) >= 0:
                    break
                if not last_loss_ts:
                    last_loss_ts = str(sub_today.loc[idx_r, "_xt"] or sub_today.loc[idx_r, "_et"])
                today_consec_l += 1
            if n_tr >= 4 and avg_1 >= 100.0 and win_p >= 45.0 and consec_l < 3:
                st_lbl = "hot"
            elif (n_tr >= 5 and (avg_1 < -75.0 or (avg_1 < 0.0 and win_p < 36.0))) or consec_l >= 3:
                st_lbl = "guarded"
            else:
                st_lbl = "neutral"
            playbooks[trig] = {
                "trades": n_tr,
                "win_pct": round(win_p, 1),
                "avg_rs_1lot": round(avg_1, 0),
                "net_rs_1lot": round(float(vals.sum()), 0),
                "consec_losses": consec_l,
                "today_consec_losses": today_consec_l,
                "last_loss_time": last_loss_ts,
                "state": st_lbl,
            }

    return {"trades_analyzed": int(len(work)), "playbooks": playbooks, "midday": midday_info}


def evaluate_live_playbook_learning(
    R: dict[str, Any],
    side: str,
    now: datetime,
    trades_df: Any = None,
    adj_score: float | None = None,
    flow_confirmed: bool = False,
) -> dict[str, Any]:
    """Decide whether a `practice` (8-playbook) auto-trade has enough rolling 1-lot expectancy & session quality
    to place a real 1-lot Angel One order. When `ok=False`, Paper Lab still simulates the trade so it can recover."""
    summary = summarize_playbook_learning(trades_df, now=now)
    trig = str(R.get("trigger") or "").strip()
    regime = str(R.get("regime") or "RANGE").upper()
    is_trend = regime in ("UP", "DOWN")
    score = float(adj_score) if adj_score is not None else 0.0
    if adj_score is None:
        for cd in R.get("strategy_candidates") or []:
            if str(cd.get("side") or "") == side and (not trig or str(cd.get("strategy") or "") == trig):
                score = max(score, float(cd.get("adj_score") or cd.get("score") or 0.0))
    pb = summary["playbooks"].get(trig) if trig else None
    pb_state = str((pb or {}).get("state") or "neutral")

    # 1) Same-day cold-streak breather: 2+ consecutive losses today on this playbook -> 20m cooldown unless high-score trend
    if pb and int(pb.get("today_consec_losses") or 0) >= 2 and pb.get("last_loss_time"):
        try:
            lt = datetime.strptime(str(pb["last_loss_time"])[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=IST)
            el_m = (now - lt).total_seconds() / 60.0
            if 0.0 <= el_m < 20.0 and not (is_trend and flow_confirmed and score >= 1.15):
                return {
                    "ok": False,
                    "trigger": trig,
                    "state": pb_state,
                    "reason": f"1-lot learner cooldown: {trig} had {pb['today_consec_losses']} losses today ({int(20 - el_m)}m left)",
                    "summary": summary,
                }
        except ValueError:
            pass

    # 2) Guarded playbook (negative rolling 1-lot expectancy / <40% win): require active trend + strong confirmation
    if pb and pb_state == "guarded":
        if not (is_trend and (score >= 1.10 or flow_confirmed)):
            return {
                "ok": False,
                "trigger": trig,
                "state": pb_state,
                "reason": (
                    f"1-lot learner guarded {trig} ({pb['avg_rs_1lot']:+.0f} Rs/lot, {pb['win_pct']:.0f}% win) "
                    f"in {regime} — kept Paper-only until expectancy recovers"
                ),
                "summary": summary,
            }

    # 3) Midday chop shield (12:00-13:45 IST) when rolling midday 1-lot expectancy is negative
    hhmm = now.strftime("%H:%M")
    mid = summary["midday"]
    if "12:00" <= hhmm < "13:45" and mid.get("guarded") and not is_trend:
        if not (pb_state == "hot" and score >= 1.10 and flow_confirmed):
            return {
                "ok": False,
                "trigger": trig,
                "state": pb_state,
                "reason": (
                    f"1-lot learner skipped midday RANGE chop ({mid['avg_rs_1lot']:+.0f} Rs/lot in 12:00-13:45) "
                    "— simulated in Paper Lab"
                ),
                "summary": summary,
            }

    # 4) Overextended VWAP chasing shield (Dec 8 lesson: chasing > 1.10 ATR past VWAP lost -Rs 1,297/tr across 7 trades)
    sg = 1 if str(side).upper() == "CALL" else -1
    raw_vdist = R.get("vwap_dist_atr")
    if raw_vdist is None and R.get("price") and R.get("vwap"):
        atr_est = max(1.0, float(R.get("atr_pts") or 15.0))
        raw_vdist = (float(R["price"]) - float(R["vwap"])) / atr_est
    ext_atr = sg * float(raw_vdist) if raw_vdist is not None else 0.0
    if ext_atr > 1.10 and not (pb_state == "hot" and flow_confirmed and score >= 1.15):
        return {
            "ok": False,
            "trigger": trig,
            "state": pb_state,
            "reason": (
                f"VWAP extension guard: {side} is +{ext_atr:.2f} ATR extended past VWAP (> 1.10 ATR) "
                "— simulated in Paper Mode to avoid late-chase reversal"
            ),
            "summary": summary,
        }

    # 5) Regime mismatch shield: ema12_pullback in RANGE chop (-Rs 3,978) & unconfirmed momentum_impulse in VOLATILE
    if trig == "ema12_pullback" and regime == "RANGE" and not (pb_state == "hot" and flow_confirmed):
        return {
            "ok": False,
            "trigger": trig,
            "state": pb_state,
            "reason": "Regime learner guard: ema12_pullback in RANGE chop kept Paper-only unless hot + flow confirmed",
            "summary": summary,
        }
    if trig == "momentum_impulse" and regime == "VOLATILE" and not (flow_confirmed or score >= 0.85):
        return {
            "ok": False,
            "trigger": trig,
            "state": pb_state,
            "reason": "Volatile whipsaw guard: momentum_impulse in VOLATILE needs flow confirmation or score >= 0.85",
            "summary": summary,
        }

    return {"ok": True, "trigger": trig, "state": pb_state, "reason": "", "summary": summary}


def anchor_reconciled_spot(pos: dict, price: float) -> None:
    """A position rebuilt from the broker without a known Nifty spot gets its spot stop/target anchored to the
    first real tick, instead of to a made-up level that would trigger an instant exit."""
    if not pos.get("spot_anchor_pending") or not price or price <= 0:
        return
    sg = int(pos.get("sg") or 1)
    pos["entry"] = float(price)
    pos["target"] = round(price + sg * float(pos.get("target_pts") or 45.0), 2)
    pos["stop"] = pos["init_stop"] = round(price - sg * float(pos.get("stop_pts") or 25.0), 2)
    pos.pop("spot_anchor_pending", None)
    log.info("[LIVE] Reconciled %s anchored to first live spot %.2f", pos.get("side"), price)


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
    adapter = LiveScalpProtectionAdapter(
        broker=brk,
        contract_resolver=resolve_nfo_option_contract,
        pilot_max_lots=pilot_max_lots,
        auth_check_fn=auth_check_fn,
    )
    if hasattr(brk, "start_order_stream"):
        try:
            brk.start_order_stream()
        except Exception as exc:   # polling still works without the stream
            log.warning("[LIVE] Order-update stream not started (%s) - using order-book polling", exc)
    return adapter
