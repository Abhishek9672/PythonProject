"""Trading engine (the paper/live bot).

Part of the niftybot package - every module sees every name, exactly as when this
was one file (see niftybot/__init__.py)."""
from __future__ import annotations

import copy
import dataclasses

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


# ---------------------------------------------------------------------------
# TRADING ENGINE
# ---------------------------------------------------------------------------


class Bot:
    def __init__(self, live: bool = False, broker: str = "angel",
                 feed: DataFeed | None = None, price_fn=None):
        self.feed = feed if feed is not None else DataFeed()
        self.price_fn = price_fn
        if not live:
            self.broker = PaperBroker()
        elif broker == "zerodha":
            self.broker = ZerodhaBroker()
        else:
            self.broker = AngelOneBroker()
        self.state = State()
        self.db = ExecDB()
        self.alert = Alerter()
        self.last_px: dict[str, float] = {}
        self.eod_day = None
        self.reconcile_ok = True
        self.startup_blocks: list[str] = []
        self.kill_seen = False
        self.risk = RiskManager(self)
        self._protect_try: dict[str, float] = {}
        self._gone: dict[str, int] = {}          # consecutive 'shares missing' observations
        self._trig_wait: dict[str, int] = {}     # consecutive 'GTT triggered, no order yet'
        self._funds: tuple = (0.0, None)        # (time, available cash)
        self.scan_started: datetime | None = None
        self._px_fail: dict[str, int] = {}        # consecutive failed price checks per position
        self._sameday_alerted: set = set()
        self._started_ts: float = time.time()

    def price(self, symbol: str) -> float:
        if self.price_fn is not None:
            return float(self.price_fn(symbol))
        if self.broker.live:
            return self.broker.ltp(symbol)
        return self.feed.last_price(symbol)

    # ---- execution ---------------------------------------------------------
    def fat_finger(self, asset: str, symbol: str, side: str, qty: int, price: float) -> str | None:
        """Independent sanity limits. Returns a reason to refuse, or None."""
        sc = CFG.safety
        if qty <= 0 or price <= 0:
            return f"invalid qty/price ({qty} @ {price})"
        if qty > sc.max_order_qty:
            return f"qty {qty} > absolute cap {sc.max_order_qty}"
        if side == "SELL":
            held = (self.state.positions.get(symbol).qty if symbol in self.state.positions
                    else self.state.options[symbol].qty if symbol in self.state.options else 0)
            return None if qty <= held else f"SELL qty {qty} > held {held}"
        if qty * price > CFG.risk.capital * sc.max_order_value_pct / 100:
            return f"order value Rs {qty * price:,.0f} > {sc.max_order_value_pct}% of capital"
        if asset == "stock":
            try:
                h = self.feed.history(f"{symbol}.NS", "1mo")
                prev = h["Close"].iloc[-2] if h.index[-1].date() == today_ist() else h["Close"].iloc[-1]
            except Exception:
                return "previous close unavailable - cannot sanity-check the price"
            dev = abs(price / prev - 1) * 100
            if dev > sc.max_price_dev_pct:
                return f"price {price:.2f} is {dev:.1f}% from previous close {prev:.2f}"
        return None

    def execute(self, asset: str, symbol: str, side: str, qty: int, expected: float, purpose: str,
                approval: Approval | None = None, paper_price: float | None = None) -> dict:
        """Every order goes through here: a BUY needs a Risk Manager approval; intent saved first."""
        live = self.broker.live and asset == "stock"
        if side == "BUY":
            if approval is None or not approval.valid_for(asset, symbol, qty):
                self.db.event("-", "RISK_VIOLATION_REFUSED", f"BUY {qty} {symbol} without valid approval")
                raise RiskViolation(f"BUY {symbol} x{qty} refused: no valid Risk Manager approval")
            if KILL_FILE.exists() or RISK_LOCK_FILE.exists():      # last-instant check
                raise RiskViolation("kill switch / risk lock became active - order not sent")
            if live and self.db.unresolved("live"):
                raise RiskViolation("another order has an unresolved status - order not sent")
        elif live:
            for o in self.db.unresolved("live"):
                if o["side"] == "SELL" and o["symbol"] == symbol:
                    if o["broker_order_id"]:
                        raise PendingExit(o["broker_order_id"])
                    raise OrderStatusUnknown(f"earlier SELL {symbol} has unknown status")
        why = self.fat_finger(asset, symbol, side, qty, expected)
        if why:
            if approval:
                from . import governance as _gov
                _gov.release_risk_reservation(approval.id)
            self.db.event("-", "FAT_FINGER_REFUSED", f"{side} {qty} {symbol} @ {expected}: {why}")
            raise RiskViolation(f"{side} {symbol} refused by fat-finger guard: {why}")
        oid = self.db.new_order("live" if live else "paper", asset, symbol, side, qty, expected, purpose,
                                stop_price=approval.stop_price if approval else None)
        if approval:
            self.db.event(oid, "RISK_APPROVAL", approval.id)
        if not live:
            slip = CFG.risk.paper_slippage_pct / 100
            price = round(paper_price if paper_price is not None else
                          (expected * (1 + slip) if side == "BUY" else expected * (1 - slip)), 2)
            self.db.update(oid, status="COMPLETE", broker_order_id=f"PAPER-{oid}",
                           filled_qty=qty, avg_price=price)
            log.info("[PAPER] %s %s x%d @ %.2f (%s)", side, symbol, qty, price, purpose)
            return {"order_id": oid, "broker_order_id": f"PAPER-{oid}", "qty": qty, "price": price}
        if side == "BUY" and symbol not in get_nifty50_list():
            if approval:
                from . import governance as _gov
                _gov.release_risk_reservation(approval.id)
            self.db.update(oid, status="FAILED", note="not a Nifty 50 stock - blocked")
            raise RuntimeError(f"{symbol} is not in the Nifty 50 list - order blocked")
        try:
            return self.broker.place_and_confirm(self.db, oid, symbol, side, qty, expected)
        except Exception as e:
            if approval and not isinstance(e, OrderStatusUnknown):
                from . import governance as _gov
                _gov.release_risk_reservation(approval.id)
            raise

    def live_entries_done(self) -> int:
        return int(self.db.con.execute(
            "SELECT COUNT(*) FROM orders WHERE mode='live' AND side='BUY' AND COALESCE(filled_qty,0) > 0"
        ).fetchone()[0])

    def mark_tracked(self, order_id: str, qty: int):
        """Record that `qty` of this order is now reflected in the bot's saved positions."""
        row = self.db.get(order_id)
        if row:
            self.db.update(order_id, tracked_qty=int(row.get("tracked_qty") or 0) + int(qty))

    def available_funds(self, fresh: bool = False) -> float | None:
        if not self.broker.live:
            return None
        if fresh or time.time() - self._funds[0] > 300:
            try:
                self._funds = (time.time(), float(self.broker.available_funds()))
            except Exception as e:
                log.warning("Could not read available funds: %s", e)
                self._funds = (time.time(), None)
        return self._funds[1]

    def effective_capital(self) -> float:
        """Live: never size from more money than the account actually has."""
        cfg = CFG.risk.capital
        if not self.broker.live:
            return cfg
        cash = self.available_funds()
        if cash is None:
            return 0.0                                  # fail closed: no sizing without funds
        invested = sum(p.entry * p.qty for p in self.state.positions.values())
        return min(cfg, cash + invested)

    def broker_qty(self, symbol: str) -> int | None:
        """Shares the broker says we hold: settled+T1 holdings plus today's delivery buys.
        None when the broker can't tell us (never treated as zero)."""
        try:
            h = self.broker.holdings()
        except HoldingsUnavailable:
            h = None
        except Exception:
            h = None
        try:
            tp = self.broker.today_positions()
        except Exception:
            tp = None
        if h is None and tp is None:
            return None
        if h is None:
            h = {}
        pos = self.state.positions.get(symbol)
        if pos and pos.entry_date == today_ist().isoformat() and tp is None:
            return None                       # same-day buy: holdings alone can't be trusted
        return int(h.get(symbol, 0)) + max(0, int((tp or {}).get(symbol, 0)))

    def trading_days_held(self, entry_date: str) -> int:
        hol = [d.isoformat() for d in (self._holidays or [])]
        return int(np.busday_count(entry_date, today_ist().isoformat(), holidays=hol))

    def unrealized(self) -> float:
        return self.risk.unrealized_net()

    # ---- broker protection / reconciliation / recovery ---------------------
    def _cancel_and_verify_gtt_ref(self, pos: Position, gtt_ref) -> list[str]:
        """Cancel GTT ID(s) and verify they are no longer ARMED at the broker.
        Returns any IDs whose cancellation could not be confirmed."""
        if not gtt_ref:
            return []
        ref_list = [str(x) for x in (gtt_ref if isinstance(gtt_ref, (list, tuple)) else [gtt_ref]) if x]
        if not ref_list:
            return []
        ghost = dataclasses.replace(pos, gtt_id=gtt_ref)
        failed: list[str] = []
        try:
            res = self.broker.cancel_exit_orders(ghost)
            if isinstance(res, list):
                failed.extend(str(x) for x in res if x)
        except Exception as e:
            log.error("Cancel of GTT %s for %s raised: %s", ref_list, pos.symbol, e)
            return ref_list
        try:
            states = self.broker.gtt_states(ghost)
            armed = getattr(self.broker, "ARMED", ("NEW", "ACTIVE"))
            if len(states) == len(ref_list):
                for gid, st in zip(ref_list, states):
                    if st in armed and gid not in failed:
                        failed.append(gid)
            elif any(st in armed for st in states):
                for gid in ref_list:
                    if gid not in failed:
                        failed.append(gid)
        except Exception as e:
            log.error("Could not verify GTT state after cancel for %s (%s): %s", pos.symbol, ref_list, e)
            return ref_list
        return failed

    def retry_pending_gtt_cancels(self) -> bool:
        """Retry cancelling any superseded GTT rules that previously failed to cancel.
        Returns True when all positions are clear; False if any duplicate GTT remains live."""
        if not self.broker.live:
            return True
        all_clear = True
        for pos in list(self.state.positions.values()):
            pend = [str(x) for x in (pos.pending_cancel_gtts or []) if x]
            if not pend:
                continue
            still_armed = self._cancel_and_verify_gtt_ref(pos, pend)
            pos.pending_cancel_gtts = still_armed
            self.state.save()
            if still_armed:
                all_clear = False
                self.reconcile_ok = False
                self.db.event("-", "GTT_CANCEL_STILL_ARMED", f"{pos.symbol}: {still_armed}")
                self.alert(f"{pos.symbol}: superseded GTT {still_armed} STILL ARMED at broker - "
                           "new entries remain blocked until cancelled", "CRITICAL")
            else:
                self.db.event("-", "GTT_CANCEL_RESOLVED", f"{pos.symbol}: cleared {pend}")
                log.info("%s: previously stuck GTT(s) %s confirmed cancelled", pos.symbol, pend)
        return all_clear

    def protect(self, pos: Position, apply_policy: bool = True) -> bool:
        """Place or atomically modify stop-loss/target at the broker and CONFIRM it.
        Never cancels existing protection before replacement protection is confirmed,
        and escalates/tracks any superseded GTT that fails to cancel."""
        if not self.broker.live:
            pos.protected = True
            return True
        old_gtt = copy.deepcopy(pos.gtt_id) if pos.gtt_id else None
        for _ in range(3):
            mod_fn = getattr(self.broker, "modify_exit_orders", None)
            if old_gtt and callable(mod_fn):
                try:
                    mod_ids = mod_fn(pos)
                    if mod_ids is not None:
                        pos.gtt_id = mod_ids
                        if self.broker.exit_protection_ok(pos):
                            pos.protected = True
                            self.state.save()
                            self.db.event("-", "PROTECTED", f"{pos.symbol} GTT modified {pos.gtt_id}")
                            return True
                        pos.gtt_id = old_gtt
                except Exception as e:
                    pos.gtt_id = old_gtt
                    self.db.event("-", "PROTECTION_MODIFY_ERROR", f"{pos.symbol}: {e}")
            new_gtt = None
            try:
                new_gtt = self.broker.place_exit_orders(pos)
                pos.gtt_id = new_gtt
            except Exception as e:
                pos.gtt_id = old_gtt
                self.db.event("-", "PROTECTION_ERROR", f"{pos.symbol}: {e}")
            if new_gtt and self.broker.exit_protection_ok(pos):
                if old_gtt and old_gtt != new_gtt:
                    lingering = self._cancel_and_verify_gtt_ref(pos, old_gtt)
                    if lingering:
                        merged = list(dict.fromkeys([*(pos.pending_cancel_gtts or []), *lingering]))
                        pos.pending_cancel_gtts = merged
                        self.reconcile_ok = False
                        self.db.event("-", "GTT_CANCEL_UNCONFIRMED", f"{pos.symbol}: {lingering}")
                        self.alert(f"{pos.symbol}: superseded GTT {lingering} FAILED TO CANCEL after placing "
                                   f"{new_gtt} - duplicate sell risk! Blocking new entries & retrying every minute.",
                                   "CRITICAL")
                pos.protected = True
                self.state.save()
                self.db.event("-", "PROTECTED", f"{pos.symbol} GTT {pos.gtt_id}")
                return True
            if new_gtt and new_gtt != old_gtt:
                lingering_new = self._cancel_and_verify_gtt_ref(pos, new_gtt)
                if lingering_new:
                    merged = list(dict.fromkeys([*(pos.pending_cancel_gtts or []), *lingering_new]))
                    pos.pending_cancel_gtts = merged
                    self.reconcile_ok = False
                    self.db.event("-", "GTT_CLEANUP_UNCONFIRMED", f"{pos.symbol}: {lingering_new}")
            pos.gtt_id = old_gtt
            time.sleep(2)
        if old_gtt:
            pos.gtt_id = old_gtt
            try:
                if self.broker.exit_protection_ok(pos):
                    pos.protected = True
                    self.state.save()
                    return False
            except Exception as e:
                log.warning("Verification of prior GTT %s for %s failed: %s", old_gtt, pos.symbol, e)
        pos.protected = False
        self.state.save()
        policy = CFG.safety.unprotected_policy
        self.db.event("-", "PROTECTION_FAILED", f"{pos.symbol} policy={policy}")
        self.alert(f"{pos.symbol}: broker stop-loss/target NOT confirmed (policy: {policy}). "
                   "The bot's 1-minute checks are the only protection.", "CRITICAL")
        if apply_policy and policy == "exit_now":
            self.close(pos, self.last_px.get(pos.symbol, pos.entry), "UNPROTECTED - emergency exit")
        return False

    def untracked_fills(self) -> list[dict]:
        """Live orders that FILLED but whose shares never made it into (or out of) saved positions."""
        cur = self.db.con.execute(
            "SELECT * FROM orders WHERE mode='live' AND asset='stock' AND status IN "
            "('COMPLETE','CANCELLED','REJECTED') AND COALESCE(filled_qty,0) > COALESCE(tracked_qty,0)")
        cols = [c[0] for c in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]

    def resolve_orders(self):
        """Settle orders whose final state we don't know (startup + every scan)."""
        rc = CFG.risk
        for o in self.untracked_fills():
            filled, tracked, sym = int(o["filled_qty"]), int(o.get("tracked_qty") or 0), o["symbol"]
            delta = filled - tracked
            if o["side"] == "BUY":
                have = self.broker_qty(sym)
                pos = self.state.positions.get(sym)
                if have is not None and have < (pos.qty if pos else 0) + delta:
                    self.alert(f"{sym}: filled BUY not reflected in positions, but broker shows only "
                               f"{have} shares - check the broker app", "CRITICAL")
                    continue
                avg = float(o["avg_price"] or o["expected_price"])
                if pos:
                    pos.entry = round((pos.entry * pos.qty + avg * delta) / (pos.qty + delta), 2)
                    pos.qty += delta
                else:
                    pos = Position(sym, delta, avg, o["created"][:10],
                                   stop_loss=round(avg * (1 - rc.stop_loss_pct / 100), 2),
                                   target=round(avg * (1 + rc.target_pct / 100), 2),
                                   entry_order=o["id"], expected_entry=o["expected_price"] or avg)
                    self.state.positions[sym] = pos
                self.state.save()
                self.mark_tracked(o["id"], delta)
                self.alert(f"Recovered filled BUY not in saved positions: {sym} +{delta} @ {avg:.2f}", "WARNING")
                self.protect(pos)
            else:
                pos = self.state.positions.get(sym)
                if pos and pos.exit_order != o["broker_order_id"]:
                    q = min(delta, pos.qty)
                    self.finalize(pos, float(o["avg_price"] or o["expected_price"]),
                                  "exit recovered after restart", o["expected_price"] or 0, o["id"],
                                  qty=q, remove=q >= pos.qty)
                    if q < pos.qty:
                        pos.qty -= q
                        self.state.save()
                elif not pos:
                    self.mark_tracked(o["id"], delta)    # position already gone - nothing to do
        for o in self.db.unresolved():
            if o["mode"] != "live":
                self.db.update(o["id"], status="FAILED", note="paper order interrupted")
                continue
            boid = o["broker_order_id"]
            if not boid:
                try:
                    boid = self.broker._find(o["symbol"], o["side"], o["qty"], self.db.known_broker_ids())
                except Exception:
                    if o["status"] != "UNKNOWN":
                        self.db.update(o["id"], status="UNKNOWN", note="order book unreachable")
                    continue
                if not boid:
                    self.db.update(o["id"], status="FAILED", note="never reached the broker (verified)")
                    continue
                self.db.update(o["id"], broker_order_id=boid)
            try:
                stt, filled, avg, text = self.broker._status(boid)
            except Exception as e:
                self.db.event(o["id"], "STATUS_ERROR", e)
                continue
            final = {"complete": "COMPLETE", "rejected": "REJECTED", "cancelled": "CANCELLED"}.get(stt)
            if final:
                self.db.update(o["id"], status=final, filled_qty=filled or (o["qty"] if final == "COMPLETE" else 0),
                               avg_price=avg, note=text or "resolved")
                filled = filled or (o["qty"] if final == "COMPLETE" else 0)
            elif o["status"] == "CANCEL_PENDING" and o["side"] == "BUY":
                try:
                    self.broker._cancel(boid)          # ask again
                except Exception as e:
                    log.warning("Retry cancel of BUY %s (broker id %s) failed: %s", o["symbol"], boid, e)
                    self.db.event(o["id"], "CANCEL_RETRY_ERROR", e)
            elif filled:
                self.db.update(o["id"], status="PARTIALLY_FILLED", filled_qty=filled, avg_price=avg)
            tracked = int(o.get("tracked_qty") or 0)
            if o["side"] == "BUY" and filled > tracked:
                delta, sym = filled - tracked, o["symbol"]
                pos = self.state.positions.get(sym)
                if pos:
                    pos.entry = round((pos.entry * pos.qty + avg * delta) / (pos.qty + delta), 2)
                    pos.qty += delta
                    pos.stop_loss = round(pos.entry * (1 - rc.stop_loss_pct / 100), 2)
                    pos.target = round(pos.entry * (1 + rc.target_pct / 100), 2)
                    self.alert(f"{sym}: {delta} more shares filled after cancel request - now {pos.qty}",
                               "WARNING")
                else:
                    pos = Position(sym, delta, avg, o["created"][:10],
                                   stop_loss=round(avg * (1 - rc.stop_loss_pct / 100), 2),
                                   target=round(avg * (1 + rc.target_pct / 100), 2),
                                   entry_order=o["id"], expected_entry=o["expected_price"] or avg)
                    self.state.positions[sym] = pos
                    self.alert(f"Recovered position: {sym} x{delta} @ {avg:.2f}", "WARNING")
                self.state.save()
                self.mark_tracked(o["id"], delta)
                self.protect(pos)
            elif o["side"] == "SELL" and final == "COMPLETE" and filled:
                pos = self.state.positions.get(o["symbol"])
                if pos and pos.exit_order != boid:     # crash before we noted the pending sell
                    self.finalize(pos, avg, "exit recovered after restart", o["expected_price"] or avg,
                                  o["id"], qty=min(filled, pos.qty), remove=filled >= pos.qty)
                    if filled < pos.qty:
                        pos.qty -= filled
                        self.state.save()

    def recover_orders(self):
        self.resolve_orders()

    # ---- entries ------------------------------------------------------------
    def confirm(self, view: dict) -> dict:
        """
        Remember today's views and return what is CONFIRMED - i.e. the same
        for the last `confirm_scans` scans in a row. Protects against whipsaw.
        """
        today = today_ist()
        if not hasattr(self, "view_history"):          # restart: reload today's earlier scans
            self.view_history = []
            for ts, data in self.db.con.execute(
                    "SELECT ts, data FROM snapshots WHERE kind='view' AND ts LIKE ? ORDER BY rowid",
                    (today.isoformat() + "%",)).fetchall():
                v = json.loads(data)
                v["day"] = today
                self.view_history.append(v)
        self.view_history = [v for v in self.view_history if v["day"] == today]
        entry = {"day": today, "time": datetime.now(IST).strftime("%H:%M"),
                 "regime": view["regime"], "allow_stocks": view["allow_stocks"], "score": view["score"]}
        self.view_history.append(entry)
        self.db.snapshot("view", {k: v for k, v in entry.items() if k != "day"})
        n = max(CFG.confirm_scans, 1)
        recent = self.view_history[-n:]
        full = len(recent) == n
        regimes = {v["regime"] for v in recent}
        conf = {
            "regime": recent[-1]["regime"] if full and len(regimes) == 1 else None,
            "stocks": full and all(v["allow_stocks"] for v in recent),
            "trail": " -> ".join(f"{v['time']} {v['regime']}({v['score']:+d})" for v in recent),
        }
        return conf

    def try_entries(self):
        if not self.trading_day():
            return
        view, conf, outcome = None, {"regime": None}, "error"
        try:
            view, conf, outcome = self._try_entries()
        finally:
            if view is not None:
                row = {"time": datetime.now(IST).isoformat(timespec="seconds"),
                       "score": view["score"], "regime": view["regime"],
                       "regime5": view.get("regime5", ""), "confidence": view.get("confidence", ""),
                       "confirmed": conf.get("regime") or "", "outcome": outcome,
                       "categories": json.dumps(view.get("categories", {})),
                       "details": " | ".join(view["lines"])}
                if DECISIONS_FILE.exists() and \
                        DECISIONS_FILE.read_text().split("\n", 1)[0].split(",") != list(row):
                    DECISIONS_FILE.rename(DECISIONS_FILE.with_name(
                        f"{DECISIONS_FILE.stem}_old_{int(time.time())}.csv"))
                pd.DataFrame([row]).to_csv(DECISIONS_FILE, mode="a", index=False,
                                           header=not DECISIONS_FILE.exists())
                self.db.snapshot("decision", {k: v for k, v in row.items() if k != "details"})
                self.db.snapshot("pnl", {"realised_today": self.state.realised_today,
                                         "unrealised_net": self.risk.unrealized_net(),
                                         "realised_total": self.state.realised_total})

    def reconcile(self) -> bool:
        """
        Live: bot positions vs broker holdings (blocks new trades on mismatch), plus
        warnings for unknown open orders, missing GTTs (position marked unprotected),
        and orphan/duplicate GTTs. Result stored in trading.db.
        """
        if not self.broker.live:
            return True
        self.retry_pending_gtt_cancels()
        result = {"ok": True, "mismatch": [], "unknown_orders": [], "missing_gtt": [], "extra_gtt": [],
                  "uncancelled_gtt": []}
        for p in self.state.positions.values():
            if p.pending_cancel_gtts:
                result["uncancelled_gtt"].append(f"{p.symbol}:{p.pending_cancel_gtts}")
                result["ok"] = False
        for p in self.state.positions.values():
            if p.exit_order:
                continue
            have = self.broker_qty(p.symbol)
            if have is None:
                log.error("Broker could not confirm %s quantity - blocking new trades", p.symbol)
                self.db.snapshot("reconcile", {"ok": False, "error": f"{p.symbol} quantity unavailable"})
                return False
            if have < p.qty:
                result["mismatch"].append(f"{p.symbol} (bot {p.qty}, broker {have})")
        try:
            known = self.db.known_broker_ids()
            result["unknown_orders"] = [f"{o['side']} {o['symbol']} x{o['qty']} ({o['status']})"
                                        for o in self.broker.open_orders() if o["id"] not in known]
        except Exception as e:
            log.warning("Open-order check failed: %s", e)
        try:
            active = self.broker.active_gtts()
            ids = {g["id"] for g in active}
            expected = set()
            for p in self.state.positions.values():
                mine = [str(x) for x in (p.gtt_id if isinstance(p.gtt_id, list) else [p.gtt_id]) if x]
                expected |= set(mine)
                if p.protected and (not mine or any(i not in ids for i in mine)):
                    p.protected = False
                    result["missing_gtt"].append(p.symbol)
            per_sym: dict[str, int] = {}
            for g in active:
                if g["id"] not in expected:
                    per_sym[g["symbol"]] = per_sym.get(g["symbol"], 0) + 1
            result["extra_gtt"] = [f"{k} x{v}" for k, v in per_sym.items()]
        except Exception as e:
            log.warning("GTT check failed: %s", e)
        if result["mismatch"]:
            result["ok"] = False
            log.error("POSITION MISMATCH: %s - no new trades until fixed", ", ".join(result["mismatch"]))
        if result["unknown_orders"]:
            self.alert("Open orders not placed by the bot: " + ", ".join(result["unknown_orders"]), "WARNING")
        if result["missing_gtt"]:
            self.state.save()
            self.alert("Broker stop-loss/target missing for: " + ", ".join(result["missing_gtt"]) +
                       " - re-protecting", "CRITICAL")
        if result["extra_gtt"]:
            self.alert("GTTs not tracked by the bot (yours, or duplicates): " + ", ".join(result["extra_gtt"]),
                       "WARNING")
        self.db.snapshot("reconcile", result)
        return result["ok"]

    def recheck_blocks(self):
        """Startup blocks are lifted only when the problem is actually gone."""
        blocks = []
        try:
            self.feed.history(YF["nifty"], "1mo")
        except Exception as e:
            blocks.append(f"price data unreachable ({e})")
        if self.broker.live:
            self.resolve_orders()
            if self.db.unresolved("live"):
                blocks.append(f"{len(self.db.unresolved('live'))} order(s) still unresolved")
            self.reconcile_ok = self.reconcile()
            if not self.reconcile_ok:
                blocks.append("positions do not match broker")
        rc = CFG.risk
        if not (rc.capital > 0 and 0.1 <= rc.risk_per_trade_pct <= 2.0 and rc.daily_loss_limit_pct > 0
                and 0 < rc.stop_loss_pct < rc.target_pct and rc.max_open_risk_pct > 0):
            blocks.append("risk settings missing or invalid")
        if shutil.disk_usage(BASE_DIR).free / 1e6 < 200:
            blocks.append("low disk space")
        self.startup_blocks = blocks
        return blocks

    def _try_entries(self):
        rc, st = CFG.risk, self.state
        data = self.feed.bulk_stocks(get_nifty50_list(), "2y")
        view = market_view(self.feed, data)
        for line in view["lines"]:
            log.info("  market %s", line)
        for h in view["hard_blocks"]:
            log.info("  HARD BLOCK: %s", h)
        conf = self.confirm(view)
        log.info("Market score %+d => %s (%s, confidence %s%%, %s) | last %d scans: %s | confirmed: %s",
                 view["score"], view["regime"], view.get("regime5"), view.get("confidence"),
                 view.get("coverage"), CFG.confirm_scans, conf["trail"], conf["regime"] or "NOT YET")
        self.db.snapshot("freshness", self.feed.fresh)

        # Exits first - never blocked by any safety check
        self.option_flip_exits(conf)

        if self.broker.live:
            self.resolve_orders()
            for p in list(st.positions.values()):     # periodic protection retry
                if not p.protected and not p.exit_order:
                    self.protect(p)
        self.reconcile_ok = self.reconcile()
        if self.startup_blocks:
            self.recheck_blocks()
        if self.startup_blocks:
            for x in self.startup_blocks:
                log.info("  BLOCKED by startup check: %s", x)
            return view, conf, "blocked: startup checks - " + "; ".join(self.startup_blocks)
        checks = pretrade_checks(view, st, self.reconcile_ok, self.risk.unrealized_net())
        self.risk.account_checks()
        failed = [c for c in checks if not c[1]]
        if failed:
            for name, _, detail in failed:
                log.info("  BLOCKED by safety check: %s - %s", name, detail)
            return view, conf, "blocked: " + "; ".join(c[0] for c in failed)

        outcome = []
        opt = self.option_entry(view, conf)
        if opt:
            outcome.append(opt)

        ctx = view.get("intraday") or {}
        if not view["allow_stocks"]:
            log.info("Stocks: buying not allowed now (score %+d, need >= %+d%s)",
                     view["score"], CFG.market.min_score_for_stocks,
                     ", hard block" if view["hard_blocks"] else "")
            return view, conf, "; ".join(outcome) or "no trade: score/hard block"
        if not conf["stocks"]:
            log.info("Stocks: market OK now but not yet for %d scans in a row - waiting to confirm",
                     CFG.confirm_scans)
            return view, conf, "; ".join(outcome) or "waiting for confirmation"
        if CFG.stock_entry_mode == "close":
            if not self.stock_window_open():
                w0, w1 = CFG.stock_entry_window
                return view, conf, "; ".join(outcome) or \
                    f"stocks: entries only {w0:%H:%M}-{w1:%H:%M} (same as backtest)"
        if view.get("sideways"):
            log.info("Stocks: sideways market - breakout strategy avoided")
            return view, conf, "; ".join(outcome) or "no trade: sideways market"
        if ctx.get("trend") == "DOWN" or ctx.get("gap_up_reversal"):
            log.info("Stocks: Nifty falling intraday%s - not buying into weakness",
                     " (gap-up reversal)" if ctx.get("gap_up_reversal") else "")
            return view, conf, "; ".join(outcome) or "no trade: intraday weakness"
        slots = min(rc.max_open_positions - len(st.positions),
                    rc.max_new_trades_per_day - st.trades_today)
        if slots <= 0:
            log.info("No free slots (open=%d, today=%d)", len(st.positions), st.trades_today)
            return view, conf, "; ".join(outcome) or "no free slots"

        signals = [s for s in scan_stocks(self.feed, data)
                   if s["symbol"] not in st.positions and s["symbol"] not in st.exited_today]
        log.info("Signals: %s", [s["symbol"] for s in signals] or "none")

        if self.broker.live and self.available_funds() is None:
            self.alert("Broker funds unavailable - no stock entries this scan", "WARNING")
            return view, conf, "; ".join(outcome) or "no trade: broker funds unavailable"
        bought = 0
        for sig in signals:                      # skipped signals don't use up a slot
            if bought >= slots:
                break
            sym = sig["symbol"]
            try:
                px = self.price(sym)
                drift = abs(px / sig["close"] - 1) * 100
                if drift > CFG.safety.max_entry_drift_pct:
                    log.info("%s: live price %.2f is %.1f%% away from analysed %.2f - skipped",
                             sym, px, drift, sig["close"])
                    continue
                if self.broker.live and CFG.safety.broker_candle_check:
                    try:
                        bc = self.broker.daily_candles(sym)
                        ok_b, _ = check_stock_row(add_indicators(
                            bc, self.feed.history(YF["nifty"], "2y")["Close"]).iloc[-1])
                    except Exception as e:
                        ok_b = None
                        log.info("%s: broker candles unavailable (%s) - Yahoo signal not double-checked",
                                 sym, e)
                    if ok_b is False:
                        log.info("%s: signal NOT confirmed on Angel's own candles - skipped", sym)
                        continue
                qty = position_size(px, self.effective_capital(), vix=view.get("vix"),
                                    atr_pct=sig.get("atr_pct"))
                if qty < 1:
                    log.info("%s: risk budget too small for even 1 share at %.2f - skipped", sym, px)
                    continue
                if self.broker.live and self.live_entries_done() < rc.live_pilot_trades:
                    log.info("%s: live pilot trade %d of %d - buying 1 share only", sym,
                             self.live_entries_done() + 1, rc.live_pilot_trades)
                    qty = 1
                appr = self.risk.approve("stock", sym, px, qty, px * (1 - rc.stop_loss_pct / 100))
                if not appr.ok:
                    log.info("%s: Risk Manager refused - %s", sym, "; ".join(appr.reasons))
                    break
                try:
                    fill = self.execute("stock", sym, "BUY", qty, px, "entry: all filters passed", approval=appr)
                except Exception as exc_buy:
                    if not isinstance(exc_buy, OrderStatusUnknown):
                        from . import governance as _gov
                        _gov.release_risk_reservation(appr.id)
                    raise
                entry, qty = fill["price"], fill["qty"]
                pos = Position(sym, qty, entry, today_ist().isoformat(),
                               stop_loss=round(entry * (1 - rc.stop_loss_pct / 100), 2),
                               target=round(entry * (1 + rc.target_pct / 100), 2),
                               entry_order=fill["order_id"], expected_entry=px)
                st.positions[sym] = pos
                st.trades_today += 1
                st.save()                                   # persisted BEFORE releasing reservation or GTT call
                from . import governance as _gov
                _gov.release_risk_reservation(appr.id)
                self.mark_tracked(fill["order_id"], qty)
                self.protect(pos)
                bought += 1
                outcome.append(f"bought {sym}")
                self.alert(f"BUY {sym} x{qty} @ {entry:.2f} | SL {pos.stop_loss} | TGT {pos.target}")
            except Exception as e:
                if self.entry_failed(sym, e):
                    break
        if not outcome:
            return view, conf, ("signals found but skipped (price moved / size)" if signals
                                else "no stock passed all filters")
        return view, conf, "; ".join(outcome)

    def stock_window_open(self) -> bool:
        """Judged by when the SCAN STARTED, so a slow scan that began at 15:15 still counts."""
        w0, w1 = CFG.stock_entry_window
        return w0 <= (self.scan_started or datetime.now(IST)).time() <= w1

    def entry_failed(self, sym: str, e: Exception) -> bool:
        """Alert on a failed entry. Returns True when no further entries may be tried."""
        if isinstance(e, OrderStatusUnknown):
            self.alert(f"ENTRY {sym}: order status UNKNOWN - {e}. New orders are blocked until "
                       "it is resolved; check the broker app.", "CRITICAL")
            return True
        if isinstance(e, RiskViolation):
            self.alert(f"Entry {sym} refused: {e}", "WARNING")
        else:
            self.alert(f"Entry {sym} failed: {e}", "WARNING")
        return False

    # ---- options (paper only: single legs & 2-leg vertical debit spreads) ---
    def option_flip_exits(self, conf: dict):
        """Exit an open option or debit spread only when the OPPOSITE view is confirmed."""
        for op in list(self.state.options.values()):
            if (op.kind == "CE" and conf["regime"] == "BEARISH") or \
                    (op.kind == "PE" and conf["regime"] == "BULLISH"):
                px, _ = position_option_quote(self.feed, op, date.fromisoformat(op.expiry), op.source)
                if px:
                    self.close_option(op, px, "VIEW FLIPPED (confirmed)")

    def option_entry(self, view: dict, conf: dict):
        oc, st = CFG.options, self.state
        if not oc.enabled:
            return
        if self.broker.live:
            log.info("Options: paper-only in this version - not traded in live mode")
            return
        if st.options:
            log.info("Options: one position already open - no new option trade")
            return
        if st.option_trades_today >= CFG.risk.max_option_trades_per_day:
            log.info("Options: daily option trade limit reached")
            return
        if view["regime"] in ("BULLISH", "BEARISH") and conf["regime"] != view["regime"]:
            log.info("Options: %s now, waiting for %d scans in a row to confirm",
                     view["regime"], CFG.confirm_scans)
            return
        plan = plan_option(self.feed, view, CFG.risk.capital)
        if isinstance(plan, str):
            log.info("Options: %s", plan)
            return
        px, q = plan["fill"], plan["qty"]
        op = OptionPosition(
            plan["kind"], plan["strike"], plan["expiry"].isoformat(),
            plan["lots"], q, px, today_ist().isoformat(), 0, 0, plan["source"],
            short_strike=plan.get("short_strike"),
            structure=plan.get("structure", "SINGLE"),
            long_entry=float(plan.get("long_fill") or px),
            short_entry=float(plan.get("short_fill") or 0.0),
        )
        appr = self.risk.approve("option", op.name, px, q, plan["stop_loss"])
        if not appr.ok:
            log.info("Options: Risk Manager refused - %s", "; ".join(appr.reasons))
            return
        try:
            fill = self.execute("option", op.name, "BUY", q, px, f"entry: {view['regime']} confirmed",
                                approval=appr, paper_price=plan["fill"])
        except Exception:
            from . import governance as _gov
            _gov.release_risk_reservation(appr.id)
            raise
        op.entry, op.entry_order, op.entry_spot = fill["price"], fill["order_id"], plan["spot"]
        op.target, op.stop_loss = plan["target"], plan["stop_loss"]
        st.options[op.name] = op
        st.option_trades_today += 1
        st.save()
        from . import governance as _gov
        _gov.release_risk_reservation(appr.id)
        self.alert(f"[PAPER] BUY {op.name} x{op.qty} @ {op.entry:.2f} [{op.source}] | "
                   f"SL {op.stop_loss} | TGT {op.target} | {plan.get('liquidity')}")
        return f"bought {op.name}"

    def close_option(self, op: OptionPosition, px: float, reason: str):
        st = self.state
        exp = date.fromisoformat(op.expiry)
        exit_net, l_out, s_out = position_option_exit_fill(self.feed, op, exp, px)
        fill = self.execute("option", op.name, "SELL", op.qty, px, f"exit: {reason}", paper_price=exit_net)
        price = fill["price"]
        gross = (price - op.entry) * op.qty
        if op.short_strike:
            costs = spread_trade_costs(op.long_entry or op.entry, op.short_entry, l_out, s_out, op.qty)
        else:
            costs = trade_costs("option", op.entry * op.qty, price * op.qty)
        net = gross - costs
        st.realised_today += net
        st.realised_total += net
        st.options.pop(op.name, None)
        self.last_px.pop(op.name, None)
        st.save()
        log_trade({"symbol": op.name, "asset": "option", "qty": op.qty, "entry": op.entry,
                   "entry_date": op.entry_date, "exit": round(price, 2),
                   "exit_time": datetime.now(IST).isoformat(timespec="seconds"),
                   "reason": reason + " [SIMULATED - not predictive of real fills]",
                   "gross_pnl": round(gross, 2), "costs": costs, "pnl": round(net, 2),
                   "pnl_pct": round(net / max(op.entry * op.qty, 1e-6) * 100, 2),
                   "exit_slippage": round((price / max(px, 0.05) - 1) * 100, 3),
                   "entry_order": op.entry_order, "exit_order": fill["order_id"]})
        self.alert(f"[PAPER] SELL {op.name} @ {price:.2f} ({reason}) net P&L Rs {net:+,.0f} "
                   f"(charges Rs {costs:,.0f})")

    def monitor_options(self):
        """Exit checks never stop because a quote is missing: Nifty-based, time and expiry exits
        still run, priced by estimate if the NSE quote is unavailable (across both legs for spreads)."""
        oc = CFG.options
        breach = None
        if oc.close_on_daily_limit and self.state.options:
            try:
                from . import governance as _gov
                from . import dashboard as _dash
                other_day = _gov.RISK_BUDGET.non_swing_net_today_rs(getattr(_dash, "_ACTIVE_SCALP", None))
                day = self.state.realised_today + other_day + min(0.0, self.unrealized())
                limit = CFG.risk.capital * CFG.risk.daily_loss_limit_pct / 100
                if day <= -limit:
                    breach = f"DAILY LOSS LIMIT: today {day:+,.0f} incl. open (limit -{limit:,.0f})"
            except Exception as e:
                log.info("daily-limit check skipped: %s", e)
        for op in list(self.state.options.values()):
            exp = date.fromisoformat(op.expiry)
            px, estimated = None, False
            try:
                px, _ = position_option_quote(self.feed, op, exp, op.source)
            except Exception as e:
                log.warning("Option price %s failed: %s", op.name, e)
            if not px:
                try:
                    px, _ = position_option_quote(self.feed, op, exp, None)   # estimate across leg(s)
                    estimated = True
                except Exception as e:
                    self.price_failed(op.name, e)
                    px = None
            if px:
                self._px_fail.pop(op.name, None)
                self.last_px[op.name] = px
            reason = None
            if oc.exit_basis == "underlying" and op.entry_spot:
                try:
                    spot = self.feed.spot(YF["nifty"])
                    move = (spot / op.entry_spot - 1) * 100 * (1 if op.kind == "CE" else -1)
                    if move <= -oc.underlying_stop_pct:
                        reason = f"STOP: Nifty {move:+.2f}% against"
                    elif move >= oc.underlying_target_pct:
                        reason = f"TARGET: Nifty {move:+.2f}% in favour"
                except Exception as e:
                    self.price_failed("NIFTY spot", e)
                if not reason and px and not estimated and px <= op.entry * (1 - oc.premium_hard_stop_pct / 100):
                    reason = f"PREMIUM HARD STOP -{oc.premium_hard_stop_pct:.0f}%"
            elif px and (not estimated or op.source == "estimate"):
                if px >= op.target:
                    reason = f"TARGET +{oc.target_pct:.0f}%"
                elif px <= op.stop_loss:
                    reason = f"STOPLOSS -{oc.stop_loss_pct:.0f}%"
            if not reason and breach:
                reason = breach
            if not reason and oc.max_hold_days and self.trading_days_held(op.entry_date) >= oc.max_hold_days:
                reason = f"TIME {oc.max_hold_days} trading days (theta)"
            if not reason and (exp - datetime.now(IST).date()).days <= oc.exit_days_before_expiry:
                reason = "NEAR EXPIRY"
            if reason:
                if not px:
                    self.alert(f"{op.name}: exit due ({reason}) but no price at all - will retry", "CRITICAL")
                    continue
                self.close_option(op, px, reason + (" (priced by estimate - NSE quote missing)" if estimated else ""))

    # ---- exits --------------------------------------------------------------
    def close(self, pos: Position, px: float, reason: str):
        """Exit a stock. The position is removed only after the sale is CONFIRMED."""
        st, sc = self.state, CFG.safety
        if pos.exit_order:                       # a sell is already working - never send another
            return self.check_pending_exit(pos, px)
        if not self.broker.live:
            return self._sell(pos, px, reason)

        # 1) cancel the GTT leg(s) and CONFIRM their state before doing anything else
        self.broker.cancel_exit_orders(pos)
        try:
            states = self.broker.gtt_states(pos)
        except Exception as e:
            log.warning("%s: GTT state unreadable after cancel (%s) - retry next minute", pos.symbol, e)
            return
        triggered = any(x in self.broker.TRIGGERED for x in states)
        if any(x in self.broker.ARMED for x in states):
            log.warning("%s: GTT cancel not confirmed yet - retry next minute", pos.symbol)
            return

        # 2) a GTT-triggered or manual sell may already be at the broker - never double-sell
        if self._adopt_broker_sell(pos, px):
            return
        if triggered:
            n = self._trig_wait[pos.symbol] = self._trig_wait.get(pos.symbol, 0) + 1
            if n < sc.triggered_wait_checks:
                log.info("%s: GTT triggered - waiting for its order (%d/%d)", pos.symbol, n,
                         sc.triggered_wait_checks)
                return
            self._trig_wait.pop(pos.symbol, None)
            self.alert(f"{pos.symbol}: GTT triggered but no sell appeared - its order likely failed. "
                       "Re-protecting.", "CRITICAL")
            self.protect(pos)
            return
        self._trig_wait.pop(pos.symbol, None)

        # 3) shares gone with no sell visible? only after several consistent checks
        have = self.broker_qty(pos.symbol)
        if have is not None and have < pos.qty:
            n = self._gone[pos.symbol] = self._gone.get(pos.symbol, 0) + 1
            if n < sc.gone_checks:
                log.warning("%s: broker shows %d of %d shares (%d/%d) - waiting before concluding",
                            pos.symbol, have, pos.qty, n, sc.gone_checks)
                return
            self._gone.pop(pos.symbol, None)
            price = self.broker.last_sell_price(pos.symbol)
            oid = self.db.new_order("live", "stock", pos.symbol, "SELL", pos.qty - have, px, "exit: outside bot")
            self.db.update(oid, status="UNKNOWN", note="shares gone, no sell order found")
            self.alert(f"{pos.symbol}: {pos.qty - have} shares no longer in your account and no sell found - "
                       f"recorded with {'broker' if price else 'ESTIMATED'} price", "CRITICAL")
            q = pos.qty - have
            self.finalize(pos, price or px, "SOLD OUTSIDE BOT" + ("" if price else " (price est.)"), px, oid,
                          qty=q, remove=have == 0)
            if have:
                pos.qty = have
                st.save()
            return
        self._gone.pop(pos.symbol, None)
        if reason == "GTT":
            return
        # 4) final re-check right before sending (closes the race window)
        if self._adopt_broker_sell(pos, px):
            return
        self._sell(pos, px, reason)

    def _adopt_broker_sell(self, pos: Position, px: float) -> bool:
        """True if a broker-side sell exists (adopted as pending, or recorded as filled)."""
        try:
            ext = self.broker.external_sells(pos.symbol, self.db.known_broker_ids())
        except Exception as e:
            log.warning("%s: order book unreadable (%s) - not selling this minute", pos.symbol, e)
            return True
        working = [e for e in ext if e["status"] not in ("complete", "rejected", "cancelled")]
        done = [e for e in ext if e["status"] == "complete" and e["filled"] > 0]
        if working:
            oid = self.db.new_order("live", "stock", pos.symbol, "SELL", pos.qty, px,
                                    "exit: adopted broker-side sell (GTT/manual)")
            self.db.update(oid, status="SUBMITTED", broker_order_id=working[0]["id"])
            self.db.update(oid, status="OPEN")
            pos.exit_order, pos.exit_since = working[0]["id"], time.time()
            self.state.save()
            self.alert(f"{pos.symbol}: broker-side sell {working[0]['id']} is working - waiting for it. "
                       f"Its other GTT leg is cancelled, so the BOT now watches the stop {pos.stop_loss} "
                       "every minute.", "WARNING")
            return True
        if done:
            filled = sum(e["filled"] for e in done)
            avg = sum(e["filled"] * e["avg"] for e in done) / filled
            q = min(filled, pos.qty)
            oid = self.db.new_order("live", "stock", pos.symbol, "SELL", q, px,
                                    "exit: executed at broker (GTT/manual)")
            self.db.update(oid, status="SUBMITTED", broker_order_id=done[0]["id"])
            self.db.update(oid, status="COMPLETE", filled_qty=q, avg_price=avg)
            self.finalize(pos, avg, "GTT at broker" + ("" if q >= pos.qty else " (partial)"), px, oid,
                          qty=q, remove=q >= pos.qty)
            if q < pos.qty:
                pos.qty -= q
                self.state.save()
                self.protect(pos)                   # remaining shares must stay protected
            return True
        return False

    def _sell(self, pos: Position, px: float, reason: str):
        st = self.state
        try:
            fill = self.execute("stock", pos.symbol, "SELL", pos.qty, px, f"exit: {reason}")
        except PendingExit as e:
            pos.exit_order, pos.exit_since = e.broker_order_id, time.time()
            st.save()
            self.alert(f"{pos.symbol}: sell sent ({reason}) but not confirmed yet - checking every minute",
                       "WARNING")
            return
        except Exception as e:
            self.alert(f"EXIT FAILED for {pos.symbol} ({reason}): {e} - re-protecting, will retry", "CRITICAL")
            if self.broker.live:
                self.protect(pos, apply_policy=False)   # never leave it naked between attempts
            return
        if fill["qty"] < pos.qty:
            self.finalize(pos, fill["price"], reason + " (partial)", px, fill["order_id"],
                          qty=fill["qty"], remove=False)
            pos.qty -= fill["qty"]
            st.save()
            self.alert(f"{pos.symbol}: only {fill['qty']} sold - {pos.qty} still held, will retry", "WARNING")
            if self.broker.live:
                self.protect(pos, apply_policy=False)
            return
        self.finalize(pos, fill["price"], reason, px, fill["order_id"])

    def check_pending_exit(self, pos: Position, px: float):
        try:
            stt, filled, avg, text = self.broker._status(pos.exit_order)
        except Exception as e:
            log.warning("%s: pending sell status unreadable (%s)", pos.symbol, e)
            return
        row = self.db.by_broker_id(pos.exit_order)
        if stt == "complete":
            got = filled or pos.qty
            if row:
                self.db.update(row["id"], status="COMPLETE", filled_qty=got, avg_price=avg)
            boid, pos.exit_order = pos.exit_order, ""
            self.finalize(pos, avg or px, "exit confirmed" + ("" if got >= pos.qty else " (partial)"), px,
                          row["id"] if row else boid, qty=min(got, pos.qty), remove=got >= pos.qty)
            if got < pos.qty:
                pos.qty -= got
                self.state.save()
                self.protect(pos)
        elif stt in ("rejected", "cancelled"):
            if row:
                self.db.update(row["id"], status=stt.upper(), filled_qty=filled, note=text)
            pos.exit_order = ""
            if filled:
                self.finalize(pos, avg or px, f"exit partial before {stt}", px, row["id"] if row else "",
                              qty=filled, remove=filled >= pos.qty)
                pos.qty -= min(filled, pos.qty)
            self.state.save()
            if pos.symbol in self.state.positions and px <= pos.stop_loss:
                self.alert(f"{pos.symbol}: sell {stt} ({text}) with price below stop - selling at market",
                           "CRITICAL")
                self.close(pos, px, "STOPLOSS (market, after unfilled sell)")
            elif pos.symbol in self.state.positions:
                self.alert(f"{pos.symbol}: sell {stt} ({text}) - re-protecting, will try again", "CRITICAL")
                self.protect(pos, apply_policy=False)
        else:
            if filled and row and filled != (row.get("filled_qty") or 0):
                self.db.update(row["id"], status="PARTIALLY_FILLED", filled_qty=filled, avg_price=avg)
            age = time.time() - (pos.exit_since or time.time())
            gtt_limit_floor = pos.stop_loss * (1.0 - max(0.5, float(getattr(CFG.safety, "sl_gtt_buffer_pct", 2.5))) / 100.0)
            gapped_below_limit = px < gtt_limit_floor
            if gapped_below_limit or (px <= pos.stop_loss and age > CFG.safety.stop_breach_grace_sec):
                # Immediate cancel + market exit if price gapped below the GTT limit price, or after grace period
                why_gap = f"gapped below GTT limit {gtt_limit_floor:.2f}" if gapped_below_limit else f"unfilled for {age:.0f}s below stop {pos.stop_loss}"
                self.alert(f"{pos.symbol}: sell {pos.exit_order} ({why_gap} at {px:.2f}) - "
                           "cancelling limit and selling at market", "CRITICAL")
                try:
                    self.broker._cancel(pos.exit_order)
                    if row:
                        self.db.update(row["id"], status="CANCEL_PENDING", note="stale/gap sell cancelled")
                except Exception as e:
                    log.warning("Cancel of stale sell failed: %s", e)

    def finalize(self, pos: Position, price: float, reason: str, expected_exit: float, exit_oid: str,
                 qty: int | None = None, remove: bool = True):
        st, q = self.state, qty or pos.qty
        gross = (price - pos.entry) * q
        costs = trade_costs("stock", pos.entry * q, price * q)
        net = gross - costs
        st.realised_today += net
        st.realised_total += net
        if remove:
            st.positions.pop(pos.symbol, None)
            st.exited_today.append(pos.symbol)
            self.last_px.pop(pos.symbol, None)
        st.save()
        if exit_oid and self.db.get(exit_oid):
            self.mark_tracked(exit_oid, q)
        log_trade({"symbol": pos.symbol, "asset": "stock", "qty": q, "entry": pos.entry,
                   "entry_date": pos.entry_date, "exit": round(price, 2),
                   "exit_time": datetime.now(IST).isoformat(timespec="seconds"), "reason": reason,
                   "gross_pnl": round(gross, 2), "costs": costs, "pnl": round(net, 2),
                   "pnl_pct": round(net / (pos.entry * q) * 100, 2),
                   "entry_slippage": round((pos.entry / pos.expected_entry - 1) * 100, 3)
                   if pos.expected_entry else "",
                   "exit_slippage": round((price / expected_exit - 1) * 100, 3) if expected_exit else "",
                   "entry_order": pos.entry_order, "exit_order": exit_oid})
        self.alert(f"SELL {pos.symbol} x{q} @ {price:.2f} ({reason}) net P&L Rs {net:+,.0f} "
                   f"(charges Rs {costs:,.0f})")

    def price_failed(self, key: str, err):
        n = self._px_fail[key] = self._px_fail.get(key, 0) + 1
        log.warning("Price %s failed (%d in a row): %s", key, n, err)
        if n == CFG.safety.price_fail_alert:
            self.alert(f"NO PRICE for held position {key} for {n} checks in a row - the bot cannot "
                       f"run its exits ({'broker GTT still active if protected' if self.broker.live else 'paper'}). "
                       "Check your internet / data feed.", "CRITICAL")

    def breakeven_stop(self, pos: Position) -> float:
        """Entry plus round-trip charges per share, rounded UP to the 0.05 tick."""
        per_share = trade_costs("stock", pos.entry * pos.qty, pos.entry * pos.qty) / max(pos.qty, 1)
        return math.ceil((pos.entry + per_share) / 0.05) * 0.05

    def realtime_price(self, symbol: str) -> float:
        """Real-time equity price for gap-down sweeps and exit checks:
        uses injected price_fn, live broker LTP in live mode, or live NSE equity quote in paper mode."""
        if self.price_fn is not None:
            return float(self.price_fn(symbol))
        if self.broker.live:
            return self.broker.ltp(symbol)
        return self.feed.realtime_equity_price(symbol)

    def opening_gap_stop_check(self, now: datetime | None = None) -> list[str]:
        """9:15 AM opening gap-down sweep: market-sell any held stock that gapped at or below its stop
        using live NSE/broker quotes (not delayed Yahoo) so a resting GTT limit sell never sits stranded."""
        now = now or datetime.now(IST)
        exited = []
        for pos in list(self.state.positions.values()):
            try:
                px = self.realtime_price(pos.symbol)
            except Exception as e:
                self.price_failed(pos.symbol, e)
                continue
            self._px_fail.pop(pos.symbol, None)
            self.last_px[pos.symbol] = px
            if pos.exit_order:
                self.check_pending_exit(pos, px)
                continue
            if px <= pos.stop_loss:
                self.alert(f"{pos.symbol}: opened/gapped at {px:.2f} <= stop {pos.stop_loss:.2f} - "
                           "cancelling GTTs and market-selling immediately", "CRITICAL")
                self.close(pos, px, "OPENING GAP-DOWN STOP (market)")
                exited.append(pos.symbol)
        return exited

    def monitor(self):
        rc = CFG.risk
        if self.broker.live:
            self.retry_pending_gtt_cancels()
        for pos in list(self.state.positions.values()):
            try:
                px = self.price(pos.symbol)
            except Exception as e:
                self.price_failed(pos.symbol, e)
                continue
            self._px_fail.pop(pos.symbol, None)
            self.last_px[pos.symbol] = px
            if pos.exit_order:
                self.check_pending_exit(pos, px)
                continue
            if self.broker.live and self.broker.exit_triggered(pos):
                self.close(pos, px, "GTT")
                continue
            if px >= pos.target:
                self.close(pos, px, "TARGET +%.0f%%" % rc.target_pct)
                continue
            if px <= pos.stop_loss:
                self.close(pos, px, "STOPLOSS" if not pos.breakeven_done else "BREAKEVEN STOP")
                continue
            if (rc.breakeven_trigger_pct and not pos.breakeven_done
                    and px >= pos.entry * (1 + rc.breakeven_trigger_pct / 100)):
                old = pos.stop_loss
                pos.stop_loss = round(self.breakeven_stop(pos), 2)
                if self.protect(pos, apply_policy=False):        # only once the broker confirms
                    pos.breakeven_done = True
                    self.state.save()
                    log.info("%s: +%.0f%% reached, stop moved to %.2f (entry + charges)",
                             pos.symbol, rc.breakeven_trigger_pct, pos.stop_loss)
                else:
                    pos.stop_loss = old
                    if not pos.protected:
                        self.protect(pos, apply_policy=False)   # restore only if old GTT wasn't preserved
                    self.state.save()
                    self.alert(f"{pos.symbol}: break-even move not confirmed - kept stop at {old}", "WARNING")
            held = self.trading_days_held(pos.entry_date)
            if rc.max_holding_days and held >= rc.max_holding_days:
                self.close(pos, px, f"TIME {held} trading days")
            elif self.broker.live and not pos.protected and pos.symbol in self.state.positions:
                sc = CFG.safety
                same_day = pos.entry_date == today_ist().isoformat()
                if same_day and sc.same_day_unprotected_policy == "keep_and_alert" and \
                        datetime.now(IST).time() >= sc.protection_deadline:
                    if pos.symbol not in self._sameday_alerted:
                        self._sameday_alerted.add(pos.symbol)
                        self.alert(f"{pos.symbol}: bought today, broker stop/target NOT confirmed (same-day "
                                   "shares may not accept GTTs). KEPT overnight; re-protected at next start. "
                                   "Check the Angel app.", "CRITICAL")
                elif sc.unprotected_policy == "exit_before_close" and \
                        datetime.now(IST).time() >= sc.protection_deadline:
                    self.close(pos, px, "UNPROTECTED at close - emergency exit policy")
                elif time.time() - self._protect_try.get(pos.symbol, 0) > 900:
                    self._protect_try[pos.symbol] = time.time()
                    self.protect(pos)

    # ---- startup / recovery / end of day ---------------------------------------
    def startup_checks(self) -> list[str]:
        """Pre-market validation. Anything found here BLOCKS new entries until fixed."""
        rc = CFG.risk
        mode = "LIVE" if self.broker.live else "PAPER"
        self.db.event("-", "STARTUP", f"{mode} capital={rc.capital} risk={rc.risk_per_trade_pct}%")
        blocks = self.recheck_blocks()
        if self.broker.live:
            for p in self.state.positions.values():
                if not self.broker.exit_protection_ok(p):
                    p.protected = False
                    self.protect(p)
            try:
                h = self.broker.holdings() or {}
                extra = [s for s in h if s in get_nifty50_list() and s not in self.state.positions and h[s] > 0]
                if extra:
                    log.info("Holdings not managed by the bot (left alone): %s", ", ".join(extra))
            except Exception as e:
                log.warning("Could not inspect unmanaged holdings at startup: %s", e)
        self.risk.account_checks()
        ev = events_outlook()
        if ev:
            self.alert(ev, "WARNING")
        from . import governance as _gov
        hol_warn = _gov.december_holiday_rollover_warning()
        if hol_warn:
            self.alert(hol_warn, "WARNING")
        for x in blocks:
            self.alert(f"Startup check failed: {x} - new entries blocked until fixed", "WARNING")
        log.info("Startup checks: %s", "all passed" if not blocks else f"{len(blocks)} blocking problem(s)")
        return blocks

    def end_of_day(self):
        st, today = self.state, today_ist()
        REPORTS_DIR.mkdir(exist_ok=True)
        lines = [f"Daily report {today:%a %d-%b-%Y} ({'LIVE' if self.broker.live else 'PAPER'})",
                 f"Realised net P&L today : Rs {st.realised_today:+,.0f}",
                 f"Realised net P&L total : Rs {st.realised_total:+,.0f}",
                 f"Entries today          : {st.trades_today} stock, {st.option_trades_today} option",
                 f"Open-position P&L      : Rs {self.unrealized():+,.0f}", "Open positions:"]
        for p in st.positions.values():
            lp = self.last_px.get(p.symbol, p.entry)
            prot = ("broker GTT active" if self.broker.exit_protection_ok(p) else "NO broker GTT") \
                if self.broker.live else "paper"
            lines.append(f"  {p.symbol:<12} x{p.qty} @ {p.entry} now {lp:.2f} SL {p.stop_loss} "
                         f"TGT {p.target} [{prot}]")
        for o in st.options.values():
            lines.append(f"  {o.name:<26} x{o.qty} @ {o.entry} now {self.last_px.get(o.name, o.entry):.2f}")
        if not st.positions and not st.options:
            lines.append("  none")
        if DECISIONS_FILE.exists():
            d = pd.read_csv(DECISIONS_FILE)
            d = d[d["time"].astype(str).str.startswith(today.isoformat())]
            if len(d):
                lines.append(f"Scans today: {len(d)}. Outcomes:")
                for k, v in d["outcome"].value_counts().head(6).items():
                    lines.append(f"  {v:>3} x {k}")
        if self.broker.live:
            try:
                oo = self.broker.open_orders()
                if oo:
                    self.alert(f"{len(oo)} order(s) still open at end of day - check the broker app",
                               "CRITICAL")
                    lines.append(f"OPEN ORDERS AT CLOSE: {len(oo)}")
            except Exception as e:
                lines.append(f"Could not check open orders: {e}")
            lines.append("Broker reconciliation: " + ("OK" if self.reconcile() else "MISMATCH"))
        try:
            bk = self.db.backup(BASE_DIR / ("backups_live" if self.broker.live else "backups"))
            lines.append(f"Database backup: {bk.name}")
        except Exception as e:
            lines.append(f"Database backup FAILED: {e}")
        ev = events_outlook()
        if ev:
            lines.append(f"EVENT CALENDAR: {ev}")
            self.alert(ev, "WARNING")
        ok_chain, chain_msg = self.db.verify_chain()
        lines.append(f"Audit chain: {'OK' if ok_chain else 'BROKEN'} - {chain_msg}")
        if not ok_chain:
            self.alert(f"Audit log integrity check FAILED: {chain_msg}", "CRITICAL")
        path = REPORTS_DIR / f"daily_{today.isoformat()}.txt"
        path.write_text("\n".join(lines) + "\n")
        self.db.event("-", "EOD_REPORT", str(path))
        self.alert(f"Day done: net Rs {st.realised_today:+,.0f}, open {len(st.positions) + len(st.options)}. "
                   f"Report: {path.name}")
        self.eod_day = today

    def watch_kill_switch(self):
        if KILL_FILE.exists() and not self.kill_seen:
            self.kill_seen = True
            self.db.event("-", "KILL_SWITCH_ON", KILL_FILE.read_text()[:200])
            cancelled = 0
            if self.broker.live:      # cancel ENTRY orders still working; exits untouched
                for o in self.db.unresolved("live"):
                    if o["side"] == "BUY" and o["broker_order_id"]:
                        try:
                            self.broker._cancel(o["broker_order_id"])
                            self.db.update(o["id"], status="CANCEL_PENDING", note="kill switch")
                            cancelled += 1
                        except Exception as e:
                            self.db.event(o["id"], "CANCEL_ERROR", e)
            self.alert(f"KILL SWITCH ON - no new entries ({cancelled} pending entry order(s) cancelled). "
                       "Stop losses/targets keep working.", "CRITICAL")
        elif not KILL_FILE.exists() and self.kill_seen:
            self.kill_seen = False
            self.alert("Kill switch OFF - entries allowed again")

    # ---- main loop ----------------------------------------------------------
    @staticmethod
    def market_open_now() -> bool:
        now = datetime.now(IST)
        return now.weekday() < 5 and CFG.market_open <= now.time() <= CFG.market_close

    _holidays: set | None = None
    _holidays_loaded = False

    def trading_day(self) -> bool:
        """True on NSE trading days (weekday and not an NSE holiday)."""
        today = today_ist()
        if today.weekday() >= 5:
            return False
        if not self._holidays_loaded:
            self._holidays, self._holidays_loaded = self.feed.nse_holidays(), True
        rebind(KNOWN_HOLIDAYS=self._holidays)
        if self._holidays is not None:
            if today in self._holidays:
                log.info("Today (%s) is an NSE holiday - no trading.", today)
                return False
            return True
        # fallback: Yahoo must have a Nifty candle for today (after 9:30)
        if datetime.now(IST).time() >= dtime(9, 30):
            last_bar = self.feed.history(YF["nifty"], "1mo").index[-1].date()
            if last_bar != today:
                log.info("No Nifty data for today (last %s) - market holiday? No entries.", last_bar)
                return False
        return True

    def _write_heartbeat(self, status: str = "running"):
        try:
            from . import governance as _gov
            hb_path = getattr(_gov, "BOT_HEARTBEAT_FILE", BASE_DIR / "bot_heartbeat.json")
            hb_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "pid": os.getpid(),
                "mode": "LIVE" if self.broker.live else "PAPER",
                "status": status,
                "started_ts": round(float(getattr(self, "_started_ts", time.time())), 3),
                "ts": time.time(),
                "iso": datetime.now(IST).isoformat(timespec="seconds"),
                "open_stocks": len(self.state.positions),
                "open_options": len(self.state.options),
                "realised_today": round(float(self.state.realised_today), 2),
            }
            tmp = hb_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload))
            os.replace(tmp, hb_path)
        except Exception as e:
            log.warning("Could not write bot heartbeat: %s", e)

    def run(self, auto: bool = False):
        mode = "LIVE" if self.broker.live else "PAPER"
        self._started_ts = time.time()
        self._last_beat_t = self._started_ts
        self._write_heartbeat("starting")
        log.info("Bot started (%s mode%s, pid=%d). Ctrl+C to stop.", mode, ", auto" if auto else "", os.getpid())
        if auto and not self.trading_day():
            self._write_heartbeat("stopped")
            log.info("Not a trading day - exiting.")
            return
        self.startup_checks()
        self._last_beat_t = time.time()
        self._write_heartbeat("running")

        def _self_watchdog():
            warned = False
            while not STOP_REQUESTED.wait(15.0):
                lag = time.time() - getattr(self, "_last_beat_t", time.time())
                if self.market_open_now() and lag > 180.0 and not warned:
                    warned = True
                    self.alert(f"WATCHDOG: order bot main loop stalled for {lag:.0f}s in {mode} mode", "CRITICAL")
                elif lag <= 90.0:
                    warned = False

        threading.Thread(target=_self_watchdog, daemon=True, name="bot-watchdog").start()
        log.info("Market %s-%s IST | entries %s-%s every %d min | position checks every %ds",
                 CFG.market_open.strftime("%H:%M"), CFG.market_close.strftime("%H:%M"),
                 CFG.entry_start.strftime("%H:%M"), CFG.entry_end.strftime("%H:%M"),
                 CFG.scan_every_min, CFG.monitor_interval_sec)
        last_slot = None
        gap_checked_day = None
        while not STOP_REQUESTED.is_set():
            try:
                now = datetime.now(IST)
                self._last_beat_t = time.time()
                self._write_heartbeat("running")
                if auto and now.time() >= CFG.auto_stop:
                    log.info("Market closed - auto mode exiting. See you next trading day.")
                    break
                self.state.roll_day()
                self.watch_kill_switch()
                if self.market_open_now():
                    self.broker.ensure_session()
                    if gap_checked_day != now.date() and now.time() >= dtime(9, 15):
                        gap_checked_day = now.date()
                        self.opening_gap_stop_check(now)
                    self.monitor()
                    self.monitor_options()
                    slot, secs = self.scan_slot(now)
                    if (CFG.entry_start <= now.time() <= CFG.entry_end and slot != last_slot
                            and secs >= CFG.scan_delay_sec and not STOP_REQUESTED.is_set()):
                        last_slot = slot
                        if self.trading_day():
                            self.feed._cache.clear()
                            self.scan_started = now        # window checks use THIS time
                            self.try_entries()
                if now.time() >= dtime(15, 31) and self.eod_day != now.date() and now.weekday() < 5 \
                        and (self._holidays is None or now.date() not in self._holidays):
                    self.end_of_day()
                self.sleep_until_next(now)
            except KeyboardInterrupt:
                break
            except Exception as e:
                log.exception("Loop error: %s", e)
                self.sleep_until_next(datetime.now(IST), cap=30)
        self.state.save()
        self._write_heartbeat("stopped")
        log.info("Stopped safely - state saved. Open positions keep their stop loss/target.")

    @staticmethod
    def scan_slot(now: datetime) -> tuple[int, float]:
        """Index of the current 15-min candle since 9:15 and seconds since it closed."""
        mins = (now.hour * 60 + now.minute - (9 * 60 + 15)) * 60 + now.second
        step = CFG.scan_every_min * 60
        return mins // step, mins % step

    def sleep_until_next(self, now: datetime, cap: int | None = None):
        """Sleep to the next minute or the next scan point (candle close + delay), whichever
        is first, in 1-second steps so a stop request is honoured quickly."""
        _, secs = self.scan_slot(now)
        step = CFG.scan_every_min * 60
        to_scan = (CFG.scan_delay_sec - secs) % step or step
        wait = min(CFG.monitor_interval_sec, to_scan, cap or 10 ** 6)
        end = time.time() + max(1, wait)
        while time.time() < end and not STOP_REQUESTED.is_set():
            time.sleep(min(1, end - time.time()))


_LOCK_FD = None          # open lock-file descriptor while this process holds the bot lock


def acquire_lock(live: bool = False):
    """One bot per mode. Uses an OS file lock (flock): released automatically if the process
    dies, immune to PID reuse and check-then-write races. Paper and live use separate locks."""
    global _LOCK_FD
    path = LOCK_FILE.with_name("bot_live.lock" if live else LOCK_FILE.name)
    try:
        import fcntl
    except ImportError:                                  # Windows: OS byte-range lock
        import msvcrt
        fd = os.open(path, os.O_CREAT | os.O_RDWR)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)       # released automatically if we crash
        except OSError:
            os.close(fd)
            sys.exit(f"The bot is already running ({'live' if live else 'paper'}). Not starting a second copy.")
        _LOCK_FD = fd
        rebind(_LOCK_FD=fd)
        return
    fd = os.open(path, os.O_CREAT | os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        other = os.read(fd, 32).decode().strip() or "?"
        os.close(fd)
        sys.exit(f"The bot is already running ({'live' if live else 'paper'}, process {other}). "
                 "Not starting a second copy.")
    os.ftruncate(fd, 0)
    os.write(fd, str(os.getpid()).encode())
    _LOCK_FD = fd                                        # keep open: lock lives with the process
    rebind(_LOCK_FD=fd)


def try_acquire_lock(live: bool = False) -> bool:
    """Like acquire_lock, but returns False instead of exiting when another copy holds it."""
    try:
        acquire_lock(live)
        return True
    except SystemExit:
        return False


__all__ = [_k for _k in list(globals()) if not _k.startswith("__")]
