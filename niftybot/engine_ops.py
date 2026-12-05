"""Bot exit lifecycle, gap-down sweeps, position monitor, startup/EOD checks,
kill-switch watcher, run loop, and single-instance OS file locks."""
from __future__ import annotations

import json
import math
import os
import sys
import threading
import time
from datetime import datetime
from datetime import time as dtime

import pandas as pd

from .config import (
    BASE_DIR,
    CFG,
    DECISIONS_FILE,
    IST,
    KILL_FILE,
    LOCK_FILE,
    REPORTS_DIR,
    YF,
    get_nifty50_list,
    rebind,
    today_ist,
    trade_costs,
)
from .execdb import STOP_REQUESTED, PendingExit
from .logs import log
from .signals import events_outlook
from .state import Position, log_trade


class _BotOpsMixin:
    """Mixin encapsulating stock exit state-machine, startup/EOD checks, and main trading loop."""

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
                now_w = time.time()
                scan_t = float(getattr(self, "_scan_active_ts", 0.0))
                if scan_t > 0.0 and (now_w - scan_t) < 180.0:
                    self._last_beat_t = now_w
                    self._write_heartbeat("scanning")
                lag = now_w - getattr(self, "_last_beat_t", now_w)
                # Point 23: Alert on phone via Telegram if heartbeat hasn't updated for 60s during market hours
                if self.market_open_now() and lag > 60.0 and not warned:
                    warned = True
                    self.alert(f"WATCHDOG: order bot main loop stalled for {lag:.0f}s (> 60s) in {mode} mode — check Mac laptop", "CRITICAL")
                elif lag <= 45.0:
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
                            self._scan_active_ts = time.time()
                            try:
                                self.try_entries()
                            finally:
                                self._scan_active_ts = 0.0
                                self._last_beat_t = time.time()
                                self._write_heartbeat("running")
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
