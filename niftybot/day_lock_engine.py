"""Connects the day profit lock (`day_lock.py`) to the running scalp engine.

- Live: P&L is the whole Angel account's NFO intraday P&L (position book, minus estimated charges), read every
  few seconds by a background thread. Every live entry (signal, manual and mirrored practice) is sized to fit
  the day's risk budget; when the lock or the loss cap trips, every live position is closed and live entries stop.
- Paper: the same rules run on the signal/manual paper book, so the behaviour can be watched without real money.
  The research-only practice stream keeps trading on paper either way.
"""
from __future__ import annotations

import threading
import time
from datetime import datetime
from typing import Any

import pandas as pd

from . import day_lock as dl
from .config import IST
from .logs import log


class DayLockMonitor:
    def __init__(self, engine: Any) -> None:
        self.engine = engine
        self._mu = threading.RLock()
        self.state: dl.DayLockState | None = None
        self.decision: dl.Decision | None = None
        self.pnl: dict[str, Any] = {}
        self.settings: dict[str, Any] = dict(dl.DEFAULTS)
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        # The gate is on in production. The test suite builds engines with mock brokers and no reader thread, so it
        # starts off there; tests of the lock itself switch it on.
        from . import config as _c

        self.enforce = not _c.is_test_runner()
        self._alerted: set[str] = set()      # one-off alerts already sent (keys include the day)
        self._started_check_done = False
        self.month: dl.MonthState | None = None
        self.month_decision: dl.MonthDecision | None = None
        self._month_base: tuple[str, float, int] | None = None   # (day, net of the month's finished days, days counted)
        self._edge: list[dict[str, Any]] = []
        self._edge_t = 0.0

    # ---- files -------------------------------------------------------------------------------------------
    @staticmethod
    def _settings_file():
        from . import config as _c

        return _c.BASE_DIR / "day_lock_settings.json"

    @staticmethod
    def _month_file(month: str):
        from . import config as _c

        return _c.BASE_DIR / f"month_lock_{month}.json"

    @staticmethod
    def _state_file(day: Any):
        from . import config as _c

        return _c.BASE_DIR / f"day_lock_{day}.json"

    def _live(self) -> Any:
        return getattr(self.engine.paper, "live_adapter", None)

    def _ensure_state(self, now: datetime) -> dl.DayLockState:
        if self.state is None or self.state.day != str(now.date()):
            self.state = dl.DayLockState.load(self._state_file(now.date()), now.date())
            self.decision = None
        return self.state

    # ---- P&L ---------------------------------------------------------------------------------------------
    def _paper_net(self, now: datetime) -> dict[str, Any]:
        eng = self.engine
        t = eng.paper.trades()
        net = 0.0
        if t is not None and len(t):
            td = t[t["entry_time"].astype(str).str[:10] == str(now.date())]
            if "kind" in td.columns:
                td = td[td["kind"].isin(["signal", "manual"])]
            if "valid" in td.columns and len(td):
                td = td[pd.to_numeric(td["valid"], errors="coerce").fillna(1).astype(int) == 1]
            net = float(pd.to_numeric(td["rs"], errors="coerce").fillna(0.0).sum()) if len(td) else 0.0
        pos = eng.paper.pos
        if pos is not None and pos.get("kind") in ("signal", "manual"):
            try:
                st = eng.paper.status(eng.last_px, float(pos.get("delta", 0.5)), now, persist_disk=False) or {}
                net += float(st.get("rs") or 0.0)
            except Exception as exc:
                log.debug("day lock: paper open P&L unavailable: %s", exc)
        return {"ok": True, "net_rs": round(net, 2), "source": "paper", "age_s": 0.0}

    def read_pnl(self, now: datetime) -> dict[str, Any]:
        ad = self._live()
        if ad is not None and hasattr(ad, "day_pnl"):
            return ad.day_pnl(self.settings)
        return self._paper_net(now)

    def pnl_fresh(self) -> bool:
        p = self.pnl or {}
        return p.get("net_rs") is not None and float(p.get("age_s") or 0.0) <= float(self.settings["max_pnl_age_s"])

    # ---- the loop ----------------------------------------------------------------------------------------
    def tick(self, now: datetime | None = None) -> dl.Decision | None:
        now = now or datetime.now(IST)
        with self._mu:
            self.settings = dl.load_settings(self._settings_file())
            st = self._ensure_state(now)
            pnl = self.read_pnl(now)
            self.pnl = pnl
            if pnl.get("net_rs") is None:
                return self.decision
            if not pnl.get("ok") and float(pnl.get("age_s") or 1e9) > float(self.settings["max_pnl_age_s"]):
                return self.decision           # stale reading: block entries (see entry_check), never flatten on it
            dec = dl.update(st, float(pnl["net_rs"]), now, self.settings, source=str(pnl.get("source") or ""))
            self.decision = dec
            try:
                st.save(self._state_file(now.date()))
            except OSError as exc:
                log.warning("day lock: state not saved: %s", exc)
            mdec = self._month_tick(now, float(pnl["net_rs"])) if str(pnl.get("source") or "") == "broker" else None
        if dec.flatten:
            self.flatten(now, dec.reason)
        elif mdec is not None and mdec.flatten:
            self.flatten(now, mdec.reason)
        self._refresh_edge(now)
        try:
            self.watch(now)
        except Exception as exc:
            log.warning("day lock: watch checks failed: %s", exc)
        return dec

    # ---- month lock ----------------------------------------------------------------------------------------
    def _month_tick(self, now: datetime, today_net: float) -> dl.MonthDecision:
        """Month-to-date real net = finished days of this month (day lock files) + today's broker reading."""
        day, month = str(now.date()), now.strftime("%Y-%m")
        if self._month_base is None or self._month_base[0] != day:
            from . import config as _c

            tot, n = dl.month_net_before(_c.BASE_DIR, now.date())
            self._month_base = (day, tot, n)
        if self.month is None or self.month.month != month:
            self.month = dl.MonthState.load(self._month_file(month), month)
        mdec = dl.month_update(self.month, self._month_base[1] + today_net, now, self.settings)
        self.month_decision = mdec
        try:
            self.month.save(self._month_file(month))
        except OSError as exc:
            log.warning("month lock: state not saved: %s", exc)
        return mdec

    def _refresh_edge(self, now: datetime, every_s: float = 60.0) -> None:
        """Per-playbook edge status for the dashboard (edge_gate.py), refreshed once a minute."""
        if time.monotonic() - self._edge_t < every_s and self._edge:
            return
        self._edge_t = time.monotonic()
        try:
            from . import edge_gate

            self._edge = edge_gate.summary(self.engine.paper.trades(), now)
        except Exception as exc:
            log.warning("edge gate summary unavailable: %s", exc)

    # ---- watch: alerts and the end-of-day flat check ------------------------------------------------------
    FLAT_CHECK_FROM = "15:11"
    FLAT_CHECK_UNTIL = "15:30"

    def _alert_once(self, key: str, msg: str) -> bool:
        if key in self._alerted:
            return False
        self._alerted.add(key)
        log.warning(msg)
        try:
            self.engine._notify_scalp_event(msg, "WARNING")
        except Exception as exc:
            log.warning("day lock: alert not sent: %s", exc)
        return True

    def watch(self, now: datetime) -> None:
        """Live-only checks on every tick: an open position found at start-up, an entry whose outcome is unknown,
        and the 15:11 check that the Angel account is flat (closes the bot's own positions and alerts)."""
        ad = self._live()
        if ad is None:
            return
        day = str(now.date())
        open_qty = int((self.pnl or {}).get("open_qty") or 0)
        if not self._started_check_done and self.pnl.get("net_rs") is not None:
            self._started_check_done = True
            if open_qty > 0:
                self._alert_once(f"{day}:startup", f"SERVER STARTED WITH AN OPEN OPTION POSITION at Angel "
                                                   f"(qty {open_qty}). Check it in the Angel app.")
        for book in (self.engine.paper, self.engine.practice):
            pos = book.pos
            if pos is not None and pos.get("live_entry_unknown"):
                self._alert_once(f"{day}:unknown:{pos.get('entry_time')}",
                                 f"LIVE ENTRY STATUS UNKNOWN ({pos.get('side')} {pos.get('live_tradingsymbol') or ''}). "
                                 "Check the Angel order book.")
        hhmm = now.strftime("%H:%M")
        if self.FLAT_CHECK_FROM <= hhmm < self.FLAT_CHECK_UNTIL and open_qty > 0:
            if self._alert_once(f"{day}:flat", f"15:11 FLAT CHECK: Angel still shows an open option position "
                                               f"(qty {open_qty}). Closing the bot's positions now."):
                self.flatten(now, "15:11 flat check: position still open")
            elif not self.has_open_live_position():
                # Checked again on the next reading: still open at Angel, and nothing the bot tracks is left to close.
                self._alert_once(f"{day}:flat-foreign", "15:11 FLAT CHECK: the open position is not one the bot "
                                                        "is tracking. Square it off in the Angel app.")

    def start(self, interval_s: float = 3.0) -> None:
        if self._thread is not None and self._thread.is_alive():
            return

        def _run() -> None:
            while not self._stop.is_set():
                try:
                    self.tick()
                except Exception as exc:
                    log.warning("day lock tick failed: %s", exc)
                self._stop.wait(interval_s)

        self._stop.clear()
        self._thread = threading.Thread(target=_run, daemon=True, name="day-profit-lock")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    # ---- actions -----------------------------------------------------------------------------------------
    def flatten(self, now: datetime, why: str) -> list[dict]:
        """Close every position the lock governs: all live positions, or the signal/manual paper book in paper."""
        eng = self.engine
        live = self._live() is not None
        closed: list[dict] = []
        for book in (eng.paper, eng.practice):
            pos = book.pos
            if pos is None:
                continue
            if live:
                if not (pos.get("live_opened") or pos.get("live_entry_unknown") or pos.get("sl_order_id")) or pos.get("live_closed"):
                    continue
            elif pos.get("kind") not in ("signal", "manual"):
                continue
            px = float(eng.last_px or pos.get("entry") or 0.0)
            with eng.lock:
                tr = book._pop_close_transition(px, now, "day_lock_stop", float(pos.get("delta", 0.5)),
                                                chain_pub=eng.chain.public() if getattr(eng, "chain", None) is not None else None) \
                    if book.pos is pos else None
            if tr is not None:
                row = book._flush_close_transition(*tr)
                closed.append(row)
        if closed:
            eng.invalidate_today()
        msg = f"DAY LOCK: {why}. Closed {len(closed)} position(s); no new {'live ' if live else ''}entries today."
        log.warning(msg)
        try:
            eng._notify_scalp_event(msg, "WARNING")
        except Exception as exc:
            log.warning("day lock: notification failed: %s", exc)
        return closed

    def has_open_live_position(self) -> bool:
        if self._live() is None:
            return False
        for book in (self.engine.paper, self.engine.practice):
            pos = book.pos
            if pos is not None and (pos.get("live_opened") or pos.get("live_entry_unknown")) and not pos.get("live_closed"):
                return True
        return False

    def _month_public(self) -> dict[str, Any] | None:
        m, md = self.month, self.month_decision
        if m is None:
            return None
        return {
            "month": m.month,
            "net_rs": m.last_net,
            "peak_rs": m.peak_net,
            "floor_rs": m.floor,
            "locked": m.floor is not None,
            "halted": m.halted,
            "reason": (md.reason if md is not None else m.halt_reason) or m.halt_reason,
            "risk_budget_rs": None if md is None or md.risk_budget_rs == float("inf") else round(md.risk_budget_rs, 0),
            "days_counted": (self._month_base or ("", 0.0, 0))[2] + 1,
            "events": m.events[-5:],
        }

    def on_live_close(self, rs: float, now: datetime) -> None:
        with self._mu:
            st = self._ensure_state(now)
            dl.record_closed_trade(st, float(rs), now, self.settings)

    def entry_check(self, risk_per_lot_rs: float, wanted_lots: int, now: datetime, live: bool) -> tuple[int, str]:
        """How many of `wanted_lots` the day lock allows for a new entry, and why when fewer."""
        with self._mu:
            if not self.enforce or not self.settings.get("enabled", True):
                return int(wanted_lots), ""
            if live and not self.pnl_fresh():
                return 0, "real P&L from Angel is not available right now - live entries paused"
            ad = self._live()
            if live and int((self.pnl or {}).get("open_qty") or 0) > 0 and ad is not None \
                    and not ad.has_active_live_position():
                # The account holds a position this bot did not open: another machine, or a manual trade.
                return 0, "the Angel account already has an open option position this bot did not open"
            dec = self.decision
            n, why_n = int(wanted_lots), ""
            if dec is not None:
                why = dl.entry_block_reason(dec)
                if why:
                    return 0, why
                n = dl.lots_within_budget(dec, risk_per_lot_rs, wanted_lots)
                if n < int(wanted_lots):
                    why_n = (f"day risk budget Rs {dec.risk_budget_rs:,.0f} allows {n} lot(s) "
                             f"at Rs {risk_per_lot_rs:,.0f} risk per lot")
            md = self.month_decision
            if live and md is not None:
                if md.halted:
                    return 0, f"stopped for the month: {md.reason}"
                if md.risk_budget_rs != float("inf") and risk_per_lot_rs > 0:
                    n_m = max(0, int(md.risk_budget_rs // float(risk_per_lot_rs)))
                    if n_m < n:
                        n, why_n = n_m, (f"month risk budget Rs {md.risk_budget_rs:,.0f} allows {n_m} lot(s) "
                                         f"at Rs {risk_per_lot_rs:,.0f} risk per lot")
            return n, why_n

    def resume(self, now: datetime | None = None) -> dict[str, Any]:
        """Clear today's stop by hand. The floor and peak stay, so a second fall to the floor stops the day again."""
        now = now or datetime.now(IST)
        with self._mu:
            st = self._ensure_state(now)
            st.halted, st.halt_reason, st.pause_until = False, "", ""
            st.events.append(f"{now:%H:%M} resumed by hand")
            st.save(self._state_file(now.date()))
            self.decision = None
            if self.month is not None and self.month.halted:
                self.month.halted, self.month.halt_reason = False, ""
                self.month.events.append(f"{now:%d-%b %H:%M} month resumed by hand")
                self.month.save(self._month_file(self.month.month))
                self.month_decision = None
        return self.public(now)

    def public(self, now: datetime | None = None) -> dict[str, Any]:
        now = now or datetime.now(IST)
        with self._mu:
            st = self._ensure_state(now)
            dec = self.decision
            return {
                "settings": {k: self.settings[k] for k in dl.SAVED_KEYS},
                "net_rs": (self.pnl or {}).get("net_rs"),
                "gross_rs": (self.pnl or {}).get("gross_rs"),
                "charges_rs": (self.pnl or {}).get("charges_rs"),
                "source": (self.pnl or {}).get("source"),
                "pnl_ok": self.pnl_fresh(),
                "peak_rs": st.peak_net,
                "floor_rs": st.floor,
                "locked": st.floor is not None,
                "halted": st.halted,
                "reason": (dec.reason if dec else st.halt_reason) or "",
                "risk_budget_rs": None if dec is None or dec.risk_budget_rs == float("inf") else round(dec.risk_budget_rs, 0),
                "risk_mult": dec.risk_mult if dec else 1.0,
                "paused_until": st.pause_until,
                "events": st.events[-8:],
                "updated": time.strftime("%H:%M:%S"),
                "month": self._month_public(),
                "edge": list(self._edge),
            }
