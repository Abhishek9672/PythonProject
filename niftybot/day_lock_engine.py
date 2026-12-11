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

    # ---- files -------------------------------------------------------------------------------------------
    @staticmethod
    def _settings_file():
        from . import config as _c

        return _c.BASE_DIR / "day_lock_settings.json"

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
        if dec.flatten:
            self.flatten(now, dec.reason)
        return dec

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
            if dec is None:
                return int(wanted_lots), ""
            why = dl.entry_block_reason(dec)
            if why:
                return 0, why
            n = dl.lots_within_budget(dec, risk_per_lot_rs, wanted_lots)
            if n < int(wanted_lots):
                return n, (f"day risk budget Rs {dec.risk_budget_rs:,.0f} allows {n} lot(s) "
                           f"at Rs {risk_per_lot_rs:,.0f} risk per lot")
            return n, ""

    def resume(self, now: datetime | None = None) -> dict[str, Any]:
        """Clear today's stop by hand. The floor and peak stay, so a second fall to the floor stops the day again."""
        now = now or datetime.now(IST)
        with self._mu:
            st = self._ensure_state(now)
            st.halted, st.halt_reason, st.pause_until = False, "", ""
            st.events.append(f"{now:%H:%M} resumed by hand")
            st.save(self._state_file(now.date()))
            self.decision = None
        return self.public(now)

    def public(self, now: datetime | None = None) -> dict[str, Any]:
        now = now or datetime.now(IST)
        with self._mu:
            st = self._ensure_state(now)
            dec = self.decision
            return {
                "settings": {k: self.settings[k] for k in ("enabled", "target_rs", "keep_frac_above", "daily_loss_cap_rs")},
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
            }
