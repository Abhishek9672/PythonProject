"""Day profit lock, real-money daily loss cap and the fast-market guard (unittest, so CI needs no extra package)."""
from __future__ import annotations

import tempfile
import threading
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

import pandas as pd
from niftybot import config as _cfg
from niftybot import day_lock as dl
from niftybot.day_lock_engine import DayLockMonitor

IST = _cfg.IST
T0 = datetime(2026, 12, 14, 9, 30, tzinfo=IST)
S = dl.validate_settings({**dl.DEFAULTS, "target_rs": 3000.0, "keep_frac_above": 0.5, "daily_loss_cap_rs": 1500.0,
                          "giveback_rs": 0.0})


def _at(minutes: float) -> datetime:
    return T0 + timedelta(minutes=minutes)


class TestDayLockRules(unittest.TestCase):
    def test_floor_locks_target_and_only_rises(self) -> None:
        st = dl.DayLockState(day=str(T0.date()))
        d = dl.update(st, 2900, _at(0), S)
        self.assertFalse(d.locked)
        self.assertIsNone(d.floor)
        d = dl.update(st, 3000, _at(1), S)
        self.assertTrue(d.locked)
        self.assertEqual(d.floor, 3000)
        self.assertEqual(d.risk_budget_rs, 0)          # nothing above the floor to risk yet
        d = dl.update(st, 4400, _at(2), S)
        self.assertEqual(d.floor, 3700)                # 3000 + 50% of the 1,400 above the target
        self.assertEqual(d.risk_budget_rs, 700)
        d = dl.update(st, 4000, _at(3), S)
        self.assertEqual(d.floor, 3700)                # the floor never moves down
        self.assertFalse(d.halted)
        d = dl.update(st, 3690, _at(4), S)
        self.assertTrue(d.halted)
        self.assertTrue(d.flatten)
        self.assertIn("profit lock", d.reason)
        d = dl.update(st, 5000, _at(5), S)             # stays stopped for the day
        self.assertTrue(d.halted)
        self.assertFalse(d.flatten)
        self.assertEqual(d.risk_budget_rs, 0)

    def test_daily_loss_cap_stops_the_day_before_target(self) -> None:
        st = dl.DayLockState(day=str(T0.date()))
        d = dl.update(st, -900, _at(0), S)
        self.assertFalse(d.halted)
        self.assertEqual(d.risk_budget_rs, 600)
        d = dl.update(st, -1500, _at(1), S)
        self.assertTrue(d.halted)
        self.assertTrue(d.flatten)
        self.assertIn("loss cap", d.reason)
        self.assertIn("stopped for the day", dl.entry_block_reason(d) or "")

    def test_giveback_halves_risk(self) -> None:
        s = {**S, "giveback_rs": 1000.0}
        st = dl.DayLockState(day=str(T0.date()))
        dl.update(st, 2500, _at(0), s)
        d = dl.update(st, 1400, _at(1), s)             # gave back 1,100 from the 2,500 peak
        self.assertEqual(d.risk_mult, 0.5)
        self.assertAlmostEqual(d.risk_budget_rs, (1400 + 1500) * 0.5)

    def test_losing_streak_pauses_entries(self) -> None:
        st = dl.DayLockState(day=str(T0.date()))
        dl.record_closed_trade(st, -500, _at(0), S)
        dl.record_closed_trade(st, -300, _at(1), S)
        d = dl.update(st, -800, _at(1), S)
        self.assertTrue(d.paused_until)
        self.assertIn("losing streak", dl.entry_block_reason(d) or "")
        d = dl.update(st, -800, _at(12), S)            # the 10-minute pause is over
        self.assertFalse(d.paused_until)
        self.assertIsNone(dl.entry_block_reason(d))

    def test_lots_within_budget(self) -> None:
        d = dl.Decision(0, 0, None, False, False, False, "", 1300.0, 1.0)
        self.assertEqual(dl.lots_within_budget(d, 500.0, 3), 2)
        self.assertEqual(dl.lots_within_budget(d, 1500.0, 3), 0)
        self.assertEqual(dl.lots_within_budget(None, 500.0, 3), 3)

    def test_state_persists_same_day_and_resets_next_day(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "lock.json"
            st = dl.DayLockState(day=str(T0.date()))
            dl.update(st, 3500, _at(0), S)
            st.save(f)
            again = dl.DayLockState.load(f, T0.date())
            self.assertEqual(again.floor, 3250)
            self.assertEqual(again.peak_net, 3500)
            nxt = dl.DayLockState.load(f, (T0 + timedelta(days=1)).date())
            self.assertIsNone(nxt.floor)
            self.assertEqual(nxt.peak_net, 0)

    def test_settings_round_trip_and_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "settings.json"
            out = dl.save_settings(f, {"target_rs": 2500, "keep_frac_above": 7, "daily_loss_cap_rs": -5})
            self.assertEqual(out["target_rs"], 2500)
            self.assertEqual(out["keep_frac_above"], 1.0)
            self.assertEqual(out["daily_loss_cap_rs"], 0.0)
            self.assertEqual(dl.load_settings(f)["target_rs"], 2500)

    def test_trade_after_lock_off_stops_new_entries_once_locked(self) -> None:
        s_off = {**S, "trade_after_lock": False}
        st = dl.DayLockState(day=str(T0.date()))
        d = dl.update(st, 5000, _at(0), s_off)
        self.assertEqual(d.floor, 4000)
        self.assertEqual(d.risk_budget_rs, 0)
        self.assertFalse(d.halted)                     # open trades stay protected by the floor
        self.assertIn("no risk budget", dl.entry_block_reason(d) or "")
        d_on = dl.update(dl.DayLockState(day=str(T0.date())), 5000, _at(0), S)
        self.assertEqual(d_on.risk_budget_rs, 1000)    # switched on: the cushion above the floor can be risked

    def test_settings_sanity_and_mid_trade_guard(self) -> None:
        self.assertIn("typo", dl.check_new_settings({"daily_loss_cap_rs": 150000}) or "")
        self.assertIsNone(dl.check_new_settings({"daily_loss_cap_rs": 3000}))
        cur = dict(S)
        self.assertIsNotNone(dl.settings_change_blocked({"keep_frac_above": 1.0}, cur, live_position_open=True))
        self.assertIsNone(dl.settings_change_blocked({"trade_after_lock": False}, cur, live_position_open=True))
        self.assertIsNone(dl.settings_change_blocked({"keep_frac_above": 1.0}, cur, live_position_open=False))
        self.assertIsNone(dl.settings_change_blocked({"target_rs": cur["target_rs"]}, cur, live_position_open=True))

    def test_trade_after_lock_round_trips_through_the_settings_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "s.json"
            self.assertTrue(dl.load_settings(f)["trade_after_lock"])
            dl.save_settings(f, {"trade_after_lock": False})
            self.assertFalse(dl.load_settings(f)["trade_after_lock"])

    def test_replay_skips_trades_after_stop(self) -> None:
        r = dl.replay([2000, 1500, -600, -800, 500], {"giveback_rs": 0})
        # peak 3,500 -> floor 3,250; -600 takes net to 2,900 -> stop; the last two trades are skipped
        self.assertTrue(r["halted"])
        self.assertEqual((r["trades_taken"], r["trades_skipped"], r["net"]), (3, 2, 2900))


# ---- engine wiring -----------------------------------------------------------------------------------------
class _Book:
    def __init__(self, pos=None, rows=None):
        self.pos = pos
        self._rows = rows or []
        self.closed = []

    def trades(self):
        return pd.DataFrame(self._rows, columns=["kind", "entry_time", "rs", "valid"])

    def status(self, px, delta, now, persist_disk=True):
        return {"rs": float(self.pos.get("_open_rs", 0.0))} if self.pos else None

    def _pop_close_transition(self, price, now, reason, delta=0.5, chain_pub=None):
        pos, self.pos = self.pos, None
        return ({"reason": reason, "rs": 0.0, "side": pos.get("side")}, pos)

    def _flush_close_transition(self, row, pos):
        self.closed.append(row)
        return row


class _Adapter:
    def __init__(self, pnl, own_open=False):
        self.pnl, self.own_open = pnl, own_open

    def day_pnl(self, settings):
        return dict(self.pnl)

    def has_active_live_position(self):
        return self.own_open


class _Engine:
    def __init__(self, paper, practice, adapter=None):
        self.paper, self.practice = paper, practice
        self.paper.live_adapter = adapter
        self.lock = threading.Lock()
        self.last_px = 25000.0
        self.chain = None
        self.notes = []

    def invalidate_today(self):
        pass

    def _notify_scalp_event(self, msg, level="INFO"):
        self.notes.append(msg)


class TestDayLockEngine(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        tmp = Path(self._td.name)
        patcher = mock.patch.object(_cfg, "BASE_DIR", tmp)
        patcher.start()
        self.addCleanup(patcher.stop)
        dl.save_settings(tmp / "day_lock_settings.json", {"target_rs": 3000, "daily_loss_cap_rs": 1500})

    @staticmethod
    def _monitor(eng: _Engine) -> DayLockMonitor:
        mon = DayLockMonitor(eng)
        mon.enforce = True      # the suite switches the gate off for other tests; here it is the thing under test
        return mon

    def test_gate_is_off_in_the_test_suite_unless_switched_on(self) -> None:
        eng = _Engine(_Book(), _Book(), adapter=_Adapter({"ok": False, "age_s": 999.0}))
        mon = DayLockMonitor(eng)
        self.assertFalse(mon.enforce)
        self.assertEqual(mon.entry_check(400.0, 3, _at(0), live=True), (3, ""))

    def test_paper_mode_counts_signal_book_only_and_flattens(self) -> None:
        day = str(T0.date())
        rows = [("signal", f"{day} 09:20:00", 2500.0, 1), ("practice", f"{day} 09:25:00", 9000.0, 1)]
        paper = _Book(pos={"kind": "signal", "side": "CALL", "entry": 25000.0, "_open_rs": 700.0}, rows=rows)
        eng = _Engine(paper, _Book(pos={"kind": "practice", "side": "PUT", "entry": 25000.0}))
        mon = self._monitor(eng)
        d = mon.tick(_at(0))
        self.assertEqual(d.net, 3200)                  # practice research rows are not counted
        self.assertEqual(d.floor, 3100)
        paper.pos["_open_rs"] = 550.0                  # net 3,050 < floor 3,100
        d = mon.tick(_at(1))
        self.assertTrue(d.halted)
        self.assertIsNone(paper.pos)
        self.assertEqual(len(paper.closed), 1)
        self.assertIsNotNone(eng.practice.pos)         # the paper research stream keeps running
        n, why = mon.entry_check(400.0, 2, _at(2), live=False)
        self.assertEqual(n, 0)
        self.assertIn("stopped for the day", why)

    def test_live_mode_uses_broker_pnl_and_closes_only_live_positions(self) -> None:
        ad = _Adapter({"ok": True, "net_rs": -1600.0, "age_s": 0.0, "source": "broker", "open_qty": 65})
        live_pos = {"kind": "practice", "side": "CALL", "entry": 25000.0, "live_opened": True}
        paper_only = {"kind": "signal", "side": "PUT", "entry": 25000.0}
        eng = _Engine(_Book(pos=paper_only), _Book(pos=live_pos), adapter=ad)
        mon = self._monitor(eng)
        d = mon.tick(_at(0))
        self.assertTrue(d.halted)
        self.assertIn("loss cap", d.reason)
        self.assertIsNone(eng.practice.pos)
        self.assertIs(eng.paper.pos, paper_only)

    def test_live_entries_fail_closed_on_stale_pnl_and_foreign_positions(self) -> None:
        ad = _Adapter({"ok": False, "net_rs": 100.0, "age_s": 400.0, "error": "timeout"})
        eng = _Engine(_Book(), _Book(), adapter=ad)
        mon = self._monitor(eng)
        mon.tick(_at(0))
        n, why = mon.entry_check(400.0, 1, _at(0), live=True)
        self.assertEqual(n, 0)
        self.assertIn("not available", why)
        ad.pnl = {"ok": True, "net_rs": 100.0, "age_s": 0.0, "open_qty": 65}
        mon.tick(_at(1))
        n, why = mon.entry_check(400.0, 1, _at(1), live=True)
        self.assertEqual(n, 0)
        self.assertIn("did not open", why)
        ad.own_open, ad.pnl = False, {"ok": True, "net_rs": 100.0, "age_s": 0.0, "open_qty": 0}
        mon.tick(_at(2))
        n, why = mon.entry_check(400.0, 5, _at(2), live=True)
        self.assertEqual(n, 4)                         # budget 1,600 / 400 per lot
        self.assertIn("budget", why)

    def test_resume_keeps_floor(self) -> None:
        ad = _Adapter({"ok": True, "net_rs": 3600.0, "age_s": 0.0, "open_qty": 0})
        eng = _Engine(_Book(), _Book(), adapter=ad)
        mon = self._monitor(eng)
        mon.tick(_at(0))
        ad.pnl = {**ad.pnl, "net_rs": 3200.0}
        self.assertTrue(mon.tick(_at(1)).halted)
        pub = mon.resume(_at(2))
        self.assertFalse(pub["halted"])
        self.assertEqual(pub["floor_rs"], 3300)
        self.assertTrue(mon.tick(_at(3)).halted)       # still below the floor: stops again


    def test_flat_check_at_1511_closes_and_alerts_once(self) -> None:
        ad = _Adapter({"ok": True, "net_rs": 200.0, "age_s": 0.0, "source": "broker", "open_qty": 0})
        live_pos = {"kind": "practice", "side": "CALL", "entry": 25000.0, "live_opened": True}
        eng = _Engine(_Book(), _Book(pos=live_pos), adapter=ad)
        mon = self._monitor(eng)
        mon.tick(_at(0))
        self.assertEqual(eng.notes, [])                # flat at start-up: no alert
        ad.pnl = {**ad.pnl, "open_qty": 65}
        t1511 = T0.replace(hour=15, minute=11)
        mon.tick(t1511)
        self.assertIsNone(eng.practice.pos)            # the bot's own live position is closed
        self.assertTrue(any("FLAT CHECK" in n for n in eng.notes))
        n_before = len(eng.notes)
        mon.tick(t1511 + timedelta(seconds=3))
        self.assertTrue(any("not one the bot" in n for n in eng.notes[n_before:]))   # still open, untracked
        n_mid = len(eng.notes)
        mon.tick(t1511 + timedelta(seconds=6))
        self.assertEqual(len(eng.notes), n_mid)        # each alert goes out once

    def test_alerts_on_startup_with_open_position_and_unknown_entry(self) -> None:
        ad = _Adapter({"ok": True, "net_rs": 0.0, "age_s": 0.0, "source": "broker", "open_qty": 65}, own_open=True)
        pos = {"kind": "practice", "side": "PUT", "entry": 25000.0, "live_entry_unknown": True, "entry_time": "x"}
        eng = _Engine(_Book(), _Book(pos=pos), adapter=ad)
        mon = self._monitor(eng)
        mon.tick(_at(0))
        mon.tick(_at(1))
        self.assertEqual(sum("STARTED WITH AN OPEN" in n for n in eng.notes), 1)
        self.assertEqual(sum("STATUS UNKNOWN" in n for n in eng.notes), 1)
        self.assertTrue(mon.has_open_live_position())

    def test_paper_mode_sends_no_live_alerts(self) -> None:
        eng = _Engine(_Book(), _Book())
        mon = self._monitor(eng)
        mon.tick(T0.replace(hour=15, minute=12))
        self.assertEqual(eng.notes, [])
        self.assertFalse(mon.has_open_live_position())


if __name__ == "__main__":
    unittest.main()
