"""Edge gate (real money only for playbooks with a positive forward paper record) and the month lock."""
from __future__ import annotations

import json
import tempfile
import threading
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

import pandas as pd
from niftybot import config as _cfg
from niftybot import day_lock as dl
from niftybot import edge_gate, simple_exit
from niftybot.day_lock_engine import DayLockMonitor

IST = _cfg.IST
NOW = datetime(2026, 12, 28, 12, 0, tzinfo=IST)
CFG = {"on": True, "since": "2026-12-14", "window": 40, "min_trades": 20, "k": 1.0, "proven_trades": 40,
       "proven_k": 1.5, "charges_rs": 71.0, "slip_pts": 1.0}


def _trades(playbook: str, rs_per_lot: list[float], lots: int = 5, start: str = "2026-12-14 09:30:00",
            kind: str = "practice") -> pd.DataFrame:
    t0 = pd.Timestamp(start)
    rows = []
    for i, v in enumerate(rs_per_lot):
        et = t0 + pd.Timedelta(hours=i)
        rows.append({"kind": kind, "trigger": playbook, "entry_time": str(et), "exit_time": str(et + pd.Timedelta(minutes=20)),
                     "rs": v * lots, "lots": lots, "valid": 1})
    return pd.DataFrame(rows)


class EdgeGateTests(unittest.TestCase):
    def test_not_enough_record_stays_on_paper(self) -> None:
        v = edge_gate.verdict(_trades("vwap_bounce", [900.0] * 10), "vwap_bounce", NOW, CFG)
        self.assertEqual(v["level"], "paper")
        self.assertIn("10 of 20", v["reason"])

    def test_losing_record_stays_on_paper(self) -> None:
        v = edge_gate.verdict(_trades("orb_breakout", [-300.0, 400.0] * 15), "orb_breakout", NOW, CFG)
        self.assertEqual(v["level"], "paper")
        self.assertLess(v["avg_rs"], 0)                  # +50/lot before costs is negative after Rs 71 + 1 pt

    def test_clear_positive_record_gets_probation_then_proven(self) -> None:
        good = [700.0, 300.0, 500.0, 200.0, 600.0]
        v = edge_gate.verdict(_trades("vwap_bounce", good * 5), "vwap_bounce", NOW, CFG)     # 25 trades
        self.assertEqual(v["level"], "probation")
        v = edge_gate.verdict(_trades("vwap_bounce", good * 9), "vwap_bounce", NOW, CFG)     # 45 trades, last 40 used
        self.assertEqual(v["level"], "proven")
        self.assertEqual(v["n"], 40)

    def test_noisy_small_edge_is_not_trusted(self) -> None:
        noisy = [1500.0, -1300.0] * 15                    # +100/lot average, swings of Rs 1,400
        self.assertEqual(edge_gate.verdict(_trades("x", noisy), "x", NOW, CFG)["level"], "paper")

    def test_only_practice_trades_since_the_start_date_and_closed_count(self) -> None:
        old = _trades("vwap_bounce", [800.0] * 30, start="2026-11-01 09:30:00")
        sig = _trades("vwap_bounce", [800.0] * 30, kind="signal")
        self.assertEqual(edge_gate.record(pd.concat([old, sig]), "vwap_bounce", NOW, CFG), [])
        future = _trades("vwap_bounce", [800.0] * 5, start="2026-12-28 13:00:00")
        self.assertEqual(edge_gate.record(future, "vwap_bounce", NOW, CFG), [])

    def test_costs_are_taken_off_each_trade(self) -> None:
        rec = edge_gate.record(_trades("vwap_bounce", [500.0]), "vwap_bounce", NOW, CFG)
        self.assertAlmostEqual(rec[0], 500.0 - 71.0 - 65.0, delta=0.5)

    def test_gate_off_lets_everything_through(self) -> None:
        self.assertEqual(edge_gate.verdict(None, "x", NOW, {**CFG, "on": False})["level"], "proven")

    def test_summary_lists_every_playbook(self) -> None:
        names = [v["playbook"] for v in edge_gate.summary(None, NOW, CFG)]
        self.assertIn("momentum_impulse", names)
        self.assertEqual(len(names), len(edge_gate.PLAYBOOKS))

    def test_learning_mode_trades_from_day_one_and_drops_clear_losers(self) -> None:
        learn = {**CFG, "mode": "learning"}
        self.assertEqual(edge_gate.verdict(None, "vwap_bounce", NOW, learn)["level"], "probation")
        lose = _trades("orb_breakout", [-400.0, 100.0] * 12)
        v = edge_gate.verdict(lose, "orb_breakout", NOW, learn)
        self.assertEqual(v["level"], "paper")
        self.assertIn("dropped to paper", v["reason"])
        noisy = _trades("x", [1500.0, -1300.0] * 15)          # slightly negative but not clearly: keeps learning
        self.assertEqual(edge_gate.verdict(noisy, "x", NOW, learn)["level"], "probation")
        good = _trades("vwap_bounce", [700.0, 300.0, 500.0, 200.0, 600.0] * 9)
        self.assertEqual(edge_gate.verdict(good, "vwap_bounce", NOW, learn)["level"], "proven")

    def test_every_mode_never_drops_a_playbook(self) -> None:
        every = {**CFG, "mode": "every"}
        lose = _trades("orb_breakout", [-400.0, 100.0] * 12)
        self.assertEqual(edge_gate.verdict(lose, "orb_breakout", NOW, every)["level"], "probation")

    def test_saved_mode_defaults_to_learning_and_follows_the_settings_file(self) -> None:
        with tempfile.TemporaryDirectory() as td, mock.patch.object(_cfg, "BASE_DIR", Path(td)):
            self.assertEqual(edge_gate.settings()["mode"], "learning")
            dl.save_settings(Path(td) / "day_lock_settings.json", {"real_money_mode": "strict"})
            self.assertEqual(edge_gate.settings()["mode"], "strict")
            dl.save_settings(Path(td) / "day_lock_settings.json", {"real_money_mode": "bogus"})
            self.assertEqual(edge_gate.settings()["mode"], "learning")
            self.assertIsNone(dl.settings_change_blocked({"real_money_mode": "strict"}, dl.DEFAULTS, live_position_open=True))

    def test_trial_size_comes_from_the_today_desk_setting(self) -> None:
        with tempfile.TemporaryDirectory() as td, mock.patch.object(_cfg, "BASE_DIR", Path(td)):
            self.assertEqual(edge_gate.probe_lots(), 1)             # no saved settings: live_probe_lots
            dl.save_settings(Path(td) / "day_lock_settings.json", {"lots_until_proven": 3})
            self.assertEqual(edge_gate.probe_lots(), 3)
            dl.save_settings(Path(td) / "day_lock_settings.json", {"lots_until_proven": 9})
            self.assertEqual(edge_gate.probe_lots(), 4)             # capped at 4
            self.assertEqual(dl.validate_settings({**dl.DEFAULTS, "lots_until_proven": "x"})["lots_until_proven"], 1)

    def test_switches_are_off_in_the_test_suite_unless_turned_on(self) -> None:
        self.assertFalse(edge_gate.enforced())
        self.assertFalse(simple_exit.for_paper_practice())
        with mock.patch.object(edge_gate, "ENFORCE", True), mock.patch.object(simple_exit, "PAPER_PRACTICE", True):
            self.assertTrue(edge_gate.enforced())
            self.assertTrue(simple_exit.for_paper_practice())


MS = dl.validate_settings({**dl.DEFAULTS, "month_loss_cap_rs": 3000.0, "month_target_rs": 6000.0, "month_keep_frac": 0.5})


class MonthLockRuleTests(unittest.TestCase):
    def test_loss_cap_stops_the_month(self) -> None:
        st = dl.MonthState(month="2026-12")
        d = dl.month_update(st, -1000, NOW, MS)
        self.assertFalse(d.halted)
        self.assertEqual(d.risk_budget_rs, 2000)
        d = dl.month_update(st, -3100, NOW, MS)
        self.assertTrue(d.halted)
        self.assertTrue(d.flatten)
        self.assertIn("monthly loss cap", d.reason)
        d = dl.month_update(st, 500, NOW, MS)
        self.assertTrue(d.halted)                       # stays stopped for the month
        self.assertFalse(d.flatten)

    def test_profit_lock_keeps_the_target_and_half_above(self) -> None:
        st = dl.MonthState(month="2026-12")
        d = dl.month_update(st, 8000, NOW, MS)
        self.assertEqual(d.floor, 7000)
        self.assertEqual(d.risk_budget_rs, 1000)
        d = dl.month_update(st, 7500, NOW, MS)
        self.assertEqual(d.floor, 7000)                 # never moves down
        d = dl.month_update(st, 6900, NOW, MS)
        self.assertTrue(d.halted)
        self.assertIn("month profit lock", d.reason)

    def test_month_net_comes_from_finished_broker_days(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            for day, net, src in (("2026-12-01", -800, "broker"), ("2026-12-02", 1500, "broker"),
                                  ("2026-12-03", 9999, "paper"), ("2026-11-30", 5000, "broker"),
                                  ("2026-12-28", 400, "broker")):
                (base / f"day_lock_{day}.json").write_text(json.dumps({"day": day, "last_net": net, "last_source": src}))
            (base / "day_lock_settings.json").write_text("{}")
            self.assertEqual(dl.month_net_before(base, NOW.date()), (700.0, 2))

    def test_settings_validate_and_sanity_check(self) -> None:
        s = dl.validate_settings({**dl.DEFAULTS, "month_keep_frac": 3, "month_loss_cap_rs": -5})
        self.assertEqual((s["month_keep_frac"], s["month_loss_cap_rs"]), (1.0, 0.0))
        self.assertIn("typo", dl.check_new_settings({"month_loss_cap_rs": 500000}) or "")
        self.assertIsNotNone(dl.settings_change_blocked({"month_target_rs": 1.0}, MS, live_position_open=True))


class _Book:
    def __init__(self, pos=None):
        self.pos = pos

    def trades(self):
        return pd.DataFrame(columns=["kind", "entry_time", "rs", "valid"])

    def _pop_close_transition(self, price, now, reason, delta=0.5, chain_pub=None):
        pos, self.pos = self.pos, None
        return ({"reason": reason, "rs": 0.0}, pos)

    def _flush_close_transition(self, row, pos):
        return row


class _Adapter:
    def __init__(self, pnl):
        self.pnl = pnl

    def day_pnl(self, settings):
        return dict(self.pnl)

    def has_active_live_position(self):
        return True


class _Engine:
    def __init__(self, adapter):
        self.paper, self.practice = _Book(), _Book()
        self.paper.live_adapter = adapter
        self.lock = threading.Lock()
        self.last_px, self.chain, self.notes = 26000.0, None, []

    def invalidate_today(self):
        pass

    def _notify_scalp_event(self, msg, level="INFO"):
        self.notes.append(msg)


class MonthLockEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.base = Path(self._td.name)
        p = mock.patch.object(_cfg, "BASE_DIR", self.base)
        p.start()
        self.addCleanup(p.stop)
        dl.save_settings(self.base / "day_lock_settings.json",
                         {"daily_loss_cap_rs": 1500, "month_loss_cap_rs": 3000, "month_target_rs": 6000})

    def test_month_loss_cap_blocks_live_entries_after_earlier_losing_days(self) -> None:
        (self.base / "day_lock_2026-12-01.json").write_text(json.dumps({"day": "2026-12-01", "last_net": -1500, "last_source": "broker"}))
        (self.base / "day_lock_2026-12-02.json").write_text(json.dumps({"day": "2026-12-02", "last_net": -1200, "last_source": "broker"}))
        ad = _Adapter({"ok": True, "net_rs": -400.0, "age_s": 0.0, "source": "broker", "open_qty": 0})
        eng = _Engine(ad)
        mon = DayLockMonitor(eng)
        mon.enforce = True
        mon.tick(NOW)
        self.assertTrue(mon.month_decision.halted)       # -1,500 -1,200 -400 = -3,100
        n, why = mon.entry_check(1100.0, 1, NOW, live=True)
        self.assertEqual(n, 0)
        self.assertIn("stopped for the month", why)
        pub = mon.public(NOW)
        self.assertTrue(pub["month"]["halted"])
        self.assertEqual(pub["month"]["net_rs"], -3100)
        self.assertEqual(len(pub["edge"]), len(edge_gate.PLAYBOOKS))

    def test_month_budget_limits_lots(self) -> None:
        (self.base / "day_lock_2026-12-01.json").write_text(json.dumps({"day": "2026-12-01", "last_net": -800, "last_source": "broker"}))
        ad = _Adapter({"ok": True, "net_rs": 0.0, "age_s": 0.0, "source": "broker", "open_qty": 0})
        mon = DayLockMonitor(_Engine(ad))
        mon.enforce = True
        mon.tick(NOW)
        n, why = mon.entry_check(1100.0, 3, NOW, live=True)
        self.assertEqual(n, 1)                          # day allows 1 (1,500 / 1,100), month allows 2 (2,200 / 1,100)
        n, why = mon.entry_check(700.0, 3, NOW, live=True)
        self.assertEqual(n, 2)                          # day allows 2 (1,500 / 700); month 3 (2,200 / 700)
        self.assertIn("day risk budget", why)

    def test_paper_days_do_not_count_and_paper_mode_has_no_month_lock(self) -> None:
        (self.base / "day_lock_2026-12-01.json").write_text(json.dumps({"day": "2026-12-01", "last_net": -9000, "last_source": "paper"}))
        eng = _Engine(None)
        mon = DayLockMonitor(eng)
        mon.enforce = True
        mon.tick(NOW)
        self.assertIsNone(mon.month_decision)

    def test_resume_clears_the_month_stop(self) -> None:
        (self.base / "day_lock_2026-12-01.json").write_text(json.dumps({"day": "2026-12-01", "last_net": -3500, "last_source": "broker"}))
        ad = _Adapter({"ok": True, "net_rs": 0.0, "age_s": 0.0, "source": "broker", "open_qty": 0})
        mon = DayLockMonitor(_Engine(ad))
        mon.enforce = True
        mon.tick(NOW)
        self.assertTrue(mon.month.halted)
        mon.resume(NOW + timedelta(minutes=1))
        self.assertFalse(mon.month.halted)


if __name__ == "__main__":
    unittest.main()
