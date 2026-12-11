"""Day profit lock, real-money daily loss cap and the fast-market guard."""
from __future__ import annotations

import threading
from datetime import datetime, timedelta

import pandas as pd
import pytest

from niftybot import config as _cfg
from niftybot import day_lock as dl
from niftybot.day_lock_engine import DayLockMonitor

IST = _cfg.IST
T0 = datetime(2026, 12, 14, 9, 30, tzinfo=IST)
S = dl.validate_settings({**dl.DEFAULTS, "target_rs": 3000.0, "keep_frac_above": 0.5, "daily_loss_cap_rs": 1500.0,
                          "giveback_rs": 0.0})


def _at(minutes: float) -> datetime:
    return T0 + timedelta(minutes=minutes)


def test_floor_locks_target_and_only_rises():
    st = dl.DayLockState(day=str(T0.date()))
    d = dl.update(st, 2900, _at(0), S)
    assert not d.locked and d.floor is None
    d = dl.update(st, 3000, _at(1), S)
    assert d.locked and d.floor == 3000
    assert d.risk_budget_rs == 0          # nothing above the floor to risk yet
    d = dl.update(st, 4400, _at(2), S)
    assert d.floor == 3700                # 3000 + 50% of the 1,400 above the target
    assert d.risk_budget_rs == 700
    d = dl.update(st, 4000, _at(3), S)
    assert d.floor == 3700 and not d.halted   # the floor never moves down
    d = dl.update(st, 3690, _at(4), S)
    assert d.halted and d.flatten and "profit lock" in d.reason
    d = dl.update(st, 5000, _at(5), S)    # stays stopped for the day
    assert d.halted and not d.flatten and d.risk_budget_rs == 0


def test_daily_loss_cap_stops_the_day_before_target():
    st = dl.DayLockState(day=str(T0.date()))
    d = dl.update(st, -900, _at(0), S)
    assert not d.halted and d.risk_budget_rs == 600
    d = dl.update(st, -1500, _at(1), S)
    assert d.halted and d.flatten and "loss cap" in d.reason
    assert dl.entry_block_reason(d) and "stopped for the day" in dl.entry_block_reason(d)


def test_giveback_halves_risk():
    s = {**S, "giveback_rs": 1000.0}
    st = dl.DayLockState(day=str(T0.date()))
    dl.update(st, 2500, _at(0), s)
    d = dl.update(st, 1400, _at(1), s)   # gave back 1,100 from the 2,500 peak
    assert d.risk_mult == 0.5
    assert d.risk_budget_rs == pytest.approx((1400 + 1500) * 0.5)


def test_losing_streak_pauses_entries():
    st = dl.DayLockState(day=str(T0.date()))
    dl.record_closed_trade(st, -500, _at(0), S)
    dl.record_closed_trade(st, -300, _at(1), S)
    d = dl.update(st, -800, _at(1), S)
    assert d.paused_until and "losing streak" in (dl.entry_block_reason(d) or "")
    d = dl.update(st, -800, _at(12), S)   # 10-minute pause is over
    assert not d.paused_until and dl.entry_block_reason(d) is None


def test_lots_within_budget():
    d = dl.Decision(0, 0, None, False, False, False, "", 1300.0, 1.0)
    assert dl.lots_within_budget(d, 500.0, 3) == 2
    assert dl.lots_within_budget(d, 1500.0, 3) == 0
    assert dl.lots_within_budget(None, 500.0, 3) == 3


def test_state_persists_same_day_and_resets_next_day(tmp_path):
    f = tmp_path / "lock.json"
    st = dl.DayLockState(day=str(T0.date()))
    dl.update(st, 3500, _at(0), S)
    st.save(f)
    again = dl.DayLockState.load(f, T0.date())
    assert again.floor == 3250 and again.peak_net == 3500
    nxt = dl.DayLockState.load(f, (T0 + timedelta(days=1)).date())
    assert nxt.floor is None and nxt.peak_net == 0


def test_settings_round_trip_and_bounds(tmp_path):
    f = tmp_path / "settings.json"
    out = dl.save_settings(f, {"target_rs": 2500, "keep_frac_above": 7, "daily_loss_cap_rs": -5})
    assert out["target_rs"] == 2500 and out["keep_frac_above"] == 1.0 and out["daily_loss_cap_rs"] == 0.0
    assert dl.load_settings(f)["target_rs"] == 2500


def test_replay_skips_trades_after_stop():
    r = dl.replay([2000, 1500, -600, -800, 500], {"giveback_rs": 0})
    # peak 3,500 -> floor 3,250; -600 takes net to 2,900 -> stop; the last two trades are skipped
    assert r["halted"] and r["trades_taken"] == 3 and r["trades_skipped"] == 2 and r["net"] == 2900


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


@pytest.fixture()
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(_cfg, "BASE_DIR", tmp_path)
    dl.save_settings(tmp_path / "day_lock_settings.json", {"target_rs": 3000, "daily_loss_cap_rs": 1500})
    return tmp_path


def test_paper_mode_counts_signal_book_only_and_flattens(data_dir):
    day = str(T0.date())
    rows = [("signal", f"{day} 09:20:00", 2500.0, 1), ("practice", f"{day} 09:25:00", 9000.0, 1)]
    paper = _Book(pos={"kind": "signal", "side": "CALL", "entry": 25000.0, "_open_rs": 700.0}, rows=rows)
    eng = _Engine(paper, _Book(pos={"kind": "practice", "side": "PUT", "entry": 25000.0}))
    mon = DayLockMonitor(eng)
    d = mon.tick(_at(0))
    assert d.net == 3200 and d.floor == 3100          # practice research rows are not counted
    paper.pos["_open_rs"] = 550.0                        # net 3,050 < floor 3,100
    d = mon.tick(_at(1))
    assert d.halted and paper.pos is None and len(paper.closed) == 1
    assert eng.practice.pos is not None                  # paper research stream keeps running
    n, why = mon.entry_check(400.0, 2, _at(2), live=False)
    assert n == 0 and "stopped for the day" in why


def test_live_mode_uses_broker_pnl_and_closes_only_live_positions(data_dir):
    ad = _Adapter({"ok": True, "net_rs": -1600.0, "age_s": 0.0, "source": "broker", "open_qty": 65})
    live_pos = {"kind": "practice", "side": "CALL", "entry": 25000.0, "live_opened": True}
    paper_only = {"kind": "signal", "side": "PUT", "entry": 25000.0}
    eng = _Engine(_Book(pos=paper_only), _Book(pos=live_pos), adapter=ad)
    mon = DayLockMonitor(eng)
    d = mon.tick(_at(0))
    assert d.halted and "loss cap" in d.reason
    assert eng.practice.pos is None and eng.paper.pos is paper_only


def test_live_entries_fail_closed_on_stale_pnl_and_foreign_positions(data_dir):
    ad = _Adapter({"ok": False, "net_rs": 100.0, "age_s": 400.0, "error": "timeout"})
    eng = _Engine(_Book(), _Book(), adapter=ad)
    mon = DayLockMonitor(eng)
    mon.tick(_at(0))
    n, why = mon.entry_check(400.0, 1, _at(0), live=True)
    assert n == 0 and "not available" in why
    ad.pnl = {"ok": True, "net_rs": 100.0, "age_s": 0.0, "open_qty": 65}
    mon.tick(_at(1))
    n, why = mon.entry_check(400.0, 1, _at(1), live=True)
    assert n == 0 and "did not open" in why
    ad.own_open, ad.pnl = False, {"ok": True, "net_rs": 100.0, "age_s": 0.0, "open_qty": 0}
    mon.tick(_at(2))
    n, why = mon.entry_check(400.0, 5, _at(2), live=True)
    assert n == 4 and "budget" in why                  # budget 1,600 / 400 per lot


def test_resume_keeps_floor(data_dir):
    ad = _Adapter({"ok": True, "net_rs": 3600.0, "age_s": 0.0, "open_qty": 0})
    eng = _Engine(_Book(), _Book(), adapter=ad)
    mon = DayLockMonitor(eng)
    mon.tick(_at(0))
    ad.pnl = {**ad.pnl, "net_rs": 3200.0}
    assert mon.tick(_at(1)).halted
    pub = mon.resume(_at(2))
    assert not pub["halted"] and pub["floor_rs"] == 3300
    assert mon.tick(_at(3)).halted                      # still below the floor: stops again
