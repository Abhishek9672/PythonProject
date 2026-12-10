"""Daily NIFTY option 1-minute candle recorder (fake Angel API, temp folder)."""
from __future__ import annotations

import datetime as dt
import tempfile
from pathlib import Path
from unittest import mock

import pandas as pd

from tests.helpers import Base


def _inst(exp: str, strike: int, kind: str, tok: str) -> dict:
    return {"exch_seg": "NFO", "name": "NIFTY", "instrumenttype": "OPTIDX", "symbol": f"NIFTY{exp}{strike}{kind}",
            "token": tok, "expiry": exp, "strike": str(strike * 100), "lotsize": "65"}


INST = [_inst(e, k, t, f"{e}{k}{t}") for e in ("15DEC2026", "22DEC2026") for k in range(25600, 26201, 50) for t in ("CE", "PE")]


class FakeApi:
    def __init__(self) -> None:
        self.calls = []

    def getCandleData(self, p: dict) -> dict:
        self.calls.append(p)
        if p["exchange"] == "NSE":
            return {"status": True, "data": [["2026-12-10T09:15:00+05:30", 25850, 25880, 25790, 25800, 0],
                                             ["2026-12-10T09:16:00+05:30", 25800, 25810, 25720, 25740, 0]]}
        return {"status": True, "data": [["2026-12-10T09:15:00+05:30", 150, 155, 148, 152, 1000]]}


class TestOptionRecorder(Base):
    def test_strikes_cover_day_range_plus_two_and_nearest_expiry(self) -> None:
        from niftybot.option_recorder import pick_contracts
        cs = pick_contracts(INST, dt.date(2026, 12, 10), 25720.0, 25880.0)
        ks = sorted({c["strike"] for c in cs})
        self.assertEqual(ks[0], 25600)            # 25700 - 2 strikes
        self.assertEqual(ks[-1], 26000)           # 25900 + 2 strikes
        self.assertEqual({c["expiry"].isoformat() for c in cs}, {"2026-12-15"})
        self.assertEqual(len(cs), len(ks) * 2)    # CE + PE

    def test_expiry_day_also_records_next_expiry(self) -> None:
        from niftybot.option_recorder import pick_contracts
        cs = pick_contracts(INST, dt.date(2026, 12, 15), 25900.0, 25950.0)
        self.assertEqual({c["expiry"].isoformat() for c in cs}, {"2026-12-15", "2026-12-22"})

    def test_record_day_writes_csv_and_skips_when_present(self) -> None:
        from niftybot import option_recorder as orc
        with tempfile.TemporaryDirectory() as td, mock.patch.object(orc, "OPT_CANDLE_DIR", Path(td)):
            api = FakeApi()
            res = orc.record_day(dt.date(2026, 12, 10), api=api, instruments=INST, sleep_fn=lambda s: None)
            self.assertTrue(res["ok"])
            df = pd.read_csv(Path(td) / "2026-12-10.csv")
            self.assertEqual(list(df.columns), orc.COLS)
            self.assertEqual(len(df), res["contracts"])
            self.assertTrue(set(df["type"]) == {"CE", "PE"})
            n = len(api.calls)
            again = orc.record_day(dt.date(2026, 12, 10), api=api, instruments=INST, sleep_fn=lambda s: None)
            self.assertEqual(again.get("skipped"), "already recorded")
            self.assertEqual(len(api.calls), n)       # no new downloads

    def test_holiday_returns_not_ok(self) -> None:
        from niftybot import option_recorder as orc

        class Empty:
            def getCandleData(self, p):
                return {"status": True, "data": []}

        with tempfile.TemporaryDirectory() as td, mock.patch.object(orc, "OPT_CANDLE_DIR", Path(td)):
            res = orc.record_day(dt.date(2026, 12, 25), api=Empty(), instruments=INST, sleep_fn=lambda s: None)
            self.assertFalse(res["ok"])
