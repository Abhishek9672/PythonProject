"""The 1m/5m candle cache must read back the same timestamps it wrote (pandas 3 stores microseconds)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from niftybot import history5m as h


class HistoryCacheTests(unittest.TestCase):
    def test_second_load_from_cache_keeps_the_dates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            idx = pd.date_range("2026-12-01 09:15", periods=6000, freq="1min", tz="Asia/Kolkata")
            px = 26000 + np.arange(6000) * 0.1
            pd.DataFrame({"Open": px, "High": px + 1, "Low": px - 1, "Close": px}, index=idx).to_csv(h.hist5_path("^NSEI", folder))
            first = h.hist5_load("^NSEI", folder)
            self.assertTrue((folder / ".fastcache").exists())
            h._HIST_MEM.clear()                       # force the binary cache path
            second = h.hist5_load("^NSEI", folder)
            assert first is not None and second is not None
            self.assertEqual(second.index[0].year, 2026)
            self.assertTrue(first.index.equals(second.index))

    def test_old_cache_without_unit_is_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            idx = pd.date_range("2026-12-01 09:15", periods=6000, freq="1min", tz="Asia/Kolkata")
            px = np.full(6000, 26000.0)
            p = h.hist5_path("^NSEI", folder)
            pd.DataFrame({"Open": px, "High": px, "Low": px, "Close": px}, index=idx).to_csv(p)
            st = p.stat()
            (folder / ".fastcache").mkdir()
            np.savez(folder / ".fastcache" / (p.stem + ".npz"), mtime=st.st_mtime_ns, size=st.st_size,
                     ts=(idx.tz_convert("UTC").asi8 // 1000), vals=np.zeros((6000, 4)))   # microseconds, no unit
            h._HIST_MEM.clear()
            out = h.hist5_load("^NSEI", folder)
            assert out is not None
            self.assertEqual(out.index[0].year, 2026)
            self.assertEqual(float(out["Close"].iloc[0]), 26000.0)


if __name__ == "__main__":
    unittest.main()
