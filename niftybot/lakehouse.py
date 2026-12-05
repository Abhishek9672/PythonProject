"""Parquet + DuckDB analytical lakehouse for candles, trade ledgers, and option-chain telemetry.

Uses explicit imports (no star-imports) and ZSTD-compressed Parquet files queried directly via
embedded in-memory DuckDB connections for sub-millisecond cross-book rollups and chart queries."""
from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import duckdb
import numpy as np
import pandas as pd

from . import config as _cfg

log = logging.getLogger("niftybot.lakehouse")

_LAKE_LOCK = threading.RLock()


def _nb() -> Any:
    import nifty50_bot as nb
    return nb


def parquet_dir() -> Path:
    return Path(_cfg.BASE_DIR) / "parquet"


def _atomic_write_parquet(df: pd.DataFrame, target: Path) -> None:
    """Write Parquet to a unique per-process/per-call temp path before atomic rename so concurrent
    API and worker processes can never clobber the same `.tmp` file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        df.to_parquet(tmp, index=False, compression="zstd")
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _needs_sync(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    if not dst.exists():
        return True
    try:
        return src.stat().st_mtime_ns > dst.stat().st_mtime_ns
    except OSError:
        return True


class ParquetLakehouse:
    """Synchronizes CSV candle/ledger files into columnar Parquet tables and executes DuckDB SQL."""

    def __init__(self, root: Optional[Path] = None) -> None:
        self._explicit_root = root
        self._last_sync_ts: float = 0.0

    @property
    def root(self) -> Path:
        return self._explicit_root if self._explicit_root is not None else parquet_dir()

    def sync_all(self, force: bool = False) -> Dict[str, int]:
        """Incrementally sync trade ledgers and Nifty 1m/5m candle histories into ZSTD Parquet."""
        nb = _nb()

        with _LAKE_LOCK:
            self.root.mkdir(parents=True, exist_ok=True)
            counts: Dict[str, int] = {}

            # 1) Trade ledgers -> Parquet (Point 20: scalp_trades synced directly from SQLite ExecDB)
            scalp_dst = self.root / "scalp_trades.parquet"
            db_path = Path(_cfg.DB_FILE)
            if db_path.exists() and (force or _needs_sync(db_path, scalp_dst)):
                try:
                    df_sc = nb.ScalpPaper.trades(strict=False)
                    if len(df_sc) or not scalp_dst.exists():
                        _atomic_write_parquet(df_sc, scalp_dst)
                    counts["scalp_trades"] = len(df_sc)
                except Exception as exc:
                    log.warning("Parquet sync skipped for SQLite scalp_trades: %s", exc)
            elif scalp_dst.exists():
                try:
                    with duckdb.connect(":memory:") as c_sc:
                        r_sc = c_sc.execute("SELECT COUNT(*) FROM read_parquet(?)", [str(scalp_dst)]).fetchone()
                        counts["scalp_trades"] = int(r_sc[0]) if r_sc else 0
                except Exception:
                    counts["scalp_trades"] = 0

            ledger_sources: List[tuple[str, Path]] = [
                ("m5_trades", Path(nb.M5_TRADES_FILE)),
                ("swing_trades", Path(nb.TRADE_LOG)),
                ("scalp_blocked", Path(nb.S1_BLOCKED_FILE)),
            ]
            con: Optional[duckdb.DuckDBPyConnection] = None
            try:
                for name, src_path in ledger_sources:
                    dst = self.root / f"{name}.parquet"
                    if src_path.exists() and (force or _needs_sync(src_path, dst)):
                        try:
                            df = pd.read_csv(src_path)
                            _atomic_write_parquet(df, dst)
                            counts[name] = len(df)
                        except Exception as exc:
                            log.warning("Parquet sync skipped for %s (%s): %s", name, src_path, exc)
                    elif dst.exists():
                        try:
                            if con is None:
                                con = duckdb.connect(":memory:")
                            row_n = con.execute("SELECT COUNT(*) FROM read_parquet(?)", [str(dst)]).fetchone()
                            counts[name] = int(row_n[0]) if row_n else 0
                        except Exception as exc:
                            log.debug("Parquet count failed for %s: %s", dst, exc)
            finally:
                if con is not None:
                    con.close()

            # 2) Nifty 1m and 5m candle histories -> Parquet
            for tf_name, folder in (("nifty_1m", Path(nb.HIST1_DIR)), ("nifty_5m", Path(nb.HIST5_DIR))):
                csv_p = folder / "NSEI.csv"
                if not csv_p.exists():
                    csv_p = folder / "^NSEI.csv"
                dst_p = self.root / f"{tf_name}.parquet"
                if csv_p.exists() and (force or _needs_sync(csv_p, dst_p)):
                    try:
                        cdf = pd.read_csv(csv_p)
                        time_col = cdf.columns[0]
                        cdf = cdf.rename(columns={time_col: "ts"})
                        _atomic_write_parquet(cdf, dst_p)
                        counts[tf_name] = len(cdf)
                    except Exception as exc:
                        log.warning("Candle Parquet sync skipped for %s: %s", tf_name, exc)

            self._last_sync_ts = time.time()
            return counts

    def query_bars(self, tf: str = "15m", limit: int = 180) -> List[Dict[str, Any]]:
        """Return Lightweight Charts OHLC + session VWAP + EMA20 series via DuckDB + live engine bars."""
        nb = _nb()

        lim = max(10, min(int(limit), 600))
        tf_norm = tf if tf in ("1m", "5m", "15m") else "15m"

        def _resample_ram_1m(bars_src: List[Dict[str, Any]], day_str: str, step_min: int) -> List[Dict[str, Any]]:
            buckets: Dict[int, Dict[str, Any]] = {}
            for b in bars_src:
                hh, mm = (int(x) for x in str(b["t"]).split(":"))
                mins_from_open = (hh * 60 + mm) - (9 * 60 + 15)
                slot = max(0, mins_from_open // step_min)
                s_tot = 9 * 60 + 15 + slot * step_min
                lbl = f"{s_tot // 60:02d}:{s_tot % 60:02d}"
                if slot not in buckets:
                    buckets[slot] = {
                        "label": lbl,
                        "open": float(b["o"]),
                        "high": float(b["h"]),
                        "low": float(b["l"]),
                        "close": float(b["c"]),
                        "day_open": float(b["day_open"]) if b.get("day_open") is not None else float(bars_src[0]["o"]),
                        "prev_close": float(b["prev_close"]) if b.get("prev_close") is not None else None,
                    }
                else:
                    bk = buckets[slot]
                    bk["high"] = max(bk["high"], float(b["h"]))
                    bk["low"] = min(bk["low"], float(b["l"]))
                    bk["close"] = float(b["c"])
            ordered = [buckets[k] for k in sorted(buckets)]
            if not ordered:
                return []
            closes_r = np.array([x["close"] for x in ordered], dtype=float)
            highs_r = np.array([x["high"] for x in ordered], dtype=float)
            lows_r = np.array([x["low"] for x in ordered], dtype=float)
            tp_r = (highs_r + lows_r + closes_r) / 3.0
            vw_r = np.cumsum(tp_r) / (np.arange(len(tp_r)) + 1.0)
            sp_fast_r, sp_slow_r = (8, 21) if step_min >= 15 else ((12, 30) if step_min >= 5 else (20, 50))
            em20_r = pd.Series(closes_r).ewm(span=sp_fast_r, adjust=False).mean().to_numpy()
            em50_r = pd.Series(closes_r).ewm(span=sp_slow_r, adjust=False).mean().to_numpy()
            out_r: List[Dict[str, Any]] = []
            for bk, vw_v, e20_v, e50_v in list(zip(ordered, vw_r, em20_r, em50_r))[-lim:]:
                dt_ist = datetime.strptime(f"{day_str} {bk['label']}", "%Y-%m-%d %H:%M").replace(tzinfo=_cfg.IST)
                px_c = round(bk["close"], 2)
                vw_c = round(float(vw_v), 2)
                em_c = round(float(e20_v), 2)
                reg_c = "UP" if (px_c > vw_c and em_c >= float(e50_v)) else (
                    "DOWN" if (px_c < vw_c and em_c <= float(e50_v)) else "RANGE"
                )
                out_r.append({
                    "time": int(dt_ist.timestamp()) + 19800,
                    "label": bk["label"],
                    "session_date": day_str,
                    "open": round(bk["open"], 2),
                    "high": round(bk["high"], 2),
                    "low": round(bk["low"], 2),
                    "close": px_c,
                    "vwap": vw_c,
                    "ema20": em_c,
                    "regime": reg_c,
                    "day_open": bk["day_open"],
                    "prev_close": bk["prev_close"],
                })
            return out_r

        # Prefer live RAM bars when ScalpEngine / dashboard struct has active session bars
        sc = getattr(nb, "_ACTIVE_SCALP", None)
        if tf_norm in ("1m", "5m", "15m") and sc is not None and getattr(sc, "bars_1m", None):
            day_str = sc.bars_1m_date or str(nb.today_ist())
            if tf_norm in ("5m", "15m"):
                return _resample_ram_1m(sc.bars_1m, day_str, 15 if tf_norm == "15m" else 5)
            out_live: List[Dict[str, Any]] = []
            for b in sc.bars_1m[-lim:]:
                dt_ist = datetime.strptime(f"{day_str} {b['t']}", "%Y-%m-%d %H:%M").replace(tzinfo=_cfg.IST)
                ts_chart = int(dt_ist.timestamp()) + 19800
                out_live.append({
                    "time": ts_chart,
                    "label": str(b["t"]),
                    "session_date": day_str,
                    "open": float(b["o"]),
                    "high": float(b["h"]),
                    "low": float(b["l"]),
                    "close": float(b["c"]),
                    "vwap": float(b["vwap"]) if b.get("vwap") is not None else None,
                    "ema20": float(b["e20"]) if b.get("e20") is not None else None,
                    "regime": str(b.get("regime") or "RANGE"),
                    "day_open": float(b["day_open"]) if b.get("day_open") is not None else None,
                    "prev_close": float(b["prev_close"]) if b.get("prev_close") is not None else None,
                })
            return out_live

        if tf_norm == "5m":
            S = (nb._DASH or {}).get("struct")
            today_bars = (S or {}).get("today") or []
            if today_bars:
                day_s = getattr(sc, "bars_1m_date", None) or ""
                if not day_s:
                    raw_date = str((S or {}).get("date") or "")
                    try:
                        day_s = datetime.strptime(raw_date, "%a %d %b %Y").strftime("%Y-%m-%d")
                    except ValueError:
                        day_s = str(nb.today_ist())
                closes = np.array([float(x["c"]) for x in today_bars], dtype=float)
                highs = np.array([float(x["h"]) for x in today_bars], dtype=float)
                lows = np.array([float(x["l"]) for x in today_bars], dtype=float)
                tp = (highs + lows + closes) / 3.0
                vwap_arr = np.cumsum(tp) / (np.arange(len(tp)) + 1.0)
                ema_arr = pd.Series(closes).ewm(span=12, adjust=False).mean().to_numpy()
                ema50_arr = pd.Series(closes).ewm(span=30, adjust=False).mean().to_numpy()
                day_open_5m = round(float(today_bars[0]["o"]), 2)
                out_5m: List[Dict[str, Any]] = []
                for b, vw, em, em50 in list(zip(today_bars, vwap_arr, ema_arr, ema50_arr))[-lim:]:
                    dt_ist = datetime.strptime(f"{day_s} {b['t']}", "%Y-%m-%d %H:%M").replace(tzinfo=_cfg.IST)
                    px_c = float(b["c"])
                    reg_b = "UP" if (px_c > vw and em >= em50) else ("DOWN" if (px_c < vw and em <= em50) else "RANGE")
                    out_5m.append({
                        "time": int(dt_ist.timestamp()) + 19800,
                        "label": str(b["t"]),
                        "session_date": day_s,
                        "open": float(b["o"]),
                        "high": float(b["h"]),
                        "low": float(b["l"]),
                        "close": px_c,
                        "vwap": round(float(vw), 2),
                        "ema20": round(float(em), 2),
                        "regime": reg_b,
                        "day_open": day_open_5m,
                    })
                return out_5m

        # Fallback: query Parquet lakehouse directly with DuckDB (single latest session so VWAP & time axis stay contiguous)
        if time.time() - self._last_sync_ts > 5.0:
            self.sync_all(force=False)
        base_tf = "5m" if tf_norm in ("5m", "15m") and (self.root / "nifty_5m.parquet").exists() else "1m"
        pq_file = self.root / f"nifty_{base_tf}.parquet"
        if not pq_file.exists():
            pq_file = self.root / "nifty_1m.parquet"
        if not pq_file.exists():
            return []
        con = duckdb.connect(":memory:")
        try:
            q_df = con.execute(
                """
                SELECT ts, Open AS open, High AS high, Low AS low, Close AS close
                FROM (
                    SELECT * FROM read_parquet(?)
                    ORDER BY ts DESC
                    LIMIT ?
                )
                ORDER BY ts ASC
                """,
                [str(pq_file), max(lim * 3, 900)],
            ).df()
        finally:
            con.close()
        if q_df.empty:
            return []
        ts_parsed = pd.to_datetime(q_df["ts"]).map(
            lambda t_obj: t_obj.tz_localize(_cfg.IST) if t_obj.tzinfo is None else t_obj.tz_convert(_cfg.IST)
        )
        q_df = q_df.assign(dt_ist=ts_parsed, day_str=ts_parsed.map(lambda x: str(x.date())))
        latest_day = str(q_df["day_str"].iloc[-1])
        prev_rows = q_df[q_df["day_str"] < latest_day]
        prev_close_val = round(float(prev_rows["close"].iloc[-1]), 2) if len(prev_rows) else None
        day_df = q_df[q_df["day_str"] == latest_day].reset_index(drop=True)
        if tf_norm == "15m" and len(day_df):
            raw_1m_like = [
                {
                    "t": r["dt_ist"].strftime("%H:%M"),
                    "o": float(r["open"]),
                    "h": float(r["high"]),
                    "l": float(r["low"]),
                    "c": float(r["close"]),
                    "day_open": round(float(day_df["open"].iloc[0]), 2),
                    "prev_close": prev_close_val,
                }
                for _, r in day_df.iterrows()
            ]
            return _resample_ram_1m(raw_1m_like, latest_day, 15)
        closes = day_df["close"].to_numpy(float)
        tp = (day_df["high"].to_numpy(float) + day_df["low"].to_numpy(float) + closes) / 3.0
        vwap = np.cumsum(tp) / (np.arange(len(tp)) + 1.0)
        sp_fast_f, sp_slow_f = (12, 30) if tf_norm == "5m" else (20, 50)
        e20 = pd.Series(closes).ewm(span=sp_fast_f, adjust=False).mean().to_numpy()
        e50 = pd.Series(closes).ewm(span=sp_slow_f, adjust=False).mean().to_numpy()
        day_open_val = round(float(day_df["open"].iloc[0]), 2) if len(day_df) else None
        bars_out: List[Dict[str, Any]] = []
        start_i = max(0, len(day_df) - lim)
        for idx_i in range(start_i, len(day_df)):
            r = day_df.iloc[idx_i]
            dt_ist = r["dt_ist"]
            unix_s = int(dt_ist.timestamp()) + 19800
            px_c = round(float(r["close"]), 2)
            vw_i = round(float(vwap[idx_i]), 2)
            em_i = round(float(e20[idx_i]), 2)
            reg_i = "UP" if (px_c > vw_i and em_i >= float(e50[idx_i])) else (
                "DOWN" if (px_c < vw_i and em_i <= float(e50[idx_i])) else "RANGE"
            )
            bars_out.append({
                "time": unix_s,
                "label": dt_ist.strftime("%H:%M"),
                "session_date": latest_day,
                "open": round(float(r["open"]), 2),
                "high": round(float(r["high"]), 2),
                "low": round(float(r["low"]), 2),
                "close": px_c,
                "vwap": vw_i,
                "ema20": em_i,
                "regime": reg_i,
                "day_open": day_open_val,
                "prev_close": prev_close_val,
            })
        return bars_out

    def summary(self) -> Dict[str, Any]:
        """Run DuckDB analytical SQL across Parquet tables for regime attribution & cross-book rollup."""
        if time.time() - self._last_sync_ts > 5.0:
            self.sync_all(force=False)

        tables: List[Dict[str, Any]] = []
        con = duckdb.connect(":memory:")
        try:
            for pq in sorted(self.root.glob("*.parquet")):
                try:
                    row_n = con.execute("SELECT COUNT(*) FROM read_parquet(?)", [str(pq)]).fetchone()
                    st = pq.stat()
                    tables.append({
                        "name": pq.stem,
                        "parquet_file": pq.name,
                        "rows": int(row_n[0]) if row_n else 0,
                        "size_kb": round(st.st_size / 1024.0, 2),
                        "updated_at": datetime.fromtimestamp(st.st_mtime, _cfg.IST).strftime("%Y-%m-%d %H:%M:%S"),
                    })
                except Exception as exc:
                    log.debug("DuckDB table stat skipped for %s: %s", pq, exc)

            regime_attr: List[Dict[str, Any]] = []
            book_rollup: List[Dict[str, Any]] = []
            scalp_pq = self.root / "scalp_trades.parquet"
            if scalp_pq.exists():
                try:
                    reg_df = con.execute(
                        """
                        SELECT
                            COALESCE(CAST(regime AS VARCHAR), 'UNKNOWN') AS regime,
                            COUNT(*)::INT AS trades,
                            ROUND(AVG(CASE WHEN CAST(rs AS DOUBLE) > 0 THEN 100.0 ELSE 0.0 END), 1) AS win_pct,
                            ROUND(SUM(CAST(rs AS DOUBLE)), 0) AS net_rs,
                            ROUND(AVG(CAST(option_pts AS DOUBLE)), 2) AS avg_opt_pts
                        FROM read_parquet(?)
                        WHERE CAST(kind AS VARCHAR) IN ('signal', 'manual', 'shadow')
                          AND COALESCE(TRY_CAST(valid AS INT), 1) = 1
                        GROUP BY 1
                        ORDER BY trades DESC
                        """,
                        [str(scalp_pq)],
                    ).df()
                    regime_attr = reg_df.to_dict("records")

                    bk_df = con.execute(
                        """
                        SELECT
                            'scalp_' || CAST(kind AS VARCHAR) AS book,
                            COUNT(*)::INT AS trades,
                            ROUND(SUM(CAST(rs AS DOUBLE)), 0) AS total_rs,
                            ROUND(AVG(CASE WHEN CAST(rs AS DOUBLE) > 0 THEN 100.0 ELSE 0.0 END), 1) AS win_pct
                        FROM read_parquet(?)
                        WHERE COALESCE(TRY_CAST(valid AS INT), 1) = 1
                        GROUP BY 1
                        ORDER BY 1
                        """,
                        [str(scalp_pq)],
                    ).df()
                    book_rollup.extend(bk_df.to_dict("records"))
                except Exception as exc:
                    log.debug("DuckDB scalp rollup skipped: %s", exc)

            swing_pq = self.root / "swing_trades.parquet"
            if swing_pq.exists():
                try:
                    sw_df = con.execute(
                        """
                        SELECT
                            CASE WHEN COALESCE(CAST(asset AS VARCHAR), '') = 'option' THEN 'swing_options' ELSE 'swing_stocks' END AS book,
                            COUNT(*)::INT AS trades,
                            ROUND(SUM(TRY_CAST(pnl AS DOUBLE)), 0) AS total_rs,
                            ROUND(AVG(CASE WHEN TRY_CAST(pnl AS DOUBLE) > 0 THEN 100.0 ELSE 0.0 END), 1) AS win_pct
                        FROM read_parquet(?)
                        GROUP BY 1
                        ORDER BY 1
                        """,
                        [str(swing_pq)],
                    ).df()
                    book_rollup.extend(sw_df.to_dict("records"))
                except Exception as exc:
                    log.debug("DuckDB swing rollup skipped: %s", exc)

            m5_pq = self.root / "m5_trades.parquet"
            if m5_pq.exists():
                try:
                    m5_df = con.execute(
                        """
                        SELECT
                            'm5_advisor' AS book,
                            COUNT(*)::INT AS trades,
                            ROUND(SUM(COALESCE(TRY_CAST(rs AS DOUBLE), 0.0)), 0) AS total_rs,
                            ROUND(AVG(CASE WHEN COALESCE(TRY_CAST(rs AS DOUBLE), 0.0) > 0 THEN 100.0 ELSE 0.0 END), 1) AS win_pct
                        FROM read_parquet(?)
                        WHERE COALESCE(TRY_CAST(valid AS INT), 1) = 1
                        """,
                        [str(m5_pq)],
                    ).df()
                    if len(m5_df) and int(m5_df.iloc[0]["trades"]) > 0:
                        book_rollup.extend(m5_df.to_dict("records"))
                except Exception as exc:
                    log.debug("DuckDB m5 rollup skipped: %s", exc)
        finally:
            con.close()

        return {
            "ok": True,
            "engine": f"duckdb {duckdb.__version__} + pyarrow",
            "parquet_dir": str(self.root),
            "tables": tables,
            "regime_attribution": regime_attr,
            "book_rollup": book_rollup,
        }


LAKEHOUSE = ParquetLakehouse()

__all__ = ["LAKEHOUSE", "ParquetLakehouse", "parquet_dir"]
