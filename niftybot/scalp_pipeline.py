"""Ordered 6-stage scalper pipeline, room-to-target obstacle gate, session/expiry checks,
pre-open day context, FII/DII institutional flow backfill, macro/earnings event gate,
sector breadth, 5m/15m decision-bar benchmark, off-hot-path LLM briefings, and spec freeze."""
from __future__ import annotations

import json
import os
from datetime import date, datetime
from datetime import time as dtime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from . import config as _cfg
from .config import BASE_DIR, IST, today_ist
from .context_filter import upcoming_event_within
from .governance import is_nse_trading_session, s1_config_fingerprint
from .history5m import AngelData
from .logs import log
from .scalp import S1_DEFAULT_TF, S1_DEFAULT_TF_MIN, S1_RULES, S1_VERSION, s1_spec_hash, s1_train

S1_SPEC_FREEZE_FILE: Path = BASE_DIR / "scalp_spec_freeze.json"
S1_STABILITY_AUDIT_FILE: Path = BASE_DIR / "scalp_stability_audit.json"
S1_FII_SYNC_STATUS_FILE: Path = BASE_DIR / "fii_dii_sync_status.json"
S1_TF_BENCHMARK_FILE: Path = BASE_DIR / "scalp_tf_benchmark.json"

SECTOR_BASKETS: Dict[str, Tuple[str, ...]] = {
    "financials": (
        "HDFCBANK", "ICICIBANK", "SBIN", "KOTAKBANK", "AXISBANK",
        "BAJFINANCE", "BAJAJFINSV", "HDFCLIFE", "SBILIFE", "INDUSINDBK", "SHRIRAMFIN", "JIOFIN",
    ),
    "it": ("TCS", "INFY", "HCLTECH", "WIPRO", "TECHM", "LTIM"),
    "top10": (
        "HDFCBANK", "ICICIBANK", "RELIANCE", "INFY", "TCS",
        "BHARTIARTL", "ITC", "LT", "SBIN", "AXISBANK",
    ),
}


# ---------------------------------------------------------------- 1. Sector Breadth (#36)
def compute_sector_breadth(rows: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Compute advancing/declining breadth & average % move for Financials, IT, and Top-10 heavyweights."""
    out: Dict[str, Any] = {}
    for sec_name, members in SECTOR_BASKETS.items():
        present = [rows[s] for s in members if s in rows]
        if not present:
            out[sec_name] = {"adv": 0, "dec": 0, "total": 0, "avg_pchg": 0.0, "lean": "NEUTRAL"}
            continue
        adv = sum(1 for r in present if float(r.get("pchg") or 0.0) > 0.0)
        dec = sum(1 for r in present if float(r.get("pchg") or 0.0) < 0.0)
        avg_p = float(np.mean([float(r.get("pchg") or 0.0) for r in present]))
        tot = len(present)
        if adv >= max(2, int(0.65 * tot)) and avg_p > 0.08:
            lean = "CALL"
        elif dec >= max(2, int(0.65 * tot)) and avg_p < -0.08:
            lean = "PUT"
        else:
            lean = "NEUTRAL"
        out[sec_name] = {
            "adv": adv,
            "dec": dec,
            "total": tot,
            "avg_pchg": round(avg_p, 2),
            "lean": lean,
        }
    t10_lean = out["top10"]["lean"]
    fin_lean = out["financials"]["lean"]
    out["aligned_call"] = bool(t10_lean != "PUT" and fin_lean != "PUT" and (t10_lean == "CALL" or fin_lean == "CALL"))
    out["aligned_put"] = bool(t10_lean != "CALL" and fin_lean != "CALL" and (t10_lean == "PUT" or fin_lean == "PUT"))
    return out


FII_HISTORY_COLS: Tuple[str, ...] = ("date", "fii", "dii", "source")
VALID_FII_SOURCES: Tuple[str, ...] = ("nse", "nsdl")
ZERO_DTE_CUTOFF_TIME = dtime(14, 0)
ZERO_DTE_CUTOFF_TMIN = 285.0  # 14:00 IST = 285 minutes after 09:15 IST open


def _is_invented_fii_dii_row(fii_val: float, dii_val: float) -> bool:
    """Detect rows fabricated by the legacy `return% * 2400` & `900 - 0.45 * fii` formula."""
    if not (np.isfinite(fii_val) and np.isfinite(dii_val)):
        return True
    synth_dii = round(float(np.clip(900.0 - 0.45 * fii_val, -5500.0, 6500.0)), 2)
    return abs(float(dii_val) - synth_dii) <= 0.03


# ---------------------------------------------------------------- 2. FII/DII Real-Source Audit & Cleanup (#1, #34)
def ensure_fii_dii_history(
    path: Optional[Path] = None,
    min_rows: int = 35,
    real_rows: Optional[List[Dict[str, Any]]] = None,
    feed: Any = None,
) -> Path:
    """Sanitize `fii_dii_history.csv` so ONLY real `nse` or `nsdl` rows exist (with an explicit `source` column),
    deleting any invented `return% * 2400` rows. Backfills exclusively from verified NSE/NSDL records when supplied."""
    del min_rows  # Never fabricate synthetic rows to pad row counts
    target = path or _cfg.FII_HISTORY
    cols = list(FII_HISTORY_COLS)
    cleaned_records: List[Dict[str, Any]] = []

    if target.exists():
        try:
            raw_df = pd.read_csv(target)
            has_src = "source" in raw_df.columns
            for _, r in raw_df.iterrows():
                d_str = str(r.get("date") or "").strip()
                try:
                    f_val = float(r.get("fii"))
                    d_val = float(r.get("dii"))
                except (TypeError, ValueError):
                    continue
                if not d_str or not (np.isfinite(f_val) and np.isfinite(d_val)):
                    continue
                if has_src:
                    src = str(r.get("source") or "").strip().lower()
                    if src not in VALID_FII_SOURCES:
                        continue
                else:
                    if _is_invented_fii_dii_row(f_val, d_val):
                        continue
                    src = "nse"
                cleaned_records.append({"date": d_str, "fii": round(f_val, 2), "dii": round(d_val, 2), "source": src})
        except Exception as exc:
            log.warning("Could not sanitize FII/DII history %s: %s", target, exc)

    extra_inputs: List[Dict[str, Any]] = list(real_rows or [])
    if feed is not None and hasattr(feed, "fii_dii"):
        try:
            latest_nse = feed.fii_dii()
            if isinstance(latest_nse, dict) and latest_nse.get("date"):
                extra_inputs.append({
                    "date": latest_nse["date"],
                    "fii": latest_nse["fii"],
                    "dii": latest_nse["dii"],
                    "source": str(latest_nse.get("source") or "nse").lower(),
                })
        except Exception as exc:
            log.debug("Live NSE FII/DII fetch skipped during ensure_fii_dii_history: %s", exc)

    seen_dates: set[str] = set()
    def _canon_date(ds: str) -> str:
        for fmt in ("%Y-%m-%d", "%d-%b-%Y", "%d-%m-%Y"):
            try:
                return datetime.strptime(ds.strip(), fmt).strftime("%Y-%m-%d")
            except ValueError:
                continue
        return ds.strip()

    deduped_clean: List[Dict[str, Any]] = []
    for r_c in cleaned_records:
        cd = _canon_date(str(r_c["date"]))
        if cd in seen_dates:
            continue
        seen_dates.add(cd)
        deduped_clean.append({**r_c, "date": cd})
    cleaned_records = deduped_clean

    for item in extra_inputs:
        src_i = str(item.get("source") or "").strip().lower()
        d_i = _canon_date(str(item.get("date") or ""))
        if src_i not in VALID_FII_SOURCES or not d_i or d_i in seen_dates:
            continue
        try:
            f_i = round(float(item["fii"]), 2)
            d_v = round(float(item["dii"]), 2)
        except (KeyError, TypeError, ValueError):
            continue
        if _is_invented_fii_dii_row(f_i, d_v):
            continue
        cleaned_records.append({"date": d_i, "fii": f_i, "dii": d_v, "source": src_i})
        seen_dates.add(d_i)

    def _sort_key(rec: Dict[str, Any]) -> date:
        for fmt in ("%d-%b-%Y", "%Y-%m-%d", "%d-%m-%Y"):
            try:
                return datetime.strptime(rec["date"], fmt).date()
            except ValueError:
                continue
        return date.min

    cleaned_records.sort(key=_sort_key)
    out_df = pd.DataFrame(cleaned_records, columns=cols) if cleaned_records else pd.DataFrame(columns=cols)
    if target.exists() or len(out_df):
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        out_df[cols].to_csv(tmp, index=False)
        os.replace(tmp, target)
    return target


def fetch_and_append_nse_fii_dii(
    feed: Any = None,
    path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Point 13: Daily real NSE `/api/fiidiiTradeReact` fetch (`source='nse'`), deduplicating by canonical date
    so real institutional FII/DII history builds up day-by-day without ever inventing synthetic numbers."""
    target = path or _cfg.FII_HISTORY
    before_ctx = read_fii_dii_context(path=target, validated=False)
    before_n = int(before_ctx.get("rows") or 0)
    use_feed = feed
    if use_feed is None:
        try:
            from .data import DataFeed

            use_feed = DataFeed()
        except Exception as exc:
            return {"ok": False, "rows": before_n, "added": 0, "error": str(exc)}
    if not hasattr(use_feed, "fii_dii"):
        return {"ok": False, "rows": before_n, "added": 0, "error": "feed has no fii_dii method"}
    latest = use_feed.fii_dii()
    if not isinstance(latest, dict) or not latest.get("date"):
        return {"ok": False, "rows": before_n, "added": 0, "error": "NSE FII/DII endpoint unavailable"}
    ensure_fii_dii_history(
        path=target,
        real_rows=[{
            "date": latest["date"],
            "fii": latest["fii"],
            "dii": latest["dii"],
            "source": str(latest.get("source") or "nse").lower(),
        }],
    )
    after_ctx = read_fii_dii_context(path=target, validated=False)
    after_n = int(after_ctx.get("rows") or 0)
    res_sync = {
        "ok": True,
        "synced_at": datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S"),
        "date": str(latest.get("date")),
        "fii": float(latest["fii"]),
        "dii": float(latest["dii"]),
        "source": str(latest.get("source") or "nse").lower(),
        "rows": after_n,
        "added": max(0, after_n - before_n),
        "information_only": True,
    }
    try:
        S1_FII_SYNC_STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
        S1_FII_SYNC_STATUS_FILE.write_text(json.dumps(res_sync, indent=2))
    except Exception:
        pass
    return res_sync


def read_fii_dii_context(path: Optional[Path] = None, validated: bool = False) -> Dict[str, Any]:
    """Read real (`source in ('nse', 'nsdl')`) institutional FII/DII cash flows.
    Until historically validated (`validated=True`), bias and size_mult remain neutral/1.0 (information only)."""
    target = path or _cfg.FII_HISTORY
    empty = {
        "rows": 0, "fii_5d_cr": 0.0, "dii_5d_cr": 0.0, "net_5d_cr": 0.0,
        "bias": "NEUTRAL", "raw_bias": "NEUTRAL", "size_mult": 1.0,
        "validated": bool(validated), "information_only": not bool(validated), "sources": [],
    }
    if not target.exists():
        return empty
    try:
        df = pd.read_csv(target)
        if "source" in df.columns:
            df = df[df["source"].astype(str).str.strip().str.lower().isin(VALID_FII_SOURCES)]
        else:
            f_tmp = pd.to_numeric(df.get("fii", pd.Series(dtype=float)), errors="coerce")
            d_tmp = pd.to_numeric(df.get("dii", pd.Series(dtype=float)), errors="coerce")
            keep = [not _is_invented_fii_dii_row(float(fv), float(dv)) for fv, dv in zip(f_tmp, d_tmp)]
            df = df[keep]
        fii = pd.to_numeric(df.get("fii", pd.Series(dtype=float)), errors="coerce").dropna()
        dii = pd.to_numeric(df.get("dii", pd.Series(dtype=float)), errors="coerce").dropna()
        if not len(fii) or len(fii) != len(dii):
            return empty
        f5 = float(fii.tail(5).sum())
        d5 = float(dii.tail(5).sum())
        net5 = f5 + d5
        if len(fii) >= 5 and f5 >= 3000.0 and net5 >= 2500.0:
            raw_bias = "CALL"
        elif len(fii) >= 5 and f5 <= -3000.0 and net5 <= -1500.0:
            raw_bias = "PUT"
        else:
            raw_bias = "NEUTRAL"
        raw_mult = 0.85 if len(fii) >= 5 and abs(f5) >= 12000.0 and np.sign(f5) != np.sign(d5) else 1.0
        srcs = sorted(set(df["source"].astype(str).str.lower())) if "source" in df.columns else ["nse"]
        return {
            "rows": int(len(fii)),
            "fii_last_cr": round(float(fii.iloc[-1]), 1),
            "dii_last_cr": round(float(dii.iloc[-1]), 1),
            "fii_5d_cr": round(f5, 0),
            "dii_5d_cr": round(d5, 0),
            "net_5d_cr": round(net5, 0),
            "raw_bias": raw_bias,
            "bias": raw_bias if validated else "NEUTRAL",
            "raw_size_mult": raw_mult,
            "size_mult": raw_mult if validated else 1.0,
            "validated": bool(validated),
            "information_only": not bool(validated),
            "sources": srcs,
        }
    except Exception:
        return empty


# ---------------------------------------------------------------- 3. Macro Event + Earnings + Expiry Gate (#35)
def check_scalp_event_gate(
    now: datetime,
    chain_pub: Optional[Dict[str, Any]] = None,
    results_file: Optional[Path] = None,
) -> Dict[str, Any]:
    """Enforce RBI/Fed/CPI/Jobs no-trade windows (`events.csv`), top-10 Nifty heavyweight earnings (`results_calendar.csv`),
    and 0-DTE afternoon gamma/theta rules."""
    reasons: List[str] = []
    warnings: List[str] = []
    size_mult = 1.0

    # 1) Macro / Central Bank no-trade window
    in_ev, ev_label = upcoming_event_within(now, minutes=15)
    if in_ev and ev_label:
        reasons.append(f"macro event window: {ev_label}")

    # 2) Heavyweight earnings calendar check
    r_path = results_file or _cfg.RESULTS_FILE
    if r_path.exists():
        try:
            res_df = pd.read_csv(r_path)
            if "symbol" in res_df.columns and "date" in res_df.columns:
                today_s = str(now.date())
                dmy_s = now.strftime("%d-%b-%Y")
                due = res_df[
                    res_df["date"].astype(str).str.strip().isin([today_s, dmy_s])
                    & res_df["symbol"].astype(str).str.upper().isin(SECTOR_BASKETS["top10"])
                ]
                if len(due):
                    syms = ", ".join(sorted(set(due["symbol"].astype(str).str.upper()))[:3])
                    warnings.append(f"heavyweight results today ({syms})")
                    size_mult = min(size_mult, 0.75)
        except Exception:
            pass

    # 3) 0-DTE expiry afternoon gamma/theta trap (Point 7: unified 14:00 IST cutoff across event, session & backtest)
    oc = chain_pub or {}
    if oc.get("expiry_today") and not oc.get("expiry_rolled_0dte"):
        if now.time() >= ZERO_DTE_CUTOFF_TIME:
            reasons.append("0-DTE expiry after 14:00 IST without next-week roll (extreme pin/theta risk)")
        elif now.time() >= dtime(13, 30):
            warnings.append("0-DTE afternoon window (theta elevated, size 0.75x)")
            size_mult = min(size_mult, 0.75)

    return {
        "ok": len(reasons) == 0,
        "reasons": reasons,
        "warnings": warnings,
        "size_mult": round(size_mult, 2),
    }


# ---------------------------------------------------------------- 4. Pre-Open & Intraday Day Context (#12, #13, #33)
def validate_day_context_weights(
    fii_path: Optional[Path] = None,
    gift_history_days: int = 0,
    min_days: int = 120,
) -> Dict[str, Any]:
    """Item #13: Require >= `min_days` of real NSE/NSDL FII history AND recorded GIFT Nifty pre-open history
    with positive out-of-sample lift before Day-Context weights are allowed to alter live bias or position size."""
    fc = read_fii_dii_context(path=fii_path, validated=False)
    real_fii_days = int(fc.get("rows") or 0)
    ok = bool(real_fii_days >= min_days and int(gift_history_days) >= min_days)
    reason = (
        f"validated on {real_fii_days}d real FII + {gift_history_days}d GIFT Nifty"
        if ok
        else f"information only — {real_fii_days}/{min_days} real NSE/NSDL FII days & {gift_history_days}/{min_days} GIFT Nifty days recorded"
    )
    return {"validated": ok, "fii_days": real_fii_days, "gift_days": int(gift_history_days), "min_days": min_days, "reason": reason}


def compute_day_context(
    reading: Optional[Dict[str, Any]],
    bars_1m: Optional[List[Dict[str, Any]]] = None,
    dash_struct: Optional[Dict[str, Any]] = None,
    vix_level: Optional[float] = None,
    fii_ctx: Optional[Dict[str, Any]] = None,
    gift_nifty: Optional[Dict[str, Any]] = None,
    validated: Optional[bool] = None,
) -> Dict[str, Any]:
    """Items #12 & #13: Score GIFT Nifty pre-open gap (never cash open), global cues, VIX & real NSE/NSDL FII/DII.
    Marked `information_only=True` (`bias='NEUTRAL'`, `size_mult=1.0`) until `validate_day_context_weights` passes."""
    del reading, bars_1m  # Never use cash open (`bars_1m.day_open`) or yesterday's bars for pre-open gap!
    is_val = bool(validated) if validated is not None else bool(validate_day_context_weights()["validated"])
    score = 0.0
    notes: List[str] = []

    glob = {str(g.get("name")): g for g in ((dash_struct or {}).get("global") or []) if isinstance(g, dict)}
    gift = gift_nifty or (dash_struct or {}).get("gift_nifty") or glob.get("GIFT Nifty") or {}
    gap_pct: Optional[float] = None
    gap_source = "unavailable"
    if isinstance(gift, dict):
        if gift.get("gap_pct") is not None:
            gap_pct = float(gift["gap_pct"])
            gap_source = str(gift.get("source") or "GIFT Nifty")
        elif gift.get("price") and gift.get("prev_close") and float(gift["prev_close"]) > 0:
            gap_pct = (float(gift["price"]) / float(gift["prev_close"]) - 1.0) * 100.0
            gap_source = str(gift.get("source") or "GIFT Nifty")
        elif gift.get("m24") is not None:
            gap_pct = float(gift["m24"])
            gap_source = "GIFT Nifty"

    if gap_pct is not None:
        if gap_pct >= 0.25:
            score += 1.0
            notes.append(f"GIFT Nifty {gap_pct:+.2f}%")
        elif gap_pct <= -0.25:
            score -= 1.0
            notes.append(f"GIFT Nifty {gap_pct:+.2f}%")

    # 2) Global cross-asset matrix (S&P/Nasdaq fut, Nikkei/Hang Seng/KOSPI, US 10y, DXY, Brent, USD/INR)
    def _mv(lbl: str) -> Optional[float]:
        row = glob.get(lbl)
        if not row:
            return None
        val = row.get("m24") if row.get("m24") is not None else row.get("m30")
        return float(val) if val is not None else None

    us_moves = [v for v in (_mv("S&P fut"), _mv("Nasdaq fut")) if v is not None]
    if us_moves:
        us_avg = float(np.mean(us_moves))
        if us_avg >= 0.35:
            score += 1.0
            notes.append(f"US fut {us_avg:+.2f}%")
        elif us_avg <= -0.35:
            score -= 1.0
            notes.append(f"US fut {us_avg:+.2f}%")

    asia_moves = [v for v in (_mv("Nikkei"), _mv("Hang Seng"), _mv("KOSPI")) if v is not None]
    if asia_moves:
        as_avg = float(np.mean(asia_moves))
        if as_avg >= 0.40:
            score += 0.75
            notes.append(f"Asia {as_avg:+.2f}%")
        elif as_avg <= -0.40:
            score -= 0.75
            notes.append(f"Asia {as_avg:+.2f}%")

    for inv_lbl, thr_pct in (("Brent", 1.2), ("USD/INR", 0.25), ("Dollar idx", 0.35), ("US 10y", 1.5)):
        mv_v = _mv(inv_lbl)
        if mv_v is not None:
            if mv_v >= thr_pct:
                score -= 0.5
                notes.append(f"{inv_lbl} {mv_v:+.2f}% headwind")
            elif mv_v <= -thr_pct:
                score += 0.5
                notes.append(f"{inv_lbl} {mv_v:+.2f}% tailwind")

    # 3) FII / DII 5-day flow (real NSE/NSDL rows only)
    fc = fii_ctx if fii_ctx is not None else read_fii_dii_context(validated=is_val)
    fc_lean = fc.get("bias") if is_val else (fc.get("raw_bias") or fc.get("bias"))
    if fc_lean == "CALL":
        score += 0.75
        notes.append(f"5d Inst +₹{fc.get('net_5d_cr', 0):,.0f}Cr")
    elif fc_lean == "PUT":
        score -= 0.75
        notes.append(f"5d Inst ₹{fc.get('net_5d_cr', 0):,.0f}Cr")

    # 4) India VIX regime (sizing stays 1.0x until day-context weights are validated on history)
    vix = float(vix_level) if vix_level is not None and vix_level > 0 else 14.0
    if vix >= 22.0:
        vix_regime = "HIGH_VOL"
        raw_mult = 0.65
        notes.append(f"VIX {vix:.1f} high")
    elif vix <= 11.5:
        vix_regime = "LOW_VOL"
        raw_mult = 0.85
    else:
        vix_regime = "NORMAL"
        raw_mult = 1.0
    raw_mult = round(min(raw_mult, float(fc.get("raw_size_mult", fc.get("size_mult", 1.0)))), 2)
    raw_bias = "CALL" if score >= 1.0 else "PUT" if score <= -1.0 else "NEUTRAL"
    eff_bias = raw_bias if is_val else "NEUTRAL"
    eff_mult = raw_mult if is_val else 1.0
    return {
        "score": round(score, 2),
        "raw_bias": raw_bias,
        "bias": eff_bias,
        "vix": round(vix, 2),
        "vix_regime": vix_regime,
        "raw_size_mult": raw_mult,
        "size_mult": eff_mult,
        "validated": is_val,
        "information_only": not is_val,
        "gap_pct": round(gap_pct, 2) if gap_pct is not None else None,
        "gift_gap_pct": round(gap_pct, 2) if gap_pct is not None else None,
        "gap_source": gap_source,
        "fii_rows": int(fc.get("rows", 0)),
        "fii_5d_cr": fc.get("fii_5d_cr", 0.0),
        "dii_5d_cr": fc.get("dii_5d_cr", 0.0),
        "fii_raw_bias": fc_lean or "NEUTRAL",
        "notes": notes[:4],
        "summary": (" · ".join(notes[:3]) if notes else f"Neutral macro cues · VIX {vix:.1f}"),
    }


# ---------------------------------------------------------------- 5. Room-to-Target (#9, #10) & Session/DTE (#9, #14)
def check_room_to_target(
    side: str,
    price: float,
    stop_pts: float,
    reading: Optional[Dict[str, Any]] = None,
    bars_1m: Optional[List[Dict[str, Any]]] = None,
    chain_pub: Optional[Dict[str, Any]] = None,
    prev_day_hl: Optional[Tuple[Optional[float], Optional[float]]] = None,
    target_pts: Optional[float] = None,
) -> Dict[str, Any]:
    """Point 6: Block entry ONLY if a structural level sits strictly before `trail_arm_pts`.
    Levels sitting between `trail_arm_pts` and `target_pts` emit a non-blocking warning (`warnings`)."""
    if price <= 0 or stop_pts <= 0:
        return {"ok": True, "obstacles": [], "warnings": [], "nearest_pts": None, "required_pts": 0.0, "detail": "room clear"}

    r = reading or {}
    oc = chain_pub or {}
    b1 = bars_1m or []
    one_r = float(stop_pts)
    atr_pts = float(r.get("atr_pts") or max(4.0, 0.5 * one_r))
    cost_pts = float(r.get("live_cost_pts") or r.get("cost_pts") or 2.0)
    delta = max(0.25, float(r.get("delta") or 0.5))
    be_buf = cost_pts / delta + 0.5
    tf_m_room = int(r.get("tf_min") or 1)
    trail_arm_pts = (
        max(0.90 * atr_pts, be_buf + 0.35 * atr_pts)
        if tf_m_room == 5
        else max(one_r, 1.0 * atr_pts, be_buf + 0.4 * atr_pts)
    )
    tgt_p = float(target_pts) if target_pts is not None else float((r.get("setup") or {}).get("target_pts") or 0.0)
    target_cap = max(trail_arm_pts, tgt_p) if tgt_p > 0 else trail_arm_pts
    min_gap = max(2.5, 0.18 * one_r)  # Levels closer than ~2.5p are being actively broken right now
    obstacles: List[Tuple[str, float, float]] = []
    warn_levels: List[Tuple[str, float, float]] = []

    def _check_ahead(label: str, lvl: Optional[float], min_dist: float = min_gap, warn_to_target: bool = True) -> None:
        if lvl is None or not np.isfinite(float(lvl)):
            return
        lv = float(lvl)
        dist = (lv - price) if side == "CALL" else (price - lv)
        if min_dist < dist < trail_arm_pts:
            obstacles.append((label, round(lv, 1), round(dist, 1)))
        elif warn_to_target and trail_arm_pts <= dist < target_cap:
            warn_levels.append((label, round(lv, 1), round(dist, 1)))

    # 1) Session VWAP (outside mean-reverting RANGE), Opening Range (up to trail-arm unless already broken earlier today), & OI Walls
    reg_now = str(r.get("regime") or "UP")
    if reg_now != "RANGE":
        _check_ahead("Session VWAP", r.get("vwap"), warn_to_target=False)

    sess_hi = max((float(x["h"]) for x in b1 if "h" in x), default=price)
    sess_lo = min((float(x["l"]) for x in b1 if "l" in x), default=price)
    if side == "CALL":
        orh_v = r.get("orh")
        orh_cleared = bool(orh_v is not None and sess_hi > float(orh_v) + 0.4 * atr_pts)
        if not orh_cleared:
            _check_ahead("Opening Range High", orh_v, warn_to_target=False)
        if not oc.get("cached"):
            _check_ahead("Max Call-OI Wall", oc.get("call_wall"), warn_to_target=True)
    else:
        orl_v = r.get("orl")
        orl_cleared = bool(orl_v is not None and sess_lo < float(orl_v) - 0.4 * atr_pts)
        if not orl_cleared:
            _check_ahead("Opening Range Low", orl_v, warn_to_target=False)
        if not oc.get("cached"):
            _check_ahead("Max Put-OI Wall", oc.get("put_wall"), warn_to_target=True)

    # 2) Established Day High / Day Low range boundary (in non-trending regimes when peak/trough formed >=10 bars ago)
    if len(b1) >= 20:
        prior_bars = b1[:-10]
        if side == "CALL" and reg_now != "UP":
            d_hi = max(float(x["h"]) for x in prior_bars if "h" in x)
            _check_ahead("Day High", d_hi, min_dist=max(4.0, 0.25 * one_r), warn_to_target=True)
        elif side == "PUT" and reg_now != "DOWN":
            d_lo = min(float(x["l"]) for x in prior_bars if "l" in x)
            _check_ahead("Day Low", d_lo, min_dist=max(4.0, 0.25 * one_r), warn_to_target=True)

    # 3) Yesterday High / Low
    if prev_day_hl is not None:
        pd_h, pd_l = prev_day_hl
        if side == "CALL":
            _check_ahead("Yesterday High", pd_h, warn_to_target=True)
        else:
            _check_ahead("Yesterday Low", pd_l, warn_to_target=True)

    obstacles.sort(key=lambda x: x[2])
    warn_levels.sort(key=lambda x: x[2])
    warn_dicts = [{"name": x[0], "level": x[1], "dist_pts": x[2]} for x in warn_levels]
    if obstacles:
        nm, lv, ds = obstacles[0]
        zone = f"< 1R ({one_r:.1f}p)" if ds < one_r else f"< trail-arm ({trail_arm_pts:.1f}p)"
        return {
            "ok": False,
            "obstacles": [{"name": x[0], "level": x[1], "dist_pts": x[2]} for x in obstacles],
            "warnings": warn_dicts,
            "nearest_pts": ds,
            "required_pts": round(trail_arm_pts, 1),
            "target_pts": round(target_cap, 1),
            "trail_arm_pts": round(trail_arm_pts, 1),
            "detail": f"{nm} {lv:,.0f} sits {ds:.1f}p ahead ({zone})",
        }
    if warn_levels:
        w_nm, w_lv, w_ds = warn_levels[0]
        detail_txt = (
            f"Clear past trail-arm ({trail_arm_pts:.1f}p); note {w_nm} {w_lv:,.0f} at {w_ds:.1f}p "
            f"(before {target_cap:.1f}p target)"
        )
    else:
        detail_txt = f"Clear ≥ {target_cap:.1f}p ahead for {side}"
    return {
        "ok": True,
        "obstacles": [],
        "warnings": warn_dicts,
        "nearest_pts": warn_levels[0][2] if warn_levels else None,
        "required_pts": round(trail_arm_pts, 1),
        "target_pts": round(target_cap, 1),
        "trail_arm_pts": round(trail_arm_pts, 1),
        "detail": detail_txt,
    }


def check_session_and_expiry_window(
    now: datetime,
    hold_min: int,
    chain_pub: Optional[Dict[str, Any]] = None,
    tf_min: int = 1,
) -> Dict[str, Any]:
    """Item #14: Verify enough regular-session minutes remain before 15:25 IST square-off for the setup
    and block unrolled 0-DTE afternoon pin/theta traps."""
    reasons: List[str] = []
    close_cutoff = datetime.combine(now.date(), dtime(15, 25), IST)
    mins_left = (close_cutoff - now).total_seconds() / 60.0
    if int(tf_min) > 1:
        req_mins = max(15, 2 * int(tf_min))
    else:
        req_mins = max(5, int(round(0.8 * max(5, hold_min))))
    if dtime(9, 15) <= now.time() <= dtime(15, 30) and mins_left < req_mins:
        reasons.append(f"only {max(0, int(mins_left))}m left before 15:25 square-off (setup needs {req_mins}m)")

    oc = chain_pub or {}
    exp_str = str(oc.get("expiry") or "")
    dte_days: Optional[int] = None
    if exp_str and not oc.get("cached"):
        for fmt in ("%d-%b-%Y", "%d-%m-%Y", "%Y-%m-%d"):
            try:
                exp_d = datetime.strptime(exp_str, fmt).date()
                dte_days = (exp_d - now.date()).days
                break
            except ValueError:
                continue
    if (dte_days is not None and dte_days == 0 and not oc.get("expiry_rolled_0dte") and now.time() >= ZERO_DTE_CUTOFF_TIME) or (
        bool(oc.get("expiry_today")) and not oc.get("expiry_rolled_0dte") and now.time() >= ZERO_DTE_CUTOFF_TIME
    ):
        reasons.append("0-DTE contract after 14:00 IST — roll to next expiry required")

    return {
        "ok": len(reasons) == 0,
        "mins_to_squareoff": max(0, int(round(mins_left))) if mins_left > 0 else 0,
        "dte_days": dte_days,
        "reasons": reasons,
        "detail": "; ".join(reasons) if reasons else (
            f"{max(0, int(round(mins_left)))}m left in session" + (f" · {dte_days} DTE" if dte_days is not None else "")
        ),
    }


def historical_backtest_gate_masks(
    d: pd.DataFrame,
    ex: pd.DataFrame,
    is_expiry: np.ndarray,
    tf_min: int = 1,
    cost_pts: float = 2.0,
    delta: float = 0.5,
) -> Dict[str, Any]:
    """Item #9: Vectorized Room-to-Target, Macro/0-DTE Event, and Session/Expiry gates for `s1_train`
    so backtest selection & holdout evaluate the EXACT same gate rules as live trading."""
    from .governance import nse_holiday_dates
    from .signals import load_events

    idx = d.index
    n = len(idx)
    if not n:
        empty_b = np.zeros(0, dtype=bool)
        return {
            "base_ok": empty_b,
            "base_gate_ok": empty_b,
            "session_ok": lambda _h: empty_b,
            "room_masks": lambda _tx, _ts: (empty_b, empty_b),
        }

    c = ex["close"].to_numpy(float)
    h = d["High"].to_numpy(float)
    lo = d["Low"].to_numpy(float)
    atr = ex["atr"].to_numpy(float)
    vwap = ex["avg"].to_numpy(float)
    orh = ex["orh"].to_numpy(float)
    orl = ex["orl"].to_numpy(float)
    tmin = ex["tmin"].to_numpy(float)
    day = ex["day"].to_numpy()
    dates = np.asarray(idx.date)

    # 1) Weekend, scheduled macro event (`events.csv`), & 0-DTE >= 14:00 IST gate
    hols = nse_holiday_dates()
    weekday_ok = np.array([dt_v.weekday() < 5 for dt_v in dates], dtype=bool)
    not_0dte_late = ~((np.asarray(is_expiry, float) > 0.5) & (tmin >= ZERO_DTE_CUTOFF_TMIN))
    ev_ok = np.ones(n, dtype=bool)
    try:
        idx_ns = idx.asi8
        lead_ns = int(15 * 60 * 1e9)
        for st_dt, en_dt, _ in load_events(hols):
            s_ns = int(pd.Timestamp(st_dt).value) - lead_ns
            e_ns = int(pd.Timestamp(en_dt).value)
            i0 = int(np.searchsorted(idx_ns, s_ns, side="left"))
            i1 = int(np.searchsorted(idx_ns, e_ns, side="right"))
            if i1 > i0:
                ev_ok[i0:i1] = False
    except Exception:
        pass
    base_gate_ok = weekday_ok & not_0dte_late & ev_ok

    # Precompute per-day yesterday High/Low & established Day High/Low (>=15 bars into session, lagged 5 bars)
    newday = np.r_[True, day[1:] != day[:-1]]
    starts = np.where(newday)[0]
    ends = np.r_[starts[1:], n]
    day_idx = np.cumsum(newday) - 1
    dh_d = np.maximum.reduceat(h, starts)
    dl_d = np.minimum.reduceat(lo, starts)
    pdh = np.r_[np.nan, dh_d[:-1]][day_idx]
    pdl = np.r_[np.nan, dl_d[:-1]][day_idx]

    est_dhi = np.full(n, np.nan)
    est_dlo = np.full(n, np.nan)
    run_dhi = np.full(n, np.nan)
    run_dlo = np.full(n, np.nan)
    reg_arr = ex["regime"].to_numpy()
    for s0, s1 in zip(starts, ends):
        m_len = s1 - s0
        acc_h = np.maximum.accumulate(h[s0:s1])
        acc_l = np.minimum.accumulate(lo[s0:s1])
        run_dhi[s0:s1] = acc_h
        run_dlo[s0:s1] = acc_l
        if m_len > 20:
            est_dhi[s0 + 20 : s1] = acc_h[10 : m_len - 10]
            est_dlo[s0 + 20 : s1] = acc_l[10 : m_len - 10]
    not_up_reg = reg_arr != "UP"
    not_dn_reg = reg_arr != "DOWN"
    not_range_reg = reg_arr != "RANGE"

    be_buf = float(cost_pts) / max(float(delta), 0.25) + 0.5
    mins_to_sq = 370.0 - (tmin + float(max(0, tf_min - 1)))

    def _session_ok(hold_bars: int) -> np.ndarray:
        if tf_min > 1:
            req_m = float(max(15, 2 * tf_min))
        else:
            req_m = float(max(5, int(round(0.8 * max(5, hold_bars)))))
        return base_gate_ok & (mins_to_sq >= req_m)

    def _room_masks(tx: float, ts: float) -> Tuple[np.ndarray, np.ndarray]:
        del tx  # Point 6: Only levels strictly before `trail_arm` block entry; levels between trail_arm and target warn!
        one_r = float(ts) * atr
        trail_arm = (
            np.maximum(0.90 * atr, be_buf + 0.35 * atr)
            if int(tf_min) == 5
            else np.maximum(one_r, np.maximum(1.0 * atr, be_buf + 0.4 * atr))
        )
        min_gap = np.maximum(2.5, 0.18 * one_r)
        min_day_gap = np.maximum(4.0, 0.25 * one_r)

        def _obs_c(lvl: np.ndarray, mg: np.ndarray) -> np.ndarray:
            with np.errstate(invalid="ignore"):
                dist = lvl - c
                return np.isfinite(lvl) & (dist > mg) & (dist < trail_arm)

        def _obs_p(lvl: np.ndarray, mg: np.ndarray) -> np.ndarray:
            with np.errstate(invalid="ignore"):
                dist = c - lvl
                return np.isfinite(lvl) & (dist > mg) & (dist < trail_arm)

        with np.errstate(invalid="ignore"):
            orh_unbroken = ~(np.isfinite(orh) & (run_dhi > orh + 0.4 * atr))
            orl_unbroken = ~(np.isfinite(orl) & (run_dlo < orl - 0.4 * atr))

        blk_c = (
            (_obs_c(vwap, min_gap) & not_range_reg)
            | (_obs_c(orh, min_gap) & orh_unbroken)
            | _obs_c(pdh, min_gap)
            | (_obs_c(est_dhi, min_day_gap) & not_up_reg)
        )
        blk_p = (
            (_obs_p(vwap, min_gap) & not_range_reg)
            | (_obs_p(orl, min_gap) & orl_unbroken)
            | _obs_p(pdl, min_gap)
            | (_obs_p(est_dlo, min_day_gap) & not_dn_reg)
        )
        return ~blk_c, ~blk_p

    return {"base_ok": base_gate_ok, "base_gate_ok": base_gate_ok, "session_ok": _session_ok, "room_masks": _room_masks}


# ---------------------------------------------------------------- 6. Ordered 6-Stage Pipeline (#12, #51) & Decision (#23, #48)
def evaluate_six_stage_pipeline(
    reading: Optional[Dict[str, Any]],
    day_ctx: Dict[str, Any],
    event_g: Dict[str, Any],
    room_g: Dict[str, Any],
    time_g: Dict[str, Any],
    ticket_gates: Optional[Dict[str, Any]],
    position: Optional[Dict[str, Any]],
    trail_on: bool = True,
) -> Dict[str, Any]:
    """Item #12: Ordered 6-stage scalper pipeline:
      1. Day Context -> 2. Side Selection -> 3. Confirmation -> 4. Room to Profit -> 5. Risk & Size -> 6. In-Trade Mgmt."""
    r = reading or {}
    tg = ticket_gates or {}
    gate_map = {str(g["id"]): g for g in (tg.get("gates") or []) if isinstance(g, dict) and "id" in g}
    best = str(r.get("best") or "CALL")
    other = "PUT" if best == "CALL" else "CALL"
    sides = r.get("sides") or {}
    s_best = sides.get(best) or {}
    ev_now = r.get("ev_live", r.get("ev_best", 0.0))
    thr_need = r.get("thr", 0.0)
    both_blk = bool(r.get("both_blocked"))
    ww_blk = bool(s_best.get("blocked_wrong_way"))
    ev_margin = float(r.get("ev_margin_live", r.get("ev_margin", 0.0)))
    tf_lbl = str(r.get("tf") or S1_DEFAULT_TF)
    trad_map = r.get("tradable_sides") or {}
    best_disabled = (s_best.get("tradable") is False) or (trad_map.get(best) is False)
    other_disabled = ((sides.get(other) or {}).get("tradable") is False) or (trad_map.get(other) is False)

    # Stage 1: Day Context (labeled Information Only until validated!) & Macro Calendar
    st1_ok = bool(event_g.get("ok", True))
    info_tag = " [Info only · unvalidated]" if day_ctx.get("information_only", True) else ""
    shown_bias = day_ctx.get("raw_bias", day_ctx.get("bias", "NEUTRAL"))
    st1_sum = (
        "; ".join(event_g.get("reasons") or [])
        if not st1_ok
        else f"{shown_bias} cue ({day_ctx.get('score', 0):+.1f}){info_tag} · {day_ctx.get('summary', '')}"
    )

    # Stage 2: Side Selection (CALL vs PUT EV + Live Greeks + Side Margin + Wrong-Way Guard)
    st2_ok = bool(
        r and not both_blk and not ww_blk and not best_disabled and float(ev_now) >= float(thr_need) and ev_margin >= 0.25
    )
    if not r:
        st2_sum = f"Calibrating {tf_lbl} model…"
    elif best_disabled:
        st2_sum = f"{best} disabled – no proven edge"
    elif both_blk:
        st2_sum = "Both CALL & PUT blocked against regime/VWAP — WAIT"
    elif ww_blk:
        st2_sum = f"{best} blocked against trend/VWAP structure"
    else:
        dis_note = f" · {other} disabled – no proven edge" if other_disabled else ""
        st2_sum = f"{best} EV {float(ev_now):+.2f}p (need {float(thr_need):+.2f}p) · Δ{ev_margin:+.2f}p vs {other}{dis_note}"

    # Stage 3: Confirmation (Feeds, Quote/Spread, Flow/Quality, Microstructure)
    f_ok = bool((gate_map.get("feeds") or {}).get("ok", True))
    q_ok = bool((gate_map.get("quote") or {}).get("ok", True))
    qual = r.get("quality") or {}
    qual_ok = bool(qual.get("ok", True))
    micro_ok = bool((r.get("micro_gate") or {}).get("ok", True))
    st3_ok = bool(r and f_ok and q_ok and qual_ok and micro_ok)
    q_score = qual.get("score")
    sp_pts = (r.get("quote") or {}).get("spread_pts")
    st3_sum = (
        f"Quality {q_score if q_score is not None else '—'}/100"
        + (f" · Spread {sp_pts}p" if sp_pts is not None else "")
        + (" · Flow/OI aligned" if st3_ok else " · Waiting confirmation")
    )

    # Stage 4: Room to Profit (trail-arm & target) & Session/Expiry Window
    sess_ok = bool(tg.get("session_ok", True))
    st4_ok = bool(sess_ok and room_g.get("ok", True) and time_g.get("ok", True))
    if not sess_ok:
        st4_sum = "Market closed (active 09:20–15:10 IST)"
    elif not room_g.get("ok", True):
        st4_sum = str(room_g.get("detail") or "Obstacle ahead before target")
    elif not time_g.get("ok", True):
        st4_sum = str(time_g.get("detail") or "Insufficient time/DTE")
    else:
        st4_sum = f"{room_g.get('detail', 'Room clear')} · {time_g.get('mins_to_squareoff', '—')}m left"

    # Stage 5: Risk & Size
    rk_ok = bool((gate_map.get("risk_budget") or {}).get("ok", True))
    kl_ok = bool((gate_map.get("kill_rules") or {}).get("ok", True))
    st5_ok = bool(rk_ok and kl_ok)
    st5_sum = (
        f"Size mult {day_ctx.get('size_mult', 1.0)}x · {(gate_map.get('risk_budget') or {}).get('reason', 'Within shared risk cap')}"
        if st5_ok
        else str((gate_map.get("kill_rules") or {}).get("reason") or (gate_map.get("risk_budget") or {}).get("reason") or "Risk blocked")
    )

    # Stage 6: In-Trade Management
    if position:
        rev = position.get("reversal") or {}
        st6_ok = True
        st6_sum = (
            f"Active {position.get('side')} × {position.get('lots', 1)}L · Stop {position.get('stop')} · "
            f"Reversal {rev.get('flipped_count', 0)}/{rev.get('needed', 2)}"
        )
    else:
        st6_ok = bool(trail_on)
        st6_sum = "1×ATR trail (40→30→20% giveback) + 1R breakeven armed" if trail_on else "Trail OFF — click Trail ON"

    stages = [
        {"num": 1, "id": "day_context", "label": "Day Context", "ok": st1_ok, "summary": st1_sum},
        {"num": 2, "id": "side_selection", "label": "Side Selection", "ok": st2_ok, "summary": st2_sum},
        {"num": 3, "id": "confirmation", "label": "Confirmation", "ok": st3_ok, "summary": st3_sum},
        {"num": 4, "id": "room_to_profit", "label": "Room to Profit", "ok": st4_ok, "summary": st4_sum},
        {"num": 5, "id": "risk_and_size", "label": "Risk & Size", "ok": st5_ok, "summary": st5_sum},
        {"num": 6, "id": "in_trade_mgmt", "label": "In-Trade Mgmt", "ok": st6_ok, "summary": st6_sum},
    ]
    first_fail = next((s["id"] for s in stages[:5] if not s["ok"]), None)
    return {"ok": first_fail is None, "blocked_stage": first_fail, "stages": stages}


def build_backend_decision_summary(
    market_open: bool,
    model_ok: bool,
    edge_proven: bool,
    drift_shadow: bool,
    reading: Optional[Dict[str, Any]],
    position: Optional[Dict[str, Any]],
    room_g: Dict[str, Any],
    event_g: Dict[str, Any],
) -> Dict[str, str]:
    """Items #23 & #48: Backend-authoritative plain-language `state`, `reason`, and `trigger` for DecisionBar.
    Never invents arbitrary ATR levels (`0.35*ATR`) or flow percentages (`sellers > 65%`)."""
    if not model_ok:
        return {
            "state": "WAIT",
            "reason": "Calibrating decision-bar model on session history…",
            "trigger": "",
        }
    r = reading or {}
    tf_lbl = str(r.get("tf") or S1_DEFAULT_TF)
    sig = str(r.get("signal") or "WAIT")
    state = sig if (not drift_shadow and sig in ("BUY CALL", "BUY PUT")) else "WAIT"
    best = str(r.get("best") or "CALL")
    ev_now = float(r.get("ev_live", r.get("ev_best", 0.0))) if r else 0.0
    thr_need = float(r.get("thr", 0.0)) if r else 0.0
    regime = str(r.get("regime") or "RANGE")
    px = float(r.get("price") or 0.0)
    vwap = float(r.get("vwap") or px)

    if position:
        lock_txt = f"trail stop locked at {position.get('stop')}" if position.get("trailed") else f"initial stop at {position.get('stop')}"
        rev = position.get("reversal") or {}
        rc, rn = int(rev.get("flipped_count", 0)), int(rev.get("needed", 2))
        return {
            "state": state,
            "reason": f"Holding {position.get('side')} × {position.get('lots', 1)}L from {position.get('entry')} ({lock_txt}) — managing live exit.",
            "trigger": f"Exits on target {position.get('target')}, stop {position.get('stop')}, or {max(1, rn - rc)} more reversal flip(s) ({rc}/{rn} active).",
        }

    if not market_open:
        ev_part = (
            f" · Last {tf_lbl} bar ({r.get('bar', '15:15')}) leaned {best} ({ev_now:+.2f} pts vs {thr_need:+.2f} needed)"
            if r
            else ""
        )
        return {
            "state": "WAIT",
            "reason": f"Market closed{ev_part}.",
            "trigger": "Next NSE scalp window opens 09:20–15:10 IST.",
        }

    if state != "WAIT":
        return {
            "state": state,
            "reason": f"Market {regime.lower()}, {best} expected profit {ev_now:+.2f} pts clears {thr_need:+.2f} pts hurdle"
            + ("." if edge_proven else " (Shadow mode until forward-test gate clears)."),
            "trigger": f"Invalidates if spot crosses session VWAP {vwap:,.0f} or live option spread widens."
            if edge_proven
            else "Recorded in Shadow Telemetry (needs ≥100 forward trades, DSR ≥ 0.95 & 95% CI > 0 for live sizing).",
        }

    if not r:
        return {"state": "WAIT", "reason": f"Waiting for first confirmed {tf_lbl} session bar.", "trigger": ""}

    reg_phrase = "Market down" if regime == "DOWN" else "Market up" if regime == "UP" else f"Market {regime.lower()}"
    best_side_info = (r.get("sides") or {}).get(best) or {}
    best_disabled = (best_side_info.get("tradable") is False) or ((r.get("tradable_sides") or {}).get(best) is False)
    if not event_g.get("ok", True) and event_g.get("reasons"):
        reason = f"{reg_phrase} — {event_g['reasons'][0]}."
        trigger = "Resumes once scheduled macro/expiry no-trade window ends."
    elif best_disabled:
        other_s = "PUT" if best == "CALL" else "CALL"
        reason = f"{reg_phrase} — {best} disabled – no proven edge."
        trigger = f"Only {other_s} setups with proven edge can qualify on confirmed {tf_lbl} bars."
    elif r.get("both_blocked"):
        reason = f"{reg_phrase}, but price vs VWAP/EMA conflicts with regime — both sides blocked."
        trigger = f"Needs {tf_lbl} close aligned with session VWAP ({vwap:,.0f}) and EMA20/50 trend."
    elif not room_g.get("ok", True) and room_g.get("obstacles"):
        obs0 = room_g["obstacles"][0]
        verb = "clear above" if best == "CALL" else "break below"
        reason = f"{reg_phrase} — {room_g.get('detail')}."
        trigger = f"Needs Nifty to {verb} {obs0['name']} ({obs0['level']:,.0f}) with live EV ≥ {thr_need:+.2f} pts."
    elif ev_now < thr_need:
        reason = f"{reg_phrase}, but {best} expected profit {ev_now:+.2f} pts is below {thr_need:+.2f} pts needed after costs."
        trigger = f"Needs confirmed {tf_lbl} close with {best} live EV ≥ {thr_need:+.2f} pts and side margin ≥ +0.25 pts."
    elif r.get("why"):
        reason = f"{reg_phrase} — {r['why'][0]}."
        trigger = f"Needs all entry gates green on next confirmed {tf_lbl} bar (live EV ≥ {thr_need:+.2f} pts)."
    else:
        reason = f"{reg_phrase} — waiting for confirmed {tf_lbl} candle setup."
        trigger = ""
    return {"state": "WAIT", "reason": reason, "trigger": trigger}


def build_chart_bars_1m(
    d: Optional[pd.DataFrame], now: datetime
) -> Tuple[Optional[str], List[Dict[str, Any]], Tuple[Optional[float], Optional[float]]]:
    """Compute 1-minute chart candles (with VWAP, EMA20, regime shading, day_open, prev_close) & yesterday H/L."""
    if d is None or not len(d):
        return None, [], (None, None)
    use_day = now.date()
    day_df = d[d.index.date == use_day]
    if not len(day_df):
        use_day = d.index[-1].date()
        day_df = d[d.index.date == use_day]
    if not len(day_df):
        return None, [], (None, None)
    prev_df = d[d.index.date < use_day]
    prev_close = round(float(prev_df["Close"].iloc[-1]), 2) if len(prev_df) else None
    prev_hl: Tuple[Optional[float], Optional[float]] = (None, None)
    if len(prev_df):
        last_pday = prev_df.index[-1].date()
        pday_slice = prev_df[prev_df.index.date == last_pday]
        prev_hl = (float(pday_slice["High"].max()), float(pday_slice["Low"].min()))
    day_open = round(float(day_df["Open"].iloc[0]), 2)
    c = day_df["Close"].to_numpy(float)
    h = day_df["High"].to_numpy(float)
    lo = day_df["Low"].to_numpy(float)
    tp = (h + lo + c) / 3.0
    vwap = np.cumsum(tp) / (np.arange(len(tp)) + 1.0)
    e20 = pd.Series(c).ewm(span=20, adjust=False).mean().to_numpy()
    e50 = pd.Series(c).ewm(span=50, adjust=False).mean().to_numpy()
    n_keep = min(len(day_df), 180)
    td = day_df.iloc[-n_keep:]
    bars = [
        {
            "t": idx.strftime("%H:%M"),
            "o": round(float(r.Open), 2),
            "h": round(float(r.High), 2),
            "l": round(float(r.Low), 2),
            "c": round(float(r.Close), 2),
            "vwap": round(float(v), 2),
            "e20": round(float(e), 2),
            "regime": "UP" if (float(r.Close) > v and e >= e5) else ("DOWN" if (float(r.Close) < v and e <= e5) else "RANGE"),
            "day_open": day_open,
            "prev_close": prev_close,
        }
        for (idx, r), v, e, e5 in zip(td.iterrows(), vwap[-n_keep:], e20[-n_keep:], e50[-n_keep:])
    ]
    return str(use_day), bars, prev_hl


def build_engine_pipeline_bundle(
    engine: Any,
    now: datetime,
    is_open_sess: bool,
    active_R: Optional[Dict[str, Any]],
    pos_ui: Optional[Dict[str, Any]],
    ticket_gates: Dict[str, Any],
    oc: Optional[Dict[str, Any]],
    trades_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Assemble `decision`, `pipeline`, `day_context`, and `spec_freeze` for `ScalpEngine.state()`."""
    dash_st = None
    if callable(getattr(engine, "struct_fn", None)):
        try:
            dash_st = engine.struct_fn()
        except Exception:
            dash_st = None
    tb_vix = engine.bars.frame("vix")
    vix_now = float(tb_vix["Close"].iloc[-1]) if len(tb_vix) else None
    day_ctx = compute_day_context(active_R, bars_1m=engine.bars_1m, dash_struct=dash_st, vix_level=vix_now)
    ev_g = (active_R or {}).get("event_gate") or check_scalp_event_gate(now, chain_pub=oc)
    rm_g = (active_R or {}).get("room_gate") or (
        check_room_to_target(
            str(active_R["best"]),
            float(active_R["price"]),
            float(active_R["setup"]["stop_pts"]),
            reading=active_R,
            bars_1m=engine.bars_1m,
            chain_pub=oc,
            prev_day_hl=engine.prev_day_hl,
        )
        if active_R
        else {"ok": True, "obstacles": [], "detail": "Calibrating…"}
    )
    tm_g = (active_R or {}).get("time_gate") or check_session_and_expiry_window(
        now,
        int(((active_R or {}).get("setup") or {}).get("hold", 15)),
        chain_pub=oc,
        tf_min=int((engine.M or {}).get("tf_min", S1_DEFAULT_TF_MIN)),
    )
    pipeline = evaluate_six_stage_pipeline(
        active_R, day_ctx, ev_g, rm_g, tm_g, ticket_gates, pos_ui, trail_on=engine.paper.trail
    )
    spec_freeze = get_spec_freeze_status(engine.M, trades_df, now=now)
    eff_edge = bool(((engine.M or {}).get("gate") or {}).get("ok")) or bool(
        (spec_freeze.get("forward_gate") or {}).get("ok")
    )
    decision = build_backend_decision_summary(
        is_open_sess,
        bool((engine.M or {}).get("ok")),
        eff_edge,
        bool((engine.drift.last_eval or {}).get("shadow_active")),
        active_R,
        pos_ui,
        rm_g,
        ev_g,
    )
    return {"decision": decision, "pipeline": pipeline, "day_context": day_ctx, "spec_freeze": spec_freeze}


# ---------------------------------------------------------------- 7. 5m / 15m Decision-Bar Benchmark (#3, #4)
def s1_resample_ohlcv(d: Optional[pd.DataFrame], tf_min: int) -> Optional[pd.DataFrame]:
    """Resample 1-minute IST session candles into clean `5m` or `15m` decision bars without cross-day bleed."""
    if d is None or not len(d) or tf_min <= 1:
        return d
    rule = f"{int(tf_min)}min"
    agg: Dict[str, str] = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
    if "Volume" in d.columns:
        agg["Volume"] = "sum"
    parts: List[pd.DataFrame] = []
    for _, grp in d.groupby(d.index.date):
        rs = grp.resample(rule, label="left", closed="left").agg(agg).dropna(subset=["Open", "Close"])
        if len(rs):
            parts.append(rs)
    return pd.concat(parts).sort_index() if parts else d.iloc[:0]


def s1_benchmark_timeframes(
    d: pd.DataFrame,
    bank: Optional[pd.DataFrame] = None,
    vix: Optional[pd.DataFrame] = None,
    cost: float = 2.0,
    rules: Optional[Dict[str, Any]] = None,
    timeframes: Tuple[int, ...] = (1, 5, 15),
    progress: Optional[Callable[[str], None]] = None,
    lock_choice: bool = False,
    force_rerun: bool = False,
) -> Dict[str, Any]:
    """Point 11: Compare 1m, 5m, and 15m decision-bar scalper models against the exact option cost hurdle.
    Once `lock_choice=True` locks the production choice in `scalp_tf_benchmark.json`, returns the locked
    record without re-running to cherry-pick a winner unless `force_rerun=True`."""
    from .scalp_v4 import load_historical_related_factors

    tf_out = S1_TF_BENCHMARK_FILE
    if rules is None and not force_rerun and tf_out.exists():
        try:
            cached_rep = json.loads(tf_out.read_text())
            if isinstance(cached_rep, dict) and cached_rep.get("locked") is True:
                return cached_rep
        except Exception:
            pass

    rows: List[Dict[str, Any]] = []
    base_rules = dict(S1_RULES)
    if rules:
        base_rules.update(rules)
    base_rules["extra_trials"] = 0

    for tf in timeframes:
        if progress:
            progress(f"benchmarking {tf}m decision bars...")
        d_tf = s1_resample_ohlcv(d, tf)
        b_tf = s1_resample_ohlcv(bank, tf)
        v_tf = s1_resample_ohlcv(vix, tf)
        assert d_tf is not None
        bar_atr = float((d_tf["High"] - d_tf["Low"]).median()) if len(d_tf) else 0.0
        tf_rules = dict(base_rules)
        tf_rules["tf_min"] = int(tf)
        if tf > 1 and rules is None:
            tf_rules["first_min"] = max(int(base_rules.get("first_min", 5)), tf)
            tf_rules["last_min"] = 345 if tf >= 15 else int(base_rules.get("last_min", 355))
        elif tf > 1:
            tf_rules["first_min"] = max(5, tf)
            tf_rules["last_min"] = 345
        rel_tf = load_historical_related_factors(d_tf.index, d_tf) if rules is None else None
        m_tf = s1_train(d_tf, b_tf, v_tf, cost=cost, rules=tf_rules, related=rel_tf)
        if not m_tf.get("ok"):
            rows.append({
                "tf": f"{tf}m",
                "ok": False,
                "reason": m_tf.get("reason", "insufficient bars"),
                "median_bar_range_pts": round(bar_atr, 2),
                "cost_to_bar_ratio": round(cost / max(0.5 * bar_atr, 0.01), 2) if bar_atr > 0 else None,
            })
            continue
        hold = m_tf["report"]["holdout"]
        sel = m_tf["report"]["selection"]
        bias = m_tf["report"].get("bias_audit") or {}
        rows.append({
            "tf": f"{tf}m",
            "ok": True,
            "days": m_tf["days"],
            "tradable_sides": m_tf.get("tradable_sides"),
            "median_bar_range_pts": round(bar_atr, 2),
            "option_move_per_bar_pts": round(0.5 * bar_atr, 2),
            "cost_pts": round(cost, 2),
            "bars_needed_to_cover_cost": round(cost / max(0.5 * bar_atr, 0.01), 2),
            "sel_trades": sel.get("trades", 0),
            "sel_calls": sel.get("calls", 0),
            "sel_puts": sel.get("puts", 0),
            "sel_avg_pts": sel.get("avg_pts", 0.0),
            "hold_trades": hold.get("trades", 0),
            "hold_calls": hold.get("calls", 0),
            "hold_puts": hold.get("puts", 0),
            "hold_win_pct": hold.get("win_pct", 0.0),
            "hold_avg_pts": hold.get("avg_pts", 0.0),
            "hold_pf": hold.get("profit_factor", 0.0),
            "dsr_prob": bias.get("dsr_prob", 0.0),
            "dir_skill_pct": m_tf["report"]["direction"].get("skill_pct", 0.0),
            "gate_ok": bool(m_tf["gate"]["ok"]),
        })

    best_ok = [r for r in rows if r.get("ok") and int(r.get("sel_trades", 0)) > 0] or [r for r in rows if r.get("ok")]

    def _tf_rank(r: Dict[str, Any]) -> Tuple[int, float]:
        ts = r.get("tradable_sides") or {}
        both_sides = int(bool(ts.get("CALL")) and bool(ts.get("PUT")))
        return (both_sides, float(r.get("sel_avg_pts", -999.0)))

    rec_tf = max(best_ok, key=_tf_rank)["tf"] if best_ok else S1_DEFAULT_TF
    out = {
        "generated_at": datetime.now(IST).strftime("%Y-%m-%d %H:%M"),
        "cost_pts": round(cost, 2),
        "recommended_tf": rec_tf,
        "locked": bool(lock_choice),
        "rows": rows,
    }
    try:
        tf_out.parent.mkdir(parents=True, exist_ok=True)
        tf_out.write_text(json.dumps(out, indent=2))
    except Exception as exc:
        log.debug("Could not save scalp timeframe benchmark: %s", exc)
    return out


def s1_benchmark_text(rep: Dict[str, Any]) -> str:
    lines = [
        f"\nDECISION-BAR TIMEFRAME BENCHMARK (all-in option cost = {rep.get('cost_pts', 2.0):.2f} pts)",
        "  TF   BarRange  OptMove/Bar  BarsForCost  SelTr(C/P)   HoldTr(C/P)  HoldAvg   PF     DSR   DirSkill  Gate",
    ]
    for r in rep.get("rows") or []:
        if not r.get("ok"):
            lines.append(f"  {r['tf']:<4} unavailable ({r.get('reason')})")
            continue
        lines.append(
            f"  {r['tf']:<4} {r['median_bar_range_pts']:>6.1f}p     {r['option_move_per_bar_pts']:>6.2f}p"
            f"       {r['bars_needed_to_cover_cost']:>5.2f}x"
            f"   {r['sel_trades']:>4}({r['sel_calls']}/{r['sel_puts']})"
            f"   {r['hold_trades']:>4}({r['hold_calls']}/{r['hold_puts']})"
            f"   {r['hold_avg_pts']:>+6.2f}p  {r['hold_pf']:>4.2f}  {r['dsr_prob']:>5.3f}"
            f"  {r['dir_skill_pct']:>+6.2f}%  {'PASS' if r['gate_ok'] else 'SHADOW'}"
        )
    lines.append(f"  => Best net expectancy after costs: {rep.get('recommended_tf', '5m')}")
    return "\n".join(lines)


# ---------------------------------------------------------------- 8. Spec Freeze & 200-Trade Forward Tracker (#2, #4, #5, #6, #7)
class SpecFrozenError(RuntimeError):
    """Raised when `--retrain` or specification edits are attempted while the scalp spec is frozen."""


def _spec_freeze_path(path: Optional[Path] = None) -> Path:
    return path if path is not None else S1_SPEC_FREEZE_FILE


def is_spec_frozen(path: Optional[Path] = None) -> Tuple[bool, Optional[Dict[str, Any]]]:
    target = _spec_freeze_path(path)
    if not target.exists():
        return False, None
    try:
        meta = json.loads(target.read_text())
    except Exception:
        return False, None
    return bool(isinstance(meta, dict) and meta.get("frozen") is True), meta


def enforce_spec_freeze_guard(
    force_retrain: bool = False,
    path: Optional[Path] = None,
    current_spec_id: Optional[str] = None,
) -> None:
    """Item #4: Refuse `--retrain` and refuse model-spec edits while frozen unless explicitly unfrozen first."""
    frozen, meta = is_spec_frozen(path=path)
    if not frozen or not meta:
        return
    frozen_tf = str(meta.get("tf") or S1_DEFAULT_TF)
    cur_spec = str(current_spec_id or s1_spec_hash(frozen_tf))
    exp_spec = str(meta.get("spec_id") or "")
    if exp_spec and cur_spec != exp_spec:
        raise SpecFrozenError(
            f"Scalp spec is FROZEN (spec_id={exp_spec} since {meta.get('frozen_since')}), but active code has "
            f"spec_id={cur_spec}. Revert spec edits or run 'python nifty50_bot.py scalp --unfreeze' "
            f"(unfreezing resets the 200-trade forward-test counter)."
        )
    if force_retrain:
        raise SpecFrozenError(
            f"Scalp spec is FROZEN ({meta.get('version')} · {exp_spec} since {meta.get('frozen_since')}). "
            f"--retrain is blocked while frozen. Run 'python nifty50_bot.py scalp --unfreeze' first "
            f"(unfreezing resets the forward-test counter)."
        )


def unfreeze_scalp_spec(
    reason: str = "manual unfreeze",
    path: Optional[Path] = None,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Item #4: Explicitly unfreeze the scalper specification and reset the forward-test counter."""
    now_dt = now or datetime.now(IST)
    target = _spec_freeze_path(path)
    prev: Dict[str, Any] = {}
    if target.exists():
        try:
            prev = json.loads(target.read_text()) or {}
        except Exception:
            prev = {}
    now_s = now_dt.strftime("%Y-%m-%d %H:%M:%S")
    reset_n = int(prev.get("reset_count") or prev.get("unfreeze_count") or 0) + 1
    payload = {
        **prev,
        "frozen": False,
        "unfrozen_at": now_s,
        "unfreeze_reason": str(reason or "manual unfreeze"),
        "forward_reset_at": now_s,
        "reset_count": reset_n,
        "unfreeze_count": reset_n,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, target)
    return payload


def freeze_scalp_spec(
    M: Optional[Dict[str, Any]] = None,
    path: Optional[Path] = None,
    now: Optional[datetime] = None,
    target_trades: int = 200,
    review_min_trades: int = 50,
    review_target_trades: int = 100,
    review_window_days: int = 90,
    require_clean_git: bool = False,
    stability_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Points 4, 5, 10, 11, 12 & 13: Freeze the active scalper specification (`spec_id`, `tf`, `version`, `config_id`, `git_commit`),
    verifying stability-audit trade-count consistency, targeting 50-100 forward trades, and enforcing the strict
    100-trade / 0.95-DSR / CI>0 live-capital gate."""
    import subprocess

    from .governance import git_head_commit

    if require_clean_git:
        proc = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=normal"],
            cwd=str(_cfg.ROOT_DIR),
            capture_output=True,
            text=True,
            check=False,
        )
        dirty = [
            ln for ln in (proc.stdout or "").splitlines()
            if ln.strip() and not ln[3:].startswith("data/")
        ]
        if dirty:
            raise SpecFrozenError(
                f"Cannot freeze spec with {len(dirty)} uncommitted file(s) ({dirty[0].strip()}). Commit all code changes first."
            )

    now_dt = now or datetime.now(IST)
    target = _spec_freeze_path(path)
    prev: Dict[str, Any] = {}
    if target.exists():
        try:
            prev = json.loads(target.read_text()) or {}
        except Exception:
            prev = {}
    now_s = now_dt.strftime("%Y-%m-%d %H:%M:%S")
    reset_at = str(prev.get("forward_reset_at") or "")
    since_s = max(now_s, reset_at) if reset_at else now_s
    use_tf = str((M or {}).get("tf") or S1_DEFAULT_TF)
    cur_spec = s1_spec_hash(use_tf)

    sel_rep = ((M or {}).get("report") or {}).get("selection") or {}
    sel_days = max(1, int(sel_rep.get("days") or 969))
    sel_trades_n = int(sel_rep.get("trades") or 0)

    stab_summary: Optional[Dict[str, Any]] = None
    stab_file = stability_path or S1_STABILITY_AUDIT_FILE
    if stab_file.exists():
        try:
            st_raw = json.loads(stab_file.read_text())
            st_trades = int(st_raw.get("sel_trades") or 0)
            counts_match = (sel_trades_n == 0) or (st_trades == sel_trades_n)
            if st_raw.get("spec_id") == cur_spec and counts_match:
                stab_summary = {
                    "stable": bool(st_raw.get("stable")),
                    "runs_checked": int(st_raw.get("runs_checked", 3)),
                    "checked_at": st_raw.get("checked_at"),
                    "sel_trades": st_raw.get("sel_trades"),
                    "sel_calls": st_raw.get("sel_calls"),
                    "sel_puts": st_raw.get("sel_puts"),
                    "tradable_sides": st_raw.get("tradable_sides"),
                }
            elif require_clean_git and st_raw.get("spec_id") == cur_spec and not counts_match:
                raise ValueError(
                    f"Stability audit mismatch ({st_trades} vs {sel_trades_n} selection trades) — run 'python nifty50_bot.py scalp --check-stability' first."
                )
        except ValueError:
            raise
        except Exception:
            stab_summary = None

    est_per_day = round(sel_trades_n / sel_days, 3) if sel_trades_n > 0 else 0.1
    trading_sessions_90d = int(round(review_window_days * 5.0 / 7.0 * 0.96))
    est_90d_trades = max(1, int(round(est_per_day * trading_sessions_90d)))

    payload = {
        "frozen": True,
        "spec_id": cur_spec,
        "tf": use_tf,
        "version": (M or {}).get("version", S1_VERSION),
        "config_id": s1_config_fingerprint(M) if M and M.get("ok") else f"{S1_VERSION}-frozen",
        "git_commit": git_head_commit(),
        "frozen_since": since_s,
        "frozen_date": since_s[:10],
        "holdout_last_date": str((M or {}).get("last") or ""),
        "target_trades": int(target_trades),
        "review_min_trades": int(review_min_trades),
        "review_target_trades": int(review_target_trades),
        "review_window_days": int(review_window_days),
        "review_horizon_months": round(review_window_days / 30.0, 1),
        "expected_trades_per_day": est_per_day,
        "expected_trades_in_review_window": est_90d_trades,
        "go_live_min_trades": 100,
        "go_live_min_dsr": 0.95,
        "require_ci_positive": True,
        "no_retrain_during_forward_test": True,
        "stability_audit": stab_summary,
        "reset_count": int(prev.get("reset_count") or 0),
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, target)
    return payload


def _forward_go_live_metrics(non_prac: pd.DataFrame, min_trades: int = 100, min_dsr: float = 0.95) -> Dict[str, Any]:
    """Item #7: Strict go-live gate evaluated ONLY on post-freeze forward trades (100+ trades, DSR >= 0.95, 95% CI > 0)."""
    from .governance import s1_overfit_metrics

    n_tr = int(len(non_prac))
    if n_tr == 0 or "option_pts" not in non_prac.columns:
        return {
            "ok": False,
            "trades": 0,
            "min_trades": min_trades,
            "dsr_prob": 0.0,
            "min_dsr_prob": min_dsr,
            "ci95_pts": [0.0, 0.0],
            "why": f"0/{min_trades} post-freeze forward trades collected",
        }
    pts = pd.to_numeric(non_prac["option_pts"], errors="coerce").fillna(0.0).to_numpy(float)
    d_arr = np.array([str(x)[:10] for x in non_prac["entry_time"].astype(str)])
    tr_mat = np.column_stack([np.arange(n_tr, dtype=float), np.ones(n_tr, dtype=float), pts])
    ov = s1_overfit_metrics(tr_mat, d_arr, [{"trial": 1}], extra_trials=0)
    dsr = float(ov.get("dsr_prob") or 0.0)
    ci = list(ov.get("holdout_ci95_pts") or [0.0, 0.0])
    ok = bool(n_tr >= min_trades and float(np.mean(pts)) > 0.0 and dsr >= min_dsr and float(ci[0]) > 0.0)
    if ok:
        why = f"Forward edge proven: {n_tr} trades, {float(np.mean(pts)):+.2f}p/tr, DSR {dsr:.3f}, 95% CI [{ci[0]:+.2f}, {ci[1]:+.2f}]p"
    elif n_tr < min_trades:
        why = f"Collecting forward trades: {n_tr}/{min_trades} (avg {float(np.mean(pts)):+.2f}p, DSR {dsr:.3f})"
    elif float(ci[0]) <= 0.0:
        why = f"Forward 95% CI [{ci[0]:+.2f}, {ci[1]:+.2f}]p includes zero"
    else:
        why = f"Forward DSR {dsr:.3f} < {min_dsr:.2f} requirement"
    return {
        "ok": ok,
        "trades": n_tr,
        "min_trades": min_trades,
        "avg_pts": round(float(np.mean(pts)), 2),
        "dsr_prob": dsr,
        "min_dsr_prob": min_dsr,
        "ci95_pts": ci,
        "why": why,
    }


def get_spec_freeze_status(
    M: Optional[Dict[str, Any]],
    trades_df: Optional[pd.DataFrame],
    path: Optional[Path] = None,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Items #4-#7: Return current spec-freeze metadata, forward-test trade progress toward the 200-trade milestone,
    breakdown by side/regime/exit_reason, and strict 100-trade / 0.95-DSR / CI>0 forward go-live gate."""
    from .scalp_v4 import scalp_trade_breakdown

    now_dt = now or datetime.now(IST)
    target = _spec_freeze_path(path)
    use_tf = str((M or {}).get("tf") or S1_DEFAULT_TF)
    cur_spec = s1_spec_hash(use_tf)
    cur_ver = (M or {}).get("version", S1_VERSION)
    cur_tf = use_tf
    cur_cfg = s1_config_fingerprint(M) if M and M.get("ok") else ""

    meta: Optional[Dict[str, Any]] = None
    if target.exists():
        try:
            meta = json.loads(target.read_text())
        except Exception:
            meta = None

    if not meta or not meta.get("frozen"):
        target_n = max(1, int((meta or {}).get("target_trades", 200)))
        return {
            "frozen": False,
            "spec_matches": True,
            "spec_id": cur_spec,
            "tf": cur_tf,
            "version": cur_ver,
            "config_id": cur_cfg,
            "frozen_since": str((meta or {}).get("unfrozen_at") or ""),
            "frozen_date": "",
            "days_elapsed": 0,
            "target_trades": target_n,
            "forward_trades": 0,
            "forward_exec_trades": 0,
            "forward_calls": 0,
            "forward_puts": 0,
            "forward_net_rs": 0.0,
            "progress_pct": 0.0,
            "ready_for_review": False,
            "reset_count": int((meta or {}).get("reset_count") or 0),
            "forward_breakdown": scalp_trade_breakdown(pd.DataFrame(), target_review_trades=target_n),
            "forward_gate": _forward_go_live_metrics(pd.DataFrame()),
        }

    frozen_since = str(meta.get("frozen_since") or now_dt.strftime("%Y-%m-%d 00:00:00"))
    frozen_date = str(meta.get("frozen_date") or frozen_since[:10])
    target_n = max(1, int(meta.get("target_trades", 200)))
    min_live_n = max(1, int(meta.get("go_live_min_trades", 100)))
    min_live_dsr = float(meta.get("go_live_min_dsr", 0.95))
    frozen_tf = str(meta.get("tf") or cur_tf)
    spec_for_frozen_tf = s1_spec_hash(frozen_tf)
    spec_matches = (str(meta.get("spec_id") or "") == spec_for_frozen_tf) and (frozen_tf == cur_tf)
    hold_last = str(meta.get("holdout_last_date") or "")

    fwd_exec = 0
    fwd_all = 0
    fwd_calls = 0
    fwd_puts = 0
    fwd_net_rs = 0.0
    days_elapsed = 0
    non_prac = pd.DataFrame()
    try:
        days_elapsed = max(0, (now_dt.date() - date.fromisoformat(frozen_date[:10])).days)
    except Exception:
        days_elapsed = 0

    if spec_matches and trades_df is not None and len(trades_df) and "entry_time" in trades_df.columns:
        v_col = (
            pd.to_numeric(trades_df["valid"], errors="coerce").fillna(1).astype(int) == 1
            if "valid" in trades_df.columns
            else pd.Series(True, index=trades_df.index)
        )
        et_str = trades_df["entry_time"].astype(str)
        since_m = et_str >= frozen_since
        # Item #5: Only trades on new days strictly after the historical holdout end date count
        new_day_m = (et_str.str[:10] > hold_last) if hold_last else pd.Series(True, index=trades_df.index)
        if "config_id" in trades_df.columns and meta.get("version"):
            ver_prefix = str(meta["version"])
            cfg_col = trades_df["config_id"].fillna("").astype(str)
            ver_m = (cfg_col == "") | cfg_col.str.startswith(ver_prefix)
        else:
            ver_m = pd.Series(True, index=trades_df.index)
        fwd = trades_df[v_col & since_m & new_day_m & ver_m]
        if len(fwd):
            non_prac = fwd[fwd["kind"].isin(["signal", "manual", "shadow"])] if "kind" in fwd.columns else fwd
            exec_only = fwd[fwd["kind"].isin(["signal", "manual"])] if "kind" in fwd.columns else fwd
            fwd_exec = int(len(exec_only))
            fwd_all = int(len(non_prac))
            if "side" in non_prac.columns:
                fwd_calls = int((non_prac["side"] == "CALL").sum())
                fwd_puts = int((non_prac["side"] == "PUT").sum())
            if "rs" in non_prac.columns:
                fwd_net_rs = round(float(pd.to_numeric(non_prac["rs"], errors="coerce").fillna(0.0).sum()), 0)

    pct_trades = round(min(100.0, 100.0 * fwd_all / target_n), 1)
    rev_min_n = max(1, int(meta.get("review_min_trades", 50)))
    rev_target_n = max(rev_min_n, int(meta.get("review_target_trades", 100)))
    rev_days = max(1, int(meta.get("review_window_days", 90)))
    pct = round(min(100.0, 100.0 * fwd_all / rev_target_n), 1)
    fwd_capture_pct: Optional[float] = None
    if len(non_prac) and "peak_rs" in non_prac.columns and "rs" in non_prac.columns:
        pk_s = pd.to_numeric(non_prac["peak_rs"], errors="coerce")
        rs_s = pd.to_numeric(non_prac["rs"], errors="coerce").fillna(0.0)
        m_pk = pk_s.notna()
        if m_pk.any():
            pos_real = float(rs_s[m_pk & (rs_s > 0)].sum())
            pk_tot = float(np.maximum(pk_s[m_pk].clip(lower=0.0), rs_s[m_pk].clip(lower=0.0)).sum())
            fwd_capture_pct = round(100.0 * pos_real / pk_tot, 1) if pk_tot > 0 else 0.0
    return {
        "frozen": bool(meta.get("frozen", True) and spec_matches),
        "spec_matches": spec_matches,
        "spec_id": str(meta.get("spec_id") or cur_spec),
        "tf": str(meta.get("tf") or cur_tf),
        "version": cur_ver,
        "config_id": cur_cfg or str(meta.get("config_id") or ""),
        "git_commit": str(meta.get("git_commit") or ""),
        "frozen_since": frozen_since,
        "frozen_date": frozen_date,
        "days_elapsed": days_elapsed,
        "review_window_days": rev_days,
        "review_min_trades": rev_min_n,
        "review_target_trades": rev_target_n,
        "expected_trades_in_review_window": int(meta.get("expected_trades_in_review_window") or 0),
        "target_trades": target_n,
        "forward_trades": fwd_all,
        "forward_exec_trades": fwd_exec,
        "forward_calls": fwd_calls,
        "forward_puts": fwd_puts,
        "forward_net_rs": fwd_net_rs,
        "forward_capture_pct": fwd_capture_pct,
        "progress_pct": max(pct, pct_trades),
        "ready_for_review": bool(fwd_all >= rev_min_n),
        "stability_audit": meta.get("stability_audit"),
        "reset_count": int(meta.get("reset_count") or 0),
        "forward_breakdown": scalp_trade_breakdown(non_prac, target_review_trades=rev_min_n),
        "forward_gate": _forward_go_live_metrics(non_prac, min_trades=min_live_n, min_dsr=min_live_dsr),
    }


# ---------------------------------------------------------------- 9. Off-Hot-Path Briefings & Reviews (#37, #39)
def generate_premarket_briefing(
    day_ctx: Dict[str, Any],
    event_g: Dict[str, Any],
    spec_status: Dict[str, Any],
) -> Dict[str, Any]:
    """Item #39: Pre-open structured briefing (runs off the hot path before 09:15 or on demand)."""
    bias = day_ctx.get("bias", "NEUTRAL")
    plan = (
        "Focus on long CALL setups above session VWAP & opening range high."
        if bias == "CALL"
        else "Focus on long PUT setups below session VWAP & opening range low."
        if bias == "PUT"
        else "Two-sided tape — wait for 09:15–09:30 opening range breakout with volume confirmation."
    )
    risks = [*event_g.get("reasons", []), *event_g.get("warnings", [])]
    return {
        "bias": bias,
        "score": day_ctx.get("score", 0.0),
        "summary": day_ctx.get("summary", ""),
        "size_mult": min(float(day_ctx.get("size_mult", 1.0)), float(event_g.get("size_mult", 1.0))),
        "plan": plan,
        "risks": risks,
        "spec_badge": f"Spec {spec_status.get('version')} frozen since {spec_status.get('frozen_date')} ({spec_status.get('forward_trades')}/{spec_status.get('target_trades')} tr)",
    }


def generate_eod_trade_review(trades_df: Optional[pd.DataFrame], day: Optional[date] = None) -> Dict[str, Any]:
    """Item #39: Post-close EOD scalp review summarizing CALL vs PUT expectancy, profit capture, and exit mix."""
    use_day = str(day or today_ist())
    if trades_df is None or trades_df.empty or "entry_time" not in trades_df.columns:
        return {"date": use_day, "trades": 0, "headline": "No scalp trades recorded for session.", "notes": []}
    sub = trades_df[trades_df["entry_time"].astype(str).str[:10] == use_day]
    if sub.empty:
        return {"date": use_day, "trades": 0, "headline": f"0 trades on {use_day} — strict EV/gate discipline preserved.", "notes": []}
    rs = pd.to_numeric(sub["rs"], errors="coerce").fillna(0.0)
    wins = int((rs > 0).sum())
    calls = int((sub["side"] == "CALL").sum()) if "side" in sub.columns else 0
    puts = int((sub["side"] == "PUT").sum()) if "side" in sub.columns else 0
    reasons = sub["reason"].astype(str).value_counts().head(3).to_dict() if "reason" in sub.columns else {}
    return {
        "date": use_day,
        "trades": int(len(sub)),
        "calls": calls,
        "puts": puts,
        "win_pct": round(100.0 * wins / len(sub), 1),
        "net_rs": round(float(rs.sum()), 0),
        "top_exits": reasons,
        "headline": f"{len(sub)} trades ({calls}C/{puts}P), {round(100.0 * wins / len(sub), 1)}% win, net ₹{rs.sum():+,.0f}",
    }


# ---------------------------------------------------------------- 10. Angel One NFO Option-Chain & Futures Adapter (#42)
_ANGEL_SHARED: Dict[str, Any] = {"client": None, "failed_ts": 0.0}


def _get_angel_client(angel: Any = None) -> Any:
    if angel is not None:
        return angel
    if not AngelData.available():
        return None
    if _ANGEL_SHARED["client"] is not None:
        return _ANGEL_SHARED["client"]
    import time as _t

    if _t.time() - float(_ANGEL_SHARED["failed_ts"]) < 300.0:
        return None
    try:
        _ANGEL_SHARED["client"] = AngelData()
        return _ANGEL_SHARED["client"]
    except Exception as exc:
        _ANGEL_SHARED["failed_ts"] = _t.time()
        log.debug("AngelData NFO client unavailable: %s", exc)
        return None


def _load_nfo_nifty_instruments(instruments_file: Optional[Path] = None) -> List[Dict[str, Any]]:
    p = instruments_file or _cfg.INSTRUMENTS_FILE
    if not p.exists():
        return []
    try:
        raw = json.loads(p.read_text())
        rows = raw.get("data", raw) if isinstance(raw, dict) else raw
        if not isinstance(rows, list):
            return []
        return [
            r for r in rows
            if isinstance(r, dict)
            and str(r.get("exch_seg", "")).upper() == "NFO"
            and str(r.get("name", "")).upper() == "NIFTY"
        ]
    except Exception:
        return []


def angel_nfo_option_chain(
    spot: Optional[float],
    angel: Any = None,
    instruments: Optional[List[Dict[str, Any]]] = None,
    today: Optional[date] = None,
) -> Optional[Dict[str, Any]]:
    """Item #42: Fetch real-time NIFTY NFO option chain (LTP, best bid/ask, OI, volume) via Angel One SmartAPI
    `getMarketData('FULL', ...)` and return NSE-compatible `records.data` payload."""
    cli = _get_angel_client(angel)
    if cli is None or not spot or spot <= 0:
        return None
    inst = instruments if instruments is not None else _load_nfo_nifty_instruments()
    opts = [r for r in inst if str(r.get("instrumenttype", "")).upper() == "OPTIDX"]
    if not opts:
        return None

    ref_day = today or today_ist()
    parsed: List[Tuple[date, str, float, str, str]] = []
    for r in opts:
        exp_raw = str(r.get("expiry") or "").strip()
        exp_d: Optional[date] = None
        for fmt in ("%d%b%Y", "%d-%b-%Y", "%Y-%m-%d"):
            try:
                exp_d = datetime.strptime(exp_raw.title() if fmt == "%d%b%Y" else exp_raw, fmt).date()
                break
            except ValueError:
                continue
        if exp_d is None or exp_d < ref_day:
            continue
        sym = str(r.get("symbol") or "")
        kind = "CE" if sym.endswith("CE") else ("PE" if sym.endswith("PE") else "")
        tok = str(r.get("token") or "")
        try:
            raw_k = float(r.get("strike") or 0.0)
            strike = raw_k / 100.0 if raw_k > 200000 else raw_k
        except (TypeError, ValueError):
            continue
        if kind and tok and strike > 0:
            parsed.append((exp_d, exp_d.strftime("%d-%b-%Y"), strike, kind, tok))

    if not parsed:
        return None
    nearest_exp = min(p[0] for p in parsed)
    atm = round(float(spot) / 50.0) * 50.0
    near_contracts = [p for p in parsed if p[0] == nearest_exp and abs(p[2] - atm) <= 350.0]
    if not near_contracts:
        return None

    tokens = [p[4] for p in near_contracts[:48]]
    api_obj = getattr(cli, "api", cli)
    resp = api_obj.getMarketData("FULL", {"NFO": tokens})
    fetched = ((resp or {}).get("data") or {}).get("fetched") or []
    if not fetched:
        return None

    by_tok = {str(q.get("symbolToken") or q.get("token")): q for q in fetched if isinstance(q, dict)}
    by_strike: Dict[float, Dict[str, Any]] = {}
    exp_label = near_contracts[0][1]
    for _, exp_s, k_val, kind, tok in near_contracts:
        q = by_tok.get(tok)
        if not q:
            continue
        depth = q.get("depth") or {}
        buy0 = ((depth.get("buy") or [{}])[0]) or {}
        sell0 = ((depth.get("sell") or [{}])[0]) or {}
        row = by_strike.setdefault(k_val, {"strikePrice": k_val, "expiryDate": exp_s})
        row[kind] = {
            "openInterest": float(q.get("opnInterest") or q.get("oi") or 0.0),
            "changeinOpenInterest": float(q.get("netChangeOpnInterest") or q.get("doi") or 0.0),
            "totalTradedVolume": float(q.get("tradeVolume") or q.get("volume") or 0.0),
            "lastPrice": float(q.get("ltp") or 0.0),
            "bidprice": float(buy0.get("price") or 0.0) or None,
            "askPrice": float(sell0.get("price") or 0.0) or None,
            "underlyingValue": float(spot),
        }
    if not by_strike:
        return None
    return {
        "source": "Angel One NFO",
        "records": {
            "underlyingValue": float(spot),
            "expiryDates": [exp_label],
            "data": [by_strike[k] for k in sorted(by_strike)],
        },
    }


def angel_nfo_futures_quote(
    spot: Optional[float] = None,
    angel: Any = None,
    instruments: Optional[List[Dict[str, Any]]] = None,
    today: Optional[date] = None,
) -> Optional[Dict[str, Any]]:
    """Item #42: Fetch nearest NIFTY NFO futures quote + 5-level order-book depth via Angel One SmartAPI."""
    cli = _get_angel_client(angel)
    if cli is None:
        return None
    inst = instruments if instruments is not None else _load_nfo_nifty_instruments()
    futs = [r for r in inst if str(r.get("instrumenttype", "")).upper() == "FUTIDX"]
    if not futs:
        return None
    ref_day = today or today_ist()
    cands: List[Tuple[date, str, str]] = []
    for r in futs:
        exp_raw = str(r.get("expiry") or "").strip()
        exp_d: Optional[date] = None
        for fmt in ("%d%b%Y", "%d-%b-%Y", "%Y-%m-%d"):
            try:
                exp_d = datetime.strptime(exp_raw.title() if fmt == "%d%b%Y" else exp_raw, fmt).date()
                break
            except ValueError:
                continue
        tok = str(r.get("token") or "")
        if exp_d and exp_d >= ref_day and tok:
            cands.append((exp_d, exp_d.strftime("%d-%b-%Y"), tok))
    if not cands:
        return None
    cands.sort(key=lambda x: x[0])
    _, exp_s, tok = cands[0]
    api_obj = getattr(cli, "api", cli)
    resp = api_obj.getMarketData("FULL", {"NFO": [tok]})
    fetched = ((resp or {}).get("data") or {}).get("fetched") or []
    if not fetched:
        return None
    q = fetched[0]
    depth = q.get("depth") or {}
    buys = depth.get("buy") or [{}]
    sells = depth.get("sell") or [{}]
    b0 = buys[0] if buys else {}
    s0 = sells[0] if sells else {}
    tbq = float(q.get("totBuyQuan") or sum(float(x.get("quantity") or 0) for x in buys))
    tsq = float(q.get("totSellQuan") or sum(float(x.get("quantity") or 0) for x in sells))
    return {
        "underlyingValue": spot,
        "stocks": [
            {
                "metadata": {
                    "instrumentType": "Index Futures",
                    "expiryDate": exp_s,
                    "identifier": f"ANGEL-NFO-{tok}",
                    "lastPrice": float(q.get("ltp") or 0.0),
                },
                "underlyingValue": spot,
                "marketDeptOrderBook": {
                    "totalBuyQuantity": tbq,
                    "totalSellQuantity": tsq,
                    "bid": [{"price": float(b0.get("price") or 0.0), "quantity": float(b0.get("quantity") or 0.0)}],
                    "ask": [{"price": float(s0.get("price") or 0.0), "quantity": float(s0.get("quantity") or 0.0)}],
                    "tradeInfo": {
                        "tradedVolume": float(q.get("tradeVolume") or 0.0),
                        "openInterest": float(q.get("opnInterest") or 0.0),
                    },
                },
            }
        ],
    }


__all__ = [
    "FII_HISTORY_COLS",
    "S1_SPEC_FREEZE_FILE",
    "S1_TF_BENCHMARK_FILE",
    "SECTOR_BASKETS",
    "SpecFrozenError",
    "VALID_FII_SOURCES",
    "angel_nfo_futures_quote",
    "angel_nfo_option_chain",
    "build_backend_decision_summary",
    "build_chart_bars_1m",
    "build_engine_pipeline_bundle",
    "check_room_to_target",
    "check_scalp_event_gate",
    "check_session_and_expiry_window",
    "compute_day_context",
    "compute_sector_breadth",
    "enforce_spec_freeze_guard",
    "ensure_fii_dii_history",
    "evaluate_six_stage_pipeline",
    "freeze_scalp_spec",
    "generate_eod_trade_review",
    "generate_premarket_briefing",
    "get_spec_freeze_status",
    "historical_backtest_gate_masks",
    "is_nse_trading_session",
    "is_spec_frozen",
    "read_fii_dii_context",
    "s1_benchmark_text",
    "s1_benchmark_timeframes",
    "s1_resample_ohlcv",
    "unfreeze_scalp_spec",
    "validate_day_context_weights",
]
