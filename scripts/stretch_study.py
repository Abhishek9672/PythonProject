#!/usr/bin/env python3
"""Counterfactual log for the "stretched above/below VWAP" block (scalp_v4 extension filter).

For one trading day it finds moments (11:00-14:30 IST) where Nifty was stretched from the session VWAP in a clean
trend and broke its 15-minute extreme - the moments where the frozen strategy refuses to chase - and records what a
CALL (or PUT) taken there would have done over the next 15 and 30 minutes, in Nifty points and in option points
(delta 0.5, minus the live cost). It never trades and never edits strategy files.

  python3 scripts/stretch_study.py                     # today, from data/history_1m/NSEI.csv
  python3 scripts/stretch_study.py --day 2026-12-10
  python3 scripts/stretch_study.py --csv server_data/2026-12-11/NSEI_1m_tail.csv --day 2026-12-11

Appends to docs/daily_review/stretch_counterfactual.csv (one row per case, de-duplicated) and prints the running totals,
so the daily review can decide on evidence whether an exception to the rule is worth un-freezing the spec for.
"""
from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "daily_review" / "stretch_counterfactual.csv"
STRETCH_PCT = 0.40        # % distance from session VWAP counted as "stretched"
GAP_MIN = 30              # one case per 30 minutes per side
DELTA = 0.5               # option delta used to translate Nifty points
COST_OPT_PTS = 1.6        # round-trip cost in option points (live 1.4 / model 2.0)


def load(csv: Path) -> pd.DataFrame:
    d = pd.read_csv(csv)
    d = d.rename(columns={d.columns[0]: "ts", "Open": "o", "High": "h", "Low": "l", "Close": "c"})
    d["ts"] = pd.to_datetime(d["ts"], errors="coerce", utc=True).dt.tz_convert("Asia/Kolkata")
    d = d.dropna(subset=["ts"]).sort_values("ts").reset_index(drop=True)
    d["day"] = d["ts"].dt.date
    d["tm"] = d["ts"].dt.hour * 60 + d["ts"].dt.minute
    return d


def cases_for_day(day: pd.DataFrame) -> pd.DataFrame:
    day = day.copy().reset_index(drop=True)
    day["vwap"] = ((day.h + day.l + day.c) / 3).expanding().mean()
    day["e20"] = day.c.ewm(span=100, adjust=False).mean()      # ~5-minute EMA20 on 1-minute bars
    day["e50"] = day.c.ewm(span=250, adjust=False).mean()
    day["hi15"] = day.h.rolling(15, min_periods=1).max().shift(1)
    day["lo15"] = day.l.rolling(15, min_periods=1).min().shift(1)
    day["dist"] = (day.c - day.vwap) / day.vwap * 100
    for h in (15, 30):
        day[f"f{h}"] = day.c.shift(-h) - day.c
    rows, last = [], {"CALL": -999, "PUT": -999}
    for _, r in day.iterrows():
        if not (11 * 60 <= r.tm <= 14 * 60 + 30) or pd.isna(r.f30):
            continue
        side = None
        if r.dist > STRETCH_PCT and r.e20 > r.e50 and r.c >= r.hi15:
            side, sg = "CALL", 1.0
        elif r.dist < -STRETCH_PCT and r.e20 < r.e50 and r.c <= r.lo15:
            side, sg = "PUT", -1.0
        if side and r.tm - last[side] >= GAP_MIN:
            last[side] = r.tm
            f15, f30 = sg * r.f15, sg * r.f30
            rows.append({
                "day": str(r.ts.date()), "time": r.ts.strftime("%H:%M"), "side": side, "nifty": round(r.c, 1),
                "dist_vwap_pct": round(r.dist, 2), "fwd15_nifty": round(f15, 1), "fwd30_nifty": round(f30, 1),
                "fwd30_opt_net": round(f30 * DELTA - COST_OPT_PTS, 2),
            })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(ROOT / "data" / "history_1m" / "NSEI.csv"))
    ap.add_argument("--day", default=dt.date.today().isoformat())
    ap.add_argument("--backfill", type=int, default=0, help="log the last N trading days found in the CSV instead of one day")
    a = ap.parse_args()
    d = load(Path(a.csv))
    if a.backfill:
        days = sorted(d["day"].unique())[-a.backfill:]
        day = d[d["day"].isin(days)]
        new = pd.concat([cases_for_day(g) for _, g in day.groupby("day")], ignore_index=True)
        a.day = f"last {a.backfill} trading days"
    else:
        day = d[d["day"] == dt.date.fromisoformat(a.day)]
        if day.empty:
            print(f"No 1-minute bars for {a.day} in {a.csv}")
            return
        new = cases_for_day(day)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=new.columns)
    parts = [x for x in (old, new) if len(x)]
    allc = pd.concat(parts, ignore_index=True) if parts else new.drop_duplicates(subset=["day", "time", "side"], keep="last")
    allc.sort_values(["day", "time"]).to_csv(OUT, index=False)
    print(f"{a.day}: {len(new)} stretched-trend case(s) logged")
    if len(new) and not a.backfill:
        print(new.to_string(index=False))
    if len(allc):
        n = len(allc)
        print(f"\nRunning total: {n} cases over {allc['day'].nunique()} days | mean fwd30 {allc.fwd30_nifty.mean():+.1f} Nifty pts"
              f" | mean net option pts after cost {allc.fwd30_opt_net.mean():+.2f} | win-after-cost {(allc.fwd30_opt_net > 0).mean():.0%}")
        print("Rule of thumb: need 30+ cases and a clearly positive net before asking to un-freeze the spec.")


if __name__ == "__main__":
    main()
