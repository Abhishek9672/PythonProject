"""Compare per-lot stop / trailing-giveback amounts on Nifty 1-minute history (research only; places no orders).

Same entries for every setting, so only the exit differs:
  entry  : 1-minute 20/50 EMA trend plus a break of the last 15-minute high (CALL) or low (PUT), 09:45-14:30 IST,
           filled at the next bar's open, then no new entry for 30 minutes (a trade never overlaps the next).
  option : delta 0.5 (option points = 0.5 x index points), lot = 65, round-trip cost 1.6 option points, plus 1.0
           point of slippage on a stop or trailing exit. Theta, gamma and IV changes are not modelled.
  exits  : hard stop at -S rupees per lot; once profit has reached G, a trail exits when profit falls G below its peak;
           otherwise a time exit after 30 minutes or at 15:10. In a bar that could hit both the stop and a profit,
           the stop is assumed to come first (the worst case).
Usage: python3 scripts/exit_backtest.py [--csv data/history_1m/NSEI.csv]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

LOT = 65
DELTA = 0.5
COST_PTS = 1.6
SLIP_PTS = 1.0
HOLD = 30
SETTINGS = [  # (stop Rs per lot, trail giveback Rs per lot or None for no trail)
    (300, 300), (400, 400), (500, 500), (600, 600), (800, 800), (1000, 1000), (1500, 1500),
    (600, None), (600, 400), (600, 800),
]


def load(csv: Path) -> pd.DataFrame:
    d = pd.read_csv(csv)
    d = d.rename(columns={d.columns[0]: "ts", "Open": "o", "High": "h", "Low": "l", "Close": "c"})
    d["ts"] = pd.to_datetime(d["ts"], errors="coerce", utc=True).dt.tz_convert("Asia/Kolkata")
    d = d.dropna(subset=["ts", "o", "h", "l", "c"]).sort_values("ts").reset_index(drop=True)
    d["day"] = d["ts"].dt.date
    d["hm"] = d["ts"].dt.hour * 60 + d["ts"].dt.minute
    return d


def find_entries(d: pd.DataFrame) -> list[dict]:
    c = d["c"]
    e20, e50 = c.ewm(span=20, adjust=False).mean(), c.ewm(span=50, adjust=False).mean()
    hi15 = d["h"].rolling(15).max().shift(1)
    lo15 = d["l"].rolling(15).min().shift(1)
    up = ((e20 > e50) & (c > hi15)).to_numpy()
    dn = ((e20 < e50) & (c < lo15)).to_numpy()
    day, hm = d["day"].to_numpy(), d["hm"].to_numpy()
    out, i, n = [], 50, len(d)
    while i < n - 2:
        if day[i] == day[i + 1] and 9 * 60 + 45 <= hm[i] <= 14 * 60 + 30 and (up[i] or dn[i]):
            e = i + 1                                   # filled at the next bar's open
            end = e
            while end + 1 < n and day[end + 1] == day[e] and hm[end + 1] <= 15 * 60 + 10 and end + 1 < e + HOLD:
                end += 1
            out.append({"e": e, "end": end, "side": 1 if up[i] else -1, "day": day[e]})
            i = e + HOLD
        else:
            i += 1
    return out


def simulate(d: pd.DataFrame, tr: dict, stop_rs: float, give_rs: float | None) -> tuple[float, str]:
    """Net rupees per lot and how the trade ended."""
    s = tr["side"]
    e, end = tr["e"], tr["end"]
    o = d["o"].to_numpy()[e]
    hi, lo, cl = d["h"].to_numpy()[e:end + 1], d["l"].to_numpy()[e:end + 1], d["c"].to_numpy()[e:end + 1]
    fav = DELTA * ((hi - o) if s == 1 else (o - lo))          # best profit inside each bar, option points
    adv = DELTA * ((o - lo) if s == 1 else (hi - o))          # worst loss inside each bar
    peak_prev = np.concatenate(([0.0], np.maximum.accumulate(fav)[:-1]))
    stop = stop_rs / LOT
    give = None if give_rs is None else give_rs / LOT
    trail_hit = np.zeros(len(hi), bool)
    if give is not None:
        trail_hit = (peak_prev >= give) & (-adv <= peak_prev - give)
    stop_hit = adv >= stop
    hit = trail_hit | stop_hit
    if hit.any():
        k = int(np.argmax(hit))
        if trail_hit[k]:
            pts, how = float(peak_prev[k] - give), "trail"      # type: ignore[operator]
        else:
            pts, how = -stop, "stop"
        return (pts - COST_PTS - SLIP_PTS) * LOT, how
    pts = DELTA * ((cl[-1] - o) if s == 1 else (o - cl[-1]))
    return (pts - COST_PTS) * LOT, "time"


def summarise(rows: pd.DataFrame, label: str) -> dict:
    n = len(rows)
    w, l = rows[rows.rs > 0].rs, rows[rows.rs <= 0].rs
    daily = rows.groupby("day").rs.sum()
    return {
        "setting": label, "trades": n, "win_pct": round(100 * len(w) / n, 1),
        "avg_win": round(w.mean()) if len(w) else 0, "avg_loss": round(l.mean()) if len(l) else 0,
        "net_per_trade": round(rows.rs.mean(), 1), "profit_factor": round(w.sum() / abs(l.sum()), 2) if len(l) and l.sum() else 0,
        "stopped_pct": round(100 * (rows.how == "stop").mean(), 1), "trailed_pct": round(100 * (rows.how == "trail").mean(), 1),
        "net_total_1lot": round(rows.rs.sum()), "day_avg": round(daily.mean()), "days_up_pct": round(100 * (daily > 0).mean(), 1),
        "worst_day": round(daily.min()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/history_1m/NSEI.csv")
    a = ap.parse_args()
    d = load(Path(a.csv))
    entries = find_entries(d)
    days = sorted({t["day"] for t in entries})
    recent = set(days[-250:])
    print(f"{len(d):,} bars, {d['day'].nunique()} sessions, {len(entries)} entries on {len(days)} days "
          f"(CALL {sum(t['side'] == 1 for t in entries)}, PUT {sum(t['side'] == -1 for t in entries)})")
    res_all, res_recent, res_side = [], [], []
    for stop, give in SETTINGS:
        rows = []
        for t in entries:
            rs, how = simulate(d, t, stop, give)
            rows.append({"day": t["day"], "side": t["side"], "rs": rs, "how": how})
        r = pd.DataFrame(rows)
        label = f"stop {stop} / trail {give if give else 'none'}"
        res_all.append(summarise(r, label))
        res_recent.append(summarise(r[r.day.isin(recent)], label))
        for sd, nm in ((1, "CALL"), (-1, "PUT")):
            x = r[r.side == sd]
            res_side.append({"setting": label, "side": nm, "trades": len(x), "net_per_trade": round(x.rs.mean(), 1)})
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print("\nALL DAYS (Rs per 1 lot; multiply by lots for real size)")
    print(pd.DataFrame(res_all).to_string(index=False))
    print("\nLAST 250 TRADING DAYS")
    print(pd.DataFrame(res_recent).to_string(index=False))
    print("\nBY SIDE (net Rs per trade)")
    print(pd.DataFrame(res_side).pivot(index="setting", columns="side", values="net_per_trade").to_string())
    out = Path("docs/daily_review")
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(res_all).to_csv(out / "exit_backtest.csv", index=False)


if __name__ == "__main__":
    main()
