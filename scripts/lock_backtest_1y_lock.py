"""Step 2 of 2. Usage: python3 scripts/lock_backtest_1y_lock.py

Replay the 1-year holdout trades through the current day lock (niftybot/day_lock.py) at target Rs 5,000."""
import json, sys
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from niftybot import day_lock as dl
from niftybot.config import IST

ROOT = Path(__file__).resolve().parents[1]
SP = str(ROOT / "docs" / "daily_review" / "lock_backtest_1y") + "/"
meta = json.load(open(SP + "meta.json"))
T = pd.read_csv(SP + "holdout_trades.csv", parse_dates=["entry_time"])
LOT, DELTA, COST = 65, float(meta["delta"]), float(meta["cost_pts"])
PREMIUM = 150.0          # assumed ATM premium, only for STT/exchange-fee estimate
SLIP_RS_PER_LOT = 1.0 * LOT   # 1 option point slippage when the lock/cap forces an exit
all_days = pd.bdate_range(meta["holdout_from"], meta["last_day"])
trade_days = sorted(set(T["day"]))
n_days = meta["trading_days"]

def run(lots_wanted, lock_settings):
    """lock_settings None = no day lock (today's code with the lock switched off)."""
    S = dl.validate_settings({**dl.DEFAULTS, **(lock_settings or {})}) if lock_settings else None
    rows, day_rows = [], []
    for day, g in T.groupby("day", sort=True):
        st = dl.DayLockState(day=day)
        t0 = pd.Timestamp(day + " 09:15", tz=IST).to_pydatetime()
        net = 0.0
        dec = dl.update(st, 0.0, t0, S) if S else None
        n_taken = n_skip = 0
        stop_why = ""
        for _, r in g.iterrows():
            ent = r.entry_time.to_pydatetime()
            ext = ent + timedelta(minutes=int(r.minutes))
            lots = lots_wanted
            if S:
                dec = dl.update(st, net, ent, S)
                risk_lot = (DELTA * abs(float(r.stop_nifty_pts)) + COST) * LOT
                if dl.entry_block_reason(dec) is not None:
                    n_skip += 1; continue
                lots = dl.lots_within_budget(dec, risk_lot, lots_wanted)
                if lots <= 0:
                    n_skip += 1; continue
            charges = dl.estimate_charges(2, PREMIUM * LOT * lots * 2, dl.DEFAULTS)
            rs = float(r.net_pts) * LOT * lots - charges
            forced = ""
            if S:
                # open-trade swing: peak during the trade (from the trade's best Nifty move)
                peak_open = max(0.0, (DELTA * float(r.mfe_pts) - COST) * LOT * lots - charges)
                dec_mid = dl.update(st, net + peak_open, ent, S)        # floor can rise while the trade is open
                fl = st.floor
                end_net = net + rs
                if fl is not None and end_net < fl and not dec_mid.halted:
                    rs = (fl - net) - SLIP_RS_PER_LOT * lots; forced = "lock_floor"
                elif fl is None and S["daily_loss_cap_rs"] > 0 and end_net <= -S["daily_loss_cap_rs"]:
                    rs = (-S["daily_loss_cap_rs"] - net) - SLIP_RS_PER_LOT * lots; forced = "loss_cap"
            net += rs
            n_taken += 1
            rows.append({"day": day, "entry": str(ent), "side": r.side, "lots": lots, "rs": round(rs, 0), "forced": forced})
            if S:
                dl.record_closed_trade(st, rs, ext, S)
                dec = dl.update(st, net, ext, S)
                if dec.halted:
                    stop_why = st.halt_reason
        day_rows.append({"day": day, "net": round(net, 0), "trades": n_taken, "skipped": n_skip,
                         "locked": bool(S and st.floor is not None), "stop": stop_why})
    D = pd.DataFrame(day_rows)
    eq = D["net"].cumsum()
    dd = float((eq - eq.cummax().clip(lower=0)).min())
    return D, pd.DataFrame(rows), {
        "total_rs": round(D["net"].sum()), "trading_days": n_days, "days_traded": int((D.trades > 0).sum()),
        "trades": int(D.trades.sum()), "skipped_by_lock": int(D.skipped.sum()),
        "green_days": int((D.net > 0).sum()), "red_days": int((D.net < 0).sum()),
        "days_5000_plus": int((D.net >= 5000).sum()),
        "days_locked": int(D.locked.sum()), "loss_cap_days": int(D.stop.str.startswith("daily loss cap").sum()),
        "best_day": round(D.net.max()), "worst_day": round(D.net.min()),
        "avg_per_trading_day": round(D.net.sum() / n_days), "max_drawdown_rs": round(dd),
        "worst_month": None}

if __name__ == "__main__":
    res = {}
    for lots in (3, 5):
        for name, s in (("without lock", None),
                        ("lock 5000 (current: keep trading after lock)", {"target_rs": 5000}),
                        ("lock 5000 + stop after lock", {"target_rs": 5000, "trade_after_lock": False})):
            D, R, s_ = run(lots, s)
            m = D.assign(m=D.day.str[:7]).groupby("m").net.sum()
            s_["worst_month"] = f"{m.idxmin()} Rs {m.min():,.0f}"
            s_["months_green"] = f"{int((m > 0).sum())}/{len(m)}"
            res[f"{lots} lots | {name}"] = s_
            D.to_csv(SP + f"days_{lots}lots_{name.split()[0]}_{'stop' if s and not s.get('trade_after_lock', True) else ''}.csv", index=False)
            m.rename("net_rs").to_csv(SP + f"months_{lots}lots_{name[:12].replace(' ', '_')}{'_stop' if s and not s.get('trade_after_lock', True) else ''}.csv")
    print(pd.DataFrame(res).T.to_string())
    json.dump(res, open(SP + "lock_results.json", "w"), indent=1, default=str)
