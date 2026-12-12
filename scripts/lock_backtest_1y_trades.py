"""Step 1 of 2. Usage: python3 scripts/lock_backtest_1y_trades.py [cost_pts=2.0]   (needs history-1m first)

1-year replay of the live (discovery practice -> Angel) entry logic on real Nifty candles. Research only."""
import json, sys, time
from pathlib import Path
from datetime import timedelta
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from niftybot import scalp
from niftybot import scalp_v4 as v4
from niftybot.scalp_pipeline import s1_resample_ohlcv
from niftybot.intraday_model import m5_apply_cal

from pathlib import Path
import shutil
ROOT = Path(__file__).resolve().parents[1]
SP = str(ROOT / "docs" / "daily_review" / "lock_backtest_1y") + "/"
# pandas 3 reads history_1m/.fastcache back with the wrong time unit (1970 dates): always read the CSVs
shutil.rmtree(ROOT / "data" / "history_1m" / ".fastcache", ignore_errors=True)
COST = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0      # round-trip option points (spread + slippage)
HOLD_DAYS, TF, DELTA = 250, 5, 0.5
LAST_MIN = 345                                               # live entry cutoff 15:00
P = v4.S1_PRACTICE
d1, b1, v1 = (scalp.s1_history(s) for s in ("^NSEI", "^NSEBANK", "^INDIAVIX"))
d, bank, vix = (s1_resample_ohlcv(x, TF) for x in (d1, b1, v1))
rel = v4.load_historical_related_factors(d.index, d)
t0 = time.time()
M = scalp.s1_train(d, bank, vix, COST, rules={"tf_min": TF, "first_min": 5, "last_min": 355, "holdout_days": HOLD_DAYS}, related=rel)
hold_from = pd.Timestamp(M["report"]["holdout_from"]).date()
print("trained", round(time.time() - t0), "s; holdout from", hold_from, "sealed", M["validation"].get("holdout_sealed"), flush=True)

F, ex = scalp.s1_features(d, bank, vix, related=rel)
F = F[[c for c in M["features"] if c in F.columns]].reindex(columns=M["features"], fill_value=0.0)
X = F.to_numpy(float); reg_at = ex["regime"].to_numpy()

# s1_score_batch, also keeping raw_pts (what the discovery score uses)
def lin(spec, ym_k="ym", w_k="w"):
    return float(spec[ym_k]) + ((X - np.asarray(spec["mu"])) / np.asarray(spec["sd"])) @ np.asarray(spec[w_k])
n = len(X); reg_mat = np.full((n, 5), np.nan); has_reg = np.zeros(n, bool)
for rg, rs in (M.get("regime_models") or {}).items():
    m = reg_at == rg
    if m.any():
        reg_mat[m] = np.asarray(rs["ym"]) + ((X[m] - np.asarray(rs["mu"])) / np.asarray(rs["sd"])) @ np.asarray(rs["w"]); has_reg |= m
G = M.get("gbdt") or {}
sides = {}
for i_s, (name, key) in enumerate((("CALL", "long"), ("PUT", "short"))):
    mm = M["models"][key]
    rp = np.where(has_reg, 0.25 * lin(mm) + 0.75 * reg_mat[:, i_s], lin(mm))
    rw = np.where(has_reg, 0.25 * lin(mm, "ym_win", "w_win") + 0.75 * reg_mat[:, 2 + i_s], lin(mm, "ym_win", "w_win"))
    if key in G:
        rp = rp + float(mm.get("gbdt_scale", 1.0)) * v4.FastHistGBDT.predict_from_dict(G[key], X)
    pw = np.array([m5_apply_cal(float(v), tuple(mm["cal_win"])) for v in np.clip(rw, 0.01, 0.99)])
    sides[name] = {"raw": rp if "kx" in mm else np.interp(rp, mm["kx"], mm["ky"]), "p_win": pw,
                   "exp": np.interp(rp, mm["kx"], mm["ky"])}

# 1-minute arrays for exits
d1c = d1[(d1.index.time >= pd.Timestamp("09:15").time()) & (d1.index.time <= pd.Timestamp("15:29").time())]
d1c = d1c[d1c.index.date >= hold_from]
H, L, C = (d1c[c].to_numpy(float) for c in ("High", "Low", "Close"))
day1 = np.array([x.toordinal() for x in d1c.index.date]); tmin1 = ((d1c.index.hour * 60 + d1c.index.minute) - 555).to_numpy(float)
pos1 = {t: i for i, t in enumerate(d1c.index)}
nanv = np.full(len(C), np.nan); zero = np.zeros(len(C))

rows = []; idx5 = d.index
hold_rows = np.where(np.asarray(idx5.date) >= hold_from)[0]
last_exit = None; last_exit_reason = ""; last_exit_side = ""; busy_until = None; cur_day = None
for i in hold_rows:
    ts = idx5[i]; decide = ts + timedelta(minutes=TF)          # bar closes; live acts on the closed bar
    if ts.date() != cur_day:
        cur_day = ts.date(); last_exit = None; busy_until = None
    if busy_until is not None and decide < busy_until:
        continue
    tm = (decide.hour * 60 + decide.minute) - 555
    if not (5 <= tm <= LAST_MIN):
        continue
    sd = {s: {"raw_pts": float(sides[s]["raw"][i]), "p_win": float(sides[s]["p_win"][i])} for s in sides}
    cands = v4.evaluate_discovery_strategies(F.iloc[i], ex.iloc[i], sd, tf_min=TF, delta=DELTA)
    pick = next((c for c in cands if float(c["score"]) >= float(P["discovery_min_score"])), None)
    if pick is None:
        continue
    side = pick["side"]
    gap_need = float(P["discovery_gap_min"])
    if last_exit_reason in v4.STOP_EXIT_REASONS and last_exit_side == side:
        gap_need = max(gap_need, float(P["discovery_stop_cooldown_min"]))
    if last_exit is not None and (decide - last_exit).total_seconds() / 60 < gap_need:
        continue
    j = pos1.get(decide - timedelta(minutes=1))               # entry at the close of the last 1m bar of the 5m bar
    if j is None:
        continue
    hb, tx, tsx, _ = v4.DISCOVERY_STRATEGY_SPECS[pick["strategy"]]
    atr5 = max(float(ex["atr"].iloc[i]), 4.0)
    atr_arr = np.full(len(C), atr5)
    sgn = 1 if side == "CALL" else -1
    net, k, why, mfe = v4.simulate_single_trade_with_rescore(j, sgn, hb * TF, tx, tsx, H, L, C, day1, tmin1, atr_arr,
                                                            zero, zero, nanv, nanv, 9e9, COST, delta=DELTA, tf_min=1, auto_partial=True)
    if np.isnan(net):
        continue
    ext = decide + timedelta(minutes=int(k))
    rows.append({"entry_time": str(decide), "day": str(decide.date()), "side": side, "strategy": pick["strategy"],
                 "score": pick["score"], "net_pts": round(float(net), 2), "mfe_pts": round(float(mfe), 2), "minutes": int(k),
                 "bars": max(1, int(round(k / TF))), "reason": why, "stop_nifty_pts": round(tsx * atr5, 2), "exit_time": str(ext)})
    last_exit, last_exit_reason, last_exit_side, busy_until = ext, why, side, ext

T = pd.DataFrame(rows)
T.to_csv(SP + f"holdout_trades.csv", index=False)
meta = {"holdout_from": str(hold_from), "last_day": str(d.index[-1].date()), "cost_pts": COST, "delta": DELTA,
        "trading_days": int(len(set(np.asarray(d.index.date)[np.asarray(d.index.date) >= hold_from]))),
        "signal_model_gate": M.get("gate"), "trades": len(T)}
json.dump(meta, open(SP + "meta.json", "w"), indent=1, default=str)
print(json.dumps(meta, indent=1, default=str))
print(T.groupby("strategy").net_pts.agg(["count", "mean", "sum"]).round(2))
print(T.reason.value_counts())
print("per day", round(len(T) / meta["trading_days"], 1), "win%", round((T.net_pts > 0).mean() * 100, 1), "avg pts", round(T.net_pts.mean(), 2))
