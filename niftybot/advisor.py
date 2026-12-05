"""CALL / PUT checks, signal checklist and paper position HOLD/EXIT."""
from __future__ import annotations

import json
import os
from datetime import datetime
from datetime import time as dtime

import numpy as np
import pandas as pd

from .config import BASE_DIR, CFG, IST, trade_costs
from .intraday_model import M5_LOG
from .logs import log
from .sizing import nifty_lot_size

M5_OPTION_RULES = {"min_skill_pct": 2.0, "min_edge": 0.05, "delta": 0.5, "premium": 150.0,
                   # ATM theta over a 30-min hold (~3.6 pts/hr normal, ~10.5 pts/hr on expiry day; ~55% avg time held)
                   "theta_pts_hr": 3.6, "theta_pts_hr_expiry": 10.5, "hold_min": 30}


def m5_option_call(p_down: float, ev: dict, move_pts: float, regime: str | None = None,
                   lot: int | None = None, rules: dict = M5_OPTION_RULES,
                   news: dict | None = None, is_expiry: bool = False) -> tuple[str, list[str], dict]:
    """
    CALL / PUT / NO TRADE for the next 30 minutes. A side is named ONLY if all hold:
      1. the 30-min model showed real skill on unseen days,
      2. the adjusted chance is clearly away from 50 %,
      3. the expected gain on an ATM option beats the round-trip cost (spread + charges),
      4. it doesn't fight the bot's 15-min market view.
    Information only - nothing is bought.
    """
    lot = lot or nifty_lot_size()
    prem = rules["premium"]
    spread_pts = 2 * prem * CFG.options.est_half_spread_pct / 100
    charge_pts = trade_costs("option", prem * lot, prem * lot) / lot
    th_hr = rules.get("theta_pts_hr_expiry", 10.5) if is_expiry else rules.get("theta_pts_hr", 3.6)
    theta_pts = th_hr * 0.55 * rules.get("hold_min", 30) / 60.0
    cost_pts = spread_pts + charge_pts + theta_pts
    edge = abs(p_down - 0.5)
    side = "PUT" if p_down > 0.5 else "CALL"
    # expected option gain per unit: delta x (P(right) - P(wrong)) x typical move
    gain_pts = rules["delta"] * (2 * edge) * move_pts
    info = {"side": side, "gain_pts": gain_pts, "cost_pts": cost_pts, "edge": edge}
    why = []
    sk = ev.get("skill_pct", -99) if ev.get("n", 0) >= 300 else -99
    if sk < rules["min_skill_pct"]:
        why.append(f"the 30-min model has no proven skill on unseen days "
                   f"(needs {rules['min_skill_pct']:+.1f}% or better, has {sk:+.1f}%)"
                   if sk > -99 else "not enough tested history")
    if edge < rules["min_edge"]:
        why.append(f"the chance is too close to 50/50 ({p_down * 100:.0f}% lower; needs at least "
                   f"{(0.5 + rules['min_edge']) * 100:.0f}% one way)")
    if gain_pts <= cost_pts:
        why.append(f"expected gain about {gain_pts:.1f} pts per unit is less than the cost of about "
                   f"{cost_pts:.1f} pts (bid-ask spread {spread_pts:.1f} + charges {charge_pts:.1f}"
                   f" + time decay {theta_pts:.1f})")
    if regime:
        r = regime.upper()
        if side == "CALL" and "BEAR" in r or side == "PUT" and "BULL" in r:
            why.append(f"a {side} would go against the bot's 15-min market view ({regime})")
    if news:
        against = news["breaking_neg"] if side == "CALL" else news["breaking_pos"]
        if against:
            why.append(f"high-impact {'negative' if side == 'CALL' else 'positive'} news in the last 30 min "
                       f"goes against a {side}: \"{against[0]['title'][:80]}\"")
        elif news["breaking"]:
            why.append("high-impact news in the last 30 min - option prices jump around; wait for it to settle")
    info["prob"] = 1 - p_down if side == "CALL" else p_down
    if not why:
        info["strength"] = "strong - all checks passed"
    elif sk >= rules["min_skill_pct"] and edge >= rules["min_edge"]:
        info["strength"] = "moderate - tested edge, but blocked"
    elif edge >= rules["min_edge"]:
        info["strength"] = "weak - clear %, but no proven skill"
    else:
        info["strength"] = "very weak - close to a coin flip"
    return ("NO TRADE" if why else side), why, info


# ---- paper option position: HOLD or EXIT -------------------------------------------
M5_POS_FILE = BASE_DIR / "m5_position.json"
M5_TRADES_FILE = BASE_DIR / "m5_paper_trades.csv"
M5_POS_RULES = {"hold_min": 30, "target_x": 1.0, "stop_x": 0.6, "min_target": 15.0, "min_stop": 10.0,
                "flip_prob": 0.55, "delta": 0.5}


def m5_pos_load() -> dict | None:
    try:
        return json.loads(M5_POS_FILE.read_text()) if M5_POS_FILE.exists() else None
    except Exception:
        return None


M5_TRADE_COLS = ["opened", "closed", "side", "entry", "exit", "nifty_pts", "est_option_pts",
                 "lots", "qty", "premium", "charges_rs", "rs", "valid", "reason"]


def m5_pos_open(side: str, price: float, size30_pts: float, now: datetime | None = None,
                p_side_entry: float | None = None, best_side: str | None = None,
                lots: int | None = None, premium: float | None = None) -> dict:
    """Record a PAPER option position with lot sizing, planned stop/target, and write-time session validity."""
    if side not in ("CALL", "PUT"):
        raise ValueError("side must be CALL or PUT")
    now = now or datetime.now(IST)
    r = M5_POS_RULES
    stop_pts = round(max(r["stop_x"] * size30_pts, r["min_stop"]), 1)
    tgt_pts = round(max(r["target_x"] * size30_pts, r["min_target"]), 1)
    lot_sz = int(nifty_lot_size())
    prem = float(premium) if premium and premium > 0 else float(M5_OPTION_RULES["premium"])
    if lots is None:
        from . import config as _cfg_m5
        from .scalp_v4 import S1_PRACTICE as _prac_m5
        default_p = max(1, int(getattr(_cfg_m5.CFG.options, "paper_lots", 5) or 5)) if not _cfg_m5.is_test_runner() else 0
        fixed_p = int(_prac_m5.get("paper_lots") or default_p) if not _cfg_m5.IS_LIVE else 0
        if fixed_p > 0:
            lots = fixed_p
        else:
            cost_est = M5_OPTION_COST_PTS()
            risk_lot = (r["delta"] * stop_pts + cost_est) * lot_sz
            cap = float(CFG.risk.capital)
            by_risk = int(cap * float(CFG.options.max_risk_pct) / 100.0 // max(risk_lot, 1.0))
            by_prem = int(cap * float(CFG.options.max_premium_pct) / 100.0 // max(prem * lot_sz, 1.0))
            lots = max(1, min(by_risk, by_prem)) if min(by_risk, by_prem) >= 1 else 1
    from . import governance as _gov
    is_valid = int(_gov.is_regular_session_timestamp(now.strftime("%Y-%m-%d %H:%M:%S")))
    pos = {"side": side, "entry": round(float(price), 2), "time": now.isoformat(),
           "target_pts": tgt_pts, "stop_pts": stop_pts,
           "lots": int(lots), "lot_size": lot_sz, "qty": int(lots) * lot_sz, "premium": round(prem, 2),
           "valid": is_valid,
           "p_entry": None if p_side_entry is None else round(float(p_side_entry), 3),
           "against": bool(best_side and best_side != side)}
    tmp = M5_POS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(pos))
    os.replace(tmp, M5_POS_FILE)
    return pos


def m5_pos_close(price: float, reason: str = "closed by you", now: datetime | None = None) -> dict | None:
    pos = m5_pos_load()
    if not pos:
        return None
    now = now or datetime.now(IST)
    move = (price - pos["entry"]) * (1 if pos["side"] == "CALL" else -1)
    lot_sz = int(pos.get("lot_size") or nifty_lot_size())
    lots = max(1, int(pos.get("lots") or 1))
    qty = int(pos.get("qty") or (lots * lot_sz))
    prem_in = float(pos.get("premium") or M5_OPTION_RULES["premium"])
    spread_pts = 2.0 * prem_in * CFG.options.est_half_spread_pct / 100.0
    gross_opt_pts = M5_POS_RULES["delta"] * move - spread_pts
    prem_out = max(0.05, prem_in + gross_opt_pts)
    charges_rs = trade_costs("option", prem_in * qty, prem_out * qty)
    net_rs = round(gross_opt_pts * qty - charges_rs, 2)
    net_opt_pts = round(net_rs / max(qty, 1), 1)
    from . import governance as _gov
    valid_flag = int(pos["valid"]) if "valid" in pos else int(_gov.is_regular_session_timestamp(pos.get("time")))
    row = {"opened": pos["time"], "closed": now.isoformat(), "side": pos["side"], "entry": pos["entry"],
           "exit": round(float(price), 2), "nifty_pts": round(move, 1),
           "est_option_pts": net_opt_pts, "lots": lots, "qty": qty, "premium": round(prem_in, 2),
           "charges_rs": charges_rs, "rs": net_rs, "valid": valid_flag, "reason": reason}
    if M5_TRADES_FILE.exists():
        try:
            old_df = pd.read_csv(M5_TRADES_FILE)
            if list(old_df.columns) != M5_TRADE_COLS:
                if "valid" not in old_df.columns:
                    old_df["valid"] = old_df["opened"].map(_gov.is_regular_session_timestamp).astype(int)
                if "lots" not in old_df.columns:
                    old_df["lots"] = 1
                if "qty" not in old_df.columns:
                    old_df["qty"] = old_df["lots"].astype(int) * lot_sz
                if "premium" not in old_df.columns:
                    old_df["premium"] = prem_in
                if "charges_rs" not in old_df.columns:
                    old_df["charges_rs"] = trade_costs("option", prem_in * lot_sz, prem_in * lot_sz)
                if "rs" not in old_df.columns:
                    old_df["rs"] = (pd.to_numeric(old_df["est_option_pts"], errors="coerce").fillna(0.0) * old_df["qty"]).round(2)
                old_df.reindex(columns=M5_TRADE_COLS).to_csv(M5_TRADES_FILE, index=False)
        except Exception as e:
            log.warning("Could not upgrade m5_paper_trades.csv columns: %s", e)
    pd.DataFrame([row]).reindex(columns=M5_TRADE_COLS).to_csv(
        M5_TRADES_FILE, mode="a", header=not M5_TRADES_FILE.exists(), index=False
    )
    M5_POS_FILE.unlink(missing_ok=True)
    return row


def M5_OPTION_COST_EST() -> float:
    """Estimated round-trip cost per unit for an ATM option (1% spread assumption + charges)."""
    prem, lot = M5_OPTION_RULES["premium"], nifty_lot_size()
    return 2 * prem * CFG.options.est_half_spread_pct / 100 + trade_costs("option", prem * lot, prem * lot) / lot


def M5_OPTION_COST_PTS() -> float:
    """Measured from recorded live option-chain spreads once there are enough, else the estimate."""
    from .optionchain import measured_option_cost

    return float(measured_option_cost())


def m5_pos_status(pos: dict, S: dict, now: datetime | None = None) -> dict:
    """HOLD or EXIT for the open paper position, re-checked on every update."""
    now = now or datetime.now(IST)
    r = M5_POS_RULES
    nowh = next((h for h in S["horizons"] if h["key"] == "NOW"), {})
    price = nowh.get("price") or S["close"]
    sign = 1 if pos["side"] == "CALL" else -1
    move = (price - pos["entry"]) * sign
    held = (now - datetime.fromisoformat(pos["time"])).total_seconds() / 60
    h30 = next((h for h in S["horizons"] if h["key"] == "30 MIN" and "p_down" in h), None)
    p_side = None
    if h30:
        p_side = 1 - h30["p_down"] if pos["side"] == "CALL" else h30["p_down"]
    news = S.get("news") or {}
    against = news.get("hi_put", 0) if pos["side"] == "CALL" else news.get("hi_call", 0)
    late = now.time() >= dtime(15, 20)
    if move >= pos["target_pts"]:
        action, why = "EXIT", f"target reached (+{move:.0f} pts) - book the profit"
    elif move <= -pos["stop_pts"]:
        action, why = "EXIT", f"stop hit ({move:.0f} pts) - cut the loss"
    elif held >= r["hold_min"]:
        action, why = "EXIT", f"time is up ({held:.0f} min) - the 30-min idea has played out"
    elif late:
        action, why = "EXIT", "3:20 PM - close before the market shuts"
    elif p_side is not None and 1 - p_side >= r["flip_prob"] and \
            (pos.get("p_entry") is None or (1 - p_side) >= (1 - pos["p_entry"]) + 0.05):
        action, why = "EXIT", f"model has turned against you ({(1 - p_side) * 100:.0f}% for the other side)"
    elif against and move < 0:
        action, why = "EXIT", "fresh high-impact news against you while the trade is losing"
    else:
        action = "HOLD"
        why = (f"inside target/stop; model {'still favours' if p_side and p_side > 0.52 else 'is neutral on' if p_side and p_side >= 0.48 else 'leans against'} "
               f"{pos['side']}" + (f" ({p_side * 100:.0f}%)" if p_side is not None else ""))
    if action == "HOLD" and pos.get("against"):
        why += " - note: you entered against the signals"
    return {"side": pos["side"], "entry": pos["entry"], "price": round(float(price), 2), "nifty_pts": round(move, 1),
            "against": bool(pos.get("against")),
            "est_option_pts": round(r["delta"] * move - M5_OPTION_COST_PTS(), 1),
            "target": round(pos["entry"] + sign * pos["target_pts"], 1),
            "stop": round(pos["entry"] - sign * pos["stop_pts"], 1),
            "held_min": round(held, 1), "time_left_min": max(0, round(r["hold_min"] - held, 1)),
            "action": action, "why": why}


M5_VOTE_RULES = {"min_votes": 4, "min_agree": 0.7}


def m5_history_analog(F: pd.DataFrame, y: pd.Series, min_n: int = 100) -> dict:
    """What happened over the next 30 min after the SAME setup in past data:
    same candle-pattern signal, same Supertrend side, same opening-range state."""
    keys = [np.sign(F["pat_score"]), F["ind_st"], F["lv_orb"]]
    now_k = [k.iloc[-1] for k in keys]
    m = np.ones(len(F), dtype=bool)
    for k, v in zip(keys, now_k):
        m &= (k.values == v)
    m &= y.notna().values
    m[-1] = False
    n = int(m.sum())
    if n < min_n:                                       # too rare: relax to Supertrend + opening range
        m = (keys[1].values == now_k[1]) & (keys[2].values == now_k[2]) & y.notna().values
        m[-1] = False
        n = int(m.sum())
    down = float(y[m].mean()) if n else 0.5
    return {"n": n, "down_rate": round(down, 3), "days": int(len(set(np.array(F.index.date)[m]))) if n else 0}


def m5_votes(p30: float, pat: dict | None, ns: dict | None, regime: str | None, glob: list,
             analog: dict | None) -> list[dict]:
    """Independent checks, each voting CALL / PUT / - (neutral)."""
    v = []

    def add(name, side, reading):
        v.append({"name": name, "side": side, "reading": reading})
    add("30-min model (tested)", "CALL" if p30 <= 0.47 else "PUT" if p30 >= 0.53 else "-",
        f"{(1 - p30) * 100:.0f}% up / {p30 * 100:.0f}% down")
    if pat:
        sides = [x["side"] for x in pat["patterns"] if x["side"] in ("CALL", "PUT")]
        ps = "CALL" if sides.count("CALL") > sides.count("PUT") else "PUT" if sides.count("PUT") > sides.count("CALL") else "-"
        add("Candle pattern", ps, ", ".join(x["name"] for x in pat["patterns"]) or "none on the last candle")
        tr = "CALL" if pat["supertrend"] == "UP" and pat["macd"] == "rising" else \
             "PUT" if pat["supertrend"] == "DOWN" and pat["macd"] == "falling" else "-"
        add("Trend (Supertrend + MACD)", tr, f"Supertrend {pat['supertrend']}, MACD {pat['macd']}")
        add("Opening-range breakout", "CALL" if pat["orb"].startswith("above") else
            "PUT" if pat["orb"].startswith("below") else "-", pat["orb"])
    if analog and analog.get("n"):
        d = analog["down_rate"]
        add("Same setup in history", "CALL" if d <= 0.45 else "PUT" if d >= 0.55 else "-",
            f"fell {d * 100:.0f}% of {analog['n']} times over 30 min ({analog['days']} days)")
    if ns and ns.get("n") and not ns.get("information_only", False):
        bp, bc = len(ns["breaking_neg"]), len(ns["breaking_pos"])
        if bp or bc:
            side = "PUT" if bp > bc else "CALL" if bc > bp else "-"
            reading = f"LLM India-market 30m: {bp} PUT-side, {bc} CALL-side"
        else:
            side = "CALL" if ns["pos"] >= 1.3 * max(ns["neg"], 1) else "PUT" if ns["neg"] >= 1.3 * max(ns["pos"], 1) else "-"
            reading = f"LLM India-market 6h: {ns['pos']} CALL-side, {ns['neg']} PUT-side"
        add("News (LLM)", side, reading)
    fut = [g["m30"] for g in glob if g["name"] in ("S&P fut", "Nasdaq fut")]
    if fut:
        a = float(np.mean(fut))
        add("Global futures (30 min)", "CALL" if a >= 0.15 else "PUT" if a <= -0.15 else "-", f"S&P/Nasdaq avg {a:+.2f}%")
    if regime:
        r = regime.upper()
        add("Bot 15-min market view", "CALL" if "BULL" in r else "PUT" if "BEAR" in r else "-", regime)
    return v


def m5_vote_result(votes: list[dict], rules: dict = M5_VOTE_RULES) -> dict:
    c = sum(1 for x in votes if x["side"] == "CALL")
    p = sum(1 for x in votes if x["side"] == "PUT")
    active = c + p
    side = "CALL" if c > p else "PUT" if p > c else None
    agree = max(c, p) / active if active else 0.0
    ok = bool(side) and max(c, p) >= rules["min_votes"] and agree >= rules["min_agree"]
    return {"call": c, "put": p, "neutral": len(votes) - active, "side": side, "agree": round(agree, 2), "ok": ok}


def m5_log_row(row: dict) -> dict:
    return {k: v for k, v in row.items() if k not in ("struct", "_C")}


def m5_log(row: dict):
    new = pd.DataFrame([row])
    if M5_LOG.exists():
        head = pd.read_csv(M5_LOG, nrows=0).columns.tolist()
        if head == list(new.columns):
            new.to_csv(M5_LOG, mode="a", header=False, index=False)
            return
        new = pd.concat([pd.read_csv(M5_LOG), new], ignore_index=True)   # columns changed: rewrite
    tmp = M5_LOG.with_suffix(".tmp")
    new.to_csv(tmp, index=False)
    os.replace(tmp, M5_LOG)


def m5_live_record(df5: pd.DataFrame) -> str | None:
    """How the LIVE predictions logged so far actually turned out."""
    if not M5_LOG.exists():
        return None
    lg = pd.read_csv(M5_LOG).drop_duplicates("time", keep="last")
    lg["time"] = pd.to_datetime(lg["time"], utc=True).dt.tz_convert(IST)
    c = df5["Close"]
    c.index = c.index.tz_convert(IST)
    out = []
    for h, col, lab in ((1, "p_down_1", "this candle"), (2, "p_down_2", "next candle"),
                        (6, "p_down_6", "30-min")):
        if col not in lg.columns:
            continue
        fut = c.groupby(pd.Series(c.index.date, index=c.index)).shift(-h)
        m = lg.set_index("time").join(pd.DataFrame({"c": c, "fut": fut}), how="inner").dropna(subset=["fut", col])
        if len(m) < 5:
            continue
        down = (m["fut"] < m["c"]).astype(float)
        hit = ((m[col] >= 0.5) == (down == 1)).mean() * 100
        out.append(f"{lab}: {len(m)} live calls, right {hit:.0f}%")
    return ("LIVE record: " + " | ".join(out)) if out else None
