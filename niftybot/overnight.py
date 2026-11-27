"""Overnight CALL / PUT analysis.

Part of the niftybot package - every module sees every name, exactly as when this
was one file (see niftybot/__init__.py)."""
from __future__ import annotations

from .config import *  # noqa: F401,F403
from .logs import *  # noqa: F401,F403
from .indicators import *  # noqa: F401,F403
from .data import *  # noqa: F401,F403
from .signals import *  # noqa: F401,F403
from .options import *  # noqa: F401,F403
from .sizing import *  # noqa: F401,F403
from .execdb import *  # noqa: F401,F403
from .brokers import *  # noqa: F401,F403
from .state import *  # noqa: F401,F403
from .engine import *  # noqa: F401,F403
from .backtest import *  # noqa: F401,F403
from .intraday_model import *  # noqa: F401,F403
from .history5m import *  # noqa: F401,F403
from .intraday_view import *  # noqa: F401,F403
from .news import *  # noqa: F401,F403
from .advisor import *  # noqa: F401,F403


# ---------------------------------------------------------------------------
# OVERNIGHT: carry a CALL or PUT to tomorrow?  (information only - never trades)
# ---------------------------------------------------------------------------
ON_FEATURES = {
    "ret_day": "today's change %", "ret_oc": "open-to-now %", "gap_t": "today's opening gap %",
    "clv": "where today closes in its range (0 low - 1 high)", "r5": "5-day change %", "r20": "20-day change %",
    "d_ema20": "distance from daily EMA20 %", "d_ema50": "distance from daily EMA50 %", "rsi": "daily RSI",
    "vix": "India VIX", "vix_chg": "India VIX change %", "spx_prev": "S&P 500 last session %",
    "crude_prev": "Brent last session %", "inr_prev": "USD/INR last session %", "nights": "nights until next session",
}
ON_RULES = {"min_skill_pct": 2.0, "min_edge": 0.05, "delta": 0.5, "days_to_expiry": 7, "vix_caution": 20.0}


def on_features(n: pd.DataFrame, vix: pd.Series | None = None, spx: pd.Series | None = None,
                crude: pd.Series | None = None, inr: pd.Series | None = None,
                holidays: set | None = None) -> pd.DataFrame:
    """One row per Nifty trading day, using only what is known near that day's close."""
    c, o, h, l = n["Close"], n["Open"], n["High"], n["Low"]
    pc = c.shift(1)
    f = pd.DataFrame(index=n.index)
    f["ret_day"] = (c / pc - 1) * 100
    f["ret_oc"] = (c / o - 1) * 100
    f["gap_t"] = (o / pc - 1) * 100
    f["clv"] = ((c - l) / (h - l).replace(0, np.nan)).fillna(0.5)
    f["r5"] = (c / c.shift(5) - 1) * 100
    f["r20"] = (c / c.shift(20) - 1) * 100
    f["d_ema20"] = (c / ema(c, 20) - 1) * 100
    f["d_ema50"] = (c / ema(c, 50) - 1) * 100
    f["rsi"] = rsi(c, 14)

    def prev_session(s: pd.Series | None) -> pd.Series:
        """% move of a foreign market on its last session that ENDED before India's close (no look-ahead)."""
        if s is None or not len(s):
            return pd.Series(0.0, index=n.index)
        r = s.ffill().pct_change(fill_method=None) * 100
        r.index = pd.to_datetime(r.index).tz_localize(None).normalize() + pd.Timedelta(days=1)
        r = r[~r.index.duplicated(keep="last")]
        return r.reindex(n.index, method="ffill").fillna(0.0)

    if vix is not None and len(vix):
        v = vix.reindex(n.index).ffill()
        f["vix"], f["vix_chg"] = v, (v.pct_change(fill_method=None) * 100)
    else:
        f["vix"], f["vix_chg"] = 15.0, 0.0
    f["spx_prev"], f["crude_prev"], f["inr_prev"] = prev_session(spx), prev_session(crude), prev_session(inr)
    days = [d.date() for d in n.index]
    f["nights"] = [(_next_session(d, holidays) - d).days for d in days]
    return f[list(ON_FEATURES)].replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)


def on_targets(n: pd.DataFrame) -> dict[str, pd.Series]:
    c, o = n["Close"], n["Open"]
    nxt_o, nxt_c = o.shift(-1), c.shift(-1)
    out = {}
    for k, fut in (("gap", nxt_o), ("close", nxt_c)):
        y = (fut < c).astype(float)
        y[fut.isna()] = np.nan
        out[k] = y
    out["gap_pct"] = (nxt_o / c - 1) * 100
    out["close_pct"] = (nxt_c / c - 1) * 100
    return out


def on_theta_pts(spot: float, vix: float, nights: int, dte: int = ON_RULES["days_to_expiry"]) -> float:
    """Time value an at-the-money option loses over the nights it is held (Black-Scholes, VIX as volatility)."""
    sig = max(vix, 8.0) / 100
    t1, t2 = dte / 365, max(dte - nights, 0.5) / 365
    k = round(spot / 50) * 50
    return max(0.0, (bs_price(spot, k, t1, 0.065, sig, "CE") - bs_price(spot, k, t2, 0.065, sig, "CE")
                     + bs_price(spot, k, t1, 0.065, sig, "PE") - bs_price(spot, k, t2, 0.065, sig, "PE")) / 2)


def on_events_ahead(now: datetime, holidays: set | None = None) -> list[str]:
    """Scheduled events between now and the end of the next session."""
    nxt = _next_session(now.date(), holidays)
    until = datetime.combine(nxt, CFG.market_close, IST)
    out = []
    try:
        for start, end, name in load_events(holidays):
            if now < end and start <= until and start.date() >= now.date():
                out.append(f"{name} ({start:%a %H:%M})")
    except Exception as e:
        log.warning("Could not load upcoming macro events: %s", e)
    return out


def overnight_analysis(feed, now: datetime | None = None, holidays: set | None = None,
                       ev_cache: dict | None = None) -> dict:
    """Should a CALL or PUT be carried overnight? Same honesty rules as the 30-min card."""
    now = now or datetime.now(IST)
    ev_cache = ev_cache if ev_cache is not None else {}
    for k in ("nifty", "vix", "sp500", "crude", "usdinr"):          # today's daily bar keeps changing
        feed._cache.pop(f"{YF[k]}:10y", None) if hasattr(feed, "_cache") else None

    def get(k):
        try:
            return feed.history(YF[k], "10y")
        except Exception:
            return None
    n = get("nifty")
    if n is None or len(n) < 400:
        raise RuntimeError("not enough daily Nifty history")
    vix_d, spx, crude, inr = (get(k) for k in ("vix", "sp500", "crude", "usdinr"))
    F = on_features(n, None if vix_d is None else vix_d["Close"], None if spx is None else spx["Close"],
                    None if crude is None else crude["Close"], None if inr is None else inr["Close"], holidays)
    T = on_targets(n)
    is_today = n.index[-1].date() == now.date()
    res = {}
    for key in ("gap", "close"):
        y = T[key]
        ok = y.notna()
        ck = ("on", key, str(now.date()), len(F))
        if ck not in ev_cache:
            ev_cache[ck] = (m5_eval_cached(f"overnight_{key}", 0, F[ok], y[ok]),
                            m5_model_cached(f"overnight_{key}", 0, F[ok], y[ok]))
        ev, model = ev_cache[ck]
        p = m5_apply_cal(float(model.predict(F.values[-1:])[0]), ev.get("cal"))
        mv = T[f"{key}_pct"].dropna().iloc[-250:]
        res[key] = {"p_down": round(p, 4), "skill_pct": round(ev.get("skill_pct", 0.0), 2),
                    "days": ev.get("days", 0), "acc": round(ev.get("acc", 0) * 100, 1),
                    "acc_base": round(ev.get("acc_base", 0) * 100, 1),
                    "verdict": m5_verdict(ev).split(" - ")[0].lower(),
                    "size_pct": round(float(mv.abs().mean()), 3),
                    "band70_pct": round(float(mv.abs().quantile(0.7)), 3),
                    "drivers": [{"name": ON_FEATURES[nm], "value": round(float(F[nm].iloc[-1]), 2),
                                 "dir": "DOWN" if c > 0 else "UP"}
                                for nm, c in model.drivers(F.values[-1], list(F.columns), 4)]}
    spot = float(n["Close"].iloc[-1])
    vix_now = float(F["vix"].iloc[-1])
    nights = int(F["nights"].iloc[-1]) if is_today else 1
    pc = res["close"]["p_down"]
    side = "PUT" if pc > 0.5 else "CALL"
    edge = abs(pc - 0.5)
    move_pts = spot * res["close"]["size_pct"] / 100
    gain = ON_RULES["delta"] * 2 * edge * move_pts
    theta = on_theta_pts(spot, vix_now, nights)
    cost = M5_OPTION_COST_PTS() + theta
    events = on_events_ahead(now, holidays)
    why = []
    if res["close"]["skill_pct"] < ON_RULES["min_skill_pct"]:
        why.append(f"no proven skill ({res['close']['skill_pct']:+.1f}% vs +{ON_RULES['min_skill_pct']:.1f}% needed)")
    if edge < ON_RULES["min_edge"]:
        why.append(f"too close to 50/50 ({max(pc, 1 - pc) * 100:.0f}%)")
    if gain <= cost:
        why.append(f"gain {gain:.0f} < cost {cost:.0f} pts (spread+charges {M5_OPTION_COST_PTS():.0f}, "
                   f"time decay {theta:.0f} over {nights} night{'s' if nights > 1 else ''})")
    if events:
        why.append("scheduled event before the next close: " + "; ".join(events[:2]))
    risks = []
    if nights > 1:
        risks.append(f"{nights} nights until the next session (weekend/holiday) - more decay and gap risk")
    if vix_now >= ON_RULES["vix_caution"]:
        risks.append(f"India VIX {vix_now:.1f} is high - bigger gaps both ways")
    t = now.time()
    phase = "final" if t >= dtime(15, 0) else "preview" if t >= dtime(14, 30) else "early"
    verdict = side if not why else "NO OVERNIGHT"
    if not why:
        strength = "strong - all checks passed"
    elif res["close"]["skill_pct"] >= ON_RULES["min_skill_pct"] and edge >= ON_RULES["min_edge"]:
        strength = "moderate - tested edge, but blocked"
    elif edge >= ON_RULES["min_edge"]:
        strength = "weak - clear %, but no proven skill"
    else:
        strength = "very weak - close to a coin flip"
    nxt = _next_session(now.date(), holidays)
    return {"time": now.strftime("%H:%M:%S"), "phase": phase, "spot": round(spot, 1), "next_session": nxt.strftime("%a %d %b"),
            "verdict": verdict, "side": side, "prob": round(1 - pc if side == "CALL" else pc, 3), "strength": strength,
            "reasons": why, "risks": risks, "events": events, "nights": nights, "vix": round(vix_now, 1),
            "gap": {**res["gap"], "lo": round(spot * (1 - res["gap"]["band70_pct"] / 100)),
                    "hi": round(spot * (1 + res["gap"]["band70_pct"] / 100))},
            "close": {**res["close"], "lo": round(spot * (1 - res["close"]["band70_pct"] / 100)),
                      "hi": round(spot * (1 + res["close"]["band70_pct"] / 100))},
            "gain": round(gain, 1), "cost": round(cost, 1), "theta": round(theta, 1),
            "years": round(len(n) / 248, 1)}


def overnight_text(O: dict) -> str:
    g, c = O["gap"], O["close"]
    lines = [f"\nOVERNIGHT ({O['phase']}, {O['time']} IST) | Nifty {O['spot']:.0f} | next session {O['next_session']}",
             f"BEST SIDE {O['side']} {O['prob'] * 100:.0f}% - {O['strength']}",
             f"VERDICT  {O['verdict']}" + (": " + " | ".join(O["reasons"]) if O["reasons"] else ""),
             f"OPEN     gap DOWN {g['p_down'] * 100:.0f}% / UP {100 - g['p_down'] * 100:.0f}% | typical gap +/-{g['size_pct']:.2f}% "
             f"| 70% range {g['lo']}-{g['hi']} | skill {g['skill_pct']:+.1f}% on {g['days']} unseen days",
             f"CLOSE    DOWN {c['p_down'] * 100:.0f}% / UP {100 - c['p_down'] * 100:.0f}% | typical move +/-{c['size_pct']:.2f}% "
             f"| 70% range {c['lo']}-{c['hi']} | skill {c['skill_pct']:+.1f}% on {c['days']} unseen days",
             f"COST     {O['cost']:.0f} pts per unit (incl. time decay {O['theta']:.0f}) vs expected gain {O['gain']:.0f}",
             "DRIVERS  " + " | ".join(f"{d['name']} {d['value']:+.2f} {d['dir']}" for d in c["drivers"])]
    for r in O["risks"]:
        lines.append(f"RISK     {r}")
    lines.append("Info only. Not investment advice. Overnight positions carry gap risk you can't stop out of.")
    return "\n".join(lines)


__all__ = [_k for _k in list(globals()) if not _k.startswith("__")]
