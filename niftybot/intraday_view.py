"""5-minute reading: NOW / NEXT / 30 MIN and its text and page data."""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from .advisor import M5_VOTE_RULES, m5_history_analog, m5_option_call, m5_vote_result, m5_votes
from .config import CFG, DECISIONS_FILE, IST
from .data import DataFeed
from .history5m import m5_load
from .indicators import norm_cdf
from .intraday_model import (
    M5_CORE,
    M5_EXTERNAL,
    M5_FEATURES,
    M5_HEAVYWEIGHTS,
    M5_PATTERN_FEATURES,
    _size_fit,
    m5_apply_cal,
    m5_completed,
    m5_eval_cached,
    m5_features,
    m5_labels,
    m5_load_external,
    m5_model_cached,
    m5_pattern_summary,
    m5_size_eval,
    m5_size_frame,
    m5_targets,
    m5_verdict,
)
from .logs import log
from .news import fetch_news, global_lines, global_snapshot, news_lines, news_summary


def m5_report(feed: DataFeed, now: datetime | None = None, ev_cache: dict | None = None,
              detail: bool = False) -> tuple[str, dict]:
    """Chance that Nifty closes lower after the next 5-min candle and after 30 minutes.
    Short point-by-point output by default; detail=True gives the long explanation."""
    now = now or datetime.now(IST)
    raw, extra = m5_load(feed)
    vix, bank = extra.get("vix"), extra.get("banknifty")
    df = m5_completed(raw, now)
    forming = raw[raw.index > df.index[-1]] if len(df) else raw.iloc[0:0]
    if len(df) < 500:
        raise RuntimeError(f"only {len(df)} completed 5-min candles - need more history")
    ext = m5_load_external(feed)
    F = m5_features(df, vix, bank, extra, ext)
    live_ext = sum(1 for sy in list(M5_EXTERNAL) + M5_HEAVYWEIGHTS if sy in ext)
    # 'full' model (all world markets) only on days those markets have data for
    es = extra.get("es_fut")
    full_mask = None
    if es is not None and len(es):
        ext_first = max(es.index[0], min(v.index[0] for v in ext.values())) if ext else es.index[0]
        m = np.asarray(F.index >= ext_first)
        if m.sum() > 1500:
            full_mask = m
    labels = m5_labels()
    lines, row = [], {"time": df.index[-1].isoformat(), "close": float(df["Close"].iloc[-1])}
    p30, ev30, move5 = None, {}, None
    C = {"now": now, "hz": {}, "forming": None, "size": None, "sev": {}, "drivers": [], "glob": [],
         "news": None, "failed": [], "view": None, "opt": None,
         "patterns": m5_pattern_summary(df, F[list(M5_PATTERN_FEATURES)])}
    ev_cache = ev_cache if ev_cache is not None else {}
    last = df.index[-1]
    close = float(df["Close"].iloc[-1])
    lines.append(f"\nInputs: {F.shape[1]} ({len(M5_FEATURES)} Nifty/VIX/Bank Nifty/futures/crude/rupee + "
                 f"{live_ext} of {len(M5_EXTERNAL) + len(M5_HEAVYWEIGHTS)} extra markets loaded) | "
                 f"training: {len(set(df.index.date))} days of 5-min candles")
    lines.append(f"NIFTY 5-MIN DOWN-CHANCE  at {now:%H:%M:%S} IST  (last finished candle "
                 f"{last:%H:%M}-{last + pd.Timedelta(minutes=5):%H:%M} closed {close:.1f}, {F['r1'].iloc[-1]:+.2f}%)")
    if len(forming) and forming.index[0].date() == last.date():
        fc = forming.iloc[0]
        C["forming"] = (forming.index[0], float(fc.Open), float(fc.Close))
        lines.append(f"  Candle forming now {forming.index[0]:%H:%M}-{forming.index[0] + pd.Timedelta(minutes=5):%H:%M}: "
                     f"opened {fc.Open:.1f}, now {fc.Close:.1f} ({(fc.Close / close - 1) * 100:+.2f}% vs last close) "
                     f"- this is a live, unfinished reading")
    # how big the next move is likely to be (direction-free)
    Xs, ys = m5_size_frame(df, F)
    sk = ("size", str(df.index[-1].date()))
    if sk not in ev_cache:
        ev_cache[sk] = m5_size_eval(Xs, ys)
    sev = ev_cache[sk]
    okz = Xs.notna().all(axis=1) & ys.notna()
    if okz.sum() > 200 and Xs.iloc[-1].notna().all():
        coef, q70 = _size_fit(Xs.values[okz.values], ys.values[okz.values])
        exp_pct = max(float(np.r_[1.0, Xs.values[-1]] @ coef), 0.005)
        pts, band = close * exp_pct / 100, close * exp_pct * q70 / 100
        row["exp_move_pts"] = round(pts, 1)
        move5 = pts
        C["size"] = (exp_pct, q70)
        nxt = last + pd.Timedelta(minutes=5)
        lines.append(f"  Candle {nxt:%H:%M}-{nxt + pd.Timedelta(minutes=5):%H:%M}: expected move about {pts:.0f} points "
                     f"(either way). About 70% of the time it closes within {close - band:.0f} - {close + band:.0f}.")
        C["sev"] = sev
        if sev.get("n"):
            better = (1 - sev["mae"] / sev["mae_naive"]) * 100 if sev["mae_naive"] else 0
            lines.append(f"      tested on {sev['days']} unseen days: that range held {sev['band_hit']:.0f}% of the time "
                         f"(aim 70%); size forecast {better:+.0f}% more accurate than a fixed average")
    nx = last + pd.Timedelta(minutes=5)
    n2 = nx + pd.Timedelta(minutes=5)
    for h, label in ((1, f"{nx:%H:%M}-{nx + pd.Timedelta(minutes=5):%H:%M}"),
                     (2, f"{n2:%H:%M}-{n2 + pd.Timedelta(minutes=5):%H:%M}"),
                     (6, f"by {nx + pd.Timedelta(minutes=30):%H:%M}")):
        y = m5_targets(df, h)
        ok = y.notna()
        variants = {"core": F[[c for c in M5_CORE if c in F.columns]]}
        if full_mask is not None:
            variants["full"] = F[full_mask]
        res = {}
        for kind, Fk in variants.items():
            yk = y.loc[Fk.index]
            ck = (kind, h, str(df.index[-1].date()), len(Fk))
            if ck not in ev_cache:
                mv = None
                if h == 6:                                     # 30-min Nifty move in points, same day
                    c_ = df["Close"]
                    mv = (c_.groupby(pd.Series(df.index.date, index=df.index)).shift(-6) - c_).loc[Fk.index]
                ev_cache[ck] = (m5_eval_cached(kind, h, Fk, yk, moves=mv), m5_model_cached(kind, h, Fk, yk))
            res[kind] = (ev_cache[ck][0], ev_cache[ck][1], list(Fk.columns))
        kind = max(res, key=lambda k: res[k][0].get("skill_pct", -99) if res[k][0].get("n") else -99)
        ev, model, cols = res[kind]
        C.setdefault("models", {})[h] = {k: {"skill": round(v[0].get("skill_pct", 0.0), 2),
                                             "days": v[0].get("days", 0), "inputs": len(v[2])}
                                         for k, v in res.items()}
        C["models"][h]["used"] = kind
        p_raw = float(model.predict(F[cols].values[-1:])[0])
        p = m5_apply_cal(p_raw, ev.get("cal"))                    # adjusted by its real track record
        late = h > 1 and (last + pd.Timedelta(minutes=5 * (h + 1))).time() > CFG.market_close
        row[f"p_down_{h}"] = round(p, 4)
        row[f"p_raw_{h}"] = round(p_raw, 4)
        if h == 6:
            p30, ev30 = p, ev
            try:
                C["analog"] = m5_history_analog(F, y)
            except Exception as e:
                log.info("history check failed: %s", e)
        C["hz"][h] = {"p": p, "ev": ev, "late": late}
        if late:
            lines.append(f"  {label:<12}: n/a (runs past 3:30 PM)")
            continue
        lines.append(f"  {label:<12}: {p * 100:4.0f}% chance it closes LOWER than {close:.1f}  |  "
                     f"{100 - p * 100:4.0f}% higher or same"
                     f"   (model said {p_raw * 100:.0f}%, adjusted by how its % held up on unseen days; "
                     f"normally lower {y[ok].mean() * 100:.0f}%)")
        if ev.get("n", 0):
            lines.append(f"      tested on {ev['days']} unseen days ({ev['n']} candles): right "
                         f"{ev['acc'] * 100:.1f}% vs {ev['acc_base'] * 100:.1f}% by always guessing the usual "
                         f"outcome; its % were {ev['skill_pct']:+.1f}% better than always saying the usual rate")
            for bk in (ev["buckets"] if h == 1 else []):
                lines.append(f"      when it said {bk['range']:<7} ({bk['n']:>4} times): it actually fell "
                             f"{bk['actual'] * 100:.0f}% of the time")
        lines.append(f"      => {m5_verdict(ev)}")
        if h == 1:
            dr = model.drivers(F[cols].values[-1], cols)
            C["drivers"] = [(labels.get(n, n), float(F[n].iloc[-1]), c) for n, c in dr[:3]]
            lines.append("  Biggest influences now: " + "; ".join(
                f"{labels.get(n, n)} {F[n].iloc[-1]:+.2f} -> {'DOWN' if c > 0 else 'UP'}" for n, c in dr))
    C["glob"] = global_snapshot(extra, ext)
    prev_day_df = df[df.index.date < last.date()]
    prev_close_ref = float(prev_day_df["Close"].iloc[-1]) if len(prev_day_df) else None
    try:
        C["gift_nifty"] = feed.gift_nifty(prev_close=prev_close_ref) if hasattr(feed, "gift_nifty") else None
    except Exception:
        C["gift_nifty"] = None
    lines += global_lines(C["glob"])
    try:
        news_items, failed = fetch_news(now=now, getter=getattr(feed, "news_getter", None))
    except Exception as e:
        news_items, failed = [], [f"news ({e})"]
    ns = news_summary(news_items)
    C["news"], C["failed"] = ns, failed
    lines += news_lines(ns, failed)
    row["news_mood"] = round(ns["mood"], 2)
    row["news_breaking"] = len(ns["breaking"])
    regime = None
    if DECISIONS_FILE.exists():
        try:                                                      # context only, not in the %
            dec = pd.read_csv(DECISIONS_FILE).iloc[-1]
            if str(dec.iloc[0])[:10] == str(now.date()):
                regime = str(dec.iloc[2])
            C["view"] = (str(dec.iloc[2]), dec.iloc[1], str(dec.iloc[0])[11:16])
            lines.append(f"  Bot's last 15-min market view (not part of the %): {dec.iloc[2]} "
                         f"score {dec.iloc[1]} at {str(dec.iloc[0])[11:16]}")
        except Exception as e:
            log.warning("Could not read latest decision in m5_report: %s", e)
    if p30 is not None and move5:
        move30 = move5 * np.sqrt(6)                  # typical 30-min move from the 5-min size
        try:
            from .scalp import s1_is_expiry
            exp_today = bool(s1_is_expiry(np.array([now.date()], dtype="datetime64[D]"))[0] > 0.5)
        except Exception:
            exp_today = False
        verdict, why, info = m5_option_call(p30, ev30, move30, regime, news=ns, is_expiry=exp_today)
        votes = m5_votes(p30, C.get("patterns"), ns, regime, C["glob"], C.get("analog"))
        vr = m5_vote_result(votes)
        info["votes"], info["vote"] = votes, vr
        info["record"] = (ev30 or {}).get("signal")
        if vr["side"]:
            info["side"] = vr["side"]                      # best side = what most checks say
            info["prob"] = 1 - p30 if vr["side"] == "CALL" else p30
        if not vr["ok"]:
            why = why + [f"signals don't agree enough ({vr['call']} CALL / {vr['put']} PUT / {vr['neutral']} neutral; "
                         f"needs {M5_VOTE_RULES['min_votes']}+ votes and {M5_VOTE_RULES['min_agree'] * 100:.0f}% agreement)"]
        elif verdict != "NO TRADE" and verdict != vr["side"]:
            why = why + ["the model and the other signals point different ways"]
        if why:
            verdict = "NO TRADE"
            if info.get("strength", "").startswith("strong"):
                info["strength"] = "moderate - tested edge, but blocked"
        row["option_call"] = verdict
        C["opt"] = (verdict, why, info)
        lines.append(f"  CALL or PUT for the next 30 min?  >>> {verdict} <<<")
        if verdict == "NO TRADE":
            lines.append(f"      leaning {info['side']} ({p30 * 100:.0f}% chance lower) but not worth a trade because:")
            for w in why:
                lines.append(f"      - {w}")
        else:
            lines.append(f"      ATM {verdict}: expected gain about {info['gain_pts']:.1f} pts vs cost "
                         f"{info['cost_pts']:.1f} pts per unit. Paper only - check it with the bot's option rules.")
        lines.append("      (Names a side only when ALL hold: proven skill on unseen days, a clear %, gain above "
                     "costs, no clash with the 15-min market view, and no fresh high-impact news against it.)")
    lines.append("  Information only. Next-candle direction is mostly noise; no trade is placed from this.")
    if detail:
        return "\n".join(lines), row
    C.update(last=last, close=close, r1=float(F["r1"].iloc[-1]), n_in=F.shape[1], days=len(set(df.index.date)))
    td = raw[(raw.index.date == last.date()) & (raw.index <= last + pd.Timedelta(minutes=5))]
    C["today"] = [{"t": t.strftime("%H:%M"), "o": round(float(r.Open), 2), "h": round(float(r.High), 2),
                   "l": round(float(r.Low), 2), "c": round(float(r.Close), 2)} for t, r in td.iterrows()]
    text, extra_row = m5_compact(C)
    row.update(extra_row)
    return text, row


def _short_reasons(why: list[str], info: dict) -> list[str]:
    out = []
    for w in why:
        if "skill" in w or "history" in w:
            out.append("no proven skill")
        elif "50/50" in w:
            out.append("too close to 50/50")
        elif "cost" in w:
            out.append(f"gain {info['gain_pts']:.1f} < cost {info['cost_pts']:.1f} pts")
        elif "market view" in w:
            out.append("against 15-min view")
        elif "agree" in w or "different ways" in w:
            out.append("signals disagree")
        elif "news" in w:
            out.append("fresh high-impact news")
        else:
            out.append(w[:40])
    return out


def m5_news_pick(ns: dict, limit: int = 15) -> list[dict]:
    """High-impact headlines first, then every other CALL- or PUT-side one, newest first."""
    hi = ns["high_impact"]
    rest = [i for i in ns.get("all", []) if not i["topics"] and i["mood"] != 0]
    return (hi + rest)[:limit]


def m5_struct(C: dict) -> dict:
    """Everything one reading shows, as plain data (used by the text view and the dashboard)."""
    T = pd.Timedelta
    now, last, close, size, hz = C["now"], C["last"], C["close"], C["size"], C["hz"]

    def move(h, p, start_pct=0.0, frac=1.0):
        if not size:
            return {}
        e = size[0] * np.sqrt(h * frac)
        lean = start_pct + ((1 - 2 * p) * e if frac == 1.0 else 0.0)
        band = size[1] * e
        return {"exp_pct": round(lean, 3), "exp_pts": int(round(close * lean / 100)),
                "size_pct": round(e, 3), "size_pts": int(round(close * e / 100)),
                "lo": round(close * (1 + (lean - band) / 100), 1), "hi": round(close * (1 + (lean + band) / 100), 1)}

    S = {"time": now.strftime("%H:%M:%S"), "date": now.strftime("%a %d %b %Y"), "close": round(close, 2),
         "candle": f"{last:%H:%M}-{last + T(minutes=5):%H:%M}", "candle_pct": round(C["r1"], 3),
         "inputs": C["n_in"], "days": C["days"], "horizons": [], "today": C.get("today", [])}
    nx = last + T(minutes=5)
    if 1 in hz:
        p1, extra = hz[1]["p"], {}
        fm = C["forming"]
        start_pct, frac = 0.0, 1.0
        if fm and size and fm[0] == nx:
            left = max(0.0, min(1.0, ((fm[0] + T(minutes=5)) - pd.Timestamp(now)).total_seconds() / 300))
            so_far = (fm[2] / close - 1) * 100
            if left < 0.97:
                sd_left = size[0] * 1.2533 * np.sqrt(left)
                drift = (1 - 2 * p1) * size[0] * left
                p1 = 1 - norm_cdf((so_far + drift) / sd_left) if sd_left > 0 else float(so_far < 0)
                start_pct, frac = so_far + drift, max(left, 1e-6)
            extra = {"price": round(fm[2], 2), "so_far_pct": round(so_far, 3), "left_s": int(left * 300)}
        S["horizons"].append({"key": "NOW", "window": f"{nx:%H:%M}-{nx + T(minutes=5):%H:%M}",
                              "p_down": round(p1, 4), **move(1, p1, start_pct, frac), **extra})
    n2 = nx + T(minutes=5)
    for h, key, win in ((2, "NEXT", f"{n2:%H:%M}-{n2 + T(minutes=5):%H:%M}"),
                        (6, "30 MIN", f"to {nx + T(minutes=30):%H:%M}")):
        if h in hz:
            item = {"key": key, "window": win, "late": bool(hz[h]["late"])}
            if not hz[h]["late"]:
                item.update(p_down=round(hz[h]["p"], 4), **move(h, hz[h]["p"]))
            S["horizons"].append(item)
    S["skill"] = []
    for h, lab in ((1, "5 min"), (2, "10 min"), (6, "30 min")):
        ev = hz.get(h, {}).get("ev", {})
        if ev.get("n"):
            v = m5_verdict(ev)
            S["skill"].append({"h": lab, "skill_pct": round(ev["skill_pct"], 2), "acc": round(ev["acc"] * 100, 1),
                               "acc_base": round(ev["acc_base"] * 100, 1), "days": ev["days"],
                               "verdict": "none" if v.startswith("NO") else "slight" if v.startswith("SLIGHT")
                               else "too little data" if v.startswith("NOT") else "some"})
    S["range_hit"] = round(C["sev"]["band_hit"], 1) if C["sev"].get("n") else None
    S["models"] = {str(k): v for k, v in (C.get("models") or {}).items()}
    S["patterns"] = C.get("patterns")
    S["price_source"] = C.get("price_source", "Yahoo (5-min candles)")
    if 1 in hz and size:
        S["now_model"] = {"close": round(close, 2), "start": (last + T(minutes=5)).isoformat(),
                          "exp_pct": round(float(size[0]), 5), "q70": round(float(size[1]), 4),
                          "p1": round(float(hz[1]["p"]), 4)}
    S["drivers"] = [{"name": n, "value": round(v, 3), "dir": "DOWN" if c > 0 else "UP"} for n, v, c in C["drivers"]]
    S["global"] = C["glob"]
    S["gift_nifty"] = C.get("gift_nifty")
    ns = C["news"]
    if ns and ns["n"]:
        bp, bc = len(ns["breaking_neg"]), len(ns["breaking_pos"])
        S["news"] = {"n": ns["n"], "call": ns.get("display_pos", ns["pos"]), "put": ns.get("display_neg", ns["neg"]),
                     "hi_put": bp, "hi_call": bc,
                     "information_only": bool(ns.get("information_only", True)),
                     "llm_classified_count": int(ns.get("llm_classified_count", 0)),
                     "tilt": "PUT side" if bp > bc else "CALL side" if bc > bp else "neutral",
                     "failed": C["failed"],
                     "items": [{"side": {1: "CALL", -1: "PUT", 0: "-"}[i["mood"]], "age": i["age_min"],
                                "age_min": i["age_min"],
                                "title": i["title"], "source": i["source"], "topics": i["topics"],
                                "hi": bool(i["topics"] or i.get("llm_high_impact")),
                                "classification_source": i.get("classification_source", "keyword_info_only"),
                                "india_relevant": bool(i.get("india_relevant", False)),
                                "information_only": bool(i.get("information_only", True)),
                                "link": i["link"] if str(i["link"]).startswith(("http://", "https://")) else ""}
                               for i in m5_news_pick(ns)]}
    else:
        S["news"] = {"n": 0, "information_only": True, "failed": C["failed"]}
    S["view"] = {"regime": C["view"][0], "score": str(C["view"][1]), "at": C["view"][2]} if C["view"] else None
    if C["opt"]:
        verdict, why, info = C["opt"]
        S["option"] = {"verdict": verdict, "lean": info["side"], "reasons": _short_reasons(why, info),
                       "gain": round(info["gain_pts"], 1), "cost": round(info["cost_pts"], 1),
                       "prob": round(info.get("prob", 0.5), 3), "strength": info.get("strength", ""),
                       "votes": info.get("votes", []), "vote": info.get("vote"), "record": info.get("record")}
    else:
        S["option"] = None
    return S


def m5_text(S: dict) -> str:
    out = [f"\n{S['time']} IST | NIFTY {S['close']:.1f} | candle {S['candle']} {S['candle_pct']:+.2f}% | "
           f"{S['inputs']} inputs, {S['days']} days"]
    for hz in S["horizons"]:
        head = f"{hz['key']:<6} {hz['window']}"
        if hz.get("price") is not None:
            head += f" at {hz['price']:.1f} ({hz['so_far_pct']:+.2f}%), {hz['left_s'] // 60}m{hz['left_s'] % 60:02d}s left"
        if hz.get("late"):
            out.append(f"{head} | n/a (after 3:30 PM)")
            continue
        line = f"{head} | DOWN {hz['p_down'] * 100:.0f}% UP {100 - hz['p_down'] * 100:.0f}%"
        if "exp_pct" in hz:
            line += (f" | expected {hz['exp_pct']:+.2f}% ({hz['exp_pts']:+d} pts) | size +/-{hz['size_pct']:.2f}% "
                     f"(+/-{hz['size_pts']} pts) | 70% range {hz['lo']:.0f}-{hz['hi']:.0f}")
        out.append(line)
    sk = [f"{x['h']} {x['verdict']} ({x['skill_pct']:+.1f}%)" for x in S["skill"]]
    if S["range_hit"] is not None:
        sk.append(f"range held {S['range_hit']:.0f}% (aim 70%)")
    out.append("SKILL  " + " | ".join(sk) + "  (needs +2.0% to count)")
    if S.get("models"):
        m = S["models"].get("1") or {}
        out.append("MODEL  " + " | ".join(f"{k} {v['days']} days, {v['inputs']} inputs, skill {v['skill']:+.1f}%"
                                          for k, v in m.items() if k != "used") + f"  -> using {m.get('used')}")
    pt = S.get("patterns")
    if pt:
        pats = ", ".join(f"{x['name']} ({x['side']})" for x in pt["patterns"]) or "none"
        out.append(f"CANDLE {pats} | Supertrend {pt['supertrend']} | MACD {pt['macd']} | Stoch {pt['stoch']:.0f} | "
                   f"BB %B {pt['bb']:.2f} | {pt['orb']}")
        out.append("LEVELS " + " | ".join(f"{x['name']} {x['price']:.0f} ({x['dist_pct']:+.2f}%)" for x in pt["levels"][:5]))
    if S["drivers"]:
        out.append("DRIVERS " + " | ".join(f"{d['name']} {d['value']:+.2f} {d['dir']}" for d in S["drivers"]))
    if S["global"]:
        out.append("GLOBAL " + " | ".join(f"{g['name']} {g['m30']:+.2f}%" for g in S["global"]) + "  (30 min)")
    else:
        out.append("GLOBAL unavailable")
    n = S["news"]
    if n.get("n"):
        out.append(f"NEWS   {n['n']} in 6h: {n['call']} CALL-side, {n['put']} PUT-side | high-impact in 30m: "
                   f"{n['hi_put']} PUT, {n['hi_call']} CALL -> {n['tilt']}")
        for i in n["items"][:6]:
            out.append(f"  {i['side']:<4} {i['age']:>3}m {'*' if i['hi'] else ' '} {i['title'][:95]}")
        if n.get("failed"):
            out.append("  not loaded: " + ", ".join(n["failed"]))
    else:
        out.append("NEWS   unavailable" + (f" ({', '.join(n.get('failed') or [])})" if n.get("failed") else ""))
    if S["view"]:
        out.append(f"VIEW   bot 15-min: {S['view']['regime']} {S['view']['score']} ({S['view']['at']})")
    o = S["option"]
    if o:
        out.append(f"BEST SIDE {o['lean']} {o['prob'] * 100:.0f}% - {o['strength']}")
        rec = o.get("record")
        if rec and rec.get("trades"):
            out.append(f"RECORD following this signal on unseen days: {rec['trades']} trades, win {rec['win_pct']:.0f}%, "
                       f"avg {rec['avg_pts']:+.1f} pts per trade after costs")
        vr = o.get("vote")
        if vr:
            out.append(f"SIGNALS {vr['call']} CALL / {vr['put']} PUT / {vr['neutral']} neutral: " +
                       " | ".join(f"{x['name']} {x['side']}" for x in o.get("votes", [])))
        out.append(f"OPTION {o['verdict']}" + (": blocked by " + " | ".join(o["reasons"])
                                              if o["verdict"] == "NO TRADE" else
                                              f": gain {o['gain']} vs cost {o['cost']} pts (paper only)"))
    out.append("Info only. Not a trade signal.")
    return "\n".join(out)


def m5_compact(C: dict) -> tuple[str, dict]:
    S = m5_struct(C)
    row = {"struct": S, "_C": C}
    now_h = next((h for h in S["horizons"] if h["key"] == "NOW"), None)
    if now_h and now_h.get("price") is not None:
        row["p_down_now"] = now_h["p_down"]
    if S["news"].get("n"):
        row["news_tilt"] = S["news"]["tilt"]
    return m5_text(S), row
