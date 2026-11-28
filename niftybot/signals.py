"""Market view, event calendar, stock filters and scan."""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from .config import (
    BASE_DIR,
    CFG,
    EVENTS_FILE,
    IS_LIVE,
    IST,
    KILL_FILE,
    RISK_LOCK_FILE,
    TRADE_LOG,
    YF,
    MarketFilters,
    SafetyConfig,
    StockFilters,
    get_nifty50_list,
    today_ist,
)
from .data import DataFeed
from .indicators import add_indicators, adx, atr, ema
from .logs import log

# ---------------------------------------------------------------------------
# SIGNAL CHECKS
# ---------------------------------------------------------------------------


def nifty_intraday(feed: DataFeed, sc: SafetyConfig = CFG.safety) -> dict | None:
    """Today's Nifty structure from 15-min candles: gap, opening range, trend, freshness."""
    try:
        df = feed.intraday(YF["nifty"])
    except Exception as e:
        log.warning("Intraday Nifty data unavailable: %s", e)
        return None
    today, now = today_ist(), datetime.now(IST)
    t_all = df[df.index.date == today]
    prev = df[df.index.date < today]
    if t_all.empty or prev.empty:
        return None
    done = df[df.index + pd.Timedelta(minutes=15) <= now]      # completed candles only for signals
    t = done[done.index.date == today]
    prev_close, open_, last = prev["Close"].iloc[-1], t_all["Open"].iloc[0], t_all["Close"].iloc[-1]
    or_high, or_low = t_all["High"].iloc[0], t_all["Low"].iloc[0]  # 9:15-9:30 opening range
    e9, e20 = ema(done["Close"], 9).iloc[-1], ema(done["Close"], 20).iloc[-1]
    gap = (open_ / prev_close - 1) * 100
    lc = t["Close"].iloc[-1] if not t.empty else open_
    if t.empty:
        trend = "MIXED"                                          # no completed candle yet today
    elif lc > e9 > e20 and lc > open_:
        trend = "UP"
    elif lc < e9 < e20 and lc < open_:
        trend = "DOWN"
    else:
        trend = "MIXED"
    issues = []
    if t_all.index.duplicated().any():
        issues.append("duplicate 15-min candles")
    open_dt = datetime.combine(today, CFG.market_open, IST)
    expected = min(25, int((min(now, datetime.combine(today, CFG.market_close, IST)) - open_dt)
                           .total_seconds() // 900) + 1)
    if len(t_all) < expected - 2:
        issues.append(f"missing 15-min candles ({len(t_all)} of ~{expected})")
    return {"last": float(last), "open": float(open_), "prev_close": float(prev_close),
            "gap_pct": float(gap), "or_high": float(or_high), "or_low": float(or_low),
            "day_high": float(t["High"].max()), "day_low": float(t["Low"].min()),
            "ema9": float(e9), "ema20": float(e20), "trend": trend,
            "gap_up_reversal": bool(gap >= sc.gap_pct and last < or_low),
            "gap_down_recovery": bool(gap <= -sc.gap_pct and last > or_high),
            "age_min": float((now - t_all.index[-1].to_pydatetime()).total_seconds() / 60),
            "candle": t_all.index[-1].strftime("%H:%M"), "issues": issues}


DEFAULT_EVENTS = """date,time,event,block_before_min,block_after_min
# No new trades from (time - before) to (time + after), IST.
# time = after_close: the event happens after Indian market hours (US data, Fed); the block
#        applies to the NEXT trading session, from 09:15 for block_after_min minutes.
# Lines starting with # are ignored. Sources: rbi.org.in, federalreserve.gov, bls.gov.
2026-12-04,10:00,RBI MPC policy decision,60,120
2026-12-04,after_close,US jobs report (Employment Situation),0,45
2026-12-09,after_close,US Fed (FOMC) decision,0,45
2026-12-10,after_close,US CPI inflation,0,45
2027-01-08,after_close,US jobs report (Employment Situation),0,45
2027-01-13,after_close,US CPI inflation,0,45
2027-01-27,after_close,US Fed (FOMC) decision,0,45
2027-02-05,10:00,RBI MPC policy decision,60,120
2027-02-05,after_close,US jobs report (Employment Situation),0,45
2027-02-11,after_close,US CPI inflation,0,45
2027-03-05,after_close,US jobs report (Employment Situation),0,45
2027-03-10,after_close,US CPI inflation,0,45
2027-03-17,after_close,US Fed (FOMC) decision,0,45
# Union Budget 2027-28 is expected on 2027-02-01 (convention since 2017) but NOT yet confirmed.
# Uncomment once announced:
# 2027-02-01,11:00,Union Budget,120,300
"""


def _next_session(d: date, holidays: set | None = None) -> date:
    n = d + timedelta(days=1)
    while n.weekday() >= 5 or (holidays and n in holidays):
        n += timedelta(days=1)
    return n


def load_events(holidays: set | None = None) -> list[tuple[datetime, datetime, str]]:
    """[(block_start, block_end, name)] from events.csv."""
    if not EVENTS_FILE.exists():
        EVENTS_FILE.write_text(DEFAULT_EVENTS)
    out = []
    ev = pd.read_csv(EVENTS_FILE, comment="#", skip_blank_lines=True, dtype=str)
    for _, r in ev.iterrows():
        d = datetime.strptime(str(r["date"]).strip(), "%Y-%m-%d").date()
        t = str(r["time"]).strip().lower()
        before, after = int(r["block_before_min"]), int(r["block_after_min"])
        if t == "after_close":
            start = datetime.combine(_next_session(d, holidays), CFG.market_open, IST)
            out.append((start, start + timedelta(minutes=after), f"{r['event']} (overnight)"))
        else:
            at = datetime.strptime(f"{d} {t}", "%Y-%m-%d %H:%M").replace(tzinfo=IST)
            out.append((at - timedelta(minutes=before), at + timedelta(minutes=after), str(r["event"])))
    return out


KNOWN_HOLIDAYS: set | None = None     # filled once the NSE holiday list is loaded


def active_event(now: datetime | None = None, holidays: set | None = None) -> str | None:
    """Name of a scheduled event whose no-trade window covers `now`, else None."""
    now = now or datetime.now(IST)
    try:
        for start, end, name in load_events(holidays if holidays is not None else KNOWN_HOLIDAYS):
            if start <= now <= end:
                return f"{name} (no new trades {start:%H:%M}-{end:%H:%M})"
    except Exception as e:
        log.warning("events.csv could not be read (%s) - fix the file", e)
    return None


def events_outlook(now: datetime | None = None, horizon_days: int = 21) -> str | None:
    """Warning text when the calendar is running out (nothing scheduled ahead)."""
    now = now or datetime.now(IST)
    try:
        future = [s for s, e, _ in load_events() if e >= now]
    except Exception as e:
        return f"events.csv unreadable: {e}"
    if not future:
        return "events.csv has NO upcoming events - add RBI/Fed/CPI/Budget dates"
    if min(future) > now + timedelta(days=horizon_days):
        return f"events.csv has nothing in the next {horizon_days} days - check it is up to date"
    return None


def closed_trades() -> pd.DataFrame:
    if not TRADE_LOG.exists():
        return pd.DataFrame(columns=["symbol", "pnl", "exit_time", "reason"])
    df = pd.read_csv(TRADE_LOG)
    df["exit_time"] = pd.to_datetime(df["exit_time"], utc=True).dt.tz_convert(IST)
    return df


def all_execution_trades_checked() -> tuple[pd.DataFrame, list[str]]:
    """Unified closed execution trades across ALL books with fail-closed error reporting.
    Returns `(merged_df, errors)` so risk checks block new entries whenever any ledger file is unreadable."""
    frames: list[pd.DataFrame] = []
    errors: list[str] = []
    if TRADE_LOG.exists():
        try:
            sw = closed_trades()
            if not sw.empty:
                sw_pnl = pd.to_numeric(sw["pnl"], errors="coerce")
                if sw_pnl.isna().all():
                    raise ValueError("non-numeric pnl in TRADE_LOG")
                frames.append(pd.DataFrame({
                    "symbol": sw["symbol"].astype(str),
                    "pnl": sw_pnl.fillna(0.0),
                    "exit_time": sw["exit_time"],
                    "reason": sw.get("reason", ""),
                    "book": "swing",
                }))
        except Exception as e:
            log.error("Could not read TRADE_LOG for risk limits: %s", e)
            errors.append(f"TRADE_LOG unreadable ({e})")

    from . import advisor as _adv
    from . import governance as _gov
    from . import scalp as _sc
    from . import sizing as _sz
    from .scalp_engine import ScalpPaper

    if _sc.S1_TRADES_FILE.exists():
        try:
            st_df = ScalpPaper.trades(strict=True)
            if not st_df.empty and "kind" in st_df.columns:
                valid_m = pd.to_numeric(st_df.get("valid", 1), errors="coerce").fillna(1).astype(int) == 1
                ex_s = st_df[st_df["kind"].isin(["signal", "manual"]) & valid_m]
                if len(ex_s):
                    et_col = pd.to_datetime(ex_s["exit_time"], errors="coerce")
                    if et_col.isna().all():
                        raise ValueError("invalid exit_time in scalp_paper_trades")
                    if et_col.dt.tz is None:
                        et_col = et_col.dt.tz_localize(IST)
                    else:
                        et_col = et_col.dt.tz_convert(IST)
                    frames.append(pd.DataFrame({
                        "symbol": "SCALP " + ex_s["side"].astype(str),
                        "pnl": pd.to_numeric(ex_s["rs"], errors="coerce").fillna(0.0),
                        "exit_time": et_col,
                        "reason": ex_s.get("reason", ""),
                        "book": "scalp",
                    }).dropna(subset=["exit_time"]))
        except Exception as e:
            log.error("Could not read S1_TRADES_FILE for risk limits: %s", e)
            errors.append(f"scalp_paper_trades unreadable ({e})")

    if _adv.M5_TRADES_FILE.exists():
        try:
            mt = pd.read_csv(_adv.M5_TRADES_FILE)
            ts_col = "closed" if "closed" in mt.columns else ("exit_time" if "exit_time" in mt.columns else None)
            if not ts_col:
                raise ValueError("missing closed/exit_time column in m5_paper_trades")
            if len(mt):
                if "valid" in mt.columns:
                    mt = mt[pd.to_numeric(mt["valid"], errors="coerce").fillna(1).astype(int) == 1]
                elif "opened" in mt.columns:
                    mt = mt[mt["opened"].map(_gov.is_regular_session_timestamp)]
                if len(mt):
                    lot = _sz.nifty_lot_size()
                    mt_ts = pd.to_datetime(mt[ts_col], utc=True, errors="coerce").dt.tz_convert(IST)
                    if "rs" in mt.columns and mt["rs"].notna().any():
                        mt_pnl = pd.to_numeric(mt["rs"], errors="coerce").fillna(0.0)
                    else:
                        mt_lots = pd.to_numeric(mt.get("lots", 1), errors="coerce").fillna(1.0)
                        mt_pnl = pd.to_numeric(mt.get("est_option_pts", 0), errors="coerce").fillna(0.0) * mt_lots * lot
                    frames.append(pd.DataFrame({
                        "symbol": "M5 " + mt.get("side", pd.Series(["OPT"] * len(mt))).astype(str),
                        "pnl": mt_pnl,
                        "exit_time": mt_ts,
                        "reason": mt.get("reason", ""),
                        "book": "m5_advisor",
                    }).dropna(subset=["exit_time"]))
        except Exception as e:
            log.error("Could not read M5_TRADES_FILE for risk limits: %s", e)
            errors.append(f"m5_paper_trades unreadable ({e})")

    if not frames:
        return pd.DataFrame(columns=["symbol", "pnl", "exit_time", "reason", "book"]), errors
    merged = pd.concat(frames, ignore_index=True).sort_values("exit_time").reset_index(drop=True)
    return merged, errors


def all_execution_trades() -> pd.DataFrame:
    df, _ = all_execution_trades_checked()
    return df


def weekly_pnl() -> float:
    df = all_execution_trades()
    if df.empty:
        return 0.0
    monday = today_ist() - timedelta(days=today_ist().weekday())
    return float(pd.to_numeric(df[df["exit_time"].dt.date >= monday]["pnl"], errors="coerce").sum())


def loss_streak() -> tuple[int, bool]:
    """(losing execution trades in a row across all books, whether the latest loss was today)."""
    df = all_execution_trades()
    n = 0
    for pnl in reversed(df["pnl"].tolist()):
        if pnl < 0:
            n += 1
        else:
            break
    last_today = bool(n and df["exit_time"].iloc[-1].date() == today_ist())
    return n, last_today


def equity_drawdown_pct(unrealized: float = 0.0) -> float:
    """% fall of portfolio equity (capital + all-book net P&L + all-book open P&L) from its highest point."""
    cap = CFG.risk.capital
    df = all_execution_trades()
    other_open = 0.0
    try:
        from . import dashboard as _dash
        from . import portfolio_risk as _pr
        other_open = _pr.RISK_BUDGET.non_swing_open_pnl_rs(getattr(_dash, "_ACTIVE_SCALP", None))
    except Exception as e:
        log.debug("Cross-book open P&L read skipped in equity_drawdown_pct: %s", e)
    eq = cap + (df["pnl"].astype(float).cumsum() if not df.empty else pd.Series([0.0]))
    peak = max(cap, float(eq.max()))
    now = cap + (float(df["pnl"].astype(float).sum()) if not df.empty else 0.0) + unrealized + other_open
    return max(0.0, (peak - now) / peak * 100)


def monthly_pnl() -> float:
    df = all_execution_trades()
    if df.empty:
        return 0.0
    first = today_ist().replace(day=1)
    return float(pd.to_numeric(df[df["exit_time"].dt.date >= first]["pnl"], errors="coerce").sum())


def risk_limit_checks(state=None, unrealized: float = 0.0) -> list[tuple[str, bool, str]]:
    """Account-level limits. Also re-checked immediately before every single order."""
    sc, rc = CFG.safety, CFG.risk
    out = []

    def add(name, ok, detail=""):
        out.append((name, bool(ok), detail))

    add("Kill switch off", not KILL_FILE.exists(),
        "STOP file present - run: python nifty50_bot.py resume" if KILL_FILE.exists() else "")
    _, ledger_errs = all_execution_trades_checked()
    other_day = 0.0
    try:
        from . import dashboard as _dash
        from . import portfolio_risk as _pr
        from .state import State
        exp_ns = _pr.RISK_BUDGET.exposure(
            scalp_engine=getattr(_dash, "_ACTIVE_SCALP", None), state=State(), include_swing=False
        )
        other_day = float(exp_ns["net_today_rs"])
        for le in exp_ns.get("ledger_errors") or []:
            if le not in ledger_errs:
                ledger_errs.append(le)
    except Exception as e:
        log.error("Shared cross-book P&L read failed in risk_limit_checks: %s", e)
        ledger_errs.append(f"shared risk budget error ({e})")
    if ledger_errs:
        add("Cross-book ledger readable", False, "; ".join(ledger_errs))
    if state is not None or other_day != 0.0:
        sw_day = (state.realised_today if state is not None else 0.0) + min(0.0, unrealized)
        day = sw_day + other_day
        extra_txt = f" (swing {sw_day:+,.0f}, scalper/5m {other_day:+,.0f})" if other_day else ""
        add("Daily loss limit", day > -rc.capital * rc.daily_loss_limit_pct / 100,
            f"today {day:+,.0f} incl. all books & open losses{extra_txt} "
            f"(limit -{rc.capital * rc.daily_loss_limit_pct / 100:,.0f})")
    wk = weekly_pnl()
    if IS_LIVE or sc.weekly_limit_in_paper:
        add("Weekly loss limit", wk > -rc.capital * sc.weekly_loss_limit_pct / 100,
            f"this week {wk:+,.0f} (limit -{rc.capital * sc.weekly_loss_limit_pct / 100:,.0f})")
    else:
        add("Weekly loss limit", True, f"off in paper trading (this week {wk:+,.0f})")
    streak, last_today = loss_streak()
    add("Consecutive losses", not (streak >= sc.max_consecutive_losses and last_today),
        f"{streak} losing trade(s) in a row (stop at {sc.max_consecutive_losses})")
    mo = monthly_pnl()
    add("Monthly loss limit", mo > -rc.capital * rc.monthly_loss_limit_pct / 100,
        f"this month {mo:+,.0f} (limit -{rc.capital * rc.monthly_loss_limit_pct / 100:,.0f})")
    dd = equity_drawdown_pct(unrealized)
    add("Max drawdown", dd < rc.max_drawdown_pct, f"{dd:.1f}% below peak equity (limit {rc.max_drawdown_pct}%)")
    lock = json.loads(RISK_LOCK_FILE.read_text()) if RISK_LOCK_FILE.exists() else None
    if lock and not (IS_LIVE or sc.weekly_limit_in_paper) and str(lock.get("reason", "")).startswith("Weekly loss limit"):
        add("Risk lock clear", True, f"weekly-limit lock from {lock['time']} ignored in paper trading")
    else:
        add("Risk lock clear", lock is None,
            f"LOCKED since {lock['time']}: {lock['reason']} - review, then run: python nifty50_bot.py resume"
            if lock else "")
    return out


def pretrade_checks(view: dict, state=None, reconcile_ok: bool = True,
                    unrealized: float = 0.0) -> list[tuple[str, bool, str]]:
    """Safety checks that must ALL pass before any new trade. Exits are never blocked."""
    sc, rc = CFG.safety, CFG.risk
    now = datetime.now(IST)
    out = []

    def add(name, ok, detail=""):
        out.append((name, bool(ok), detail))

    from . import governance as _gov_sess
    add("Market session open", _gov_sess.is_nse_trading_session(now, CFG.market_open, CFG.market_close),
        now.strftime("%a %d-%b %H:%M IST"))
    ctx = view.get("intraday")
    if ctx:
        add("Nifty data fresh", ctx["age_min"] <= sc.max_data_age_min,
            f"latest 15-min candle {ctx['candle']} ({ctx['age_min']:.0f} min ago)")
    else:
        add("Nifty data fresh", False, "no 15-min Nifty data for today")
    issues = ([view.get("data_issue")] if not view.get("data_ok", True) else []) + \
        ((ctx or {}).get("issues") or [])
    add("Nifty data valid", not issues, "; ".join(issues) or "OHLC and candle checks passed")
    ev = active_event(now)
    add("No major event window", ev is None, ev or "none scheduled now")
    out += risk_limit_checks(state, unrealized)
    rr_s = rc.target_pct / rc.stop_loss_pct
    rr_o = CFG.options.target_pct / CFG.options.stop_loss_pct
    add("Reward/risk", min(rr_s, rr_o) >= sc.min_reward_risk,
        f"stocks {rr_s:.1f}:1, options {rr_o:.1f}:1 (min {sc.min_reward_risk}:1)")
    add("Positions match broker", reconcile_ok, "" if reconcile_ok else "mismatch - check your broker app")
    return out


def market_view(feed: DataFeed, stock_data: dict | None = None,
                mf: MarketFilters = CFG.market) -> dict:
    """Scores the whole market. Returns score, regime, hard blocks and reasons."""
    score, lines, hard = 0, [], []
    info = {}
    cat = "trend"
    raw: dict[str, int] = {}

    def add(pts: int, msg: str):
        nonlocal score
        score += pts
        raw[cat] = raw.get(cat, 0) + pts
        lines.append(f"{pts:+d}  [{cat}] {msg}")

    # 0. Data validity
    nd = feed.history(YF["nifty"], "2y")
    tail = nd.tail(5)
    issues = []
    if tail.isna().any().any():
        issues.append("missing values")
    if (tail[["Open", "High", "Low", "Close"]] <= 0).any().any():
        issues.append("zero/negative prices")
    if (tail["High"] < tail["Low"]).any() or (tail["Close"] > tail["High"] * 1.001).any() \
            or (tail["Close"] < tail["Low"] * 0.999).any():
        issues.append("broken OHLC")
    if tail.index.duplicated().any():
        issues.append("duplicate candles")
    info["data_ok"] = not issues
    info["data_issue"] = ", ".join(issues) if issues else "OHLC checks passed"

    # 1. Nifty trend
    n = nd["Close"]
    c, e20, e50, e200 = n.iloc[-1], ema(n, 20).iloc[-1], ema(n, 50).iloc[-1], ema(n, 200).iloc[-1]
    if c > e20 > e50:
        add(1, f"Nifty short-term uptrend ({c:.0f} > EMA20 {e20:.0f} > EMA50 {e50:.0f})")
    elif c < e20 < e50:
        add(-1, f"Nifty short-term downtrend ({c:.0f} < EMA20 {e20:.0f} < EMA50 {e50:.0f})")
    else:
        add(0, f"Nifty short-term trend mixed ({c:.0f}, EMA20 {e20:.0f}, EMA50 {e50:.0f})")
    gap = (e50 / e200 - 1) * 100
    if abs(gap) < mf.long_trend_band_pct:
        add(0, f"Nifty long-term trend flat - EMA50 {e50:.0f} within {mf.long_trend_band_pct}% of "
               f"EMA200 {e200:.0f} ({gap:+.2f}%)")
    else:
        add(1 if gap > 0 else -1,
            f"Nifty long-term trend {'up' if gap > 0 else 'down'} (EMA50 {e50:.0f} vs EMA200 {e200:.0f}, "
            f"{gap:+.2f}%)")

    # 2. India VIX (fear gauge)
    cat = "volatility"
    vix = feed.history(YF["vix"], "1mo")["Close"]
    v, vchg = vix.iloc[-1], (vix.iloc[-1] / vix.iloc[-2] - 1) * 100
    info["vix"] = float(v)
    if v > mf.max_india_vix:
        hard.append(f"India VIX {v:.1f} > {mf.max_india_vix}")
    if vchg > mf.max_vix_jump_pct:
        hard.append(f"India VIX jumped {vchg:+.1f}%")
    add(-1 if v > 20 else 0, f"India VIX {v:.1f} ({'high fear' if v > 20 else 'normal'})")
    if vchg > 6:
        add(-1, f"VIX rising {vchg:+.1f}% (fear increasing)")
    elif vchg < -6:
        add(1, f"VIX falling {vchg:+.1f}% (fear easing)")
    else:
        add(0, f"VIX change {vchg:+.1f}%")

    # 3. Global cues
    cat = "global"
    try:
        sp, nq = feed.pct_change_last(YF["sp500"]), feed.pct_change_last(YF["nasdaq"])
        avg = (sp + nq) / 2
        if sp <= mf.sp500_crash_pct:
            hard.append(f"S&P 500 crashed {sp:+.2f}%")
            add(-2, f"US markets sharp fall (S&P {sp:+.2f}%, Nasdaq {nq:+.2f}%)")
        elif avg <= mf.global_weak_pct:
            add(-1, f"US markets weak (S&P {sp:+.2f}%, Nasdaq {nq:+.2f}%)")
        elif avg >= mf.global_strong_pct:
            add(1, f"US markets strong (S&P {sp:+.2f}%, Nasdaq {nq:+.2f}%)")
        else:
            add(0, f"US markets no clear signal - average {avg:+.2f}% is inside "
                   f"{mf.global_weak_pct:+.1f}%..{mf.global_strong_pct:+.1f}% (S&P {sp:+.2f}%, Nasdaq {nq:+.2f}%)")
    except Exception as e:
        lines.append(f" ?  US markets unavailable: {e}")
    cat = "macro"
    try:
        cr = feed.pct_change_last(YF["crude"])
        add(-1 if cr > mf.max_crude_jump_pct else 0, f"Brent crude {cr:+.2f}%"
            + (" (spike - bad for India)" if cr > mf.max_crude_jump_pct else ""))
    except Exception as e:
        lines.append(f" ?  Crude unavailable: {e}")
    try:
        fx = feed.pct_change_last(YF["usdinr"])
        if fx > mf.usdinr_move_pct:
            add(-1, f"USD/INR {fx:+.2f}% (rupee weakening - FIIs tend to sell)")
        elif fx < -mf.usdinr_move_pct:
            add(1, f"USD/INR {fx:+.2f}% (rupee strengthening - supports FII buying)")
        else:
            add(0, f"USD/INR {fx:+.2f}%")
    except Exception as e:
        lines.append(f" ?  USD/INR unavailable: {e}")

    # 3b. Live global cues during Indian hours (US futures + Asia)
    cat = "global"
    live = {}
    for k, label in (("es_fut", "S&P fut"), ("nq_fut", "Nasdaq fut"), ("nikkei", "Nikkei"), ("hangseng", "Hang Seng")):
        try:
            live[label] = feed.pct_change_last(YF[k])
        except Exception as e:
            log.warning("Global cue %s unavailable: %s", label, e)
    if live:
        avg = sum(live.values()) / len(live)
        txt = ", ".join(f"{k} {v:+.2f}%" for k, v in live.items())
        if avg >= 0.5:
            add(1, f"Live global cues positive ({txt})")
        elif avg <= -0.7:
            add(-1, f"Live global cues negative ({txt})")
        else:
            add(0, f"Live global cues mixed ({txt})")
    else:
        lines.append(" ?  Live global cues unavailable")

    # 4. FII / DII cash market - who is buying, who is booking profit
    cat = "institutional"
    fd = feed.fii_dii()
    if fd:
        f, d = fd["fii"], fd["dii"]
        tag = f"(FII {f:+,.0f} Cr, DII {d:+,.0f} Cr, {fd.get('date')})"
        if f > 0 and d > 0:
            add(2, f"Both FII and DII buying {tag}")
        elif f > 0 >= d:
            add(1, f"FII buying, DII booking profit {tag}")
        elif d > 0 >= f:
            if d >= abs(f):
                add(0, f"FII selling / booking profit, DII absorbing it fully {tag}")
            else:
                add(-1, f"FII selling more than DII can absorb {tag}")
        else:
            add(-2, f"Both FII and DII selling - profit booking across the board {tag}")
        if f + d < mf.heavy_inst_selling_cr:
            hard.append(f"Heavy institutional selling (net {f + d:+,.0f} Cr)")
        if fd.get("fii_5d") is not None:
            f5 = fd["fii_5d"]
            if f5 <= mf.fii_5d_heavy_sell_cr:
                add(-1, f"FII persistent selling: {f5:+,.0f} Cr over last 5 sessions")
            elif f5 >= mf.fii_5d_strong_buy_cr:
                add(1, f"FII persistent buying: {f5:+,.0f} Cr over last 5 sessions")
            else:
                add(0, f"FII 5-session total {f5:+,.0f} Cr")
        else:
            lines.append(f" ?  FII 5-day trend: collecting history "
                         f"({fd['days_in_history']}/3 days saved so far)")
        if fd.get("fii_20d") is not None:
            lines.append(f"    FII 20-session total {fd['fii_20d']:+,.0f} Cr (monthly context, no points)")
    else:
        lines.append(" ?  FII/DII cash data unavailable from NSE")

    # 5. FII positioning in index futures (their directional bet)
    fut = feed.fii_index_futures_long_pct()
    if fut:
        lp, day = fut
        if lp >= mf.fii_fut_long_bull_pct:
            add(1, f"FIIs net LONG index futures ({lp:.0f}% long, {day})")
        elif lp <= 25:
            add(-2, f"FIIs heavily SHORT index futures ({lp:.0f}% long, {day})")
        elif lp <= mf.fii_fut_long_bear_pct:
            add(-1, f"FIIs mostly short index futures ({lp:.0f}% long, {day})")
        else:
            add(0, f"FII index futures balanced ({lp:.0f}% long, {day})")
    else:
        lines.append(" ?  FII futures positioning unavailable")

    # 6. Put-call ratio (option writers' view)
    cat = "options"
    p = feed.pcr()
    info["pcr"] = p
    pc = feed.pcr_change(p)
    if pc is not None and abs(pc) >= 0.01:
        lines.append(f"    PCR change since first reading today: {pc:+.2f}")
    oi = feed.oi_change_summary()
    if oi:
        lines.append(f"    {oi}")
    if p is None:
        lines.append(" ?  Put-call ratio unavailable (NSE option chain blocked)")
    elif p >= mf.pcr_extreme:
        add(0, f"PCR {p:.2f} very high - crowded bullish bets, reversal risk")
    elif p >= mf.pcr_bull:
        add(1, f"PCR {p:.2f} (put writers confident - support below)")
    elif p <= mf.pcr_bear:
        add(-1, f"PCR {p:.2f} (call writers dominant - resistance above)")
    else:
        add(0, f"PCR {p:.2f} neutral")

    # 7. Breadth - is the rally broad or just a few heavyweights?
    cat = "breadth"
    if stock_data:
        above = [float(df["Close"].iloc[-1] > ema(df["Close"], 50).iloc[-1])
                 for df in stock_data.values() if len(df) > 60]
        b = 100 * sum(above) / max(len(above), 1)
        info["breadth"] = b
        if b >= mf.breadth_bull_pct:
            add(1, f"Breadth strong: {b:.0f}% of Nifty 50 stocks above their 50-EMA")
        elif b <= mf.breadth_bear_pct:
            add(-1, f"Breadth weak: only {b:.0f}% of Nifty 50 stocks above their 50-EMA")
        else:
            add(0, f"Breadth mixed: {b:.0f}% above 50-EMA")

    # 8. Intraday Nifty structure (15-min candles): trend, gap, opening range
    cat = "trend"
    ctx = nifty_intraday(feed)
    info["intraday"] = ctx
    if ctx:
        desc = (f"15-min trend {ctx['trend']} (Nifty {ctx['last']:.0f}, EMA9 {ctx['ema9']:.0f}, "
                f"EMA20 {ctx['ema20']:.0f}, open {ctx['open']:.0f}, gap {ctx['gap_pct']:+.2f}%)")
        add({"UP": 1, "DOWN": -1}.get(ctx["trend"], 0), desc)
        if ctx["gap_up_reversal"]:
            lines.append(f" !  Gap-up reversal: opened {ctx['gap_pct']:+.2f}% but now below the opening "
                         f"range low {ctx['or_low']:.0f} - no bullish entries")
        if ctx["gap_down_recovery"]:
            lines.append(f" !  Gap-down recovery: opened {ctx['gap_pct']:+.2f}% but now above the opening "
                         f"range high {ctx['or_high']:.0f} - no bearish entries")
    else:
        lines.append(" ?  Intraday Nifty data: none for today yet (market closed or data delayed)")

    # 9. Sideways detection (Nifty daily ADX low + ATR compressed)
    try:
        a_v = float(adx(nd).iloc[-1])
        atr_p = atr(nd) / nd["Close"] * 100
        ratio = float(atr_p.iloc[-1] / atr_p.tail(100).median())
        info["sideways"] = a_v < mf.sideways_adx and ratio < mf.sideways_atr_ratio
        if info["sideways"]:
            lines.append(f" ~  SIDEWAYS market: Nifty ADX {a_v:.0f}, ATR at {ratio:.0%} of normal - "
                         "breakout/momentum entries avoided")
    except Exception:
        info["sideways"] = False

    # Weighted, capped categories - correlated indicators can't stack up
    caps = dict(mf.category_caps)
    capped = {c: max(-caps.get(c, 1), min(caps.get(c, 1), v)) for c, v in raw.items()}
    for c in raw:
        if capped[c] != raw[c]:
            lines.append(f"    [{c}] {raw[c]:+d} capped at {capped[c]:+d} (correlated signals)")
    score = sum(capped.values())
    sign = (score > 0) - (score < 0)
    agree = sum(1 for v in capped.values() if v and ((v > 0) - (v < 0)) == sign)
    oppose = sum(1 for v in capped.values() if v and ((v > 0) - (v < 0)) == -sign)
    confidence = round(100 * agree / len(caps)) if sign else 0
    if oppose >= 2:
        confidence = min(confidence, 50)          # contradictory evidence -> never high confidence
    regime = "BULLISH" if score >= mf.bull_score else "BEARISH" if score <= mf.bear_score else "NEUTRAL"
    if regime == "BULLISH":
        regime5 = "STRONGLY BULLISH" if score >= mf.strong_score and confidence >= 60 else "BULLISH"
    elif regime == "BEARISH":
        regime5 = "STRONGLY BEARISH" if score <= -mf.strong_score and confidence >= 60 else "BEARISH"
    else:
        regime5 = "SIDEWAYS" if info.get("sideways") else "NEUTRAL"
    info.update(categories=capped, confidence=confidence, regime5=regime5,
                coverage=f"{len(raw)}/{len(caps)} categories")
    return {"score": score, "regime": regime, "lines": lines, "hard_blocks": hard,
            "allow_stocks": not hard and score >= mf.min_score_for_stocks, **info}


def check_stock_row(r: pd.Series, sf: StockFilters | None = None) -> tuple[bool, dict]:
    """Evaluate one day's indicator row. Returns (all_pass, details)."""
    sf = sf or CFG.stock
    required = ["Close", "ema_fast", "ema_mid", "ema_slow", "rsi", "adx", "macd", "macd_sig",
                "macd_hist", "vol_avg", "prior_high", "atr_pct", "turnover_cr", "Volume", "rs"]
    missing = [k for k in required if pd.isna(r.get(k))]
    if missing:   # never let NaN (warm-up / bad data) pass a filter
        return False, {f"data present ({', '.join(missing)} missing)": False}
    checks = {
        "trend (close>EMA20>EMA50>EMA200)": r.Close > r.ema_fast > r.ema_mid > r.ema_slow,
        f"RSI {sf.rsi_min:.0f}-{sf.rsi_max:.0f}": sf.rsi_min <= r.rsi <= sf.rsi_max,
        "MACD bullish": r.macd > r.macd_sig and r.macd_hist > 0,
        f"ADX>{sf.adx_min:.0f}": r.adx >= sf.adx_min,
        f"volume>{sf.volume_mult}x avg": r.vol_avg > 0 and r.Volume >= sf.volume_mult * r.vol_avg,
        f"{sf.breakout_lookback}d breakout": r.Close > r.prior_high,
        "not over-extended": (r.Close / r.ema_fast - 1) * 100 <= sf.max_dist_from_ema20_pct,
        f"ATR%>={sf.min_atr_pct}": r.atr_pct >= sf.min_atr_pct,
        "liquidity": r.turnover_cr >= sf.min_avg_turnover_cr,
        "beating Nifty (3m)": bool(not pd.isna(r.get("rs")) and r.rs > 0),   # unknown = fail
    }
    checks = {k: bool(v) for k, v in checks.items()}
    return all(checks.values()), checks


# Typical NSE cash-market cumulative volume by time of day (U-shaped: heavy open and close).
# Used only when the empirical profile can't be computed. (minutes since 9:15, fraction)
DEFAULT_VOLUME_PROFILE = [(0, 0.0), (15, 0.09), (30, 0.15), (60, 0.24), (90, 0.31), (120, 0.37),
                          (150, 0.43), (180, 0.49), (210, 0.55), (240, 0.61), (270, 0.67),
                          (300, 0.74), (330, 0.82), (345, 0.87), (360, 0.92), (375, 1.0)]
VOLUME_PROFILE_FILE = BASE_DIR / "volume_profile.json"


def volume_profile(feed: "DataFeed | None" = None) -> list:
    """Cumulative intraday volume curve, estimated once a day from 15-min bars of large
    Nifty stocks (last ~30 sessions); falls back to DEFAULT_VOLUME_PROFILE."""
    try:
        if VOLUME_PROFILE_FILE.exists():
            d = json.loads(VOLUME_PROFILE_FILE.read_text())
            if d.get("day") == today_ist().isoformat():
                return d["profile"]
        if feed is None:
            return DEFAULT_VOLUME_PROFILE
        curves = []
        for sym in ("RELIANCE.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS"):
            df = feed.yf.Ticker(sym).history(period="1mo", interval="15m")
            if df.empty or "Volume" not in df:
                continue
            idx = df.index.tz_convert(IST) if df.index.tz is not None else df.index.tz_localize("UTC").tz_convert(IST)
            v = pd.Series(df["Volume"].values, index=idx)
            mins = (v.index.hour * 60 + v.index.minute) - (9 * 60 + 15)
            by_day = pd.DataFrame({"d": v.index.date, "m": mins, "v": v.values})
            full = by_day.groupby("d").filter(lambda g: len(g) >= 24)
            if full.empty:
                continue
            full = full.assign(share=full.groupby("d")["v"].transform(lambda x: x / x.sum()))
            curves.append(full.groupby("m")["share"].mean())
        if not curves:
            return DEFAULT_VOLUME_PROFILE
        share = pd.concat(curves, axis=1).mean(axis=1).sort_index()
        share = share / share.sum()
        cum = share.cumsum()
        prof = [(0, 0.0)] + [(int(m) + 15, round(float(c), 4)) for m, c in cum.items()]
        prof[-1] = (375, 1.0)
        VOLUME_PROFILE_FILE.write_text(json.dumps({"day": today_ist().isoformat(), "profile": prof}))
        return prof
    except Exception as e:
        log.info("Volume profile estimate failed (%s) - using the default U-shape", e)
        return DEFAULT_VOLUME_PROFILE


def volume_fraction(now: datetime, profile: list | None = None) -> float:
    """Share of a normal day's volume traded by `now` (1.0 outside market hours)."""
    if now.weekday() >= 5 or not (CFG.market_open <= now.time() <= CFG.market_close):
        return 1.0
    m = (now.hour * 60 + now.minute) - (9 * 60 + 15)
    prof = profile or DEFAULT_VOLUME_PROFILE
    xs, ys = [p[0] for p in prof], [p[1] for p in prof]
    return float(min(max(np.interp(m, xs, ys), 0.08), 1.0))


SIGNAL_COLS = ["Close", "ema_fast", "ema_mid", "ema_slow", "rsi", "adx", "macd", "macd_sig",
               "macd_hist", "vol_avg", "prior_high", "atr_pct", "turnover_cr", "Volume", "rs"]


def signal_mask(r: pd.DataFrame, sf: StockFilters = CFG.stock) -> pd.Series:
    """check_stock_row for every row at once (backtests). Must give identical answers."""
    ok = r[SIGNAL_COLS].notna().all(axis=1)
    m = (ok & (r.Close > r.ema_fast) & (r.ema_fast > r.ema_mid) & (r.ema_mid > r.ema_slow)
         & (r.rsi >= sf.rsi_min) & (r.rsi <= sf.rsi_max) & (r.macd > r.macd_sig) & (r.macd_hist > 0)
         & (r.adx >= sf.adx_min) & (r.vol_avg > 0) & (r.Volume >= sf.volume_mult * r.vol_avg)
         & (r.Close > r.prior_high) & ((r.Close / r.ema_fast - 1) * 100 <= sf.max_dist_from_ema20_pct)
         & (r.atr_pct >= sf.min_atr_pct) & (r.turnover_cr >= sf.min_avg_turnover_cr) & (r.rs > 0))
    return m.fillna(False).astype(bool)


def scan_stocks(feed: DataFeed, data: dict[str, pd.DataFrame] | None = None) -> list[dict]:
    data = data or feed.bulk_stocks(get_nifty50_list(), "2y")
    nifty = feed.history(YF["nifty"], "2y")
    nifty_close = nifty["Close"]
    expected_last = nifty.index[-1].date()          # last session Nifty traded
    signals, stale = [], []
    # During market hours today's candle is incomplete: project its volume to a full
    # day using the U-shaped intraday volume curve (not a straight line).
    now = datetime.now(IST)
    frac = volume_fraction(now, volume_profile(feed) if frac_needed(now) else None)
    for name, df in data.items():
        if len(df) < CFG.stock.ema_slow + 60:   # EMA200 needs a proper warm-up
            continue
        if df.index[-1].date() < expected_last:  # per-stock freshness
            stale.append(name)
            continue
        df = df[df["Volume"] > 0] if (df["Volume"].iloc[:-1] == 0).any() else df  # drop dead candles
        if frac < 1.0 and df.index[-1].date() == now.date():
            df = df.copy()
            df["Volume"] = df["Volume"].astype(float)        # projected volume is fractional
            df.iloc[-1, df.columns.get_loc("Volume")] /= frac
        ind = add_indicators(df, nifty_close)
        r = ind.iloc[-1]
        ok, checks = check_stock_row(r)
        log.debug("%-12s %d/%d %s", name, sum(checks.values()), len(checks), checks)
        if not ok:
            continue
        if feed.results_soon(name, CFG.stock.skip_results_within_days):
            log.info("%s passes but results are due soon - skipped", name)
            continue
        signals.append({"symbol": name, "close": round(float(r.Close), 2),
                        "rsi": round(float(r.rsi), 1), "adx": round(float(r.adx), 1),
                        "vol_x": round(float(r.Volume / r.vol_avg), 2),
                        "atr_pct": round(float(r.atr_pct), 2),
                        "rs": round(float(r.rs), 1) if not pd.isna(r.rs) else None})
    if stale:
        log.warning("Stale data for %d stock(s), skipped: %s", len(stale), ", ".join(stale[:10]))
    feed.mark("Yahoo per-stock bars", not stale, expected_last,
              f"{len(stale)} stale: {', '.join(stale[:5])}" if stale else None)
    signals.sort(key=lambda s: (s["adx"] * s["vol_x"]), reverse=True)
    return signals


def frac_needed(now: datetime) -> bool:
    return now.weekday() < 5 and CFG.market_open <= now.time() <= CFG.market_close


__all__ = [_k for _k in list(globals()) if not _k.startswith("__")]
