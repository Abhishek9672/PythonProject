"""Backtests, walk-forward and strategy comparison.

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


# ---------------------------------------------------------------------------
# BACKTEST
# ---------------------------------------------------------------------------


MEMBERSHIP_FILE = CONFIG_DIR / "nifty50_membership.csv"
DEFAULT_MEMBERSHIP = """symbol,start,end
# Official NSE Indices semi-annual & ad-hoc Nifty 50 constituent changes (2016-2026)
# Sources: NSE Indices press releases (including Feb 23, 2026: no Mar-2026 changes;
# Aug 10, 2026: BSE replaces WIPRO effective Sep 30, 2026).
# Corporate actions & symbol renames mapped to current active NSE/Yahoo tickers:
#   - TMPV (in NIFTY50_FALLBACK): Tata Motors Passenger Vehicles (demerged CV arm Oct 14, 2025;
#     symbol renamed TATAMOTORS -> TMPV on Oct 24, 2025; continuous Nifty 50 constituent).
#   - ETERNAL: entered as ZOMATO on Mar 28, 2025; symbol renamed ZOMATO -> ETERNAL on Apr 9, 2025.
#   - LTM: entered as LTIM on Jul 13, 2023; symbol renamed LTIM -> LTM on Feb 27, 2026.
#   - SAMMAANCAP: Indiabulls Housing Finance (IBULHSGFIN), renamed Jul 2024.
#   - INDUSTOWER: Bharti Infratel (INFRATEL), excluded Sep 25, 2020; merged/renamed Dec 2020.
#   - TATAMTRDVR (Apr 1, 2016 - Sep 28, 2017) was a secondary DVR share class of existing member
#     Tata Motors (51st security across the same 50 companies) and is omitted to avoid double-counting.
# Blank start = member since before 2016-01-01; blank end = current member.
# Multiple rows for the same symbol represent distinct historical spells in the index.
CAIRN,,2016-03-31
PNB,,2016-03-31
VEDL,,2016-03-31
VEDL,2017-05-26,2020-07-30
AUROPHARMA,2016-04-01,2018-04-01
EICHERMOT,2016-04-01,
INDUSTOWER,2016-04-01,2020-09-24
BHEL,,2017-03-30
IDEA,,2017-03-30
SAMMAANCAP,2017-03-31,2019-09-26
IOC,2017-03-31,2022-03-30
GRASIM,,2017-05-25
GRASIM,2018-04-02,
ACC,,2017-09-28
BANKBARODA,,2017-09-28
TATAPOWER,,2017-09-28
BAJFINANCE,2017-09-29,
HINDPETRO,2017-09-29,2019-03-28
UPL,2017-09-29,2024-03-27
AMBUJACEM,,2018-04-01
BOSCHLTD,,2018-04-01
BAJAJFINSV,2018-04-02,
TITAN,2018-04-02,
LUPIN,,2018-09-27
JSWSTEEL,2018-09-28,
BRITANNIA,2019-03-29,2025-03-27
NESTLEIND,2019-09-27,
YESBANK,,2020-03-18
SHREECEM,2020-03-19,2022-09-29
HDFCLIFE,2020-07-31,
ZEEL,,2020-09-24
SBILIFE,2020-09-25,
DIVISLAB,2020-09-25,2024-09-29
GAIL,,2021-03-30
TATACONSUM,2021-03-31,
APOLLOHOSP,2022-03-31,
ADANIENT,2022-09-30,
HDFC,,2023-07-12
LTM,2023-07-13,2024-09-29
SHRIRAMFIN,2024-03-28,
BEL,2024-09-30,
TRENT,2024-09-30,
BPCL,,2025-03-27
JIOFIN,2025-03-28,
ETERNAL,2025-03-28,
HEROMOTOCO,,2025-09-29
INDUSINDBK,,2025-09-29
INDIGO,2025-09-30,
MAXHEALTH,2025-09-30,
WIPRO,,2026-09-29
BSE,2026-09-30,
"""


def load_membership() -> pd.DataFrame:
    if not MEMBERSHIP_FILE.exists():
        MEMBERSHIP_FILE.write_text(DEFAULT_MEMBERSHIP)
    m = pd.read_csv(MEMBERSHIP_FILE, comment="#", dtype=str).fillna("")
    m["symbol"] = m["symbol"].str.strip()
    return m


def backtest_universe(current: list[str]) -> list[str]:
    """Current constituents plus stocks that LEFT the index - reduces survivorship bias."""
    return sorted(set(current) | set(load_membership()["symbol"]))


def member_on(m: pd.DataFrame, current: set, sym: str, d) -> bool:
    spells = getattr(m, "attrs", {}).get("_spells")
    if spells is None:
        spells = {}
        for r in m.itertuples(index=False):
            spells.setdefault(str(r.symbol).strip(), []).append((str(r.start).strip(), str(r.end).strip()))
        if hasattr(m, "attrs"):
            m.attrs["_spells"] = spells
    rows = spells.get(sym)
    if not rows:
        return sym in current
    ds = d.isoformat() if hasattr(d, "isoformat") else str(d)[:10]
    return any((st == "" or ds >= st) and (en == "" or ds <= en) for st, en in rows)


def historical_scores(nifty: pd.DataFrame, vix: pd.Series | None, us: dict, macro: dict,
                      ind: dict, mf: MarketFilters = CFG.market) -> pd.Series:
    """Daily market score from the parts that have free history: Nifty trend, VIX, US close,
    crude/rupee, breadth. US/global data is shifted one day so no future data leaks in."""
    idx = nifty.index
    c = nifty["Close"]
    e20, e50, e200 = ema(c, 20), ema(c, 50), ema(c, 200)
    lt_gap = (e50 / e200 - 1) * 100
    trend = np.where((c > e20) & (e20 > e50), 1, np.where((c < e20) & (e20 < e50), -1, 0)) + \
        np.where(lt_gap >= mf.long_trend_band_pct, 1, np.where(lt_gap <= -mf.long_trend_band_pct, -1, 0))
    score = pd.Series(np.clip(trend, -3, 3), index=idx, dtype=float)

    def prev_day(series: pd.Series) -> pd.Series:      # value known BEFORE India opens on date d
        r = series.ffill().pct_change(fill_method=None) * 100
        r.index = r.index + pd.Timedelta(days=1)
        return r.reindex(idx, method="ffill")

    if vix is not None and len(vix):
        v = vix.reindex(idx, method="ffill")
        vc = v.ffill().pct_change(fill_method=None) * 100
        vol = np.where(v > 20, -1, 0) + np.where(vc > 6, -1, np.where(vc < -6, 1, 0))
        score += np.clip(vol, -1, 1)
    if us:
        g = pd.concat([prev_day(x) for x in us.values()], axis=1).mean(axis=1)
        score += np.where(g >= mf.global_strong_pct, 1, np.where(g <= mf.global_weak_pct, -1, 0))
    if macro:
        m = 0
        if "crude" in macro:
            m = m + np.where(prev_day(macro["crude"]) > mf.max_crude_jump_pct, -1, 0)
        if "usdinr" in macro:
            fx = prev_day(macro["usdinr"])
            m = m + np.where(fx > mf.usdinr_move_pct, -1, np.where(fx < -mf.usdinr_move_pct, 1, 0))
        score += np.clip(m, -1, 1)
    if ind:
        above = pd.concat([(d["Close"] > d["ema_mid"]).astype(float) for d in ind.values()], axis=1)
        b = above.reindex(idx).mean(axis=1) * 100
        score += np.where(b >= mf.breadth_bull_pct, 1, np.where(b <= mf.breadth_bear_pct, -1, 0))
    return score


def bool_frame(cols: dict) -> pd.DataFrame:
    """Columns of True/False on a shared date index; dates a stock lacks become False."""
    df = pd.DataFrame(cols)
    return df.astype("boolean").fillna(False).astype(bool)


def historical_blocks(nifty: pd.DataFrame, mf: MarketFilters = CFG.market,
                      sc: SafetyConfig = CFG.safety) -> pd.Series:
    """Daily-bar versions of the live no-entry gates: sideways market (ADX + compressed ATR),
    gap-up reversal (gapped up, closed below the open) and a weak day (closed below open and
    below yesterday - the closest daily proxy for 'Nifty 15-min trend DOWN')."""
    c, o = nifty["Close"], nifty["Open"] if "Open" in nifty else nifty["Close"]
    pc = c.shift(1)
    a = adx(nifty) if {"High", "Low"} <= set(nifty.columns) else pd.Series(99.0, index=c.index)
    atrp = (atr(nifty) / c * 100) if {"High", "Low"} <= set(nifty.columns) else pd.Series(1.0, index=c.index)
    sideways = (a < mf.sideways_adx) & (atrp < mf.sideways_atr_ratio * atrp.rolling(100, min_periods=20).median())
    gap_rev = (o >= pc * (1 + sc.gap_pct / 100)) & (c < o)
    weak = (c < o) & (c < pc)
    return (sideways | gap_rev | weak).fillna(False)


@dataclass
class Strategy:
    """A rule set for the backtest comparison. The LIVE bot still trades 'breakout_fixed'."""
    name: str = "breakout_fixed"
    entry: str = "breakout"          # breakout | pullback
    exit: str = "fixed"              # fixed (5 % / 10 %) | atr (stop/target in ATRs) | trail (ATR trailing stop)
    atr_stop: float = 2.0            # initial stop = entry - atr_stop x ATR   (atr / trail)
    atr_target: float = 4.0          # target = entry + atr_target x ATR       (atr)
    atr_trail: float = 3.0           # trail  = highest high - atr_trail x ATR (trail)
    max_hold: int = 30               # trading days (0 = no limit)
    pb_band_pct: float = 1.0         # pullback: day's low within this % of the 20 EMA
    pb_rsi_max: float = 60.0         # pullback: RSI cooled off to at most this


STRATEGIES = {
    "breakout_fixed": Strategy(),
    "breakout_atr": Strategy("breakout_atr", "breakout", "atr", 2.0, 4.0),
    "breakout_trail": Strategy("breakout_trail", "breakout", "trail", 2.0, 0, 3.0, max_hold=60),
    "pullback_atr": Strategy("pullback_atr", "pullback", "atr", 1.5, 3.0),
    "pullback_trail": Strategy("pullback_trail", "pullback", "trail", 1.5, 0, 3.0, max_hold=60),
}

# walk-forward grids: each variant tunes only its own key settings (4 combinations each)
STRATEGY_GRIDS = {
    "breakout_fixed": [{"volume_mult": v, "rsi_max": r} for v in (1.3, 1.8) for r in (70.0, 75.0)],
    "breakout_atr": [{"atr_stop": a, "atr_target": a * m} for a in (1.5, 2.5) for m in (2.0, 3.0)],
    "breakout_trail": [{"atr_stop": a, "atr_trail": t} for a in (1.5, 2.5) for t in (2.5, 4.0)],
    "pullback_atr": [{"pb_band_pct": b, "atr_target": t} for b in (0.5, 1.5) for t in (2.0, 3.0)],
    "pullback_trail": [{"pb_band_pct": b, "atr_trail": t} for b in (0.5, 1.5) for t in (2.5, 4.0)],
}

# Decided BEFORE looking at results. A variant "passes" only if its walk-forward
# (unseen data) result meets every one of these.
PASS_RULES = {"min_trades": 60, "min_pf": 1.3, "min_win_windows_pct": 60.0, "max_dd_pct": -20.0}


def pullback_mask(r: pd.DataFrame, sf: StockFilters | None = None, st: Strategy | None = None) -> pd.Series:
    """Strong uptrend, RSI has cooled, price dipped to the 20 EMA today and closed back
    above it on an up-day. Everything uses today's completed bar only."""
    sf, st = sf or CFG.stock, st or Strategy()
    cols = ["Close", "Open", "Low", "ema_fast", "ema_mid", "ema_slow", "rsi", "adx", "atr_pct",
            "turnover_cr", "rs"]
    ok = r[cols].notna().all(axis=1)
    m = (ok & (r.ema_fast > r.ema_mid) & (r.ema_mid > r.ema_slow) & (r.Close > r.ema_mid)
         & (r.ema_mid > r.ema_mid.shift(10))
         & (r.Low <= r.ema_fast * (1 + st.pb_band_pct / 100)) & (r.Close > r.ema_fast) & (r.Close > r.Open)
         & (r.rsi >= 40) & (r.rsi <= st.pb_rsi_max) & (r.adx >= sf.adx_min)
         & (r.atr_pct >= sf.min_atr_pct) & (r.turnover_cr >= sf.min_avg_turnover_cr) & (r.rs > 0))
    return m.fillna(False).astype(bool)


def strategy_mask(r: pd.DataFrame, sf: StockFilters, st: Strategy) -> pd.Series:
    return pullback_mask(r, sf, st) if st.entry == "pullback" else signal_mask(r, sf)


def portfolio_backtest(data: dict[str, pd.DataFrame], nifty_close: pd.Series,
                       vix: pd.Series | None = None, gate: pd.Series | None = None,
                       membership: pd.DataFrame | None = None, current: set | None = None,
                       rc: RiskConfig = CFG.risk, slippage_pct: float = 0.1,
                       sf: StockFilters | None = None, start=None, end=None,
                       ind: dict | None = None, masks: pd.DataFrame | None = None,
                       strat: Strategy | None = None, close_at_end: bool = False):
    """
    Portfolio simulation matching the live rules: signals on the daily close, entry at that
    close (live buys in the 15:00-15:15 window), max open positions, max entries per day,
    1 % risk sizing with VIX/ATR scaling, capital limit, real cost model, break-even move to
    entry + charges, time stop in TRADING bars. SL is assumed hit before target inside a bar.
    Not modelled: FII/DII, PCR, results dates (no free history), options.
    """
    sf = sf or CFG.stock
    st = strat or Strategy(max_hold=rc.max_holding_days)
    if ind is None:
        ind = {s: add_indicators(df, nifty_close) for s, df in data.items()
               if len(df) >= CFG.stock.ema_slow + 60}
    if masks is None:
        masks = bool_frame({s: strategy_mask(df, sf, st) for s, df in ind.items()})
    rank = pd.DataFrame({s: (df["rs"] if st.entry == "pullback" else df["adx"] * df["Volume"] / df["vol_avg"])
                         for s, df in ind.items()})
    dates = [d for d in nifty_close.index[CFG.stock.ema_slow + 60:]
             if (start is None or d >= pd.Timestamp(start)) and (end is None or d < pd.Timestamp(end))]
    slip = slippage_pct / 100
    cash, pos, trades, equity = rc.capital, {}, [], []
    peak_eq = float(rc.capital)
    m = membership if membership is not None else load_membership()
    cur = current if current is not None else set(get_nifty50_list())
    vix_d = vix.reindex(nifty_close.index, method="ffill") if vix is not None else None
    max_sec_pos = int(getattr(rc, "max_sector_positions", 2))
    max_sec_pct = float(getattr(rc, "max_sector_pct", 35.0))
    max_beta_pct = float(getattr(rc, "max_portfolio_beta_pct", 150.0))
    max_cap_use_pct = float(getattr(rc, "max_capital_use_pct", 80.0))
    for d in dates:
        for sym, p in list(pos.items()):
            df = ind[sym]
            if d not in df.index:
                continue
            bar = df.loc[d]
            p["bars"] += 1
            px, why = None, None
            if bar.Open <= p["sl"]:
                px, why = bar.Open, "STOPLOSS(gap)" if not p["be"] else "BREAKEVEN(gap)"
            elif bar.Low <= p["sl"]:
                px, why = p["sl"], "STOPLOSS" if not p["be"] else "BREAKEVEN"
            elif bar.Open >= p["tgt"]:
                px, why = bar.Open, "TARGET(gap)"
            elif bar.High >= p["tgt"]:
                px, why = p["tgt"], "TARGET"
            elif st.max_hold and p["bars"] >= st.max_hold:
                px, why = bar.Close, "TIME"
            if why and why.startswith("STOPLOSS") and p.get("trailed"):
                why = why.replace("STOPLOSS", "TRAIL")
            if px is not None:
                px *= (1 - slip)
                q = p["qty"]
                costs = trade_costs("stock", p["entry"] * q, px * q)
                net = (px - p["entry"]) * q - costs
                cash += px * q - costs
                trades.append({"symbol": sym, "entry_date": p["date"].date(), "exit_date": d.date(),
                               "entry": round(p["entry"], 2), "exit": round(px, 2), "qty": q,
                               "reason": why, "bars": p["bars"], "costs": round(costs, 2),
                               "pnl": round(net, 2), "ret_pct": round(net / (p["entry"] * q) * 100, 2),
                               "risk": round(p["risk"], 2)})
                del pos[sym]
            elif st.exit == "trail":
                p["hi"] = max(p["hi"], float(bar.High))          # applies from the NEXT bar
                new_sl = p["hi"] - st.atr_trail * p["atr"]
                if new_sl > p["sl"]:
                    p["sl"], p["trailed"] = new_sl, True
            elif st.exit == "fixed" and rc.breakeven_trigger_pct and not p["be"] and \
                    bar.High >= p["entry"] * (1 + rc.breakeven_trigger_pct / 100):
                per_share = trade_costs("stock", p["entry"] * p["qty"], p["entry"] * p["qty"]) / p["qty"]
                p["sl"], p["be"] = p["entry"] + per_share, True
        slots = min(rc.max_open_positions - len(pos), rc.max_new_trades_per_day)
        allowed = gate is None or float(gate.get(d, -99)) >= CFG.market.min_score_for_stocks
        if slots > 0 and allowed and d in masks.index:
            cands = []
            row = masks.loc[d]
            for sym in row.index[row.values.astype(bool)]:
                if sym in pos or not member_on(m, cur, sym, d.date()):
                    continue
                cands.append((float(rank.at[d, sym]), sym, ind[sym].loc[d]))
            open_risk = sum(p["risk"] for p in pos.values())
            used_val = sum(p["entry"] * p["qty"] for p in pos.values())
            mtm_pre = sum(p["qty"] * float(ind[s].loc[d].Close if d in ind[s].index else p["entry"])
                          for s, p in pos.items())
            cur_eq = cash + mtm_pre
            peak_eq = max(peak_eq, cur_eq)
            dd_pct = max(0.0, (peak_eq - cur_eq) / max(peak_eq, 1.0) * 100.0)
            dd_mult = drawdown_multiplier(dd_pct, rc)
            sec_counts: dict[str, int] = {}
            sec_vals: dict[str, float] = {}
            for s_held, p_held in pos.items():
                sec_h = NIFTY50_SECTORS.get(s_held)
                if sec_h:
                    sec_counts[sec_h] = sec_counts.get(sec_h, 0) + 1
                    sec_vals[sec_h] = sec_vals.get(sec_h, 0.0) + p_held["entry"] * p_held["qty"]

            for _, sym, r in sorted(cands, key=lambda x: x[0], reverse=True):
                if slots <= 0:
                    break
                sec = NIFTY50_SECTORS.get(sym)
                if sec and sec_counts.get(sec, 0) >= max_sec_pos:
                    continue
                price = r.Close * (1 + slip)
                v = float(vix_d.get(d)) if vix_d is not None and not pd.isna(vix_d.get(d)) else None
                a = float(r.atr_pct) / 100 * float(r.Close)          # ATR in rupees, known at entry
                if st.exit == "fixed":
                    qty = position_size(price, rc.capital, rc=rc, vix=v, atr_pct=float(r.atr_pct), drawdown_pct=dd_pct)
                    sl, tgt = price * (1 - rc.stop_loss_pct / 100), price * (1 + rc.target_pct / 100)
                else:
                    sl = price - st.atr_stop * a
                    tgt = price + st.atr_target * a if st.exit == "atr" else float("inf")
                    budget = rc.capital * rc.risk_per_trade_pct / 100 * vix_multiplier(v, rc) * dd_mult
                    qty = max(0, min(math.floor(budget / max(price - sl, 0.01)),
                                     math.floor(rc.capital * rc.max_position_pct / 100 * dd_mult / price)))
                new_val = price * qty
                risk = (price - sl) * qty
                if (qty < 1 or new_val > cash
                        or open_risk + risk > rc.capital * rc.max_open_risk_pct / 100
                        or used_val + new_val > rc.capital * min(max_cap_use_pct, max_beta_pct) / 100
                        or (sec and sec_vals.get(sec, 0.0) + new_val > rc.capital * max_sec_pct / 100)):
                    continue
                pos[sym] = {"qty": qty, "entry": price, "date": d, "bars": 0, "be": False, "risk": risk,
                            "sl": sl, "tgt": tgt, "atr": a, "hi": price, "trailed": False}
                cash -= new_val
                used_val += new_val
                open_risk += risk
                if sec:
                    sec_counts[sec] = sec_counts.get(sec, 0) + 1
                    sec_vals[sec] = sec_vals.get(sec, 0.0) + new_val
                slots -= 1
        mtm = sum(p["qty"] * float(ind[s].loc[d].Close if d in ind[s].index else p["entry"])
                  for s, p in pos.items())
        peak_eq = max(peak_eq, cash + mtm)
        equity.append((d, cash + mtm))
    if close_at_end and dates:
        # walk-forward windows: sell what's left at the last day's close, with charges, so the
        # trade list and the account value tell the same story
        d = dates[-1]
        for sym, p in list(pos.items()):
            df = ind[sym]
            px = float(df.loc[:d, "Close"].iloc[-1]) * (1 - slip)
            q = p["qty"]
            costs = trade_costs("stock", p["entry"] * q, px * q)
            net = (px - p["entry"]) * q - costs
            cash += px * q - costs
            trades.append({"symbol": sym, "entry_date": p["date"].date(), "exit_date": d.date(),
                           "entry": round(p["entry"], 2), "exit": round(px, 2), "qty": q,
                           "reason": "WINDOW_END", "bars": p["bars"], "costs": round(costs, 2),
                           "pnl": round(net, 2), "ret_pct": round(net / (p["entry"] * q) * 100, 2),
                           "risk": round(p["risk"], 2)})
            del pos[sym]
        equity[-1] = (d, cash)
    for sym, p in pos.items():
        last = float(ind[sym]["Close"].iloc[-1])
        trades.append({"symbol": sym, "entry_date": p["date"].date(), "exit_date": None,
                       "entry": round(p["entry"], 2), "exit": round(last, 2), "qty": p["qty"],
                       "reason": "OPEN", "bars": p["bars"], "costs": 0.0,
                       "pnl": round((last - p["entry"]) * p["qty"], 2),
                       "ret_pct": round((last / p["entry"] - 1) * 100, 2), "risk": round(p["risk"], 2)})
    eq = pd.Series(dict(equity)).sort_index() if equity else pd.Series(dtype=float)
    return pd.DataFrame(trades), eq


def bt_metrics(trades: pd.DataFrame, eq: pd.Series, capital: float = None) -> dict:
    capital = capital or CFG.risk.capital
    closed = trades[trades["reason"] != "OPEN"] if len(trades) else trades
    out = {"trades": len(closed)}
    if eq.empty:
        return out
    ret = eq.pct_change(fill_method=None).dropna()
    years = max((eq.index[-1] - eq.index[0]).days / 365.25, 1e-9)
    dd = (eq / eq.cummax() - 1)
    out.update(total_return_pct=(eq.iloc[-1] / capital - 1) * 100,
               cagr_pct=((eq.iloc[-1] / capital) ** (1 / years) - 1) * 100,
               max_dd_pct=dd.min() * 100,
               sharpe=(ret.mean() / ret.std() * np.sqrt(252)) if ret.std() > 0 else 0.0,
               sortino=(ret.mean() / ret[ret < 0].std() * np.sqrt(252)) if (ret < 0).sum() > 1 else 0.0)
    if len(closed):
        w, l = closed[closed.pnl > 0], closed[closed.pnl <= 0]
        streak = mx = 0
        for v in closed.sort_values("exit_date")["pnl"]:
            streak = streak + 1 if v < 0 else 0
            mx = max(mx, streak)
        net = closed.pnl.sum()
        out.update(net_pnl=net, win_rate=len(w) / len(closed) * 100,
                   avg_win=w.pnl.mean() if len(w) else 0.0, avg_loss=l.pnl.mean() if len(l) else 0.0,
                   profit_factor=(w.pnl.sum() / abs(l.pnl.sum())) if l.pnl.sum() else float("inf"),
                   expectancy=closed.pnl.mean(), expectancy_r=(closed.pnl / closed.risk).mean(),
                   max_losing_streak=mx, avg_bars=closed.bars.mean(), charges=closed.costs.sum(),
                   recovery_factor=net / abs(dd.min() * eq.cummax().max()) if dd.min() < 0 else float("inf"))
    return out


def quarterly_pnl(eq: pd.Series) -> pd.Series:
    """Rupee P&L of each calendar quarter (from the equity curve)."""
    if eq.empty:
        return pd.Series(dtype=float)
    q = eq.groupby(eq.index.to_period("Q")).last()
    prev = q.shift(1)
    prev.iloc[0] = eq.iloc[0]
    return q - prev


def fmt_metrics(x: dict) -> str:
    if x.get("trades", 0) == 0:
        return "  no closed trades"
    return "\n".join([
        f"  Trades {x['trades']} | win rate {x.get('win_rate', 0):.1f}% | profit factor {x.get('profit_factor', 0):.2f} "
        f"| expectancy Rs {x.get('expectancy', 0):+,.0f} ({x.get('expectancy_r', 0):+.2f} R)",
        f"  Net P&L Rs {x.get('net_pnl', 0):+,.0f} after charges Rs {x.get('charges', 0):,.0f} | "
        f"return {x.get('total_return_pct', 0):+.1f}% (CAGR {x.get('cagr_pct', 0):+.1f}%)",
        f"  Max drawdown {x.get('max_dd_pct', 0):.1f}% | Sharpe {x.get('sharpe', 0):.2f} | "
        f"Sortino {x.get('sortino', 0):.2f} | recovery factor {x.get('recovery_factor', 0):.2f}",
        f"  Avg win Rs {x.get('avg_win', 0):+,.0f} / loss Rs {x.get('avg_loss', 0):+,.0f} | worst losing streak "
        f"{x.get('max_losing_streak', 0)} | avg hold {x.get('avg_bars', 0):.1f} trading days"])


def backtest_report(trades: pd.DataFrame, eq: pd.Series, title: str) -> str:
    lines = [f"\n=== {title} ===", fmt_metrics(bt_metrics(trades, eq))]
    if len(trades) and not eq.empty:
        closed = trades[trades.reason != "OPEN"].copy()
        closed["year"] = pd.to_datetime(closed["exit_date"]).dt.year
        yr_eq = eq.groupby(eq.index.year).agg(["first", "last"])
        lines.append("  By year:  year  trades  win%   net P&L   equity change")
        for y, g in closed.groupby("year"):
            ch = (yr_eq.loc[y, "last"] / yr_eq.loc[y, "first"] - 1) * 100 if y in yr_eq.index else 0
            lines.append(f"            {y}  {len(g):>6}  {(g.pnl > 0).mean() * 100:4.0f}  {g.pnl.sum():+9,.0f}"
                         f"   {ch:+6.1f}%")
        cut_d = eq.index[int(len(eq) * 0.7)]
        lines.append("  Simple split (NOT walk-forward - see --walk-forward):")
        for lab, sel in (("first 70%", closed.exit_date.astype(str) < str(cut_d.date())),
                         ("last 30%", closed.exit_date.astype(str) >= str(cut_d.date()))):
            part = closed[sel]
            e = eq[eq.index < cut_d] if "first" in lab else eq[eq.index >= cut_d]
            lines.append(f"  {lab}: {len(part)} trades, win {((part.pnl > 0).mean() * 100) if len(part) else 0:.0f}%, "
                         f"net Rs {part.pnl.sum():+,.0f}, equity {((e.iloc[-1] / e.iloc[0] - 1) * 100) if len(e) > 1 else 0:+.1f}%")
    return "\n".join(lines)


WF_GRID = [{"volume_mult": v, "rsi_max": r} for v in (1.3, 1.5, 1.8) for r in (65.0, 70.0, 75.0)]


def _split(g: dict, st: Strategy):
    sf_keys = set(StockFilters.__dataclass_fields__)
    sfg = replace(CFG.stock, **{k: v for k, v in g.items() if k in sf_keys})
    stg = replace(st, **{k: v for k, v in g.items() if k not in sf_keys})
    return sfg, stg


def walk_forward(data: dict, nifty_close: pd.Series, vix=None, gate=None, current: set | None = None,
                 train_months: int = 24, test_months: int = 6, grid: list | None = None,
                 min_trades: int = 8, strat: Strategy | None = None, ind: dict | None = None):
    """
    True walk-forward: for each window, pick the best filter settings on the PAST `train_months`
    (profit factor, needing >= min_trades), then trade the NEXT `test_months` with them.
    Only the test windows count. Each test window starts flat with fresh capital.
    """
    grid = grid or WF_GRID
    st0 = strat or Strategy(max_hold=CFG.risk.max_holding_days)
    if ind is None:
        ind = {s: add_indicators(df, nifty_close) for s, df in data.items()
               if len(df) >= CFG.stock.ema_slow + 60}
    mask_cache = {}
    for g in grid:
        sfg, stg = _split(g, st0)
        mask_cache[tuple(sorted(g.items()))] = bool_frame(
            {s: strategy_mask(df, sfg, stg) for s, df in ind.items()})
    first = nifty_close.index[CFG.stock.ema_slow + 60]
    last = nifty_close.index[-1]
    folds, oos_trades, oos_eq = [], [], []
    t0 = first + pd.DateOffset(months=train_months)
    while t0 + pd.DateOffset(months=test_months) <= last + pd.Timedelta(days=1):
        tr0, te1 = t0 - pd.DateOffset(months=train_months), t0 + pd.DateOffset(months=test_months)
        best, best_score, best_info = None, -np.inf, ""
        for g in grid:
            key = tuple(sorted(g.items()))
            sfg, stg = _split(g, st0)
            t, e = portfolio_backtest(data, nifty_close, vix, gate, current=current, start=tr0, end=t0,
                                      sf=sfg, ind=ind, masks=mask_cache[key], strat=stg, close_at_end=True)
            mt = bt_metrics(t, e)
            sc = mt.get("profit_factor", 0) if mt.get("trades", 0) >= min_trades else -np.inf
            sc = 10.0 if sc == np.inf else sc
            if sc > best_score:
                best, best_score, best_info = g, sc, f"PF {mt.get('profit_factor', 0):.2f}, {mt.get('trades', 0)} trades"
        if best is None:
            best, best_info = grid[0], "first setting (too few training trades)"
        key = tuple(sorted(best.items()))
        sfb, stb = _split(best, st0)
        t, e = portfolio_backtest(data, nifty_close, vix, gate, current=current, start=t0, end=te1,
                                  sf=sfb, ind=ind, masks=mask_cache.get(key), strat=stb, close_at_end=True)
        closed = t[t.reason != "OPEN"] if len(t) else t
        folds.append({"train": f"{tr0:%Y-%m}..{t0:%Y-%m}", "test": f"{t0:%Y-%m}..{te1:%Y-%m}",
                      "chosen": ", ".join(f"{k}={v:g}" for k, v in best.items()),
                      "train_result": best_info, "test_trades": len(closed),
                      "test_net": float(closed.pnl.sum()) if len(closed) else 0.0,
                      "test_return_pct": float((e.iloc[-1] / e.iloc[0] - 1) * 100) if len(e) > 1 else 0.0})
        if len(t):
            oos_trades.append(t)
        if len(e) > 1:
            oos_eq.append(e.pct_change(fill_method=None).fillna(0))
        t0 = te1
    trades = pd.concat(oos_trades, ignore_index=True) if oos_trades else pd.DataFrame(
        columns=["reason", "pnl", "exit_date", "risk", "bars", "costs"])
    eq = (1 + pd.concat(oos_eq)).cumprod() * CFG.risk.capital if oos_eq else pd.Series(dtype=float)
    return pd.DataFrame(folds), trades, eq


def walk_forward_report(folds: pd.DataFrame, trades: pd.DataFrame, eq: pd.Series) -> str:
    if folds.empty:
        return "Walk-forward: not enough history (need train + at least one test window)."
    lines = ["\n=== Walk-forward (only out-of-sample test windows count) ==="]
    for f in folds.itertuples():
        lines.append(f"  train {f.train} -> {f.chosen} ({f.train_result}) | test {f.test}: "
                     f"{f.test_trades} trades, net Rs {f.test_net:+,.0f}, {f.test_return_pct:+.1f}%")
    lines.append("  Combined out-of-sample result:")
    lines.append(fmt_metrics(bt_metrics(trades, eq)))
    pos = (folds.test_return_pct > 0).sum()
    lines.append(f"  Profitable test windows: {pos} of {len(folds)}. If the chosen settings jump around "
                 "or most windows lose, the edge is not stable.")
    return "\n".join(lines)


def compare_strategies(data: dict, nifty_close: pd.Series, vix=None, gate=None,
                       current: set | None = None, names: list | None = None) -> pd.DataFrame:
    """Walk-forward every strategy variant on the same data and gate. One row each."""
    ind = {s: add_indicators(df, nifty_close) for s, df in data.items() if len(df) >= CFG.stock.ema_slow + 60}
    rows = []
    for name in names or list(STRATEGIES):
        st, grid = STRATEGIES[name], STRATEGY_GRIDS[name]
        if name == "breakout_fixed":
            st = replace(st, max_hold=CFG.risk.max_holding_days)
        folds, t, e = walk_forward(data, nifty_close, vix, gate, current=current, grid=grid,
                                   strat=st, ind=ind)
        mt = bt_metrics(t, e)
        q = quarterly_pnl(e)
        win_w = float((folds.test_return_pct > 0).mean() * 100) if len(folds) else 0.0
        pr = PASS_RULES
        passed = (mt.get("trades", 0) >= pr["min_trades"] and mt.get("profit_factor", 0) >= pr["min_pf"]
                  and win_w >= pr["min_win_windows_pct"] and mt.get("max_dd_pct", -100) >= pr["max_dd_pct"])
        rows.append({"strategy": name, "trades": mt.get("trades", 0),
                     "win_pct": mt.get("win_rate", 0.0), "profit_factor": mt.get("profit_factor", 0.0),
                     "cagr_pct": mt.get("cagr_pct", 0.0), "max_dd_pct": mt.get("max_dd_pct", 0.0),
                     "win_windows_pct": win_w, "net_pnl": mt.get("net_pnl", 0.0),
                     "best_quarter": float(q.max()) if len(q) else 0.0,
                     "median_quarter": float(q.median()) if len(q) else 0.0,
                     "worst_quarter": float(q.min()) if len(q) else 0.0,
                     "quarters_ge_1lakh": int((q >= 100_000).sum()), "quarters": len(q),
                     "passed": passed})
        folds.assign(strategy=name).to_csv(BASE_DIR / f"wf_{name}.csv", index=False)
    return pd.DataFrame(rows)


def compare_report(df: pd.DataFrame, bh_cagr: float | None = None) -> str:
    pr = PASS_RULES
    lines = ["\n=== Strategy comparison - walk-forward, unseen data only, Rs 1 lakh, with market gate ===",
             f"Pass rules (fixed before the run): >= {pr['min_trades']} trades, profit factor >= {pr['min_pf']}, "
             f">= {pr['min_win_windows_pct']:.0f}% of 6-month windows profitable, max drawdown no worse than "
             f"{pr['max_dd_pct']:.0f}%.",
             f"{'strategy':<16}{'trades':>7}{'win%':>6}{'PF':>6}{'CAGR%':>7}{'maxDD%':>8}{'win win%':>9}"
             f"{'net Rs':>10}{'best Q':>9}{'median Q':>9}{'worst Q':>9}{'Q>=1L':>7}  result"]
    for r in df.itertuples():
        lines.append(f"{r.strategy:<16}{r.trades:>7}{r.win_pct:>6.0f}{r.profit_factor:>6.2f}{r.cagr_pct:>7.1f}"
                     f"{r.max_dd_pct:>8.1f}{r.win_windows_pct:>9.0f}{r.net_pnl:>10,.0f}{r.best_quarter:>9,.0f}"
                     f"{r.median_quarter:>9,.0f}{r.worst_quarter:>9,.0f}{r.quarters_ge_1lakh:>4}/{r.quarters:<3}"
                     f"  {'PASS' if r.passed else 'fail'}")
    if bh_cagr is not None:
        lines.append(f"Nifty 50 buy-and-hold over the same years: CAGR {bh_cagr:+.1f}%")
    lines.append("Q = calendar-quarter P&L in rupees. 'win win%' = share of 6-month test windows that made money.")
    lines.append("Per-window details: wf_<strategy>.csv. The LIVE bot still uses breakout_fixed.")
    return "\n".join(lines)


# kept for compatibility with older scripts
def backtest(data, nifty_close=None, **kw):
    trades, _ = portfolio_backtest(data, nifty_close if nifty_close is not None else
                                   next(iter(data.values()))["Close"], **kw)
    return trades


def summarise(bt: pd.DataFrame, rc: RiskConfig = CFG.risk) -> str:
    return fmt_metrics(bt_metrics(bt, pd.Series(dtype=float)))


def score_check(decisions: Path, nifty_close: pd.Series) -> str:
    """Do live market scores actually predict the next day? (validates bull_score etc.)"""
    if not decisions.exists():
        return "No decisions.csv yet - run the bot for a few weeks first."
    d = pd.read_csv(decisions)
    d["day"] = pd.to_datetime(d["time"].astype(str).str[:10])
    last = d.groupby("day").last()
    nc = nifty_close.copy()
    nc.index = pd.to_datetime(nc.index).normalize()
    nxt = (nc.shift(-1) / nc - 1) * 100
    last["next_day_pct"] = nxt.reindex(last.index)
    last = last.dropna(subset=["next_day_pct"])
    if len(last) < 5:
        return f"Only {len(last)} scored day(s) with a known next day - need more history."
    out = [f"Scored days: {len(last)} | correlation(score, next-day Nifty %): "
           f"{last['score'].corr(last['next_day_pct']):+.2f}",
           "  regime            days  avg next-day   % up"]
    for reg, g in last.groupby("regime"):
        out.append(f"  {reg:<16} {len(g):>5}  {g.next_day_pct.mean():+8.2f}%   {(g.next_day_pct > 0).mean() * 100:5.0f}%")
    out.append("If BULLISH days are not clearly better than BEARISH ones, the thresholds are not working.")
    return "\n".join(out)


__all__ = [_k for _k in list(globals()) if not _k.startswith("__")]
