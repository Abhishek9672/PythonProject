"""Nifty option ideas (paper)."""
from __future__ import annotations

import math
from datetime import date, datetime, timedelta
from datetime import time as dtime
from typing import TYPE_CHECKING

import pandas as pd

from .config import CFG, IST, YF, CostConfig, OptionsConfig, SafetyConfig, trade_costs
from .data import DataFeed
from .indicators import bs_price, implied_vol
from .sizing import drawdown_multiplier, nifty_lot_size, vix_multiplier

if TYPE_CHECKING:
    from .state import OptionPosition


# ---------------------------------------------------------------------------
# NIFTY OPTIONS (paper only)
# ---------------------------------------------------------------------------


def pick_expiry(feed: DataFeed, oc: OptionsConfig = CFG.options) -> date:
    today = datetime.now(IST).date()
    chain = feed.option_chain()
    if chain is not None:
        for e in sorted(chain.expiry.unique()):
            if (e - today).days >= oc.min_days_to_expiry:
                return e
    from . import governance as _gov
    hols = _gov.nse_holiday_dates()
    d = today  # fallback: Nifty weekly expiry is Tuesday, shifted earlier when Tuesday is an NSE holiday
    while True:
        d += timedelta(days=1)
        if d.weekday() == 1:
            exp = _gov.shift_expiry_for_holidays(d, hols)
            if (exp - today).days >= oc.min_days_to_expiry:
                return exp


def option_quote(feed: DataFeed, kind: str, strike: float, expiry: date,
                 need_source: str | None = None, oc: OptionsConfig = CFG.options):
    """Returns (premium, source) where source is 'NSE' or 'estimate'."""
    if need_source in (None, "NSE"):
        chain = feed.option_chain()
        if chain is not None:
            m = chain[(chain.expiry == expiry) & (chain.strike == strike)]
            if len(m) and m.iloc[0][f"{kind.lower()}_ltp"] > 0:
                return float(m.iloc[0][f"{kind.lower()}_ltp"]), "NSE"
        if need_source == "NSE":
            return None, "NSE"
    spot, vix = feed.spot(YF["nifty"]), feed.spot(YF["vix"])
    t = (datetime.combine(expiry, dtime(15, 30), IST) - datetime.now(IST)).total_seconds()
    return round(bs_price(spot, strike, max(t, 0) / (365 * 86400), oc.risk_free, vix / 100, kind), 2), "estimate"


def option_bid_ask(feed: DataFeed, kind: str, strike: float, expiry: date):
    chain = feed.option_chain()
    if chain is None:
        return None
    m = chain[(chain.expiry == expiry) & (chain.strike == strike)]
    if not len(m):
        return None
    k = kind.lower()
    bid, ask = float(m.iloc[0].get(f"{k}_bid", 0) or 0), float(m.iloc[0].get(f"{k}_ask", 0) or 0)
    return (bid, ask) if bid > 0 and ask > 0 else None


def option_fill(feed: DataFeed, op_kind: str, strike: float, expiry: date, mid: float, side: str,
                source: str, oc: OptionsConfig | None = None) -> float:
    """Realistic paper fill: pay the ask / receive the bid (or an estimated half-spread)."""
    oc = oc or CFG.options
    ba = option_bid_ask(feed, op_kind, strike, expiry) if source == "NSE" else None
    if ba:
        return ba[1] if side == "BUY" else ba[0]
    h = oc.est_half_spread_pct / 100
    return round(mid * (1 + h) if side == "BUY" else mid * (1 - h), 2)


def option_exit_premiums(fill: float, spot: float, strike: float, expiry: date, kind: str, vix: float,
                         now: datetime | None = None, oc: OptionsConfig = CFG.options) -> tuple[float, float]:
    """Option price expected if Nifty reaches the stop / target about a day later (before the
    half-spread haircut). Uses this option's own implied volatility, from the price paid."""
    now = now or datetime.now(IST)
    sign = 1 if kind == "CE" else -1
    secs = (datetime.combine(expiry, dtime(15, 30), IST) - now).total_seconds()
    t_now, t_left = max(secs / 86400, 0.1) / 365, max(secs / 86400 - 1, 0.1) / 365
    iv = implied_vol(fill, spot, strike, t_now, oc.risk_free, kind) or (vix / 100)
    return (bs_price(spot * (1 - sign * oc.underlying_stop_pct / 100), strike, t_left, oc.risk_free, iv, kind),
            bs_price(spot * (1 + sign * oc.underlying_target_pct / 100), strike, t_left, oc.risk_free, iv, kind))


def _check_option_leg_liquidity(chain: pd.DataFrame | None, expiry: date, strike: float, kind: str,
                                px: float, sc: SafetyConfig) -> tuple[bool, str]:
    """Validate spread %, OI, and volume on a single option strike from the NSE option chain."""
    if chain is None:
        return False, "option chain missing for NSE liquidity check"
    sub = chain[(chain.expiry == expiry) & (chain.strike == strike)]
    if sub.empty:
        return False, f"strike {strike:.0f} {kind} absent from NSE option chain"
    row = sub.iloc[0]
    k = kind.lower()
    bid, ask, oi, vol = row[f"{k}_bid"], row[f"{k}_ask"], row[f"{k}_oi"], row[f"{k}_vol"]
    if bid > 0 and ask > 0:
        spread = (ask - bid) / max(px, 0.05) * 100
        if spread > sc.max_option_spread_pct:
            return False, f"bid-ask spread {spread:.1f}% > {sc.max_option_spread_pct}% - poor liquidity"
    else:
        spread = None
    if oi and oi < sc.min_option_oi:
        return False, f"open interest {oi:,.0f} < {sc.min_option_oi:,.0f} - poor liquidity"
    if vol and vol < sc.min_option_volume:
        return False, f"volume {vol:,.0f} < {sc.min_option_volume:,.0f} - poor liquidity"
    iv = row.get(f"{k}_iv", 0)
    desc = (f"spread {spread:.1f}%" if spread is not None else "spread n/a") + \
        f", OI {oi:,.0f} ({row.get(f'{k}_chg_oi', 0):+,.0f} today), volume {vol:,.0f}" + \
        (f", IV {iv:.1f}%" if iv else "") + " [real NSE quote]"
    return True, desc


def option_net_reward_risk(fill: float, target: float, stop: float, qty: int, oc: OptionsConfig = CFG.options,
                           spread_short: tuple[float, float, float] | None = None) -> tuple[float, float, float]:
    """PROFIT CHECK before buying: rupee reward at target and rupee loss at stop, both AFTER the exit
    half-spread and round-trip charges. `spread_short=(short_in, short_at_target, short_at_stop)` for
    debit spreads. Returns `(net_reward_rs, net_risk_rs, ratio)`."""
    hs = oc.est_half_spread_pct / 100.0
    tgt_out = float(target) * (1 - hs)
    stp_out = float(stop)
    if spread_short is None:
        c_t = trade_costs("option", fill * qty, tgt_out * qty)
        c_s = trade_costs("option", fill * qty, stp_out * qty)
    else:
        s_in, s_t, s_s = spread_short
        c_t = spread_trade_costs(fill + s_in, s_in, tgt_out + s_t, s_t, qty)
        c_s = spread_trade_costs(fill + s_in, s_in, stp_out + s_s, s_s, qty)
    reward = (tgt_out - fill) * qty - c_t
    risk = (fill - stp_out) * qty + c_s
    return round(reward, 2), round(risk, 2), round(reward / max(risk, 0.01), 2)


def plan_option(feed: DataFeed, view: dict, capital: float,
                oc: OptionsConfig = CFG.options) -> dict | str:
    """What option trade the market view supports - a dict, or a reason string for none."""
    if not oc.enabled:
        return "options disabled in config"
    kind = {"BULLISH": "CE", "BEARISH": "PE"}.get(view["regime"])
    if not kind:
        return f"market NEUTRAL (score {view['score']:+d}) - no option trade"
    if view.get("sideways"):
        return "sideways market - no directional option trade"
    if view.get("confidence", 100) < CFG.market.min_confidence_options:
        return (f"confidence {view.get('confidence')}% < {CFG.market.min_confidence_options}% "
                "(indicators disagree)")
    if kind == "CE" and view["hard_blocks"]:
        return "bullish score but hard block active (" + "; ".join(view["hard_blocks"]) + ") - no CE"
    if view.get("vix", 0) > oc.max_vix:
        return f"VIX {view['vix']:.1f} > {oc.max_vix} - premiums too expensive"
    ctx = view.get("intraday")
    if ctx:
        need = "UP" if kind == "CE" else "DOWN"
        if ctx["trend"] != need:
            return f"15-min Nifty trend is {ctx['trend']} - {kind} needs it {need} (multi-timeframe check)"
        if kind == "CE" and ctx["gap_up_reversal"]:
            return "gap-up reversal today - no CE"
        if kind == "PE" and ctx["gap_down_recovery"]:
            return "gap-down recovery today - no PE"
    spot = feed.spot(YF["nifty"])
    strike = round(spot / oc.strike_step) * oc.strike_step
    expiry = pick_expiry(feed)
    px, src = option_quote(feed, kind, strike, expiry)
    if not px or px <= 0:
        return "could not price the option"
    liquidity = "not checked - THEORETICAL estimate, not a real quote (NSE prices unavailable)"
    chain = feed.option_chain() if src == "NSE" else None
    if src == "NSE":
        ok_liq, liq_msg = _check_option_leg_liquidity(chain, expiry, strike, kind, px, CFG.safety)
        if not ok_liq:
            return liq_msg
        liquidity = liq_msg
    lot_size = nifty_lot_size()
    fill = option_fill(feed, kind, strike, expiry, px, "BUY", src)
    vix = view.get("vix") or feed.spot(YF["vix"])
    sign = 1 if kind == "CE" else -1
    dd_mult = drawdown_multiplier()
    if oc.exit_basis == "underlying":
        stop_prem, tgt_prem = option_exit_premiums(fill, spot, strike, expiry, kind, vix, oc=oc)
        stop_prem = max(stop_prem * (1 - oc.est_half_spread_pct / 100), fill * (1 - oc.premium_hard_stop_pct / 100))
    else:
        stop_prem, tgt_prem = fill * (1 - oc.stop_loss_pct / 100), fill * (1 + oc.target_pct / 100)
    risk_lot = max(fill - stop_prem, 0.01) * lot_size
    lot_cost = fill * lot_size
    risk_budget = capital * oc.max_risk_pct / 100 * vix_multiplier(view.get("vix")) * dd_mult
    lots = min(math.floor(risk_budget / risk_lot), math.floor(capital * oc.max_premium_pct / 100 * dd_mult / lot_cost))
    from . import config as _cfg_opt
    from .scalp_v4 import S1_PRACTICE as _prac_opt
    default_p_opt = max(1, int(getattr(_cfg_opt.CFG.options, "paper_lots", 5) or 5)) if not _cfg_opt.is_test_runner() else 0
    fixed_p_opt = int(_prac_opt.get("paper_lots") or default_p_opt) if not _cfg_opt.IS_LIVE else 0
    if fixed_p_opt > 0:
        lots = fixed_p_opt
    spread_reject_reason = ""
    if lots < 1 and getattr(oc, "debit_spread_enabled", False):
        short_strike = strike + sign * getattr(oc, "spread_width_pts", 200)
        s_px, s_src = option_quote(feed, kind, short_strike, expiry)
        if s_px and s_px > 0:
            short_liq_ok = True
            short_liq_txt = "estimate"
            if src == "NSE" or s_src == "NSE":
                s_chain = chain if chain is not None else feed.option_chain()
                if s_src != "NSE" or s_chain is None:
                    short_liq_ok = False
                    spread_reject_reason = f"short leg {short_strike:.0f} {kind} missing real NSE quote"
                else:
                    short_liq_ok, short_liq_txt = _check_option_leg_liquidity(
                        s_chain, expiry, short_strike, kind, s_px, CFG.safety
                    )
                    if not short_liq_ok:
                        spread_reject_reason = f"short leg {short_strike:.0f} {kind} failed liquidity ({short_liq_txt})"
            if short_liq_ok:
                s_fill = option_fill(feed, kind, short_strike, expiry, s_px, "SELL", s_src, oc=oc)
                net_fill = round(fill - s_fill, 2)
                if net_fill >= 5.0:
                    if oc.exit_basis == "underlying":
                        s_stop, s_tgt = option_exit_premiums(s_fill, spot, short_strike, expiry, kind, vix, oc=oc)
                        sp_stop = max(0.0, (stop_prem - s_stop) * (1 - oc.est_half_spread_pct / 100))
                        sp_stop = max(sp_stop, net_fill * (1 - oc.premium_hard_stop_pct / 100))
                        sp_tgt = min(float(getattr(oc, "spread_width_pts", 200)), max(net_fill * 1.15, tgt_prem - s_tgt))
                    else:
                        sp_stop = net_fill * (1 - oc.stop_loss_pct / 100)
                        sp_tgt = min(float(getattr(oc, "spread_width_pts", 200)), net_fill * (1 + oc.target_pct / 100))
                    sp_risk_lot = max(net_fill - sp_stop, 0.01) * lot_size
                    sp_cost = net_fill * lot_size
                    sp_lots = min(math.floor(risk_budget / sp_risk_lot),
                                  math.floor(capital * oc.max_premium_pct / 100 * dd_mult / sp_cost))
                    sp_rw, sp_rk, sp_rr = option_net_reward_risk(
                        net_fill, sp_tgt, sp_stop, lot_size, oc=oc, spread_short=(s_fill, 0.0, 0.0))
                    if sp_lots >= 1 and (sp_rw <= 0 or sp_rr < oc.min_net_reward_risk):
                        spread_reject_reason = (f"spread not profitable after costs: reward Rs {sp_rw:,.0f} vs "
                                                f"risk Rs {sp_rk:,.0f} per lot ({sp_rr:.2f} < {oc.min_net_reward_risk})")
                    elif sp_lots >= 1:
                        return {
                            "kind": kind, "structure": "DEBIT_SPREAD",
                            "strike": strike, "short_strike": short_strike, "expiry": expiry,
                            "premium": round(px - s_px, 2), "fill": net_fill,
                            "long_fill": round(fill, 2), "short_fill": round(s_fill, 2),
                            "source": "NSE" if (src == "NSE" and s_src == "NSE") else "estimate", "spot": spot,
                            "lots": sp_lots, "qty": sp_lots * lot_size, "lot_size": lot_size,
                            "max_loss_rs": round(sp_cost * sp_lots, 0),
                            "liquidity": f"{liquidity}; short {short_strike:.0f}: {short_liq_txt} [vertical debit spread]",
                            "target": round(sp_tgt, 2), "stop_loss": round(sp_stop, 2),
                        }
    if lots >= 1:
        rw, rk, rr = option_net_reward_risk(fill, tgt_prem, stop_prem, lot_size, oc=oc)
        if rw <= 0 or rr < oc.min_net_reward_risk:
            return (f"{kind} not profitable enough after spread, charges and 1 day of time decay: "
                    f"reward Rs {rw:,.0f} vs risk Rs {rk:,.0f} per lot ({rr:.2f} < {oc.min_net_reward_risk})")
    if lots < 1:
        extra = f" (debit spread skipped: {spread_reject_reason})" if spread_reject_reason else ""
        return (f"1 lot costs Rs {lot_cost:,.0f} (expected loss at stop Rs {risk_lot:,.0f}) "
                f"- over the Rs {risk_budget:,.0f} risk budget{extra}")
    return {"kind": kind, "structure": "SINGLE", "strike": strike, "expiry": expiry, "premium": px,
            "fill": round(fill, 2), "long_fill": round(fill, 2), "short_fill": 0.0,
            "source": src, "spot": spot, "lots": lots, "qty": lots * lot_size,
            "lot_size": lot_size, "liquidity": liquidity, "target": round(tgt_prem, 2),
            "stop_loss": round(stop_prem, 2)}


def spread_trade_costs(long_in: float, short_in: float, long_out: float, short_out: float,
                       qty: int, cc: "CostConfig | None" = None) -> float:
    """Exact 4-order round-trip Indian option charges for a 2-leg vertical debit spread:
    Entry buys long leg & sells short leg; exit sells long leg & buys back short leg."""
    cc = cc or CFG.costs
    buy_val = max(0.0, float(long_in) * qty) + max(0.0, float(short_out) * qty)
    sell_val = max(0.0, float(short_in) * qty) + max(0.0, float(long_out) * qty)
    turnover = buy_val + sell_val
    brok = 4 * cc.brokerage_option_per_order
    stt = sell_val * cc.stt_option_sell_pct / 100.0
    exch = turnover * cc.exch_option_pct / 100.0
    sebi = turnover * cc.sebi_per_crore / 1e7
    stamp = buy_val * cc.stamp_option_buy_pct / 100.0
    gst = (brok + exch + sebi) * cc.gst_pct / 100.0
    return round(brok + stt + exch + sebi + stamp + gst, 2)


def position_option_quote(feed: DataFeed, op: "OptionPosition", exp: date,
                          need_source: str | None = None,
                          oc: OptionsConfig = CFG.options) -> tuple[float | None, str]:
    """Mark-to-market net premium for either a single option or a 2-leg vertical debit spread."""
    l_px, l_src = option_quote(feed, op.kind, op.strike, exp, need_source)
    if not l_px:
        return None, need_source or l_src
    short_k = getattr(op, "short_strike", None)
    if not short_k:
        return l_px, l_src
    s_px, s_src = option_quote(feed, op.kind, float(short_k), exp, need_source)
    if s_px is None:
        return None, need_source or s_src
    max_val = abs(float(short_k) - float(op.strike))
    net_px = round(min(max_val, max(0.05, float(l_px) - float(s_px))), 2)
    src = "NSE" if (l_src == "NSE" and s_src == "NSE") else "estimate"
    return net_px, src


def position_option_exit_fill(feed: DataFeed, op: "OptionPosition", exp: date,
                              net_mid_px: float, oc: OptionsConfig = CFG.options) -> tuple[float, float, float]:
    """Realistic paper exit fill: single option sells at bid; vertical debit spread sells long leg at bid
    and buys back short leg at ask, bounded by [0.05, spread_width]."""
    short_k = getattr(op, "short_strike", None)
    if not short_k:
        bid = option_fill(feed, op.kind, op.strike, exp, net_mid_px, "SELL", op.source, oc=oc)
        return bid, bid, 0.0
    l_px, l_src = option_quote(feed, op.kind, op.strike, exp, op.source)
    if not l_px:
        l_px, l_src = option_quote(feed, op.kind, op.strike, exp, None)
    s_px, s_src = option_quote(feed, op.kind, float(short_k), exp, op.source)
    if s_px is None:
        s_px, s_src = option_quote(feed, op.kind, float(short_k), exp, None)
    l_bid = option_fill(feed, op.kind, op.strike, exp, float(l_px or net_mid_px), "SELL", l_src, oc=oc)
    s_ask = option_fill(feed, op.kind, float(short_k), exp, float(s_px or 0.0), "BUY", s_src, oc=oc)
    max_val = abs(float(short_k) - float(op.strike))
    net_exit = round(min(max_val, max(0.05, l_bid - s_ask)), 2)
    return net_exit, round(l_bid, 2), round(s_ask, 2)
