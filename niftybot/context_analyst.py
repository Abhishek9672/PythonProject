"""Async 60-second pre-trade LLM context analyst (Anthropic Claude / Claude Code CLI + deterministic fallback),
event-proximity checks, microstructure divergence/midday/IV-crush gates, and A/B counterfactual lift audit.

Split out of `context_filter.py` (which keeps tick management, ticket gates and trade persistence).
Runs strictly off the tick path."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import subprocess
import threading
import time
from datetime import datetime, timedelta
from datetime import time as dtime
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Mapping, Optional, Tuple

import httpx
from pydantic import BaseModel, Field

from . import config as _cfg
from . import signals as _sig
from .governance import PROD_SCALP_CONFIG

log = logging.getLogger("nifty50_bot")

S1_CONTEXT_AUDIT_FILE: Path = _cfg.BASE_DIR / "scalp_context_audit.jsonl"
HEAVYWEIGHTS: Tuple[str, ...] = ("HDFCBANK", "ICICIBANK", "RELIANCE", "INFY", "TCS")
_EVENTS_MEM_CACHE: Dict[str, Any] = {"path": "", "mtime_ns": -1, "holidays_id": 0, "rows": []}


def upcoming_event_within(now: datetime, minutes: int = 15) -> Tuple[bool, Optional[str]]:
    """Check whether `now` falls inside an active no-trade macro/RBI window or within `minutes` of one starting."""
    try:
        ev_file = Path(_cfg.EVENTS_FILE)
        mtime_ns = ev_file.stat().st_mtime_ns if ev_file.exists() else -1
        hols = _sig.KNOWN_HOLIDAYS
        hol_id = id(hols)
        if (
            _EVENTS_MEM_CACHE["path"] != str(ev_file)
            or _EVENTS_MEM_CACHE["mtime_ns"] != mtime_ns
            or _EVENTS_MEM_CACHE["holidays_id"] != hol_id
        ):
            rows = _sig.load_events(hols)
            mtime_after = ev_file.stat().st_mtime_ns if ev_file.exists() else -1
            _EVENTS_MEM_CACHE.update(path=str(ev_file), mtime_ns=mtime_after, holidays_id=hol_id, rows=rows)
        lead = timedelta(minutes=max(0, int(minutes)))
        for start, end, name in _EVENTS_MEM_CACHE["rows"]:
            if (start - lead) <= now <= end:
                if now < start:
                    return True, f"{name} (starts {start:%H:%M})"
                return True, f"{name} ({start:%H:%M}-{end:%H:%M})"
    except Exception as exc:
        log.debug("Event proximity check skipped: %s", exc)
    return False, None

ANALYST_SYSTEM_PROMPT = """You are a pre-trade market analyst for an Indian index-options scalper
(Nifty / Bank Nifty, CE and PE, holding seconds to a few minutes).
You do NOT place or manage orders. You output a structured bias that a
rule engine uses. Be conservative: NO_TRADE is a valid and often correct answer.

ANALYSIS STEPS:
1. Regime: trending, range-bound, or volatile/choppy.
2. Direction: do price, VWAP, volume, depth, heavyweights and OI agree?
   Count confirming vs contradicting signals.
3. Volume check: is the move backed by rising volume? Price up on falling volume = weak.
4. Index check: is the move broad or driven by one heavyweight? Do Nifty and Bank Nifty diverge?
5. News check: is there fresh news that explains the move or could reverse it?
   Treat news older than 15 minutes as likely already priced in.
6. Reversal risk: exhaustion (wide spike then volume fade), rejection at VWAP/day high/low,
   OI unwinding at the strike, IV crush, divergence with heavyweights or global cues.
7. Cost check: is the expected move over the next 60 seconds clearly larger than
   spread + slippage + brokerage + taxes? If not, NO_TRADE.

HARD RULES:
- Output NO_TRADE if: fewer than 3 confirming signals, signals conflict,
  spread is wide, a major event is within 15 minutes, VIX is spiking abnormally,
  data is stale or missing, or confidence is under 65.
- Never invent data. If an input is missing, say so and lower confidence.
- Do not predict with certainty. Give probabilities.
- Never recommend averaging down, widening stops, or increasing size after a loss.

OUTPUT (JSON only, no markdown fences):
{
  "decision": "BUY_CE" | "BUY_PE" | "NO_TRADE",
  "confidence": 0-100,
  "regime": "TRENDING_UP | TRENDING_DOWN | RANGE_BOUND | VOLATILE_CHOP",
  "confirming_signals": ["..."],
  "contradicting_signals": ["..."],
  "reversal_risk": "LOW" | "MEDIUM" | "HIGH",
  "news_impact": "none" | "supportive" | "adverse",
  "invalidation": "what would prove this view wrong",
  "valid_for_seconds": 60
}"""


class ContextVerdictModel(BaseModel):
    decision: Literal["BUY_CE", "BUY_PE", "NO_TRADE"] = "NO_TRADE"
    confidence: int = Field(default=0, ge=0, le=100)
    regime: str = "UNKNOWN"
    confirming_signals: List[str] = Field(default_factory=list)
    contradicting_signals: List[str] = Field(default_factory=list)
    reversal_risk: Literal["LOW", "MEDIUM", "HIGH"] = "MEDIUM"
    news_impact: Literal["none", "supportive", "adverse"] = "none"
    invalidation: str = ""
    valid_for_seconds: int = Field(default=60, ge=10, le=300)


def _extract_json_object(raw: str) -> Dict[str, Any]:
    txt = raw.strip()
    if txt.startswith("```"):
        lines = [ln for ln in txt.splitlines() if not ln.strip().startswith("```")]
        txt = "\n".join(lines).strip()
    start = txt.find("{")
    end = txt.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in LLM response")
    return json.loads(txt[start : end + 1])


def enforce_context_hard_rules(
    verdict: ContextVerdictModel,
    inputs: Dict[str, Any],
    max_spread_pts: float = 2.5,
) -> Tuple[ContextVerdictModel, List[str]]:
    """Deterministic post-LLM safety enforcement of every HARD RULE in the analyst specification."""
    overrides: List[str] = []
    if inputs.get("data_stale"):
        overrides.append("data is stale or missing")
    if inputs.get("event_within_15m"):
        overrides.append(f"scheduled event within 15m ({inputs.get('upcoming_event')})")
    sp = inputs.get("spread_pts")
    if sp is not None and float(sp) > max_spread_pts:
        overrides.append(f"option spread wide ({float(sp):.2f}p > {max_spread_pts:.2f}p)")
    vix_chg = inputs.get("vix_chg_pct")
    vix_lvl = inputs.get("vix")
    if (vix_chg is not None and float(vix_chg) >= 8.0) or (vix_lvl is not None and float(vix_lvl) >= 25.0):
        overrides.append("VIX spiking abnormally")
    if len(verdict.confirming_signals) < 3:
        overrides.append(f"fewer than 3 confirming signals ({len(verdict.confirming_signals)})")
    if len(verdict.contradicting_signals) >= len(verdict.confirming_signals) and verdict.decision != "NO_TRADE":
        overrides.append("contradicting signals >= confirming signals")
    if verdict.confidence < 65:
        overrides.append(f"confidence {verdict.confidence} < 65 minimum")
    if verdict.reversal_risk == "HIGH":
        overrides.append("reversal_risk is HIGH")
    if verdict.news_impact == "adverse":
        overrides.append("adverse fresh news (<15m)")
    if not inputs.get("cost_hurdle_clear", True):
        overrides.append("expected 60s move does not clear spread + charges")

    if overrides and verdict.decision != "NO_TRADE":
        verdict = verdict.model_copy(
            update={
                "decision": "NO_TRADE",
                "contradicting_signals": list(dict.fromkeys([*verdict.contradicting_signals, *overrides])),
            }
        )
    return verdict, overrides


def build_context_inputs(
    now: datetime,
    reading: Optional[Dict[str, Any]],
    bars_1m: Optional[List[Dict[str, Any]]] = None,
    chain_pub: Optional[Dict[str, Any]] = None,
    flow_pub: Optional[Dict[str, Any]] = None,
    dash_struct: Optional[Dict[str, Any]] = None,
    bank_ret_3m_pct: Optional[float] = None,
    vix_level: Optional[float] = None,
    vix_chg_pct: Optional[float] = None,
    upcoming_event: Optional[str] = None,
    event_within_15m: bool = False,
    spot_age_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Assemble the complete pre-trade analyst snapshot from in-memory feeds with zero I/O."""
    r = reading or {}
    oc = chain_pub or {}
    fl = flow_pub or {}
    st = dash_struct or {}
    b1 = (bars_1m or [])[-5:]
    spot = float(r.get("price") or oc.get("spot") or 0.0)
    vwap = float(r.get("vwap") or (b1[-1]["vwap"] if b1 and "vwap" in b1[-1] else spot))
    day_hi = max((float(x.get("h", spot)) for x in (bars_1m or [])), default=spot)
    day_lo = min((float(x.get("l", spot)) for x in (bars_1m or [])), default=spot)

    nifty_3m_pct = 0.0
    if bars_1m and len(bars_1m) >= 4 and float(bars_1m[-4].get("c", 0)) > 0:
        nifty_3m_pct = round((spot / float(bars_1m[-4]["c"]) - 1.0) * 100.0, 3)

    movers = fl.get("movers") or []
    hw_up = sum(1 for m in movers if m.get("sym") in HEAVYWEIGHTS and float(m.get("pts", 0)) > 0)
    hw_dn = sum(1 for m in movers if m.get("sym") in HEAVYWEIGHTS and float(m.get("pts", 0)) < 0)

    # Fresh (<15m) vs priced-in (>15m) news classification (Point 17: preserve LLM vs keyword provenance)
    fresh_news: List[Dict[str, Any]] = []
    older_news_count = 0
    for item in ((st.get("news") or {}).get("items") or [])[:8]:
        age_m = item.get("age_min") if item.get("age_min") is not None else item.get("age")
        is_fresh = age_m is not None and float(age_m) <= 15.0
        if is_fresh:
            fresh_news.append({
                "title": item.get("title", ""),
                "side": item.get("side", "NEUTRAL"),
                "age_min": age_m,
                "classification_source": item.get("classification_source", "keyword_info_only"),
                "india_relevant": bool(item.get("india_relevant", False)),
                "information_only": bool(item.get("information_only", True)),
            })
        else:
            older_news_count += 1

    w1 = ((fl.get("windows") or {}).get("1m") or {})
    w5 = ((fl.get("windows") or {}).get("5m") or {})
    spread_pts = oc.get("spread_pts")
    if spread_pts is None and r.get("quote"):
        spread_pts = (r.get("quote") or {}).get("spread_pts")
    live_cost = float(r.get("live_cost_pts") or r.get("cost_pts") or 1.6)
    ev_live = float(r.get("ev_live", r.get("ev_best", -1.0)))
    # Point 8: Never rely on next-candle direction (`next1`) to clear the cost hurdle
    cost_clear = bool(ev_live > 0.0)

    t_now = now.time()
    midday_chop = dtime(11, 30) <= t_now <= dtime(13, 30)
    expiry_today = bool(oc.get("expiry_today", False))
    data_stale = bool(spot <= 0 or (spot_age_s is not None and spot_age_s > 20.0))

    return {
        "timestamp_ist": now.strftime("%Y-%m-%d %H:%M:%S"),
        "spot": round(spot, 2),
        "vwap": round(vwap, 2),
        "vwap_delta_pts": round(spot - vwap, 2) if spot and vwap else 0.0,
        "day_high": round(day_hi, 2),
        "day_low": round(day_lo, 2),
        "last_1m_candles": b1,
        "nifty_3m_ret_pct": nifty_3m_pct,
        "banknifty_3m_ret_pct": round(float(bank_ret_3m_pct), 3) if bank_ret_3m_pct is not None else None,
        "model_regime": r.get("regime", "FLAT"),
        "model_best_side": r.get("best", "CALL"),
        "model_ev_live_pts": round(ev_live, 2),
        "live_all_in_cost_pts": round(live_cost, 2),
        "cost_hurdle_clear": cost_clear,
        "spread_pts": spread_pts,
        "volume_and_depth": {
            "futures_obi": fl.get("obi"),
            "top_book_imbalance": fl.get("top_imb"),
            "futures_basis_pts": fl.get("basis"),
            "cash_buy_share_1m": w1.get("buy_share"),
            "cash_buy_share_5m": w5.get("buy_share"),
            "fut_buy_share_5m": w5.get("fut_buy_share"),
            "flow_lean": (fl.get("lean") or {}).get("label"),
        },
        "index_breadth_and_heavyweights": {
            "advancing": fl.get("adv"),
            "declining": fl.get("dec"),
            "top_movers": movers[:5],
            "heavyweight_up_count": hw_up,
            "heavyweight_down_count": hw_dn,
        },
        "options": {
            "atm_strike": oc.get("atm"),
            "atm_iv": oc.get("atm_iv"),
            "pe_iv": oc.get("pe_iv"),
            "iv_chg": oc.get("iv_chg"),
            "iv_jump_30m": oc.get("iv_jump_30m"),
            "put_iv_jump_30m": oc.get("put_iv_jump_30m"),
            "iv_skew_pe_minus_ce": oc.get("iv_skew"),
            "pcr": oc.get("pcr"),
            "max_pain": oc.get("max_pain"),
            "near_call_oi_chg": oc.get("near_call_oi_chg"),
            "near_put_oi_chg": oc.get("near_put_oi_chg"),
            "expiry": oc.get("expiry"),
            "expiry_today": expiry_today,
            "expiry_rolled_0dte": bool(oc.get("expiry_rolled_0dte", False)),
        },
        "vix": vix_level,
        "vix_chg_pct": vix_chg_pct,
        "global_cues": (st.get("global") or [])[:6],
        "fresh_news_15m": fresh_news,
        "older_priced_in_news_count": older_news_count,
        "midday_chop_window": midday_chop,
        "expiry_afternoon_0dte": bool(expiry_today and t_now >= dtime(13, 30)),
        "upcoming_event": upcoming_event,
        "event_within_15m": event_within_15m,
        "data_stale": data_stale,
    }


def extract_engine_context_inputs(
    engine: Any,
    reading: Dict[str, Any],
    now: datetime,
    chain_pub: Optional[Dict[str, Any]],
    flow_pub: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Extract live BankNifty, VIX, global cues/news (`struct_fn`), and cached event-window inputs."""
    spot_age = (now.timestamp() - engine.last_tick_ts) if engine.last_tick_ts else None
    bn_ret_3m = None
    tb_bank = engine.bars.frame("bank")
    if len(tb_bank) >= 4 and float(tb_bank["Close"].iloc[-4]) > 0:
        bn_ret_3m = round((float(tb_bank["Close"].iloc[-1]) / float(tb_bank["Close"].iloc[-4]) - 1.0) * 100.0, 3)
    tb_vix = engine.bars.frame("vix")
    vix_lvl = float(tb_vix["Close"].iloc[-1]) if len(tb_vix) else None
    vix_chg = (
        round((float(tb_vix["Close"].iloc[-1]) / float(tb_vix["Close"].iloc[0]) - 1.0) * 100.0, 2)
        if len(tb_vix) >= 2 and float(tb_vix["Close"].iloc[0]) > 0
        else None
    )
    dash_struct = None
    st_fn = getattr(engine, "struct_fn", None)
    if callable(st_fn):
        try:
            dash_struct = st_fn()
        except Exception:
            dash_struct = None
    ev_15m, ev_name = upcoming_event_within(now, minutes=15)
    return build_context_inputs(
        now=now,
        reading=reading,
        bars_1m=engine.bars_1m,
        chain_pub=chain_pub,
        flow_pub=flow_pub,
        dash_struct=dash_struct,
        bank_ret_3m_pct=bn_ret_3m,
        vix_level=vix_lvl,
        vix_chg_pct=vix_chg,
        upcoming_event=ev_name,
        event_within_15m=ev_15m,
        spot_age_s=spot_age,
    )


def evaluate_microstructure_gates(
    side: str,
    inputs: Dict[str, Any],
    iv_change_pts: Optional[float] = None,
) -> Dict[str, Any]:
    """Deterministic pre-trade gates for Heavyweight/BankNifty divergence, Midday chop,
    0DTE expiry-afternoon gamma, and IV crush."""
    reasons: List[str] = []
    sg = 1 if side == "CALL" else -1
    n_ret = float(inputs.get("nifty_3m_ret_pct") or 0.0)
    bn_ret = inputs.get("banknifty_3m_ret_pct")
    hw = inputs.get("index_breadth_and_heavyweights") or {}
    hw_up = int(hw.get("heavyweight_up_count") or 0)
    hw_dn = int(hw.get("heavyweight_down_count") or 0)
    adv = hw.get("advancing")
    dec = hw.get("declining")

    # 1. Heavyweight & BankNifty Divergence Gate
    if sg > 0:
        bn_div = bn_ret is not None and n_ret > 0.04 and float(bn_ret) < -0.08
        hw_div = hw_dn >= 3 and hw_up == 0
        br_div = adv is not None and dec is not None and (adv + dec) >= 30 and adv < 14
        if bn_div and (hw_div or br_div):
            reasons.append("BankNifty & top heavyweights diverging bearishly against CALL breakout")
    else:
        bn_div = bn_ret is not None and n_ret < -0.04 and float(bn_ret) > 0.08
        hw_div = hw_up >= 3 and hw_dn == 0
        br_div = adv is not None and dec is not None and (adv + dec) >= 30 and dec < 14
        if bn_div and (hw_div or br_div):
            reasons.append("BankNifty & top heavyweights diverging bullishly against PUT breakdown")

    # 2. Midday "Theta Graveyard" Filter (11:30-13:30 IST)
    if inputs.get("midday_chop_window"):
        reg = str(inputs.get("model_regime") or "FLAT")
        ev = float(inputs.get("model_ev_live_pts") or 0.0)
        if reg == "FLAT" and ev < 0.75:
            reasons.append("midday chop window (11:30–13:30 IST) with FLAT regime & weak EV")

    # 3. IV Crush, 15-30m PUT IV Jump, & VIX Direction Filter (Point 3)
    vix_chg = inputs.get("vix_chg_pct")
    if side == "PUT" and vix_chg is not None and float(vix_chg) <= -3.5:
        reasons.append(f"India VIX falling sharply ({float(vix_chg):+.1f}%) — high PUT IV-crush risk")
    opt_in = inputs.get("options") or {}
    use_iv_chg = iv_change_pts if iv_change_pts is not None else opt_in.get("iv_chg")
    if use_iv_chg is not None and float(use_iv_chg) <= -1.2:
        reasons.append(f"ATM IV crushing ({float(use_iv_chg):+.2f} vol pts) — option vega headwind")
    put_iv_j30 = opt_in.get("put_iv_jump_30m") if opt_in.get("put_iv_jump_30m") is not None else opt_in.get("iv_jump_30m")
    if side == "PUT" and put_iv_j30 is not None and float(put_iv_j30) >= 1.5:
        reasons.append(f"ATM Put IV jumped {float(put_iv_j30):+.2f} vol pts in last 15-30m — post-spike IV-crush risk")

    return {"ok": len(reasons) == 0, "reasons": reasons}


def deterministic_context_analyst(
    inputs: Dict[str, Any],
    max_spread_pts: float = 2.5,
) -> Tuple[ContextVerdictModel, List[str]]:
    """Fast deterministic 7-step fallback analyst used when ANTHROPIC_API_KEY is unset or unreachable."""
    bull: List[str] = []
    bear: List[str] = []

    vd = float(inputs.get("vwap_delta_pts") or 0.0)
    if vd > 6.0:
        bull.append(f"Spot +{vd:.1f}p above session VWAP")
    elif vd < -6.0:
        bear.append(f"Spot {vd:.1f}p below session VWAP")

    reg = str(inputs.get("model_regime") or "FLAT")
    if reg == "UP":
        bull.append("1m/15m trend regime UP")
    elif reg == "DOWN":
        bear.append("1m/15m trend regime DOWN")

    vd_depth = inputs.get("volume_and_depth") or {}
    obi = vd_depth.get("futures_obi")
    if obi is not None:
        if float(obi) >= 0.12:
            bull.append(f"Futures order-book bid imbalance +{float(obi):.2f}")
        elif float(obi) <= -0.12:
            bear.append(f"Futures order-book ask imbalance {float(obi):.2f}")

    c5 = vd_depth.get("cash_buy_share_5m")
    if c5 is not None:
        if float(c5) >= 0.56:
            bull.append(f"5m cash buying share {float(c5)*100:.0f}%")
        elif float(c5) <= 0.44:
            bear.append(f"5m cash selling share {(1.0-float(c5))*100:.0f}%")

    bn_ret = inputs.get("banknifty_3m_ret_pct")
    if bn_ret is not None:
        if float(bn_ret) >= 0.05:
            bull.append(f"BankNifty confirming (+{float(bn_ret):.2f}%)")
        elif float(bn_ret) <= -0.05:
            bear.append(f"BankNifty confirming ({float(bn_ret):.2f}%)")

    opt = inputs.get("options") or {}
    pcr = opt.get("pcr")
    if pcr is not None:
        if float(pcr) >= 1.15:
            bull.append(f"Put-Call Ratio supportive ({float(pcr):.2f})")
        elif float(pcr) <= 0.85:
            bear.append(f"Put-Call Ratio bearish ({float(pcr):.2f})")

    if float(inputs.get("model_ev_live_pts") or -1.0) > 0:
        if inputs.get("model_best_side") == "CALL":
            bull.append(f"Positive net CALL EV ({inputs['model_ev_live_pts']:+.2f}p)")
        else:
            bear.append(f"Positive net PUT EV ({inputs['model_ev_live_pts']:+.2f}p)")

    # Point 17: Only India-relevant headlines classified by the LLM may influence trading decisions;
    # keyword-tagged headlines are strictly information-only and dropped from decisions!
    news_items = [
        n for n in (inputs.get("fresh_news_15m") or [])
        if n.get("classification_source") == "llm" and bool(n.get("india_relevant", True)) and not n.get("information_only")
    ]
    news_call = sum(1 for n in news_items if n.get("side") == "CALL")
    news_put = sum(1 for n in news_items if n.get("side") == "PUT")

    if len(bull) >= len(bear):
        cand_side: Literal["BUY_CE", "BUY_PE"] = "BUY_CE"
        conf_sigs, contra_sigs = bull, bear
        news_imp: Literal["none", "supportive", "adverse"] = (
            "adverse" if news_put > news_call else "supportive" if news_call > 0 else "none"
        )
        micro = evaluate_microstructure_gates("CALL", inputs)
    else:
        cand_side = "BUY_PE"
        conf_sigs, contra_sigs = bear, bull
        news_imp = "adverse" if news_call > news_put else "supportive" if news_put > 0 else "none"
        micro = evaluate_microstructure_gates("PUT", inputs)

    if not micro["ok"]:
        contra_sigs = [*contra_sigs, *micro["reasons"]]

    net_edge = len(conf_sigs) - len(contra_sigs)
    conf = int(max(20, min(92, 48 + net_edge * 9 + (6 if inputs.get("cost_hurdle_clear") else -12))))
    rev_risk: Literal["LOW", "MEDIUM", "HIGH"] = (
        "HIGH" if not micro["ok"] or inputs.get("expiry_afternoon_0dte") else "MEDIUM" if contra_sigs else "LOW"
    )
    regime_lbl = (
        "TRENDING_UP" if reg == "UP" else "TRENDING_DOWN" if reg == "DOWN"
        else "VOLATILE_CHOP" if inputs.get("midday_chop_window") else "RANGE_BOUND"
    )
    raw_verdict = ContextVerdictModel(
        decision=cand_side if net_edge >= 2 else "NO_TRADE",
        confidence=conf,
        regime=regime_lbl,
        confirming_signals=conf_sigs,
        contradicting_signals=contra_sigs,
        reversal_risk=rev_risk,
        news_impact=news_imp,
        invalidation="Spot reclaiming/losing session VWAP or futures OBI flipping sign",
        valid_for_seconds=60,
    )
    return enforce_context_hard_rules(raw_verdict, inputs, max_spread_pts=max_spread_pts)


CLAUDE_CLI_SEARCH_PATHS: Tuple[str, ...] = (
    "~/.local/bin/claude",
    "~/.claude/local/claude",
    "/opt/homebrew/bin/claude",
    "/usr/local/bin/claude",
)


def resolve_claude_cli_bin(env: Optional[Mapping[str, str]] = None) -> Optional[str]:
    """Locate the local `claude` (Claude Code) CLI binary for Pro/Max account authentication."""
    e = env if env is not None else os.environ
    explicit = (e.get("NIFTYBOT_CLAUDE_BIN") or "").strip()
    if explicit:
        exp_path = Path(explicit).expanduser()
        return str(exp_path) if exp_path.exists() else explicit
    found = shutil.which("claude", path=e.get("PATH"))
    if found:
        return found
    for raw in CLAUDE_CLI_SEARCH_PATHS:
        cand = Path(raw).expanduser()
        if cand.is_file() and os.access(str(cand), os.X_OK):
            return str(cand)
    return None


DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-5-5"


def resolve_llm_backend(
    env: Optional[Mapping[str, str]] = None,
    claude_bin_fn: Optional[Callable[[Optional[Mapping[str, str]]], Optional[str]]] = None,
    has_claude_runner: bool = False,
    has_http_post: bool = False,
    automated: bool = True,
) -> Tuple[Literal["claude_code", "anthropic_api", "deterministic"], str]:
    """Point 19: Resolve pre-trade LLM backend:
    - Automated runs (`automated=True`, default for worker/engine/API) ONLY use `ANTHROPIC_API_KEY`
      (`anthropic_api`) or `deterministic` fallback — NEVER the consumer-subscription `claude` CLI.
    - Explicit interactive/manual `automated=False` may still invoke `claude_code` when explicitly requested."""
    e = env if env is not None else os.environ
    mode = (e.get("NIFTYBOT_LLM_BACKEND") or "auto").strip().lower()
    if mode in ("off", "none", "deterministic", "0", "false"):
        return "deterministic", ""

    finder = claude_bin_fn or resolve_claude_cli_bin
    api_key = (e.get("ANTHROPIC_API_KEY") or "").strip()

    if automated:
        if mode in ("claude_code", "cli", "pro", "subscription"):
            log.warning(
                "Consumer-subscription Claude CLI (%r) is disabled for automated runs; "
                "set ANTHROPIC_API_KEY or falling back to deterministic engine.",
                mode,
            )
        return ("anthropic_api", api_key) if api_key else ("deterministic", "")

    if mode in ("claude_code", "cli", "pro", "subscription"):
        c_bin = "claude" if has_claude_runner else (finder(e) or "")
        return ("claude_code", c_bin) if c_bin else ("deterministic", "")

    if mode == "api":
        return ("anthropic_api", api_key) if api_key else ("deterministic", "")

    if has_claude_runner:
        return "claude_code", "claude"
    if api_key:
        return "anthropic_api", api_key
    if not has_http_post:
        found_bin = finder(e)
        if found_bin:
            return "claude_code", found_bin
    return "deterministic", ""


def call_claude_code_analyst(
    inputs: Dict[str, Any],
    claude_bin: str = "claude",
    model: Optional[str] = None,
    timeout_s: float = 12.0,
    runner: Optional[Callable[..., Any]] = None,
) -> ContextVerdictModel:
    """Invoke local Claude Code CLI (`claude -p`) for interactive/manual checks only (never automated runs)."""
    prompt = "Evaluate this live NSE Nifty options snapshot and output JSON only:\n" + json.dumps(inputs, default=str)
    cmd: List[str] = [
        claude_bin,
        "-p",
        prompt,
        "--system-prompt",
        ANALYST_SYSTEM_PROMPT,
        "--output-format",
        "json",
        "--max-turns",
        "1",
        "--tools",
        "",
    ]
    use_model = (model or os.environ.get("CLAUDE_CODE_MODEL") or "").strip()
    if use_model:
        cmd.extend(["--model", use_model])

    clean_env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    exec_fn = runner or subprocess.run
    proc = exec_fn(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        env=clean_env,
        check=False,
    )
    if int(getattr(proc, "returncode", 1)) != 0:
        stderr_txt = (getattr(proc, "stderr", "") or getattr(proc, "stdout", "") or "").strip()
        raise RuntimeError(f"claude CLI exited {proc.returncode}: {stderr_txt[:140]}")
    raw_out = (getattr(proc, "stdout", "") or "").strip()
    if not raw_out:
        raise ValueError("Empty stdout from claude CLI")
    # `claude -p --output-format json` wraps the assistant reply in `{"type":"result","is_error":false,"result":"..."}`
    try:
        outer = json.loads(raw_out)
    except json.JSONDecodeError:
        outer = None
    if isinstance(outer, dict) and "result" in outer:
        if outer.get("is_error"):
            raise RuntimeError(f"claude CLI error: {str(outer.get('result'))[:140]}")
        res_field = outer["result"]
        parsed = res_field if isinstance(res_field, dict) else _extract_json_object(str(res_field))
    elif isinstance(outer, dict) and "decision" in outer:
        parsed = outer
    else:
        parsed = _extract_json_object(raw_out)
    return ContextVerdictModel.model_validate(parsed)


def call_anthropic_analyst(
    inputs: Dict[str, Any],
    api_key: str,
    model: Optional[str] = None,
    timeout_s: float = 4.5,
    http_post: Optional[Callable[..., Any]] = None,
) -> ContextVerdictModel:
    """Point 18 & 19: Call Anthropic Claude Messages API via `ANTHROPIC_API_KEY` (default `claude-sonnet-5-5`)."""
    use_model = model or os.environ.get("ANTHROPIC_MODEL", DEFAULT_ANTHROPIC_MODEL)
    payload = {
        "model": use_model,
        "max_tokens": 450,
        "temperature": 0.0,
        "system": ANALYST_SYSTEM_PROMPT,
        "messages": [
            {
                "role": "user",
                "content": "Evaluate this live NSE Nifty options snapshot and output JSON only:\n"
                + json.dumps(inputs, default=str),
            }
        ],
    }
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    if http_post is not None:
        resp = http_post("https://api.anthropic.com/v1/messages", headers=headers, json=payload, timeout=timeout_s)
    else:
        resp = httpx.post("https://api.anthropic.com/v1/messages", headers=headers, json=payload, timeout=timeout_s)
    resp.raise_for_status()
    body = resp.json()
    blocks = body.get("content") or []
    text = "".join(str(b.get("text", "")) for b in blocks if isinstance(b, dict))
    parsed = _extract_json_object(text)
    return ContextVerdictModel.model_validate(parsed)


class AsyncContextFilter:
    """Point 18 & 19: Non-blocking pre-trade context filter using `ANTHROPIC_API_KEY` (`claude-sonnet-5-5`)
    for automated runs and falling back cleanly to the deterministic engine (never consumer CLI)."""

    def __init__(
        self,
        refresh_interval_s: float = 60.0,
        claude_code_refresh_s: float = 180.0,
        max_spread_pts: float = 2.5,
        http_post: Optional[Callable[..., Any]] = None,
        claude_runner: Optional[Callable[..., Any]] = None,
        claude_bin_fn: Optional[Callable[[Optional[Mapping[str, str]]], Optional[str]]] = None,
        automated: bool = True,
    ) -> None:
        self.refresh_interval_s = refresh_interval_s
        self.claude_code_refresh_s = float(os.environ.get("NIFTYBOT_CLAUDE_REFRESH_S") or claude_code_refresh_s)
        self.max_spread_pts = max_spread_pts
        self.http_post = http_post
        self.claude_runner = claude_runner
        self.claude_bin_fn = claude_bin_fn
        self.automated = automated
        self._lock = threading.Lock()
        self._latest: Optional[Dict[str, Any]] = None
        self._inflight = False
        self._last_eval_ts = 0.0

    def _active_backend(self) -> Tuple[Literal["claude_code", "anthropic_api", "deterministic"], str]:
        return resolve_llm_backend(
            claude_bin_fn=self.claude_bin_fn,
            has_claude_runner=self.claude_runner is not None,
            has_http_post=self.http_post is not None,
            automated=self.automated,
        )

    def evaluate_sync(self, inputs: Dict[str, Any], now_ts: Optional[float] = None) -> Dict[str, Any]:
        """Evaluate inputs synchronously (safe inside worker threads and unit tests)."""
        ts = now_ts if now_ts is not None else time.time()
        inp_hash = hashlib.sha256(json.dumps(inputs, sort_keys=True, default=str).encode()).hexdigest()[:12]
        backend, target = self._active_backend()
        source = "deterministic_fallback"
        err_note = ""

        if backend == "claude_code":
            try:
                raw_v = call_claude_code_analyst(inputs, claude_bin=target, runner=self.claude_runner)
                verdict, overrides = enforce_context_hard_rules(raw_v, inputs, max_spread_pts=self.max_spread_pts)
                source = "claude_code"
            except Exception as exc:
                err_note = str(exc)[:120]
                log.warning("Claude Code CLI context filter fallback (%s)", err_note)
                verdict, overrides = deterministic_context_analyst(inputs, max_spread_pts=self.max_spread_pts)
        elif backend == "anthropic_api":
            try:
                raw_v = call_anthropic_analyst(inputs, api_key=target, http_post=self.http_post)
                verdict, overrides = enforce_context_hard_rules(raw_v, inputs, max_spread_pts=self.max_spread_pts)
                source = "anthropic_claude"
            except Exception as exc:
                err_note = str(exc)[:120]
                log.warning("Anthropic API context filter fallback (%s)", err_note)
                verdict, overrides = deterministic_context_analyst(inputs, max_spread_pts=self.max_spread_pts)
        else:
            verdict, overrides = deterministic_context_analyst(inputs, max_spread_pts=self.max_spread_pts)

        ttl_s = (
            max(float(verdict.valid_for_seconds), self.claude_code_refresh_s + 30.0)
            if source == "claude_code"
            else float(verdict.valid_for_seconds)
        )
        snap = verdict.model_dump()
        snap.update(
            {
                "source": source,
                "inputs_hash": inp_hash,
                "evaluated_ts": round(ts, 2),
                "expires_ts": round(ts + ttl_s, 2),
                "hard_rule_overrides": overrides,
                "error": err_note,
            }
        )
        with self._lock:
            self._latest = snap
            self._last_eval_ts = ts
        return snap

    def maybe_refresh_async(self, inputs_fn: Callable[[], Dict[str, Any]], now_ts: Optional[float] = None) -> None:
        """Trigger a background refresh if TTL expired or interval elapsed; never blocks caller."""
        ts = now_ts if now_ts is not None else time.time()
        backend, _ = self._active_backend()
        interval = self.claude_code_refresh_s if backend == "claude_code" else self.refresh_interval_s
        with self._lock:
            if self._inflight:
                return
            due = self._latest is None or (ts - self._last_eval_ts) >= interval or ts >= self._latest.get("expires_ts", 0)
            if not due:
                return
            if backend != "deterministic":
                self._inflight = True

        if backend == "deterministic":
            try:
                self.evaluate_sync(inputs_fn(), now_ts=ts)
            except Exception as exc:
                log.debug("Deterministic context refresh skipped: %s", exc)
            return

        def _bg() -> None:
            try:
                self.evaluate_sync(inputs_fn())
            except Exception as exc:
                log.warning("Async Claude context refresh failed: %s", exc)
            finally:
                with self._lock:
                    self._inflight = False

        threading.Thread(target=_bg, daemon=True, name="claude-context-filter").start()

    def current(self, now_ts: Optional[float] = None) -> Dict[str, Any]:
        """Return current verdict, failing closed to NO_TRADE if uninitialized or expired."""
        ts = now_ts if now_ts is not None else time.time()
        with self._lock:
            cur = dict(self._latest) if self._latest else None
        if cur is None:
            return {
                "decision": "NO_TRADE",
                "confidence": 0,
                "regime": "UNINITIALIZED",
                "confirming_signals": [],
                "contradicting_signals": ["context filter awaiting first snapshot"],
                "reversal_risk": "MEDIUM",
                "news_impact": "none",
                "invalidation": "",
                "valid_for_seconds": 60,
                "source": "uninitialized",
                "expired": True,
            }
        expired = ts > float(cur.get("expires_ts", 0))
        cur["expired"] = expired
        if expired and cur.get("decision") != "NO_TRADE":
            cur["decision"] = "NO_TRADE"
            cur["contradicting_signals"] = [*cur.get("contradicting_signals", []), "context verdict TTL expired"]
        return cur


def record_context_audit(entry: Dict[str, Any], path: Optional[Path] = None) -> None:
    """Append closed-trade context filter attribution record for A/B counterfactual evaluation."""
    target = path or S1_CONTEXT_AUDIT_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, default=str) + "\n")


def context_ab_summary(path: Optional[Path] = None, min_eval_trades: int = 50) -> Dict[str, Any]:
    """Compare realized net P&L of trades approved by the context filter vs blocked/counterfactual trades."""
    target = path or S1_CONTEXT_AUDIT_FILE
    if not target.exists():
        return {
            "trades": 0,
            "approved_trades": 0,
            "blocked_trades": 0,
            "all_net_rs": 0.0,
            "approved_net_rs": 0.0,
            "blocked_net_rs": 0.0,
            "net_lift_rs": 0.0,
            "auto_demote": False,
        }
    rows: List[Dict[str, Any]] = []
    for ln in target.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            try:
                rows.append(json.loads(ln))
            except Exception:
                continue
    if not rows:
        return {
            "trades": 0,
            "approved_trades": 0,
            "blocked_trades": 0,
            "all_net_rs": 0.0,
            "approved_net_rs": 0.0,
            "blocked_net_rs": 0.0,
            "net_lift_rs": 0.0,
            "auto_demote": False,
        }

    approved = [r for r in rows if bool(r.get("filter_agreed"))]
    blocked = [r for r in rows if not bool(r.get("filter_agreed"))]
    all_rs = sum(float(r.get("net_rs", 0.0)) for r in rows)
    app_rs = sum(float(r.get("net_rs", 0.0)) for r in approved)
    blk_rs = sum(float(r.get("net_rs", 0.0)) for r in blocked)
    avg_all = all_rs / len(rows)
    avg_app = app_rs / len(approved) if approved else 0.0
    # Positive lift means skipping the `blocked` trades avoided net losses (`-blk_rs > 0`)!
    lift_rs = round(app_rs - all_rs, 0)
    auto_demote = bool(len(rows) >= min_eval_trades and approved and avg_app < avg_all)
    return {
        "trades": len(rows),
        "approved_trades": len(approved),
        "blocked_trades": len(blocked),
        "all_net_rs": round(all_rs, 0),
        "approved_net_rs": round(app_rs, 0),
        "blocked_net_rs": round(blk_rs, 0),
        "avg_all_rs": round(avg_all, 1),
        "avg_approved_rs": round(avg_app, 1),
        "net_lift_rs": lift_rs,
        "auto_demote": auto_demote,
    }


def resolve_context_filter_mode(
    ab_summary: Dict[str, Any],
    env: Optional[Mapping[str, str]] = None,
    min_shadow_trades: int = 30,
) -> Tuple[bool, str]:
    """Resolve whether the Context Filter runs in non-blocking `shadow` mode (default while collecting
    A/B counterfactual lift) or active `enforce` mode (`NIFTYBOT_CONTEXT_MODE=shadow|auto|enforce`)."""
    env_map = env if env is not None else os.environ
    raw = str(env_map.get("NIFTYBOT_CONTEXT_MODE") or "").strip().lower()
    if ab_summary.get("auto_demote"):
        return False, "shadow_auto_demoted"
    if PROD_SCALP_CONFIG.get("require_llm_context") or raw == "enforce":
        return True, "enforce"
    if raw == "auto":
        trades_n = int(ab_summary.get("trades") or 0)
        lift_rs = float(ab_summary.get("net_lift_rs") or 0.0)
        if trades_n >= min_shadow_trades and lift_rs > 0.0:
            return True, "enforce_auto_promoted"
        return False, "shadow_collecting_lift"
    return False, "shadow"
