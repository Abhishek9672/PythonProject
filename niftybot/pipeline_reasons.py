"""Live, specific reasons for every stage of the 6-stage trade pipeline (10-Dec).

The stage summaries are built in the frozen spec files (scalp_pipeline.py), so they cannot change without resetting
the forward test. This module adds a `reasons` list to each stage *after* the bundle is built, from the same live
reading and gates the bot uses right now: why each stage passes or fails, side by side, with the actual numbers.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional


def _f(v: Any, nd: int = 2, sign: bool = True) -> str:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return "—"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def _side_lines(R: Dict[str, Any]) -> List[str]:
    out: List[str] = []
    sides = R.get("sides") or {}
    trad = R.get("tradable_sides") or {}
    thr_sides = R.get("thr_sides") or {}
    px, vw, atr = R.get("price"), R.get("vwap"), R.get("atr_pts")
    for side in ("CALL", "PUT"):
        s = sides.get(side) or {}
        if not s:
            continue
        bits: List[str] = []
        if s.get("tradable") is False or trad.get(side) is False:
            bits.append("disabled – no proven edge")
        if s.get("blocked_structure") and s.get("structure_reason"):
            bits.append(str(s["structure_reason"]).replace(f"{side} ", "", 1))
        if s.get("blocked_wrong_way"):
            if px is not None and vw is not None:
                bits.append(f"against trend: regime {R.get('regime', '—')}, price {float(px) - float(vw):+.0f} pts vs VWAP")
            else:
                bits.append(f"against trend (regime {R.get('regime', '—')})")
        ev = s.get("ev_live", s.get("ev"))
        thr = thr_sides.get(side, R.get("thr", 0.0))
        if ev is not None:
            ok_ev = float(ev) >= float(thr or 0.0)
            bits.append(f"EV {_f(ev)}p after costs (need ≥ {_f(thr)}p){'' if ok_ev else ' ✗'} · win {round(float(s.get('p_win') or 0) * 100)}%")
        if s.get("trigger"):
            bits.append(f"trigger {s['trigger']}")
        out.append(f"{side}: " + " · ".join(bits))
    if px is not None and vw is not None and atr:
        out.append(f"Price {float(px):,.1f} vs VWAP {float(vw):,.1f} ({(float(px) - float(vw)) / float(atr):+.2f}× ATR {float(atr):.1f})")
    em = R.get("ev_margin_live", R.get("ev_margin"))
    if em is not None and float(em) < 0.25:
        out.append(f"Edge gap between sides {_f(em)}p (need ≥ +0.25p)")
    return out


def _practice_line(practice_check: Optional[Dict[str, Any]]) -> Optional[str]:
    if not practice_check:
        return None
    if practice_check.get("ok"):
        return f"Practice playbook ready: {practice_check.get('strategy') or '—'} {practice_check.get('side') or ''}".strip()
    bad = [c for c in (practice_check.get("checks") or []) if not c.get("ok")]
    if bad:
        return "Practice playbooks: " + "; ".join(f"{c.get('name')}: {c.get('detail')}" for c in bad)
    return None


def enrich_pipeline_reasons(
    pipeline: Optional[Dict[str, Any]],
    R: Optional[Dict[str, Any]],
    ticket_gates: Optional[Dict[str, Any]] = None,
    practice_check: Optional[Dict[str, Any]] = None,
    position: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Add `reasons: [str]` to every stage (in place) and return the pipeline."""
    if not pipeline or not pipeline.get("stages"):
        return pipeline
    R = R or {}
    gates = {str(g.get("id")): g for g in ((ticket_gates or {}).get("gates") or []) if isinstance(g, dict)}
    for st in pipeline["stages"]:
        sid, rs = st.get("id"), []
        try:
            if sid == "day_context":
                ev = R.get("event_gate") or {}
                rs += [f"Event window: {x}" for x in (ev.get("reasons") or [])]
                if ev.get("ok", True):
                    rs.append("No blocking event window now")
                ctx = R.get("context") or {}
                if ctx.get("decision"):
                    rs.append(f"Context filter: {ctx.get('decision')} ({ctx.get('confidence', '—')}% · {ctx.get('mode', 'shadow')})")
            elif sid == "side_selection":
                rs += _side_lines(R)
                eq = gates.get("edge_quality")
                if eq and not eq.get("ok"):
                    rs.append(f"✗ Profit side: {eq.get('reason', '')}")
                pl = _practice_line(practice_check)
                if pl:
                    rs.append(pl)
            elif sid == "confirmation":
                fg = R.get("feed_gate") or {}
                rs += [f"Feed: {x}" for x in (fg.get("reasons") or [])] or ["Feeds fresh (spot, chain, flow)"]
                q = R.get("quote") or {}
                if q:
                    rs.append(
                        f"Quote {q.get('strike', '')}{q.get('leg', '')}: bid {q.get('bid', '—')} / ask {q.get('ask', '—')} · spread {q.get('spread_pts', '—')}p"
                        + (f" ✗ {q.get('reason')}" if not q.get("ok", True) and q.get("reason") else "")
                    )
                qual = R.get("quality") or {}
                if qual:
                    weak = [k for k, v in (qual.get("components") or {}).items() if isinstance(v, (int, float)) and v <= 0]
                    rs.append(f"Quality {qual.get('score', '—')}/100 (min {qual.get('min_score', '—')})" + (f" · zero: {', '.join(weak)}" if weak else ""))
                rs += [f"Microstructure: {x}" for x in ((R.get("micro_gate") or {}).get("reasons") or [])]
            elif sid == "room_to_profit":
                rg, tg = R.get("room_gate") or {}, R.get("time_gate") or {}
                if rg.get("detail"):
                    rs.append(f"Room: {rg['detail']}" + ("" if rg.get("ok", True) else " ✗"))
                rs += [f"Time: {x}" for x in (tg.get("reasons") or [])]
                if tg.get("mins_to_squareoff") is not None:
                    rs.append(f"{tg['mins_to_squareoff']} min to square-off")
            elif sid == "risk_and_size":
                for gid in ("risk_budget", "kill_rules", "cooldown"):
                    g = gates.get(gid)
                    if g:
                        rs.append(f"{'✓' if g.get('ok') else '✗'} {g.get('label', gid)}: {g.get('reason', '')}")
            elif sid == "in_trade_mgmt":
                if position:
                    rs.append(f"Stop {position.get('stop')} · target {position.get('target')} · open {position.get('rs', '—')}")
                else:
                    rs.append("No open trade · break-even lock at +4 option pts, profit shield from +6")
        except Exception as exc:  # reasons are display-only: never break the state payload
            rs.append(f"(reason unavailable: {str(exc)[:60]})")
        st["reasons"] = rs
    return pipeline
