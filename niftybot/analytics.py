"""Performance & Execution Analytics aggregator for unified Paper Mode vs Real Market Mode."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import DATA_DIR, IST


def _default_db_path() -> Path:
    return DATA_DIR / "trading.db"


def _summarize_bucket(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate": 0.0,
            "net_rs": 0.0,
            "gross_profit": 0.0,
            "gross_loss": 0.0,
            "profit_factor": 0.0,
            "expectancy_rs": 0.0,
            "payoff_ratio": 0.0,
            "best_trade_rs": 0.0,
            "worst_trade_rs": 0.0,
            "avg_win": 0.0,
            "avg_loss": 0.0,
            "avg_opt_pts": 0.0,
            "avg_capture_pct": 0.0,
            "avg_peak_rs": 0.0,
            "avg_giveback_rs": 0.0,
            "max_drawdown": 0.0,
            "total_lots": 0,
            "call_trades": 0,
            "put_trades": 0,
            "call_net_rs": 0.0,
            "put_net_rs": 0.0,
        }
    all_rs = [float(r["rs"]) for r in rows]
    wins_rs = [v for v in all_rs if v > 0]
    loss_rs = [v for v in all_rs if v <= 0]
    gross_p = sum(wins_rs)
    gross_l = abs(sum(loss_rs))
    pf = round(gross_p / gross_l, 2) if gross_l > 0 else (99.0 if gross_p > 0 else 0.0)
    avg_w = sum(wins_rs) / len(wins_rs) if wins_rs else 0.0
    avg_l = sum(loss_rs) / len(loss_rs) if loss_rs else 0.0
    payoff = round(avg_w / abs(avg_l), 2) if avg_l < 0 else (round(avg_w, 2) if avg_w > 0 else 0.0)
    cum = 0.0
    peak = 0.0
    max_dd = 0.0
    for v in all_rs:
        cum += v
        if cum > peak:
            peak = cum
        dd = peak - cum
        if dd > max_dd:
            max_dd = dd
    caps = [float(r["capture_pct"]) for r in rows if r.get("capture_pct") is not None]
    peaks = [float(r["peak_rs"]) for r in rows if r.get("peak_rs") is not None]
    givebacks = [
        max(0.0, float(r["peak_rs"]) - float(r["rs"]))
        for r in rows
        if r.get("peak_rs") is not None and float(r.get("peak_rs") or 0.0) > 0
    ]
    call_rows = [r for r in rows if str(r.get("side") or "").upper() == "CALL"]
    put_rows = [r for r in rows if str(r.get("side") or "").upper() == "PUT"]
    n = len(rows)
    net = sum(all_rs)
    return {
        "trades": n,
        "wins": len(wins_rs),
        "losses": len(loss_rs),
        "win_rate": round(100.0 * len(wins_rs) / n, 1),
        "net_rs": round(net, 0),
        "gross_profit": round(gross_p, 0),
        "gross_loss": round(gross_l, 0),
        "profit_factor": pf,
        "expectancy_rs": round(net / n, 0),
        "payoff_ratio": payoff,
        "best_trade_rs": round(max(all_rs), 0),
        "worst_trade_rs": round(min(all_rs), 0),
        "avg_win": round(avg_w, 0),
        "avg_loss": round(avg_l, 0),
        "avg_opt_pts": round(sum(float(r["option_pts"]) for r in rows) / n, 2),
        "avg_capture_pct": round(sum(caps) / len(caps), 1) if caps else 0.0,
        "avg_peak_rs": round(sum(peaks) / len(peaks), 0) if peaks else 0.0,
        "avg_giveback_rs": round(sum(givebacks) / len(givebacks), 0) if givebacks else 0.0,
        "max_drawdown": round(max_dd, 0),
        "total_lots": int(sum(float(r.get("lots") or 0) for r in rows)),
        "call_trades": len(call_rows),
        "put_trades": len(put_rows),
        "call_net_rs": round(sum(float(r["rs"]) for r in call_rows), 0),
        "put_net_rs": round(sum(float(r["rs"]) for r in put_rows), 0),
    }


def _is_live_trade(row: dict[str, Any], live_entry_times: list[str]) -> bool:
    reason = str(row.get("reason") or "")
    if reason.startswith("broker_"):
        return True
    et = str(row.get("entry_time") or "")
    if not et or not live_entry_times:
        return False
    try:
        t_row = datetime.fromisoformat(et[:19])
    except ValueError:
        return False
    for lt in live_entry_times:
        try:
            t_ev = datetime.fromisoformat(lt[:19])
            if abs((t_row - t_ev).total_seconds()) <= 90.0:
                return True
        except ValueError:
            continue
    return False


def _angel_qty_for(row: dict[str, Any], entries: list[tuple[str, int]]) -> int:
    """Angel quantity of the live entry confirmed within 90 s of this trade's entry (0 when unknown)."""
    try:
        t_row = datetime.fromisoformat(str(row.get("entry_time") or "")[:19])
    except ValueError:
        return 0
    best, best_gap = 0, 91.0
    for ts, qty in entries:
        try:
            gap = abs((t_row - datetime.fromisoformat(ts[:19])).total_seconds())
        except ValueError:
            continue
        if gap < best_gap:
            best, best_gap = qty, gap
    return best


def _as_angel_row(row: dict[str, Any], qty: int) -> dict[str, Any]:
    """Real Market view: re-price a mirrored trade at Angel's own quantity (paper may run more lots)."""
    if qty <= 0:
        return row
    try:
        opt = float(row.get("option_pts"))
    except (TypeError, ValueError):
        return row
    paper_rs = float(row.get("rs") or 0.0)
    angel_rs = round(opt * qty, 0)
    if abs(angel_rs - paper_rs) < 1.0:
        return row
    scale = angel_rs / paper_rs if paper_rs else 0.0
    out = {**row, "rs": angel_rs, "angel_qty": qty}
    if row.get("peak_rs") is not None and scale > 0:
        out["peak_rs"] = round(float(row["peak_rs"]) * scale, 0)
    return out


def _build_mode_view(rows: list[dict[str, Any]], today_str: str) -> dict[str, Any]:
    today_rows = [r for r in rows if str(r.get("entry_time") or "").startswith(today_str)]
    cum = 0.0
    peak = 0.0
    curve: list[dict[str, Any]] = []
    daily_map: dict[str, list[dict[str, Any]]] = {}
    reg_groups: dict[str, list[dict[str, Any]]] = {}
    exit_groups: dict[str, list[dict[str, Any]]] = {}
    strat_groups: dict[str, list[dict[str, Any]]] = {}

    for i, r in enumerate(rows, start=1):
        rs = float(r.get("rs") or 0.0)
        cum += rs
        if cum > peak:
            peak = cum
        dd = peak - cum
        et = str(r.get("entry_time") or "")
        curve.append({
            "idx": i,
            "ts": et[5:16] if len(et) >= 16 else et,
            "side": str(r.get("side") or ""),
            "strategy": str(r.get("strategy") or ""),
            "regime": str(r.get("regime") or "UNKNOWN").upper(),
            "lots": int(float(r.get("lots") or 0)),
            "option_pts": round(float(r.get("option_pts") or 0.0), 2),
            "peak_rs": round(float(r.get("peak_rs") or 0.0), 0),
            "capture_pct": round(float(r.get("capture_pct") or 0.0), 1),
            "reason": str(r.get("reason") or ""),
            "rs": round(rs, 0),
            "cum_rs": round(cum, 0),
            "drawdown_rs": round(dd, 0),
        })
        d_key = et[:10] if len(et) >= 10 else today_str
        daily_map.setdefault(d_key, []).append(r)
        reg = str(r.get("regime") or "UNKNOWN").upper()
        reg_groups.setdefault(reg, []).append(r)
        ex = str(r.get("reason") or "unknown")
        exit_groups.setdefault(ex, []).append(r)
        st = str(r.get("strategy") or "unknown")
        strat_groups.setdefault(st, []).append(r)

    daily_pnl = []
    for d_key in sorted(daily_map.keys())[-14:]:
        sub = daily_map[d_key]
        b = _summarize_bucket(sub)
        daily_pnl.append({
            "date": d_key,
            "net_rs": b["net_rs"],
            "gross_profit": b["gross_profit"],
            "gross_loss": b["gross_loss"],
            "trades": b["trades"],
            "wins": b["wins"],
            "win_rate": b["win_rate"],
        })

    recent = [
        {
            "entry_time": str(r.get("entry_time") or ""),
            "exit_time": str(r.get("exit_time") or ""),
            "kind": str(r.get("kind") or ""),
            "is_live": bool(r.get("is_live")),
            "side": str(r.get("side") or ""),
            "strategy": str(r.get("strategy") or ""),
            "regime": str(r.get("regime") or ""),
            "lots": int(float(r.get("lots") or 0)),
            "option_pts": round(float(r.get("option_pts") or 0.0), 2),
            "peak_rs": round(float(r.get("peak_rs") or 0.0), 0),
            "capture_pct": round(float(r.get("capture_pct") or 0.0), 1),
            "reason": str(r.get("reason") or ""),
            "rs": round(float(r.get("rs") or 0.0), 0),
        }
        for r in reversed(rows[-50:])
    ]

    return {
        "summary": _summarize_bucket(rows),
        "today": _summarize_bucket(today_rows),
        "equity_curve": curve,
        "daily_pnl": daily_pnl,
        "by_regime": [
            {"regime": k, **_summarize_bucket(v)}
            for k, v in sorted(reg_groups.items(), key=lambda kv: -len(kv[1]))
        ],
        "by_exit_reason": [
            {"reason": k, **_summarize_bucket(v)}
            for k, v in sorted(exit_groups.items(), key=lambda kv: -len(kv[1]))
        ],
        "by_strategy": [
            {"strategy": k, **_summarize_bucket(v)}
            for k, v in sorted(strat_groups.items(), key=lambda kv: -_summarize_bucket(kv[1])["net_rs"])
        ],
        "recent_trades": recent,
    }


def build_performance_analytics(db_path: Path | None = None, days: int = 30) -> dict[str, Any]:
    """Aggregate unified Paper Mode (Signals + Hit-and-Try Playbooks + Merged Discovery) vs Real Market analytics."""
    path = db_path or _default_db_path()
    today_str = datetime.now(IST).strftime("%Y-%m-%d")
    empty_mode = _build_mode_view([], today_str)
    empty = {
        "days": days,
        "today": today_str,
        "modes": {"real": empty_mode, "paper": empty_mode},
        "summary": {k: _summarize_bucket([]) for k in ("real", "paper", "practice", "shadow", "all")},
        "today_summary": {k: _summarize_bucket([]) for k in ("real", "paper", "practice", "shadow")},
        "equity_curve": [],
        "daily_pnl": [],
        "by_regime": [],
        "by_exit_reason": [],
        "by_strategy": [],
        "protection_telemetry": {
            "live_entries": 0,
            "sl_placed": 0,
            "sl_ratcheted": 0,
            "sl_filled": 0,
            "target_placed": 0,
            "target_filled": 0,
            "target_rejected": 0,
            "live_exits": 0,
            "volatile_trades": 0,
        },
        "recent_trades": [],
    }
    if not path.exists():
        return empty

    con = sqlite3.connect(str(path))
    con.row_factory = sqlite3.Row
    try:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "scalp_trades" not in tables:
            return empty

        where_days = ""
        params: tuple[Any, ...] = ()
        if days > 0:
            where_days = "WHERE entry_time >= date('now', ?)"
            params = (f"-{int(days)} days",)

        raw_trades = [
            dict(r)
            for r in con.execute(
                f"""
                SELECT seq, kind, side, entry_time, exit_time, entry, exit, reason,
                       nifty_pts, option_pts, regime, lots, premium, rs,
                       peak_opt_pts, peak_rs, capture_pct, trigger
                FROM scalp_trades
                {where_days}
                ORDER BY entry_time ASC, seq ASC
                """,
                params,
            )
        ]

        live_events: list[dict[str, Any]] = []
        if "events" in tables:
            ev_where = "WHERE event LIKE 'LIVE_SCALP_%'"
            ev_params: tuple[Any, ...] = ()
            if days > 0:
                ev_where += " AND ts >= date('now', ?)"
                ev_params = (f"-{int(days)} days",)
            live_events = [
                dict(r)
                for r in con.execute(
                    f"SELECT ts, event, detail FROM events {ev_where} ORDER BY seq ASC",
                    ev_params,
                )
            ]
    finally:
        con.close()

    live_entry_ts = [str(e["ts"]) for e in live_events if e["event"] == "LIVE_SCALP_ENTRY_CONFIRMED"]
    angel_entries: list[tuple[str, int]] = []
    for e in live_events:
        if e["event"] == "LIVE_SCALP_ENTRY_CONFIRMED":
            try:
                angel_entries.append((str(e["ts"]), int(json.loads(str(e.get("detail") or "{}")).get("qty") or 0)))
            except (json.JSONDecodeError, TypeError, ValueError):
                continue
    ev_counts: dict[str, int] = {}
    for e in live_events:
        nm = str(e["event"])
        ev_counts[nm] = ev_counts.get(nm, 0) + 1

    real_rows: list[dict[str, Any]] = []
    unified_paper_rows: list[dict[str, Any]] = []
    paper_exec_rows: list[dict[str, Any]] = []
    practice_rows: list[dict[str, Any]] = []
    shadow_rows: list[dict[str, Any]] = []

    for r in raw_trades:
        kind = str(r.get("kind") or "signal").lower()
        is_live = kind != "shadow" and _is_live_trade(r, live_entry_ts)
        r["is_live"] = is_live
        r["strategy"] = str(r.get("trigger") or ("signal" if kind == "signal" else kind))
        if is_live:
            real_rows.append(_as_angel_row(r, _angel_qty_for(r, angel_entries)))
        # Unified Paper Mode merges signals + manual + practice (hit-and-try) + shadow!
        unified_paper_rows.append(r)
        if kind in ("signal", "manual"):
            paper_exec_rows.append(r)
        elif kind == "practice":
            practice_rows.append(r)
        elif kind == "shadow":
            shadow_rows.append(r)

    real_view = _build_mode_view(real_rows, today_str)
    paper_view = _build_mode_view(unified_paper_rows, today_str)

    target_rejected = 0
    for e in live_events:
        if e["event"] == "LIVE_SCALP_TARGET_REJECTED":
            target_rejected += 1
        elif e["event"] == "LIVE_SCALP_SL_PLACED":
            try:
                det = json.loads(str(e.get("detail") or "{}"))
                if det.get("target_rejected"):
                    target_rejected += 1
            except (json.JSONDecodeError, TypeError, ValueError):
                det = {}

    return {
        "days": days,
        "today": today_str,
        "modes": {
            "real": real_view,
            "paper": paper_view,
        },
        "summary": {
            "real": real_view["summary"],
            "paper": paper_view["summary"],
            "practice": _summarize_bucket(practice_rows),
            "shadow": _summarize_bucket(shadow_rows),
            "all": paper_view["summary"],
        },
        "today_summary": {
            "real": real_view["today"],
            "paper": paper_view["today"],
            "practice": _summarize_bucket([r for r in practice_rows if str(r.get("entry_time") or "").startswith(today_str)]),
            "shadow": _summarize_bucket([r for r in shadow_rows if str(r.get("entry_time") or "").startswith(today_str)]),
        },
        "equity_curve": paper_view["equity_curve"],
        "daily_pnl": paper_view["daily_pnl"],
        "by_regime": paper_view["by_regime"],
        "by_exit_reason": paper_view["by_exit_reason"],
        "by_strategy": paper_view["by_strategy"],
        "protection_telemetry": {
            "live_entries": ev_counts.get("LIVE_SCALP_ENTRY_CONFIRMED", 0),
            "sl_placed": ev_counts.get("LIVE_SCALP_SL_PLACED", 0),
            "sl_ratcheted": ev_counts.get("LIVE_SCALP_SL_RATCHETED", 0),
            "sl_filled": ev_counts.get("LIVE_SCALP_SL_FILLED_AT_BROKER", 0),
            "target_placed": ev_counts.get("LIVE_SCALP_TARGET_PLACED", 0),
            "target_filled": ev_counts.get("LIVE_SCALP_TARGET_FILLED_AT_BROKER", 0),
            "target_rejected": target_rejected,
            "live_exits": ev_counts.get("LIVE_SCALP_EXIT_CONFIRMED", 0),
            "volatile_trades": sum(1 for r in unified_paper_rows if str(r.get("regime") or "").upper() == "VOLATILE"),
        },
        "recent_trades": paper_view["recent_trades"],
    }
