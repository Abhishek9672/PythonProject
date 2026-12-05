"""PID-matched order-bot supervisor watchdog, lock probing, and heartbeat reader (explicit-import module)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

from . import config as _cfg
from . import governance as _gov
from .execdb import STOP_REQUESTED, Alerter, ExecDB
from .logs import log

BOT_STARTUP_GRACE_S = 120.0
BOT_HEARTBEAT_ALERT_S = 60.0
BOT_MAX_RESTARTS = 3
BOT_RESTART_WINDOW_S = 300.0
_BOT_WATCH_STATE: Dict[str, Any] = {
    "pid": None,
    "spawned_ts": 0.0,
    "restarts": [],
    "halted": False,
    "alerted_60s_ts": 0.0,
    "scalp_alerted_60s_ts": 0.0,
}


def _dash() -> Any:
    from . import dashboard as _d
    return _d


def read_bot_heartbeat() -> Optional[Dict[str, Any]]:
    gov_any: Any = _gov
    hb_file = gov_any.BOT_HEARTBEAT_FILE
    try:
        if not hb_file.exists():
            return None
        data: Dict[str, Any] = json.loads(hb_file.read_text())
        return data
    except Exception as e:
        log.warning("Could not read bot heartbeat %s: %s", hb_file, e)
        return None


def _bot_lock_held(live: bool = False) -> bool:
    """Non-destructively probe whether another OS process holds the paper/live bot flock."""
    lock_file = _cfg.LOCK_FILE
    path = lock_file.with_name("bot_live.lock" if live else lock_file.name)
    if not path.exists():
        return False
    try:
        import fcntl
        fd = os.open(path, os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
            return False
        except OSError:
            return True
        finally:
            os.close(fd)
    except Exception as e:
        log.warning("Could not probe bot lock %s: %s", path, e)
        return False


def reset_bot_watchdog_state() -> None:
    """Reset supervisor restart history and grace tracking (used on fresh startup and in unit tests)."""
    _BOT_WATCH_STATE.update(
        pid=None, spawned_ts=0.0, restarts=[], halted=False, alerted_60s_ts=0.0, scalp_alerted_60s_ts=0.0
    )


def spawn_bot_process() -> Optional[subprocess.Popen[bytes]]:
    """Spawn the paper order bot in its own isolated OS process (under `caffeinate -dimsu` on macOS, Point 14 & 18)."""
    entry_script = _cfg.ROOT_DIR / "nifty50_bot.py"
    if not entry_script.exists():
        return None
    try:
        cmd = [sys.executable, str(entry_script), "run"]
        if sys.platform == "darwin" and Path("/usr/bin/caffeinate").exists():
            cmd = ["/usr/bin/caffeinate", "-dimsu", *cmd]
        proc = subprocess.Popen(
            cmd,
            cwd=str(_cfg.ROOT_DIR),
            stdin=subprocess.DEVNULL,
        )
        _BOT_WATCH_STATE["pid"] = proc.pid
        _BOT_WATCH_STATE["spawned_ts"] = time.time()
        log.info("Spawned isolated paper order bot subprocess (pid=%d)", proc.pid)
        return proc
    except Exception as e:
        log.warning("Could not spawn isolated bot subprocess (%s)", e)
        return None


def resume_bot_watchdog(respawn_fn: Optional[Callable[[], Any]] = None) -> Dict[str, Any]:
    """Clear a halted watchdog circuit-breaker and respawn the isolated paper bot if needed."""
    d_mod = _dash()
    cur_proc = getattr(d_mod, "_BOT_PROC", None)
    allow_spawn = respawn_fn is not None or getattr(d_mod, "_ACTIVE_LIVEFEED", None) is not None or cur_proc is not None
    use_respawn = respawn_fn or spawn_bot_process
    _BOT_WATCH_STATE.update(restarts=[], halted=False)
    try:
        with ExecDB() as db:
            db.event("-", "WATCHDOG_RESUMED", "manual watchdog resume requested")
    except Exception as e:
        log.warning("Could not record WATCHDOG_RESUMED event: %s", e)
    spawned_pid = None
    if allow_spawn and (cur_proc is None or cur_proc.poll() is not None) and not _bot_lock_held(live=False):
        cur_proc = use_respawn()
        d_mod._BOT_PROC = cur_proc
        if cur_proc is not None:
            spawned_pid = cur_proc.pid
            _BOT_WATCH_STATE["pid"] = spawned_pid
            _BOT_WATCH_STATE["spawned_ts"] = time.time()
            d_mod._dash_set(bot_owner=f"isolated subprocess (pid {spawned_pid}, watchdog resumed)", stale=False)
    else:
        d_mod._dash_set(bot_owner="watchdog resumed", stale=False)
    return {"ok": True, "halted": False, "pid": spawned_pid or (cur_proc.pid if cur_proc else None)}


def handle_bot_watchdog_tick(
    hb: Optional[Dict[str, Any]],
    now_ist: datetime,
    bot_proc: Any = None,
    alert_fn: Optional[Callable[..., Any]] = None,
    respawn_fn: Optional[Callable[[], Any]] = None,
) -> Dict[str, Any]:
    """PID-matched supervisor watchdog with 120s startup grace and 3-restarts-in-5-minutes circuit breaker."""
    d_mod = _dash()
    gov_any: Any = _gov
    send_alert = alert_fn or Alerter()
    do_respawn = respawn_fn or spawn_bot_process
    now_ep = now_ist.timestamp()
    action = "ok"
    new_proc = bot_proc

    if bot_proc is not None and _BOT_WATCH_STATE.get("pid") != bot_proc.pid:
        _BOT_WATCH_STATE["pid"] = bot_proc.pid
        _BOT_WATCH_STATE["spawned_ts"] = now_ep

    def _try_respawn(reason_tag: str) -> Tuple[Any, bool]:
        recent = [t for t in _BOT_WATCH_STATE["restarts"] if 0.0 <= (now_ep - t) <= BOT_RESTART_WINDOW_S]
        _BOT_WATCH_STATE["restarts"] = recent
        if _BOT_WATCH_STATE["halted"] and not _cfg.IS_LIVE and not _cfg.is_test_runner() and len(recent) == 0:
            _BOT_WATCH_STATE["halted"] = False
        if _BOT_WATCH_STATE["halted"] or len(recent) >= BOT_MAX_RESTARTS:
            if not _BOT_WATCH_STATE["halted"]:
                _BOT_WATCH_STATE["halted"] = True
                msg_halt = (
                    f"WATCHDOG HALTED: order bot restarted {len(recent)} times in "
                    f"{int(BOT_RESTART_WINDOW_S // 60)} minutes ({reason_tag}) - auto-respawn stopped"
                )
                send_alert(msg_halt, "CRITICAL")
                try:
                    with ExecDB() as db:
                        db.event("-", "WATCHDOG_HALTED", f"restarts={len(recent)} reason={reason_tag}")
                except Exception as e:
                    log.warning("Could not record watchdog halt event: %s", e)
                d_mod._dash_set(bot_owner="HALTED by watchdog (3 restarts in 5m)", stale=True)
            return None, True
        _BOT_WATCH_STATE["restarts"].append(now_ep)
        spawned = do_respawn()
        if spawned is not None:
            _BOT_WATCH_STATE["pid"] = spawned.pid
            _BOT_WATCH_STATE["spawned_ts"] = now_ep
        return spawned, False

    if bot_proc is not None and bot_proc.poll() is not None and not STOP_REQUESTED.is_set():
        rc_exit = bot_proc.returncode
        if not _BOT_WATCH_STATE["halted"]:
            send_alert(
                f"WATCHDOG: paper order bot subprocess (pid={bot_proc.pid}) exited (code={rc_exit}) - restarting",
                "WARNING",
            )
        if not _bot_lock_held(live=False):
            new_proc, halted_now = _try_respawn(f"exited_rc_{rc_exit}")
            if halted_now:
                return {"action": "halted_restart_limit", "proc": None}
            if new_proc is not None:
                d_mod._dash_set(bot_owner=f"isolated subprocess (pid {new_proc.pid}, restarted)")
                action = "restarted_exited"
                return {"action": action, "proc": new_proc}

    if gov_any.is_nse_trading_session(now_ist, _cfg.CFG.market_open, _cfg.CFG.market_close):
        active_scalp = getattr(d_mod, "_ACTIVE_SCALP", None)
        scalp_hb_t = float(
            (getattr(active_scalp, "heartbeat_t", 0.0) if active_scalp is not None else 0.0)
            or (getattr(d_mod, "_WORKERS", {}) or {}).get("scalp", 0.0)
            or 0.0
        )
        if scalp_hb_t > 0.0:
            scalp_lag = now_ep - scalp_hb_t
            if scalp_lag > BOT_HEARTBEAT_ALERT_S:
                if (now_ep - float(_BOT_WATCH_STATE.get("scalp_alerted_60s_ts") or 0.0)) >= 60.0:
                    _BOT_WATCH_STATE["scalp_alerted_60s_ts"] = now_ep
                    send_alert(
                        f"SCALP HEARTBEAT STALE ({scalp_lag:.0f}s > 60s): scalper stopped updating on Mac — check process / power",
                        "CRITICAL",
                    )
                if action == "ok":
                    action = "alerted_scalp_stale_60s"
            else:
                _BOT_WATCH_STATE["scalp_alerted_60s_ts"] = 0.0

        running_child = new_proc is not None and new_proc.poll() is None
        proc_age = max(0.0, now_ep - float(_BOT_WATCH_STATE.get("spawned_ts") or now_ep)) if running_child else None

        if running_child and (not hb or hb.get("pid") != new_proc.pid):
            if proc_age is not None and proc_age < BOT_STARTUP_GRACE_S:
                return {"action": "starting_grace" if action == "ok" else action, "proc": new_proc}
            msg_init = f"WATCHDOG CRITICAL: order bot subprocess (pid={new_proc.pid}) wrote no matching heartbeat after {proc_age:.0f}s"
            send_alert(msg_init, "CRITICAL")
            return {"action": "alerted_uninitialized", "proc": new_proc}

        if hb:
            hb_status = str(hb.get("status") or "")
            hb_started = float(hb.get("started_ts") or hb.get("ts") or 0.0)
            if hb_status == "starting" and (now_ep - hb_started) < BOT_STARTUP_GRACE_S:
                return {"action": "starting_grace" if action == "ok" else action, "proc": new_proc}

            lag = now_ep - float(hb.get("ts") or 0.0)
            if lag > BOT_HEARTBEAT_ALERT_S and lag <= 150.0:
                if (now_ep - float(_BOT_WATCH_STATE.get("alerted_60s_ts") or 0.0)) >= 60.0:
                    _BOT_WATCH_STATE["alerted_60s_ts"] = now_ep
                    pid_60 = hb.get("pid")
                    mode_60 = hb.get("mode", "PAPER")
                    send_alert(
                        f"HEARTBEAT STALE ({lag:.0f}s > 60s): check Mac laptop / power / sleep (pid={pid_60}, mode={mode_60})",
                        "CRITICAL",
                    )
                action = "alerted_stale_60s"
            elif lag <= BOT_HEARTBEAT_ALERT_S:
                _BOT_WATCH_STATE["alerted_60s_ts"] = 0.0
            if lag > 150.0:
                pid = hb.get("pid")
                mode = hb.get("mode", "PAPER")
                msg = f"WATCHDOG CRITICAL: order bot (pid={pid}, mode={mode}) heartbeat stalled for {lag:.0f}s"
                send_alert(msg, "CRITICAL")
                try:
                    with ExecDB() as db:
                        db.event("-", "WATCHDOG_STALE_HEARTBEAT", f"pid={pid} mode={mode} lag={lag:.0f}s")
                except Exception as e:
                    log.warning("Could not record watchdog audit event: %s", e)
                d_mod._dash_set(bot_owner=f"STALLED ({lag:.0f}s lag, pid {pid}) - watchdog intervening", stale=True)
                action = "alerted_stale"
                if running_child and pid == new_proc.pid and mode == "PAPER" and lag > 180.0:
                    try:
                        new_proc.terminate()
                        try:
                            new_proc.wait(timeout=3)
                        except Exception:
                            new_proc.kill()
                    except Exception as e:
                        log.warning("Watchdog kill of hung paper bot pid=%s failed: %s", new_proc.pid, e)
                    resp, halted_now = _try_respawn("hung_heartbeat")
                    new_proc = resp
                    if halted_now:
                        action = "halted_restart_limit"
                    elif new_proc is not None:
                        d_mod._dash_set(bot_owner=f"isolated subprocess (pid {new_proc.pid}, respawned after hang)", stale=False)
                        action = "respawned_hung"
                elif (
                    new_proc is None
                    and mode == "PAPER"
                    and not _cfg.IS_LIVE
                    and not _cfg.is_test_runner()
                    and not STOP_REQUESTED.is_set()
                    and not _bot_lock_held(live=False)
                ):
                    recent_chk = [t for t in _BOT_WATCH_STATE["restarts"] if 0.0 <= (now_ep - t) <= BOT_RESTART_WINDOW_S]
                    if len(recent_chk) == 0:
                        resp, halted_now = _try_respawn("auto_recover_stopped_paper_bot")
                        new_proc = resp
                        if not halted_now and new_proc is not None:
                            d_mod._dash_set(bot_owner=f"isolated subprocess (pid {new_proc.pid}, auto-recovered)", stale=False)
                            action = "auto_recovered_paper"
    return {"action": action, "proc": new_proc}


__all__ = [
    "BOT_MAX_RESTARTS",
    "BOT_RESTART_WINDOW_S",
    "BOT_STARTUP_GRACE_S",
    "_BOT_WATCH_STATE",
    "_bot_lock_held",
    "handle_bot_watchdog_tick",
    "read_bot_heartbeat",
    "reset_bot_watchdog_state",
    "resume_bot_watchdog",
    "spawn_bot_process",
]
