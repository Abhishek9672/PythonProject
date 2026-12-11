"""Dedicated standalone Trading & Market-Data Worker Service.

Splits the order execution & market-data engine into its own OS process (`niftybot-worker`
or `python nifty50_bot.py worker`) so `niftybot-api` (FastAPI web UI) and `niftybot-worker`
(execution engine) can be deployed, restarted, and supervised independently via Docker or systemd."""
from __future__ import annotations

import argparse
import ipaddress
import json
import logging
import os
import signal
import sys
import time
import urllib.request
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

from . import config as _cfg
from .lakehouse import LAKEHOUSE
from .scheduler import TradingScheduler

log = logging.getLogger("niftybot.worker_service")


def _nb() -> Any:
    import nifty50_bot as nb
    return nb


def _detect_public_ip() -> str:
    req = urllib.request.Request("https://api.ipify.org", headers={"User-Agent": "niftybot/3.1"})
    with urllib.request.urlopen(req, timeout=5) as resp:
        return resp.read().decode("utf-8").strip()


LIVE_CONFIRM_PREFIX = "LIVE_CONFIRMED_"


def write_live_confirm_token(
    data_dir: Optional[Path] = None,
    today: Optional[date] = None,
) -> Path:
    """Create today's one-day live-trading confirmation file (`data/LIVE_CONFIRMED_YYYY-MM-DD`)
    and prune any stale confirmation files from prior dates."""
    target_dir = data_dir if data_dir is not None else Path(_cfg.BASE_DIR)
    target_dir.mkdir(parents=True, exist_ok=True)
    cur_day = today if today is not None else datetime.now(_cfg.IST).date()
    for old in target_dir.glob(f"{LIVE_CONFIRM_PREFIX}*"):
        old.unlink(missing_ok=True)
    out = target_dir / f"{LIVE_CONFIRM_PREFIX}{cur_day.isoformat()}"
    out.write_text(
        json.dumps(
            {
                "confirmed": "YES",
                "date": cur_day.isoformat(),
                "created_ts": round(time.time(), 2),
            }
        )
        + "\n"
    )
    return out


def _has_unexpired_live_confirm_file(
    target_dir: Path,
    cur_day: date,
    max_valid_days: int = 1,
) -> tuple[bool, str]:
    if not target_dir.exists():
        return False, f"directory {target_dir} does not exist"
    found_stale: list[str] = []
    for p in sorted(target_dir.glob(f"{LIVE_CONFIRM_PREFIX}*")):
        suffix = p.name[len(LIVE_CONFIRM_PREFIX):]
        try:
            file_day = date.fromisoformat(suffix)
        except ValueError:
            continue
        age_days = (cur_day - file_day).days
        if 0 <= age_days < max(1, int(max_valid_days)):
            txt = p.read_text().strip()
            if txt == "YES" or txt.startswith("UI_CONFIRMED") or '"confirmed": "YES"' in txt or '"confirmed":"YES"' in txt:
                return True, str(p)
        else:
            found_stale.append(p.name)
    expected = target_dir / f"{LIVE_CONFIRM_PREFIX}{cur_day.isoformat()}"
    if found_stale:
        return False, f"live confirmation expired ({', '.join(found_stale)}); run 'python nifty50_bot.py confirm-live' for {expected.name}"
    return False, f"missing dated confirmation file {expected}; run 'python nifty50_bot.py confirm-live'"


def verify_live_worker_authorization(
    live: bool,
    auto: bool,
    env: Optional[Mapping[str, str]] = None,
    public_ip_fn: Optional[Callable[[], str]] = None,
    data_dir: Optional[Path] = None,
    today: Optional[date] = None,
    max_valid_days: int = 1,
    platform_name: Optional[str] = None,
    require_broker_stops: bool = True,
    mac_readiness_fn: Optional[Callable[..., dict[str, Any]]] = None,
    broker: Any = None,
) -> None:
    """Point 26: Enforce strict live-trading authorization before ANY real-money execution:
    1) Never allow `--live` with `--auto` (scheduled auto-start is strictly paper-only).
    2) On macOS (`darwin`), run the 6-point Pre-Market Mac Readiness Check (charger connected,
       `caffeinate` running, internet up, clock synced, broker logged in, >= 10 GB disk free).
    3) Require broker-side stop orders (`CFG.safety.without_broker_stop == 'block'`).
    4) Require an unexpired dated confirmation file (`data/LIVE_CONFIRMED_YYYY-MM-DD`, valid 1 day).
    5) Require `ANGEL_STATIC_IP` to be a valid IP matching the host's outbound static IP."""
    if not live:
        return
    if auto:
        raise PermissionError("Auto-start is strictly for paper trading; --live cannot be combined with --auto.")
    env_map: Mapping[str, str] = env if env is not None else os.environ
    target_dir = data_dir if data_dir is not None else Path(_cfg.BASE_DIR)
    plat = (platform_name or sys.platform).lower()
    if plat.startswith("darwin"):
        from .mac_guard import check_mac_live_readiness

        checker = mac_readiness_fn or check_mac_live_readiness
        mac_rep = checker(data_dir=target_dir, env=env_map, broker=broker)
        if not mac_rep.get("ok"):
            failed_items = [
                f"{k}: {(mac_rep.get('checks') or {}).get(k, {}).get('detail', 'failed')}"
                for k in (mac_rep.get("failed") or [])
            ]
            raise PermissionError(
                "Live trading refused on Mac — pre-market readiness check failed: " + "; ".join(failed_items)
            )
    elif not plat.startswith("linux"):
        raise PermissionError(f"Live trading refused on unsupported platform {plat!r}.")
    if require_broker_stops and getattr(_cfg.CFG.safety, "without_broker_stop", "block") != "block":
        raise PermissionError(
            "Live trading refused: CFG.safety.without_broker_stop must be 'block' so broker-side stop orders are mandatory."
        )
    cur_day = today if today is not None else datetime.now(_cfg.IST).date()
    ok_conf, detail = _has_unexpired_live_confirm_file(target_dir, cur_day, max_valid_days=max_valid_days)
    if not ok_conf:
        raise PermissionError(
            f"Live worker refused: {detail} (sticky .env flags never authorize unattended live trading)."
        )
    expected_ip = (env_map.get("ANGEL_STATIC_IP") or "").strip()
    allowed_ips = [x.strip() for x in expected_ip.split(",") if x.strip()]
    if not allowed_ips:
        raise PermissionError(
            "Live worker refused: ANGEL_STATIC_IP must be set to your registered Angel One static IP (or 'any')."
        )
    if any(x.lower() in ("any", "*", "0.0.0.0") for x in allowed_ips):
        log.info("[LIVE] Local static IP lock skipped (ANGEL_STATIC_IP=%s)", expected_ip)
        return
    try:
        for ip_item in allowed_ips:
            ipaddress.ip_address(ip_item)
    except ValueError as exc:
        raise PermissionError(f"Live worker refused: invalid ANGEL_STATIC_IP {expected_ip!r}") from exc

    ip_getter = public_ip_fn or _detect_public_ip
    try:
        actual_ip = ip_getter().strip()
    except Exception as exc:
        raise PermissionError(f"Live worker refused: could not verify static outbound IP ({exc})") from exc
    if actual_ip not in allowed_ips:
        raise PermissionError(
            f"Live worker refused: outbound IP {actual_ip!r} does not match ANGEL_STATIC_IP {expected_ip!r}"
        )


def run_worker_service(
    live: bool = False,
    broker: str = "angel",
    auto: bool = False,
    env: Optional[Mapping[str, str]] = None,
    public_ip_fn: Optional[Callable[[], str]] = None,
) -> None:
    verify_live_worker_authorization(live=live, auto=auto, env=env, public_ip_fn=public_ip_fn)
    nb = _nb()

    if live:
        nb.use_live_files()

    def _handle_stop(signum: int, _frame: Any) -> None:
        nb.STOP_REQUESTED.set()
        log.info("Worker received signal %s - shutting down safely after current step", signum)

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    if not nb.try_acquire_lock(live=live):
        log.error("Another %s worker already holds the process lock - exiting", "LIVE" if live else "PAPER")
        return

    sched = TradingScheduler(telegram_commands=False)   # the API process (live scalper) answers /kill
    sched.scheduler.add_job(
        lambda: LAKEHOUSE.sync_all(force=False),
        "interval",
        seconds=30,
        id="worker_parquet_sync",
        replace_existing=True,
    )
    sched.start()
    bot = None
    try:
        bot = nb.Bot(live=live, broker=broker)
        bot.run(auto=auto)
    finally:
        if bot is not None and getattr(bot, "db", None) is not None:
            bot.db.close()
        sched.shutdown()


def _record_unhealthy_state(
    state_file: Path,
    healthy: bool,
    now_t: float,
    cooldown_s: float,
) -> tuple[bool, int]:
    """Persist cross-invocation healthcheck state (`last_alert_ts`, `consecutive_failures`)
    so short-lived Docker `--healthcheck` probes deduplicate Telegram alerts and count strikes."""
    if healthy:
        if state_file.exists():
            state_file.unlink(missing_ok=True)
        return False, 0
    prev_alert = 0.0
    strikes = 0
    if state_file.exists():
        try:
            st = json.loads(state_file.read_text())
            prev_alert = float(st.get("last_alert_ts") or 0.0)
            strikes = int(st.get("consecutive_failures") or 0)
        except Exception:
            prev_alert, strikes = 0.0, 0
    strikes += 1
    should_alert = (now_t - prev_alert) >= cooldown_s
    new_alert_ts = now_t if should_alert else prev_alert
    try:
        state_file.parent.mkdir(parents=True, exist_ok=True)
        state_file.write_text(json.dumps({"last_alert_ts": new_alert_ts, "consecutive_failures": strikes}))
    except Exception as exc:
        log.debug("Could not write worker health state %s: %s", state_file, exc)
    return should_alert, strikes


def check_worker_heartbeat_health(
    hb_path: Optional[Path] = None,
    max_age_s: float = 60.0,
    now_ts: Optional[float] = None,
    notify_on_unhealthy: bool = False,
    recover_hung_pid: bool = False,
    alert_fn: Optional[Callable[[str, str], None]] = None,
    kill_fn: Optional[Callable[[int, int], None]] = None,
    alert_cooldown_s: float = 600.0,
) -> tuple[bool, str]:
    """Verify `bot_heartbeat.json` freshness for container/service HEALTHCHECK probes.
    When `notify_on_unhealthy=True`, dispatches a rate-limited Telegram/system alert.
    When `recover_hung_pid=True`, signals a hung worker PID after >=3 consecutive failures
    so Docker `restart: on-failure:3` restarts the container without `/var/run/docker.sock`."""
    nb = _nb()
    cur_t = float(now_ts if now_ts is not None else time.time())
    target = hb_path if hb_path is not None else Path(nb.BOT_HEARTBEAT_FILE)
    state_file = target.with_name(f".{target.stem}_health_state.json")

    raw: dict[str, Any] = {}
    ok = True
    msg = ""
    if not target.exists():
        ok, msg = False, f"heartbeat file missing: {target}"
    else:
        try:
            raw = json.loads(target.read_text())
        except Exception as exc:
            ok, msg = False, f"heartbeat unreadable: {exc}"
        else:
            ts_val = float(raw.get("ts") or 0.0)
            if ts_val <= 0:
                ok, msg = False, "heartbeat missing timestamp"
            else:
                age = max(0.0, cur_t - ts_val)
                now_ist = datetime.fromtimestamp(cur_t, _cfg.IST)
                in_session = bool(nb.is_nse_trading_session(now_ist, nb.CFG.market_open, nb.CFG.market_close))
                if in_session and age > max_age_s:
                    ok, msg = False, f"worker heartbeat stale ({age:.0f}s > {max_age_s:.0f}s)"
                else:
                    ok, msg = True, f"ok (status={raw.get('status', 'unknown')}, age={age:.1f}s)"

    if notify_on_unhealthy or recover_hung_pid:
        should_alert, strikes = _record_unhealthy_state(state_file, ok, cur_t, alert_cooldown_s)
        if not ok and notify_on_unhealthy and should_alert:
            send_alert = alert_fn or nb.Alerter()
            send_alert(f"Worker container UNHEALTHY (strike #{strikes}): {msg}", "CRITICAL")
        hb_pid = int(raw.get("pid") or 0)
        if not ok and recover_hung_pid and strikes >= 3 and hb_pid > 0 and hb_pid != os.getpid():
            sig = signal.SIGKILL if strikes >= 5 else signal.SIGTERM
            killer = kill_fn or os.kill
            try:
                killer(hb_pid, sig)
                msg = f"{msg}; sent signal {int(sig)} to hung pid {hb_pid} for container restart"
            except ProcessLookupError:
                pass
            except Exception as exc:
                log.warning("Could not signal hung worker pid %s: %s", hb_pid, exc)
    return ok, msg


def main() -> None:
    ap = argparse.ArgumentParser(description="NIFTY 50 Standalone Trading Worker Service")
    ap.add_argument("--live", action="store_true", help="Place REAL broker orders (requires live confirmation + ANGEL_STATIC_IP)")
    ap.add_argument("--broker", choices=["angel", "zerodha"], default="angel")
    ap.add_argument("--auto", action="store_true", help="Exit cleanly on holidays and after market close (paper only)")
    ap.add_argument("--healthcheck", action="store_true", help="Verify bot_heartbeat.json health and exit 0/1")
    ap.add_argument("--notify", action="store_true", help="Send rate-limited Telegram/system alert when healthcheck fails")
    ap.add_argument("--recover-hung", action="store_true", help="Terminate hung worker PID after 3 failed healthchecks so Docker restarts it")
    args = ap.parse_args()
    if args.healthcheck:
        ok, msg = check_worker_heartbeat_health(
            notify_on_unhealthy=args.notify,
            recover_hung_pid=args.recover_hung,
        )
        if not ok:
            print(f"UNHEALTHY: {msg}", file=sys.stderr)
            sys.exit(1)
        print(msg)
        return
    run_worker_service(live=args.live, broker=args.broker, auto=args.auto)


__all__ = [
    "LIVE_CONFIRM_PREFIX",
    "check_worker_heartbeat_health",
    "main",
    "run_worker_service",
    "verify_live_worker_authorization",
    "write_live_confirm_token",
]

if __name__ == "__main__":
    main()
