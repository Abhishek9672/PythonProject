"""macOS Laptop Safeguards, Pre-Market Live Readiness Guard, Phone Kill Switch,
10 GB Disk/Archive Rotation, App Nap Disabler, and Paper Failure Drills (Points 14-29)."""
from __future__ import annotations

import email.utils
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from . import config as _cfg
from .logs import log

MIN_FREE_DISK_BYTES: int = 10 * 1024 * 1024 * 1024  # 10 GiB minimum free disk space (Point 19 & 26)
MAX_CLOCK_DRIFT_S: float = 5.0                      # Maximum allowed NTP / HTTPS clock skew in seconds (Point 26)


def disable_macos_app_nap() -> bool:
    """Point 18: Disable macOS App Nap for Python / Terminal so background loops are never throttled."""
    if sys.platform != "darwin":
        return False
    applied = False
    for domain in ("org.python.python", "com.apple.Terminal"):
        try:
            res = subprocess.run(
                ["defaults", "write", domain, "NSAppSleepDisabled", "-bool", "YES"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if res.returncode == 0:
                applied = True
        except Exception:
            continue
    return applied


def _probe_charger_connected() -> Tuple[bool, str]:
    """Point 14 & 26: Verify MacBook is plugged into AC wall power (`pmset -g batt`)."""
    try:
        res = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=4, check=False)
        out = (res.stdout or "").strip()
        if "AC Power" in out:
            return True, "AC charger connected"
        if "Battery Power" in out:
            return False, "running on Battery Power — connect MagSafe / USB-C charger before trading"
        return False, f"unable to confirm AC power ({out[:80] or 'pmset empty'})"
    except Exception as exc:
        return False, f"pmset power check failed ({exc})"


def _probe_caffeinate_running(env: Mapping[str, str]) -> Tuple[bool, str]:
    """Point 14 & 26: Verify `caffeinate` is actively preventing macOS idle/system sleep."""
    try:
        res = subprocess.run(["pgrep", "-x", "caffeinate"], capture_output=True, text=True, timeout=4, check=False)
        pids = [ln.strip() for ln in (res.stdout or "").splitlines() if ln.strip()]
        if pids:
            return True, f"caffeinate active (pid {pids[0]})"
    except Exception as exc:
        return False, f"pgrep caffeinate failed ({exc})"
    if env.get("NIFTYBOT_UNDER_CAFFEINATE") == "1":
        return True, "launched under caffeinate wrapper"
    return False, "caffeinate is NOT running — start via './bot start' or 'caffeinate -dimsu'"


def _probe_internet_and_clock(timeout_s: float = 5.0) -> Tuple[bool, str, bool, str]:
    """Point 26: Verify internet connectivity and system clock drift <= 5.0s."""
    # First try sntp if available on macOS
    clock_checked = False
    clock_ok = False
    clock_detail = "clock offset unverified"
    if shutil.which("sntp"):
        try:
            sntp = subprocess.run(
                ["sntp", "time.apple.com"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            txt = (sntp.stdout or "") + " " + (sntp.stderr or "")
            m = re.search(r"([+-]\d+\.\d+)", txt)
            if sntp.returncode == 0 and m:
                drift_s = abs(float(m.group(1)))
                clock_checked = True
                clock_ok = drift_s <= MAX_CLOCK_DRIFT_S
                clock_detail = f"NTP drift {drift_s:.2f}s ({'ok' if clock_ok else f'> {MAX_CLOCK_DRIFT_S}s limit'})"
        except Exception as exc:
            log.debug("_probe_internet_and_clock: ignored error: %s", exc)

    for url in ("https://www.nseindia.com", "https://api.ipify.org", "https://www.google.com"):
        try:
            req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "niftybot/3.1"})
            t_req = time.time()
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                hdr_date = resp.headers.get("Date")
                if not clock_checked and hdr_date:
                    parsed_dt = email.utils.parsedate_to_datetime(hdr_date)
                    drift_http = abs(t_req - parsed_dt.timestamp())
                    clock_checked = True
                    clock_ok = drift_http <= MAX_CLOCK_DRIFT_S
                    clock_detail = (
                        f"HTTPS clock drift {drift_http:.2f}s ({'ok' if clock_ok else f'> {MAX_CLOCK_DRIFT_S}s limit'})"
                    )
                return True, f"internet reachable ({url})", clock_ok if clock_checked else True, clock_detail
        except Exception:
            continue
    return False, "internet unreachable — check Wi-Fi or switch to phone hotspot", False, "cannot verify clock offline"


def _probe_broker_logged_in(env: Mapping[str, str], broker: Any = None) -> Tuple[bool, str]:
    """Point 26: Verify Angel One / Zerodha live broker session is authenticated."""
    if broker is not None:
        try:
            if hasattr(broker, "ensure_session"):
                broker.ensure_session()
            if hasattr(broker, "available_funds"):
                funds = float(broker.available_funds())
                return True, f"broker session authenticated (cash Rs {funds:,.0f})"
            return True, "broker session authenticated"
        except Exception as exc:
            return False, f"broker session check failed ({exc})"

    # Credential presence + live SmartAPI session login probe when no broker object was passed
    needed = ("ANGEL_API_KEY", "ANGEL_CLIENT_CODE", "ANGEL_PIN", "ANGEL_TOTP_SECRET")
    missing = [k for k in needed if not (env.get(k) or "").strip()]
    if missing:
        if (env.get("KITE_API_KEY") or "").strip() and (env.get("KITE_ACCESS_TOKEN") or "").strip():
            return True, "Zerodha Kite credentials configured"
        return False, f"broker not logged in — missing {', '.join(missing)}"
    try:
        import pyotp
        from SmartApi import SmartConnect

        sc = SmartConnect(api_key=str(env["ANGEL_API_KEY"]).strip())
        totp = pyotp.TOTP(str(env["ANGEL_TOTP_SECRET"]).strip()).now()
        sess = sc.generateSession(str(env["ANGEL_CLIENT_CODE"]).strip(), str(env["ANGEL_PIN"]).strip(), totp)
        if sess and sess.get("status"):
            return True, f"Angel One SmartAPI logged in ({env['ANGEL_CLIENT_CODE']})"
        return False, f"Angel One login rejected ({(sess or {}).get('message', 'no session')})"
    except Exception as exc:
        return False, f"Angel One login failed ({exc})"


def _probe_wifi_backup(env: Mapping[str, str]) -> Tuple[bool, str]:
    """Point 9: Verify a backup Wi-Fi / phone hotspot network or secondary interface is ready on macOS."""
    ssid_env = (env.get("NIFTYBOT_BACKUP_WIFI_SSID") or "").strip()
    if ssid_env:
        return True, f"backup hotspot configured ({ssid_env})"
    if (env.get("NIFTYBOT_WIFI_BACKUP_VERIFIED") or "").strip() in ("1", "true", "yes", "YES"):
        return True, "backup phone hotspot verified via NIFTYBOT_WIFI_BACKUP_VERIFIED"
    if sys.platform != "darwin":
        return True, "non-macOS host"

    # 1) Check if >= 2 physical/tethered network interfaces are active simultaneously (e.g. Wi-Fi + iPhone USB/Ethernet)
    try:
        ifc = subprocess.run(["ifconfig"], capture_output=True, text=True, timeout=3, check=False)
        active_ifaces = len(re.findall(r"^\s*status:\s*active\s*$", ifc.stdout or "", flags=re.MULTILINE))
        if active_ifaces >= 2:
            return True, f"{active_ifaces} active network interfaces connected (redundant link ready)"
    except Exception as exc:
        log.debug("_probe_wifi_backup: ignored error: %s", exc)

    # 2) Check macOS preferred wireless networks list for >= 2 saved SSIDs (primary Wi-Fi + backup hotspot)
    wifi_dev = "en0"
    try:
        hw = subprocess.run(
            ["networksetup", "-listallhardwareports"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        m_dev = re.search(r"Hardware Port:\s*(?:Wi-Fi|AirPort)\s*\nDevice:\s*(\S+)", hw.stdout or "")
        if m_dev:
            wifi_dev = m_dev.group(1).strip()
        pref = subprocess.run(
            ["networksetup", "-listpreferredwirelessnetworks", wifi_dev],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        nets = [
            ln.strip()
            for ln in (pref.stdout or "").splitlines()[1:]
            if ln.strip() and "preferred networks on" not in ln.lower()
        ]
        if len(nets) >= 2:
            return True, f"{len(nets)} saved Wi-Fi networks on {wifi_dev} (primary + backup hotspot)"
    except Exception as exc:
        log.debug("_probe_wifi_backup: ignored error: %s", exc)

    return (
        False,
        "no backup Wi-Fi / phone hotspot detected — pair your phone hotspot in macOS Wi-Fi settings or set NIFTYBOT_BACKUP_WIFI_SSID",
    )


def _probe_heartbeat_alert_ready(
    data_dir: Path,
    env: Mapping[str, str],
    now: Optional[datetime] = None,
) -> Tuple[bool, str]:
    """Point 9: Verify outbound phone/webhook alert channel for 60s heartbeat stalls and check active heartbeat freshness."""
    from .governance import is_nse_trading_session

    now_dt = now or datetime.now(_cfg.IST)
    has_tg = bool((env.get("TELEGRAM_BOT_TOKEN") or "").strip() and (env.get("TELEGRAM_CHAT_ID") or "").strip())
    has_wh = bool((env.get("NIFTYBOT_WEBHOOK_URL") or "").strip())
    if not (has_tg or has_wh):
        return (
            False,
            "heartbeat alert channel not configured — set TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID (or NIFTYBOT_WEBHOOK_URL) for 60s stall alerts",
        )
    channel_lbl = "Telegram" if has_tg else "Webhook"
    hb_path = data_dir / "bot_heartbeat.json"
    if hb_path.exists():
        try:
            hb = json.loads(hb_path.read_text())
            hb_ts = float(hb.get("ts") or 0.0)
            hb_status = str(hb.get("status") or "")
            if hb_ts > 0 and hb_status == "running" and is_nse_trading_session(now_dt, _cfg.CFG.market_open, _cfg.CFG.market_close):
                age_s = max(0.0, now_dt.timestamp() - hb_ts)
                if age_s > 60.0:
                    return False, f"bot_heartbeat.json is STALE ({age_s:.0f}s > 60s) during market hours"
                return True, f"{channel_lbl} 60s heartbeat alert armed (heartbeat fresh {age_s:.0f}s ago)"
        except Exception as exc:
            return False, f"bot_heartbeat.json unreadable ({exc})"
    return True, f"{channel_lbl} 60s heartbeat alert armed"


def _probe_auto_updates_off(now: Optional[datetime] = None) -> Tuple[bool, str]:
    """Point 9: Block macOS automatic software updates / auto-restarts on NSE trading days."""
    from .governance import nse_holiday_dates

    now_dt = now or datetime.now(_cfg.IST)
    is_trading_day = now_dt.weekday() < 5 and now_dt.date() not in nse_holiday_dates()
    if sys.platform != "darwin":
        return True, "non-macOS host"

    sched_on = False
    auto_install_on = False
    try:
        sw = subprocess.run(["softwareupdate", "--schedule"], capture_output=True, text=True, timeout=3, check=False)
        if "turned on" in ((sw.stdout or "") + " " + (sw.stderr or "")).lower():
            sched_on = True
    except Exception as exc:
        log.debug("_probe_auto_updates_off: ignored error: %s", exc)
    for pref_key in ("AutomaticallyInstallMacOSUpdates", "ConfigDataInstall", "CriticalUpdateInstall"):
        try:
            pr = subprocess.run(
                ["defaults", "read", "/Library/Preferences/com.apple.SoftwareUpdate", pref_key],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if (pr.stdout or "").strip() in ("1", "true", "YES"):
                auto_install_on = True
        except Exception:
            continue

    if sched_on or auto_install_on:
        if is_trading_day:
            return (
                False,
                "macOS automatic updates are ON on a trading day — disable Automatic Updates in System Settings or run 'sudo softwareupdate --schedule off'",
            )
        return True, "weekend/holiday (turn off macOS auto-updates before next trading day)"
    return True, "macOS automatic software updates OFF"


def _probe_mac_advisories() -> List[str]:
    """Point 15: Non-blocking macOS advisory for closed lid/clamshell state."""
    warnings: List[str] = []
    if sys.platform != "darwin":
        return warnings
    try:
        lid = subprocess.run(
            ["ioreg", "-r", "-k", "AppleClamshellState", "-d", "4"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if '"AppleClamshellState" = Yes' in (lid.stdout or ""):
            warnings.append("MacBook lid is closed (clamshell) — keep external monitor + keyboard + AC power connected.")
    except Exception as exc:
        log.debug("_probe_mac_advisories: ignored error: %s", exc)
    return warnings


def check_mac_live_readiness(
    data_dir: Optional[Path] = None,
    env: Optional[Mapping[str, str]] = None,
    broker: Any = None,
    now: Optional[datetime] = None,
    min_free_bytes: int = MIN_FREE_DISK_BYTES,
    charger_fn: Optional[Callable[[], Tuple[bool, str]]] = None,
    caffeinate_fn: Optional[Callable[[], Tuple[bool, str]]] = None,
    internet_fn: Optional[Callable[[], Tuple[bool, str]]] = None,
    clock_fn: Optional[Callable[[], Tuple[bool, str]]] = None,
    broker_fn: Optional[Callable[[], Tuple[bool, str]]] = None,
    disk_free_fn: Optional[Callable[[Path], int]] = None,
    wifi_backup_fn: Optional[Callable[[], Tuple[bool, str]]] = None,
    heartbeat_alert_fn: Optional[Callable[[], Tuple[bool, str]]] = None,
    auto_updates_fn: Optional[Callable[[], Tuple[bool, str]]] = None,
) -> Dict[str, Any]:
    """Point 9, 26 & 27: Pre-market Mac readiness check replacing the Linux VPS guard.
    Blocks live real-money trading unless ALL 9 checks pass:
      1) charger_connected
      2) caffeinate_running
      3) internet_up
      4) wifi_backup_ready
      5) clock_synced
      6) broker_logged_in
      7) heartbeat_alert_ready
      8) auto_updates_off (blocked on trading days)
      9) disk_space_ok (>= 10 GB free)"""
    env_map: Mapping[str, str] = env if env is not None else os.environ
    target_dir = data_dir if data_dir is not None else Path(_cfg.BASE_DIR)
    target_dir.mkdir(parents=True, exist_ok=True)
    now_dt = now or datetime.now(_cfg.IST)

    # Point 27: Never run inside Docker on macOS (flock & SQLite WAL locks break on macOS VM bind mounts)
    in_docker_mac = Path("/.dockerenv").exists() and (
        sys.platform == "darwin" or (env_map.get("HOST_OS") or "").lower() == "darwin"
    )

    c_ok, c_msg = charger_fn() if charger_fn is not None else _probe_charger_connected()
    caf_ok, caf_msg = caffeinate_fn() if caffeinate_fn is not None else _probe_caffeinate_running(env_map)

    if internet_fn is not None and clock_fn is not None:
        net_ok, net_msg = internet_fn()
        clk_ok, clk_msg = clock_fn()
    elif internet_fn is not None:
        net_ok, net_msg = internet_fn()
        _, _, clk_ok, clk_msg = _probe_internet_and_clock() if net_ok else (False, "", False, "offline")
    elif clock_fn is not None:
        net_ok, net_msg, _, _ = _probe_internet_and_clock()
        clk_ok, clk_msg = clock_fn()
    else:
        net_ok, net_msg, clk_ok, clk_msg = _probe_internet_and_clock()

    wifi_ok, wifi_msg = wifi_backup_fn() if wifi_backup_fn is not None else _probe_wifi_backup(env_map)
    brk_ok, brk_msg = broker_fn() if broker_fn is not None else _probe_broker_logged_in(env_map, broker=broker)
    hb_ok, hb_msg = (
        heartbeat_alert_fn()
        if heartbeat_alert_fn is not None
        else _probe_heartbeat_alert_ready(target_dir, env_map, now=now_dt)
    )
    upd_ok, upd_msg = auto_updates_fn() if auto_updates_fn is not None else _probe_auto_updates_off(now=now_dt)

    free_b = int(disk_free_fn(target_dir)) if disk_free_fn is not None else int(shutil.disk_usage(target_dir).free)
    free_gb = round(free_b / (1024.0 ** 3), 2)
    req_gb = round(min_free_bytes / (1024.0 ** 3), 1)
    dsk_ok = free_b >= min_free_bytes
    dsk_msg = (
        f"{free_gb:.1f} GB free (>= {req_gb:.0f} GB required)"
        if dsk_ok
        else f"LOW DISK: {free_gb:.1f} GB free (< {req_gb:.0f} GB minimum)"
    )

    checks: Dict[str, Dict[str, Any]] = {
        "charger_connected": {"ok": bool(c_ok), "detail": c_msg},
        "caffeinate_running": {"ok": bool(caf_ok), "detail": caf_msg},
        "internet_up": {"ok": bool(net_ok), "detail": net_msg},
        "wifi_backup_ready": {"ok": bool(wifi_ok), "detail": wifi_msg},
        "clock_synced": {"ok": bool(clk_ok), "detail": clk_msg},
        "broker_logged_in": {"ok": bool(brk_ok), "detail": brk_msg},
        "heartbeat_alert_ready": {"ok": bool(hb_ok), "detail": hb_msg},
        "auto_updates_off": {"ok": bool(upd_ok), "detail": upd_msg},
        "disk_space_ok": {"ok": bool(dsk_ok), "detail": dsk_msg, "free_gb": free_gb},
    }
    if in_docker_mac:
        checks["native_macos_no_docker"] = {
            "ok": False,
            "detail": "Docker detected on macOS — run natively with './bot start' (Point 27)",
        }

    failed = [name for name, item in checks.items() if not item["ok"]]
    advisories = _probe_mac_advisories()
    return {
        "ok": len(failed) == 0,
        "platform": sys.platform,
        "checked_at": now_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "checks": checks,
        "failed": failed,
        "warnings": advisories,
        "free_disk_gb": free_gb,
    }


def format_mac_readiness_text(rep: Dict[str, Any]) -> str:
    """Human-readable CLI summary for `python nifty50_bot.py mac-check` / `./bot mac-check`."""
    head = "PASS — Mac ready for trading" if rep.get("ok") else f"BLOCKED — {len(rep.get('failed', []))} check(s) failed"
    lines = [f"MAC PRE-MARKET READINESS CHECK  ({rep.get('checked_at', '')}) -> {head}"]
    for k, v in (rep.get("checks") or {}).items():
        mark = "OK  " if v.get("ok") else "FAIL"
        lines.append(f"  [{mark}] {k:<24} {v.get('detail', '')}")
    for w in rep.get("warnings") or []:
        lines.append(f"  [WARN] {w}")
    return "\n".join(lines)


def rotate_and_prune_archives(
    data_dir: Optional[Path] = None,
    max_backups: int = 14,
    max_log_archives: int = 6,
) -> Dict[str, Any]:
    """Point 19: Rotate/prune old SQLite backup files and monthly CSV log archives, and check >= 10 GB free disk."""
    base = data_dir if data_dir is not None else Path(_cfg.BASE_DIR)
    pruned = 0
    for sub_name in ("backups", "backups_live"):
        bdir = base / sub_name
        if bdir.exists():
            dbs = sorted(bdir.glob("*.db"), key=lambda p: p.stat().st_mtime)
            for old_f in dbs[:-max(1, int(max_backups))]:
                try:
                    old_f.unlink(missing_ok=True)
                    pruned += 1
                except Exception as exc:
                    log.debug("rotate_and_prune_archives: ignored error: %s", exc)
    if base.exists():
        csv_arch = sorted(base.glob("scalp_log_*.csv"), key=lambda p: p.stat().st_mtime)
        for old_c in csv_arch[:-max(1, int(max_log_archives))]:
            try:
                old_c.unlink(missing_ok=True)
                pruned += 1
            except Exception as exc:
                log.debug("rotate_and_prune_archives: ignored error: %s", exc)
    free_b = int(shutil.disk_usage(base).free) if base.exists() else 0
    free_gb = round(free_b / (1024.0 ** 3), 2)
    low_disk = free_b < MIN_FREE_DISK_BYTES
    if low_disk:
        log.warning("LOW DISK SPACE: %.2f GB free (< 10.0 GB target)", free_gb)
    return {"pruned_files": pruned, "free_gb": free_gb, "disk_ok": not low_disk}


class TelegramCommandPoller:
    """Point 24: Phone kill switch via authorized Telegram commands (`/kill`, `/flatten`, `/status`, `/resume`).
    Strictly rejects messages from any chat ID other than the configured `TELEGRAM_CHAT_ID`."""

    def __init__(
        self,
        bot_token: Optional[str] = None,
        chat_id: Optional[str] = None,
        kill_file: Optional[Path] = None,
        get_fn: Optional[Callable[..., Any]] = None,
        post_fn: Optional[Callable[..., Any]] = None,
        flatten_fn: Optional[Callable[[], str]] = None,
        status_fn: Optional[Callable[[], str]] = None,
    ) -> None:
        self.bot_token = (bot_token if bot_token is not None else os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
        self.chat_id = (chat_id if chat_id is not None else os.getenv("TELEGRAM_CHAT_ID") or "").strip()
        self.kill_file = kill_file
        self._get_fn = get_fn
        self._post_fn = post_fn
        self._flatten_fn = flatten_fn
        self._status_fn = status_fn
        self.last_update_id: int = 0
        self._initialized: bool = False

    @property
    def enabled(self) -> bool:
        return bool(self.bot_token and self.chat_id)

    def _target_kill_file(self) -> Path:
        return self.kill_file if self.kill_file is not None else Path(_cfg.KILL_FILE)

    def _reply(self, text: str) -> None:
        if not self.enabled:
            return
        try:
            if self._post_fn is not None:
                self._post_fn(
                    f"https://api.telegram.org/bot{self.bot_token}/sendMessage",
                    data={"chat_id": self.chat_id, "text": text},
                    timeout=8,
                )
            else:
                import requests

                requests.post(
                    f"https://api.telegram.org/bot{self.bot_token}/sendMessage",
                    data={"chat_id": self.chat_id, "text": text},
                    timeout=8,
                )
        except Exception as exc:
            log.warning("Telegram command reply failed: %s", exc)

    def _default_flatten(self) -> str:
        import nifty50_bot as nb

        details: List[str] = []
        kf = self._target_kill_file()
        kf.parent.mkdir(parents=True, exist_ok=True)
        kf.write_text(f"Telegram phone kill switch activated at {datetime.now(_cfg.IST).isoformat(timespec='seconds')}\n")
        details.append("KILL_SWITCH armed")

        scalp = getattr(nb, "_ACTIVE_SCALP", None)
        closed_any = False
        # Both books: real mirrored trades live in the practice book, signal/manual trades in the paper book.
        for book_name in ("paper", "practice"):
            book = getattr(scalp, book_name, None) if scalp is not None else None
            if scalp is None or book is None or getattr(book, "pos", None) is None:
                continue
            pos = dict(book.pos)
            px = float(scalp.last_px or pos.get("entry") or 25000.0)
            now_dt = datetime.now(_cfg.IST)
            oc_pub = scalp.chain.public() if getattr(scalp, "chain", None) is not None else None
            closed_row = book.close_now(
                px, now_dt, reason="telegram_kill_switch", delta=float(pos.get("delta") or 0.5), chain_pub=oc_pub
            )
            closed_any = True
            if closed_row and closed_row.get("live_exit_pending"):
                details.append(f"{book_name}: live exit pending for {pos.get('side')} ({closed_row.get('error', 'retry queued')})")
            else:
                details.append(f"{book_name}: closed {pos.get('side')} scalp @ {px:.2f}")
        if scalp is not None and closed_any:
            scalp.invalidate_today()
        if not closed_any:
            details.append("no open scalp position")
        return "; ".join(details)

    def _default_status(self) -> str:
        from .watchdog import read_bot_heartbeat

        hb = read_bot_heartbeat() or {}
        age = round(max(0.0, time.time() - float(hb.get("ts") or 0.0)), 0) if hb.get("ts") else None
        kf = self._target_kill_file()
        free_gb = round(shutil.disk_usage(_cfg.BASE_DIR).free / (1024.0 ** 3), 1)
        return (
            f"NiftyBot status: mode={hb.get('mode', 'PAPER')}, hb_age={age if age is not None else 'n/a'}s, "
            f"kill={'ON' if kf.exists() else 'off'}, realised_today=Rs {hb.get('realised_today', 0):+,.0f}, "
            f"disk_free={free_gb}GB"
        )

    def poll_once(self) -> List[str]:
        """Fetch new Telegram updates and execute authorized `/kill`, `/flatten`, `/status`, or `/resume` commands."""
        if not self.enabled:
            return []
        url = f"https://api.telegram.org/bot{self.bot_token}/getUpdates"
        params = {"timeout": 0, "offset": self.last_update_id + 1 if self.last_update_id else 0}
        try:
            if self._get_fn is not None:
                resp = self._get_fn(url, params=params, timeout=6)
                payload = resp if isinstance(resp, dict) else resp.json()
            else:
                import requests

                r = requests.get(url, params=params, timeout=6)
                payload = r.json()
        except Exception as exc:
            log.debug("Telegram command poll skipped: %s", exc)
            return []

        updates = (payload or {}).get("result") or []
        if not self._initialized and self.last_update_id == 0 and updates and self._get_fn is None:
            # On cold start against live Telegram API, fast-forward past old historical messages
            self.last_update_id = max(int(u.get("update_id") or 0) for u in updates)
            self._initialized = True
            return []
        self._initialized = True

        handled: List[str] = []
        for upd in updates:
            uid = int(upd.get("update_id") or 0)
            if uid > self.last_update_id:
                self.last_update_id = uid
            msg = upd.get("message") or {}
            sender_chat = str((msg.get("chat") or {}).get("id") or "").strip()
            if sender_chat != self.chat_id:
                if sender_chat:
                    log.warning("Ignored Telegram command from unauthorized chat_id=%s", sender_chat)
                continue
            txt = str(msg.get("text") or "").strip().lower()
            cmd = txt.split()[0].split("@")[0] if txt else ""
            if cmd in ("/kill", "/flatten", "/panic", "/stop"):
                summary = self._flatten_fn() if self._flatten_fn is not None else self._default_flatten()
                self._reply(f"[CRITICAL] PHONE KILL SWITCH EXECUTED: {summary}")
                handled.append("kill")
            elif cmd == "/resume":
                kf = self._target_kill_file()
                kf.unlink(missing_ok=True)
                self._reply("[INFO] Kill switch cleared (/resume). New entries allowed.")
                handled.append("resume")
            elif cmd == "/status":
                st_txt = self._status_fn() if self._status_fn is not None else self._default_status()
                self._reply(f"[INFO] {st_txt}")
                handled.append("status")
        return handled


def run_paper_failure_drills(tmp_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Point 29: Practise failures safely in paper mode (isolated temp directory, zero real orders):
    1) Wi-Fi drop / stale feed > 15s -> trade blocked + hotspot alert fired.
    2) Frozen process > 60s market-hours heartbeat -> CRITICAL phone alert fired.
    3) Mid-trade crash/restart -> broker NFO INTRADAY position & SL-L reconciled automatically.
    4) Unreachable Mac -> phone `/kill` Telegram command arms KILL_SWITCH & flattens open scalp."""
    from .governance import s1_feed_gate
    from .live_scalp import LiveScalpProtectionAdapter
    from .worker_service import check_worker_heartbeat_health

    own_tmp = tmp_dir is None
    work_dir = Path(tempfile.mkdtemp()) if own_tmp else Path(tmp_dir)  # type: ignore[arg-type]
    work_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Dict[str, Any]] = {}
    try:
        now_open = datetime(2026, 11, 26, 10, 30, 0, tzinfo=_cfg.IST)

        # Drill 1: Wi-Fi drop -> feed stale > 15s blocks entries
        fg = s1_feed_gate(now_open, now_open.timestamp() - 22.0, "angel_ws", None, None, enforce_chain=True)
        results["1_wifi_drop_stale_feed"] = {
            "ok": not bool(fg.get("ok")),
            "detail": "; ".join(fg.get("reasons") or []),
        }

        # Drill 2: 60s heartbeat stall -> CRITICAL phone alert
        hb_path = work_dir / "drill_hb.json"
        hb_path.write_text(json.dumps({"pid": 999999, "mode": "PAPER", "status": "running", "ts": now_open.timestamp() - 65.0}))
        hb_alerts: List[Tuple[str, str]] = []
        hb_ok, hb_msg = check_worker_heartbeat_health(
            hb_path=hb_path,
            max_age_s=60.0,
            now_ts=now_open.timestamp(),
            notify_on_unhealthy=True,
            alert_fn=lambda m, lv: hb_alerts.append((lv, m)),
        )
        results["2_heartbeat_60s_alert"] = {
            "ok": (not hb_ok) and len(hb_alerts) == 1,
            "detail": hb_msg,
        }

        # Drill 3: Mid-trade restart -> startup broker reconciliation re-attaches / places SL-L
        class _DrillBroker:
            live = True
            placed_sl = 0

            def nfo_intraday_positions(self) -> List[Dict[str, Any]]:
                return [{"tradingsymbol": "NIFTY26NOV25000PE", "token": "54321", "qty": 65, "avg_price": 110.0, "ltp": 115.0, "product": "INTRADAY"}]

            def open_nfo_sl_orders(self) -> List[Dict[str, Any]]:
                return []

            def place_option_sl_limit(self, **kw: Any) -> Dict[str, Any]:
                self.placed_sl += 1
                return {"order_id": "SL-DRILL-1", "trigger_price": 82.0, "limit_price": 79.55, "qty": kw["qty"]}

        class _DummyDB:
            def __enter__(self) -> "_DummyDB":
                return self

            def __exit__(self, *args: Any) -> None:
                pass

            def event(self, *_args: Any) -> None:
                pass

        class _DummyPaper:
            pos: Optional[Dict[str, Any]] = None

        d_brk = _DrillBroker()
        adapter = LiveScalpProtectionAdapter(
            broker=d_brk,
            contract_resolver=lambda _p: {"tradingsymbol": "NIFTY26NOV25000PE", "token": "54321", "lot_size": 65},
            auth_check_fn=lambda: None,
            db_factory=_DummyDB,
        )
        d_paper = _DummyPaper()
        rec_res = adapter.reconcile_on_startup(d_paper, now=now_open)
        results["3_restart_broker_reconcile"] = {
            "ok": bool(rec_res.get("ok")) and d_brk.placed_sl == 1 and d_paper.pos is not None and d_paper.pos.get("sl_order_id") == "SL-DRILL-1",
            "detail": f"action={rec_res.get('action')}, sl_order_id={rec_res.get('sl_order_id')}",
        }

        # Drill 4: Phone Telegram `/kill` switch flattens & rejects unauthorized sender
        kf_drill = work_dir / "KILL_SWITCH"
        flattened_flag = {"called": False}
        replies: List[str] = []
        poller = TelegramCommandPoller(
            bot_token="drill-token",
            chat_id="777001",
            kill_file=kf_drill,
            get_fn=lambda _u, **_kw: {
                "result": [
                    {"update_id": 1, "message": {"chat": {"id": 999999}, "text": "/kill"}},
                    {"update_id": 2, "message": {"chat": {"id": 777001}, "text": "/kill"}},
                ]
            },
            post_fn=lambda _u, **kw: replies.append(str(kw.get("data", {}).get("text", ""))),
            flatten_fn=lambda: (flattened_flag.update(called=True), kf_drill.write_text("drill\n"), "flattened 1 lot")[2],
        )
        cmds = poller.poll_once()
        results["4_phone_telegram_kill_switch"] = {
            "ok": cmds == ["kill"] and flattened_flag["called"] and kf_drill.exists() and len(replies) == 1,
            "detail": replies[0] if replies else "no reply",
        }

        # Drill 5: Live exit ordering (cancel SL-L -> confirm cancel -> SELL -> confirm). Selling while the stop
        # still rests for the same quantity can over-sell into a naked short option if both fill.
        seq_log: List[str] = []

        class _ExitDrillBroker:
            live = True

            def __init__(self) -> None:
                self.sl_state = "trigger pending"

            def place_option_entry(self, **kw: Any) -> Dict[str, Any]:
                seq_log.append("buy_entry")
                return {"order_id": "BUY-D5", "qty": kw["qty"]}

            def place_option_sl_limit(self, **kw: Any) -> Dict[str, Any]:
                seq_log.append("place_sl")
                return {"order_id": "SL-D5", "trigger_price": 90.0, "limit_price": 87.3, "qty": kw["qty"]}

            def place_option_exit(self, **kw: Any) -> Dict[str, Any]:
                seq_log.append("sell_exit")
                return {"order_id": "SELL-D5", "qty": kw["qty"]}

            def cancel_option_sl_limit(self, _oid: str) -> bool:
                seq_log.append("cancel_sl")
                self.sl_state = "cancelled"
                return True

            def nfo_order_status(self, oid: str) -> Dict[str, Any]:
                if oid in ("BUY-D5", "SELL-D5"):
                    seq_log.append(f"confirm_{oid.lower()}")
                    return {"order_id": oid, "status": "complete", "filled_qty": 65, "avg_price": 112.0}
                return {"order_id": oid, "status": self.sl_state, "filled_qty": 0, "avg_price": 0.0}

        ex_brk = _ExitDrillBroker()
        ex_adp = LiveScalpProtectionAdapter(
            broker=ex_brk,
            contract_resolver=lambda _p: {"tradingsymbol": "NIFTY26NOV25000PE", "token": "54321", "lot_size": 65},
            auth_check_fn=lambda: None,
            db_factory=_DummyDB,
            sleep_fn=lambda _s: None,
        )
        pos_d5: Dict[str, Any] = {"kind": "signal", "side": "PUT", "sg": -1, "entry": 25000.0, "stop": 25020.0, "lots": 1, "premium": 100.0, "delta": 0.5}
        ex_adp.on_open(pos_d5)
        close_d5 = ex_adp.on_close(pos_d5, reason="profit_trail")
        results["5_exit_cancel_sl_then_sell"] = {
            "ok": bool(close_d5.get("ok")) and seq_log == [
                "buy_entry", "confirm_buy-d5", "place_sl", "cancel_sl", "sell_exit", "confirm_sell-d5"
            ],
            "detail": " -> ".join(seq_log),
        }
    finally:
        if own_tmp:
            shutil.rmtree(work_dir, ignore_errors=True)

    all_ok = all(v.get("ok") for v in results.values())
    return {"ok": all_ok, "drills": results}


__all__ = [
    "MAX_CLOCK_DRIFT_S",
    "MIN_FREE_DISK_BYTES",
    "TelegramCommandPoller",
    "check_mac_live_readiness",
    "disable_macos_app_nap",
    "format_mac_readiness_text",
    "rotate_and_prune_archives",
    "run_paper_failure_drills",
]
