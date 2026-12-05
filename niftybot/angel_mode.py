"""Runtime Angel One SmartAPI connection, TOTP session test, and 3-way execution mode switch:
1. `shadow`     - Zero-capital observation telemetry (no Paper Lab or real orders)
2. `paper`      - Simulated 5-lot Paper Lab + Paper Signals on live NSE / Angel One feeds
3. `angel_live` - Paper + Real NFO INTRADAY orders & STOPLOSS_LIMIT protection via Angel One SmartAPI

Follows Angel One's official Python SmartAPI flow:
  SmartConnect(api_key) -> pyotp.TOTP(totp_secret).now() -> generateSession(client_code, pin, totp) -> placeOrder(order_params)
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from . import config as _cfg
from .brokers import create_live_scalp_adapter
from .history5m import AngelData, angel_totp
from .logs import log

EXEC_MODE_FILE = _cfg.BASE_DIR / "execution_mode.json"
ENV_FILE = _cfg.BASE_DIR.parent / ".env"
_MODE_LOCK = threading.Lock()

_RUNTIME_EXEC: Dict[str, Any] = {
    "mode": "paper",  # "shadow" | "paper" | "angel_live"
    "live_lots": 1,
    "mirror_practice": True,
    "angel_verified": False,
    "client_code": "",
    "available_cash_rs": None,
    "last_verified_ts": 0.0,
    "last_error": "",
}


def _mask_client(code: str) -> str:
    s = (code or "").strip()
    if len(s) <= 3:
        return "***" if s else ""
    return f"{s[:2]}***{s[-2:]}"


def angel_credentials_present() -> Tuple[bool, list[str]]:
    keys = ("ANGEL_API_KEY", "ANGEL_CLIENT_CODE", "ANGEL_PIN", "ANGEL_TOTP_SECRET")
    missing = [k for k in keys if not (os.getenv(k) or "").strip()]
    return len(missing) == 0, missing


def save_angel_credentials(
    api_key: Optional[str] = None,
    client_code: Optional[str] = None,
    pin: Optional[str] = None,
    totp_secret: Optional[str] = None,
    static_ip: Optional[str] = None,
) -> Dict[str, Any]:
    """Persist provided Angel One SmartAPI keys into local gitignored `.env` (chmod 0600) and `os.environ`."""
    updates: Dict[str, str] = {}
    mapping = {
        "ANGEL_API_KEY": api_key,
        "ANGEL_CLIENT_CODE": client_code,
        "ANGEL_PIN": pin,
        "ANGEL_TOTP_SECRET": totp_secret,
        "ANGEL_STATIC_IP": static_ip,
    }
    for env_k, raw_v in mapping.items():
        if raw_v is not None and str(raw_v).strip() != "":
            clean_v = str(raw_v).strip()
            updates[env_k] = clean_v
            os.environ[env_k] = clean_v

    if updates and not _cfg.is_test_runner():
        existing_lines: list[str] = []
        if ENV_FILE.exists():
            existing_lines = ENV_FILE.read_text().splitlines()
        seen: set[str] = set()
        out_lines: list[str] = []
        for line in existing_lines:
            stripped = line.strip()
            replaced = False
            for k, v in updates.items():
                if stripped.startswith(f"{k}=") or stripped.startswith(f"export {k}="):
                    out_lines.append(f'{k}="{v}"')
                    seen.add(k)
                    replaced = True
                    break
            if not replaced:
                out_lines.append(line)
        for k, v in updates.items():
            if k not in seen:
                out_lines.append(f'{k}="{v}"')
        ENV_FILE.write_text("\n".join(out_lines) + "\n")
        try:
            os.chmod(ENV_FILE, 0o600)
        except OSError:
            pass

    ok, missing = angel_credentials_present()
    return {"saved": list(updates.keys()), "configured": ok, "missing": missing}


def verify_angel_smartapi_session(wire_feeds: bool = True) -> Tuple[bool, Dict[str, Any]]:
    """Run Angel One SmartAPI TOTP session handshake (`SmartConnect` + `pyotp` + `generateSession` + `rmsLimit`)."""
    ok_env, missing = angel_credentials_present()
    if not ok_env:
        msg = "Enter Angel One credentials first: " + ", ".join(missing)
        _RUNTIME_EXEC["last_error"] = msg
        return False, {"ok": False, "error": msg, "missing": missing}

    try:
        from SmartApi import SmartConnect
    except ImportError as exc:
        msg = f"SmartAPI package missing ({exc}). Run: pip install smartapi-python pyotp"
        _RUNTIME_EXEC["last_error"] = msg
        return False, {"ok": False, "error": msg}

    api_key = str(os.getenv("ANGEL_API_KEY") or "").strip()
    client_code = str(os.getenv("ANGEL_CLIENT_CODE") or "").strip()
    pin = str(os.getenv("ANGEL_PIN") or "").strip()
    totp_secret = str(os.getenv("ANGEL_TOTP_SECRET") or "").strip()

    try:
        totp_code = angel_totp(totp_secret)
        smart_api = SmartConnect(api_key=api_key)
        session_data = smart_api.generateSession(client_code, pin, totp_code)
        if not session_data or not session_data.get("status"):
            err_msg = (session_data or {}).get("message") or "Angel One login rejected"
            _RUNTIME_EXEC["angel_verified"] = False
            _RUNTIME_EXEC["last_error"] = str(err_msg)
            return False, {"ok": False, "error": f"Angel One login failed: {err_msg}"}

        s_data = session_data.get("data") or {}
        avail_cash: Optional[float] = None
        try:
            rms = smart_api.rmsLimit()
            r_data = (rms or {}).get("data") or {}
            raw_cash = r_data.get("availablecash") if r_data.get("availablecash") is not None else r_data.get("net")
            if raw_cash is not None:
                avail_cash = round(float(raw_cash), 2)
        except Exception as exc_rms:
            log.info("Angel One rmsLimit check skipped: %s", exc_rms)

        _RUNTIME_EXEC.update(
            angel_verified=True,
            client_code=client_code,
            available_cash_rs=avail_cash,
            last_verified_ts=time.time(),
            last_error="",
        )

        if wire_feeds and not _cfg.is_test_runner():
            try:
                import nifty50_bot as _nb

                ang_feed = AngelData()
                if getattr(_nb, "_ACTIVE_CHAIN", None) is not None:
                    _nb._ACTIVE_CHAIN.angel = ang_feed
                if getattr(_nb, "_ACTIVE_FLOW", None) is not None:
                    _nb._ACTIVE_FLOW.angel = ang_feed
                if getattr(_nb, "_ACTIVE_LIVEFEED", None) is not None and _nb._ACTIVE_LIVEFEED.angel is None:
                    _nb._ACTIVE_LIVEFEED.angel = ang_feed
            except Exception as exc_w:
                log.info("Angel feed hot-wire note: %s", exc_w)

        return True, {
            "ok": True,
            "client_code": _mask_client(client_code),
            "jwt_present": bool(s_data.get("jwtToken")),
            "feed_token_present": bool(s_data.get("feedToken")),
            "available_cash_rs": avail_cash,
            "message": f"Connected to Angel One ({_mask_client(client_code)})",
        }
    except Exception as exc:
        err_s = str(exc)
        _RUNTIME_EXEC["angel_verified"] = False
        _RUNTIME_EXEC["last_error"] = err_s
        return False, {"ok": False, "error": err_s}


def get_angel_execution_status(scalp_engine: Any = None) -> Dict[str, Any]:
    """Current 3-way execution mode (`shadow` | `paper` | `angel_live`) and masked Angel One SmartAPI state."""
    ok_env, missing = angel_credentials_present()
    c_code = str(os.getenv("ANGEL_CLIENT_CODE") or _RUNTIME_EXEC.get("client_code") or "").strip()
    has_live_adapter = bool(
        scalp_engine is not None
        and getattr(getattr(scalp_engine, "paper", None), "live_adapter", None) is not None
    )
    mode = str(_RUNTIME_EXEC.get("mode") or "paper")
    if has_live_adapter:
        mode = "angel_live"
    elif scalp_engine is not None and bool(getattr(scalp_engine, "shadow_only", False)):
        mode = "shadow"
    return {
        "mode": mode,
        "live_lots": int(_RUNTIME_EXEC.get("live_lots") or 1),
        "mirror_practice": bool(_RUNTIME_EXEC.get("mirror_practice", True)),
        "configured": ok_env,
        "missing": missing,
        "angel_verified": bool(_RUNTIME_EXEC.get("angel_verified")) or has_live_adapter,
        "client_code_masked": _mask_client(c_code),
        "static_ip": str(os.getenv("ANGEL_STATIC_IP") or "").strip(),
        "available_cash_rs": _RUNTIME_EXEC.get("available_cash_rs"),
        "last_error": str(_RUNTIME_EXEC.get("last_error") or ""),
    }


def _persist_exec_mode_state() -> None:
    if _cfg.is_test_runner():
        return
    try:
        EXEC_MODE_FILE.write_text(
            json.dumps(
                {
                    "mode": _RUNTIME_EXEC["mode"],
                    "live_lots": _RUNTIME_EXEC["live_lots"],
                    "mirror_practice": _RUNTIME_EXEC["mirror_practice"],
                },
                indent=2,
            )
            + "\n"
        )
    except Exception as exc:
        log.info("Could not save execution_mode.json: %s", exc)


def switch_execution_mode(
    target_mode: str,
    scalp_engine: Any,
    practice_cfg: Dict[str, Any],
    live_lots: int = 1,
    mirror_practice: bool = True,
    confirm_live: bool = False,
    adapter_factory: Any = None,
) -> Tuple[int, Dict[str, Any]]:
    """Switch live runtime between `shadow`, `paper`, and `angel_live` safely without restarting the server."""
    mode = str(target_mode or "").strip().lower()
    if mode not in ("shadow", "paper", "angel_live"):
        return 400, {"error": f"Unknown execution mode {target_mode!r}; expected shadow, paper, or angel_live"}

    lots_clamped = max(1, min(10, int(live_lots or 1)))
    with _MODE_LOCK:
        # Guard: never detach live_adapter while an Angel One live broker position is still open!
        if mode in ("shadow", "paper") and scalp_engine is not None:
            for bk_obj in (getattr(scalp_engine, "paper", None), getattr(scalp_engine, "practice", None)):
                p_cur = getattr(bk_obj, "pos", None)
                if p_cur and (p_cur.get("live_opened") or p_cur.get("sl_order_id")):
                    return 409, {
                        "error": "Flatten your open Angel One live position first before switching back to Paper/Shadow."
                    }

        if mode == "shadow":
            if scalp_engine is not None:
                with scalp_engine.lock:
                    scalp_engine.shadow_only = True
                    scalp_engine.paper.shadow_only = True
                    scalp_engine.practice.shadow_only = True
                    scalp_engine.paper.live_adapter = None
                    scalp_engine.practice.live_adapter = None
            practice_cfg["on"] = False
            _RUNTIME_EXEC.update(mode="shadow")
            _persist_exec_mode_state()
            return 200, {
                "ok": True,
                "note": "Switched to SHADOW mode (zero orders · signal telemetry only)",
                "execution": get_angel_execution_status(scalp_engine),
            }

        if mode == "paper":
            if scalp_engine is not None:
                with scalp_engine.lock:
                    scalp_engine.shadow_only = False
                    scalp_engine.paper.shadow_only = False
                    scalp_engine.practice.shadow_only = False
                    scalp_engine.paper.live_adapter = None
                    scalp_engine.practice.live_adapter = None
            practice_cfg["on"] = True
            if practice_cfg.get("mode") not in ("discovery", "sniper", "model", "trend"):
                practice_cfg["mode"] = "discovery"
            _RUNTIME_EXEC.update(mode="paper")
            _persist_exec_mode_state()
            return 200, {
                "ok": True,
                "note": f"Switched to PAPER mode ({practice_cfg.get('paper_lots', 5)} lots simulated)",
                "execution": get_angel_execution_status(scalp_engine),
            }

        # mode == "angel_live"
        if not confirm_live:
            return 428, {
                "error": "Confirmation required to route real NFO orders to Angel One.",
                "execution": get_angel_execution_status(scalp_engine),
            }

        ok_env, missing = angel_credentials_present()
        if not ok_env and adapter_factory is None:
            return 409, {
                "error": "Configure Angel One SmartAPI credentials first: " + ", ".join(missing),
                "missing": missing,
                "execution": get_angel_execution_status(scalp_engine),
            }

        try:
            def _ui_live_auth_check() -> None:
                if getattr(_cfg.CFG.safety, "without_broker_stop", "block") != "block":
                    raise PermissionError("CFG.safety.without_broker_stop must be 'block' for live orders.")
                try:
                    from .mac_guard import check_mac_live_readiness
                    mac_rep = check_mac_live_readiness(data_dir=_cfg.BASE_DIR, env=os.environ)
                    if not mac_rep.get("ok"):
                        log.warning("[ANGEL LIVE] Non-blocking Mac readiness notice: %s", mac_rep.get("failed"))
                except Exception:
                    pass

            if not _cfg.is_test_runner():
                try:
                    conf_f = _cfg.BASE_DIR / f"LIVE_CONFIRMED_{_cfg.today_ist().isoformat()}"
                    conf_f.write_text(f"UI_CONFIRMED {_cfg.today_ist().isoformat()}\n")
                except OSError:
                    pass

            factory = adapter_factory or (
                lambda: create_live_scalp_adapter(
                    broker_name="angel",
                    pilot_max_lots=lots_clamped,
                    auth_check_fn=_ui_live_auth_check,
                    allow_raise=True,
                )
            )
            adapter = factory()
            adapter.mirror_practice = bool(mirror_practice)
            if scalp_engine is not None:
                rec = adapter.reconcile_on_startup(
                    scalp_engine.paper,
                    lot_size=_cfg.CFG.options.lot_size,
                )
                log.info("[ANGEL LIVE] Runtime reconciliation on mode switch: %s", rec)
                with scalp_engine.lock:
                    scalp_engine.shadow_only = False
                    scalp_engine.paper.shadow_only = False
                    scalp_engine.practice.shadow_only = False
                    scalp_engine.paper.live_adapter = adapter
                    scalp_engine.practice.live_adapter = adapter if mirror_practice else None
            practice_cfg["on"] = True
            c_code = str(os.getenv("ANGEL_CLIENT_CODE") or "").strip()
            _RUNTIME_EXEC.update(
                mode="angel_live",
                live_lots=lots_clamped,
                mirror_practice=bool(mirror_practice),
                angel_verified=True,
                client_code=c_code,
                last_verified_ts=time.time(),
                last_error="",
            )
            _persist_exec_mode_state()
            return 200, {
                "ok": True,
                "note": f"LIVE on Angel One ({_mask_client(c_code)}) · Max {lots_clamped}L NFO INTRADAY + SL-L active",
                "execution": get_angel_execution_status(scalp_engine),
            }
        except Exception as exc:
            err_txt = str(exc)
            _RUNTIME_EXEC["last_error"] = err_txt
            log.warning("Angel One live switch refused: %s", err_txt)
            return 409, {
                "error": err_txt,
                "execution": get_angel_execution_status(scalp_engine),
            }
