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
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from . import config as _cfg
from .history5m import AngelData, angel_totp
from .live_scalp import create_live_scalp_adapter
from .logs import log

EXEC_MODE_FILE = _cfg.BASE_DIR / "execution_mode.json"
ENV_FILE = _cfg.BASE_DIR.parent / ".env"
_MODE_LOCK = threading.Lock()

_RUNTIME_EXEC: Dict[str, Any] = {
    "mode": "paper",  # "shadow" | "paper" | "angel_live"
    "live_lots": 5,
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


_SAFE_ENV_VALUE = re.compile(r"^[A-Za-z0-9._:,\-=+/*]{1,128}$")   # Base32 '=' & '*' wildcard allowed; no quotes/newlines


def save_angel_credentials(
    api_key: Optional[str] = None,
    client_code: Optional[str] = None,
    pin: Optional[str] = None,
    totp_secret: Optional[str] = None,
    static_ip: Optional[str] = None,
) -> Dict[str, Any]:
    """Persist provided Angel One SmartAPI keys into local gitignored `.env` (chmod 0600) and `os.environ`."""
    updates: Dict[str, str] = {}
    bad = [k for k, v in (("api_key", api_key), ("client_code", client_code), ("pin", pin),
                          ("totp_secret", totp_secret), ("static_ip", static_ip))
           if v is not None and str(v).strip() and not _SAFE_ENV_VALUE.match(str(v).strip())]
    if bad:
        ok_now, missing_now = angel_credentials_present()
        return {"saved": [], "configured": ok_now, "missing": missing_now,
                "error": "Invalid characters in: " + ", ".join(bad) + " (letters, digits and . _ - : , only)"}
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
    adp = getattr(getattr(scalp_engine, "paper", None), "live_adapter", None)
    mirror_on = (
        bool(getattr(adp, "mirror_practice", False))
        if adp is not None
        else bool(_RUNTIME_EXEC.get("mirror_practice", True))
    )
    return {
        "mode": mode,
        "live_lots": int(_RUNTIME_EXEC.get("live_lots") or 1),
        "mirror_practice": mirror_on,
        "configured": ok_env,
        "missing": missing,
        "angel_verified": bool(_RUNTIME_EXEC.get("angel_verified")) or has_live_adapter,
        "client_code_masked": _mask_client(c_code),
        "static_ip": str(os.getenv("ANGEL_STATIC_IP") or "").strip(),
        "available_cash_rs": _RUNTIME_EXEC.get("available_cash_rs"),
        "last_error": str(_RUNTIME_EXEC.get("last_error") or ""),
        "order_stream": _order_stream_status(scalp_engine),
        "live_evidence": live_evidence_check(scalp_engine, max_age_s=300.0)[1],   # display only: cached
        "playbook_learning": _playbook_learning_status(),
    }


_LEARNER_CACHE: Dict[str, Any] = {"t": 0.0, "res": None}


def _playbook_learning_status() -> Dict[str, Any]:
    now_t = time.time()
    if _LEARNER_CACHE["res"] is not None and (now_t - float(_LEARNER_CACHE["t"])) < 15.0:
        return dict(_LEARNER_CACHE["res"])
    try:
        from .live_scalp import summarize_playbook_learning
        from .scalp_engine import ScalpPaper

        res = summarize_playbook_learning(ScalpPaper.trades())
        _LEARNER_CACHE.update(t=now_t, res=res)
        return dict(res)
    except Exception as exc:
        log.debug("Playbook learning status unavailable: %s", exc)
        return {"trades_analyzed": 0, "playbooks": {}, "midday": {"trades": 0, "guarded": False}}


def _order_stream_status(scalp_engine: Any) -> Dict[str, Any] | None:
    adp = getattr(getattr(scalp_engine, "paper", None), "live_adapter", None)
    stream = getattr(getattr(adp, "broker", None), "order_stream", None)
    return stream.status() if stream is not None and hasattr(stream, "status") else None


_EVIDENCE_CACHE: Dict[str, Any] = {"t": 0.0, "res": None}


def live_evidence_check(scalp_engine: Any = None, max_age_s: float = 60.0) -> Tuple[bool, Dict[str, Any]]:
    """Has the frozen scalp spec PROVEN an edge in forward (post-freeze) trading? Uses the strategy's own strict
    go-live gate (100+ trades, DSR >= 0.95, 95% CI > 0). Live option scalping is refused until it passes."""
    if not getattr(_cfg.CFG.safety, "require_forward_edge_for_live", True):
        return True, {"ok": True, "disabled": True,
                      "why": "Evidence gate DISABLED in config (CFG.safety.require_forward_edge_for_live = False)"}
    now_t = time.time()
    if _EVIDENCE_CACHE["res"] is not None and now_t - float(_EVIDENCE_CACHE["t"]) < max_age_s:
        res = _EVIDENCE_CACHE["res"]
        return bool(res["ok"]), dict(res)
    try:
        from .scalp_engine import ScalpPaper
        from .scalp_pipeline import get_spec_freeze_status, is_spec_frozen

        frozen, meta = is_spec_frozen()
        if not frozen or not meta:
            res = {"ok": False, "why": "No frozen scalp spec: freeze a validated spec and collect forward trades first"}
        else:
            M = getattr(scalp_engine, "M", None) or {"tf": meta.get("tf")}
            st = get_spec_freeze_status(M, ScalpPaper.trades())
            gate = st.get("forward_gate") or {}
            if not st.get("spec_matches", False):
                res = {"ok": False, "why": "Active strategy code does not match the frozen spec - forward record is void"}
            else:
                res = {
                    "ok": bool(gate.get("ok")),
                    "why": str(gate.get("why") or "forward gate not evaluated"),
                    "trades": gate.get("trades"), "min_trades": gate.get("min_trades"),
                    "dsr_prob": gate.get("dsr_prob"), "min_dsr_prob": gate.get("min_dsr_prob"),
                    "ci95_pts": gate.get("ci95_pts"), "spec_id": meta.get("spec_id"),
                }
    except Exception as exc:
        log.warning("Live evidence check failed (%s) - treating as NOT proven", exc)
        res = {"ok": False, "why": f"evidence check failed: {exc}"}
    _EVIDENCE_CACHE.update(t=now_t, res=res)
    return bool(res["ok"]), dict(res)


def _detach_live_adapter(scalp_engine: Any) -> None:
    """Stop the old live adapter's broker resources (order-update socket) before it is replaced or removed."""
    old = getattr(getattr(scalp_engine, "paper", None), "live_adapter", None)
    if old is not None and hasattr(old, "close"):
        old.close()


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
                    "override_day": _RUNTIME_EXEC.get("override_day", ""),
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
    evidence_fn: Any = None,
    allow_pilot_override: bool = False,
    write_confirm: bool = True,
) -> Tuple[int, Dict[str, Any]]:
    """Switch live runtime between `shadow`, `paper`, and `angel_live` safely without restarting the server.
    `write_confirm` is True only for a person's switch in the dashboard: that switch is today's live confirmation.
    A restart never writes it (see `restore_execution_mode_state`)."""
    mode = str(target_mode or "").strip().lower()
    if mode not in ("shadow", "paper", "angel_live"):
        return 400, {"error": f"Unknown execution mode {target_mode!r}; expected shadow, paper, or angel_live"}

    lots_clamped = max(1, min(10, int(live_lots or 1)))
    with _MODE_LOCK:
        # Guard: never detach live_adapter while an Angel One live broker position is still open!
        if mode in ("shadow", "paper") and scalp_engine is not None:
            for bk_obj in (getattr(scalp_engine, "paper", None), getattr(scalp_engine, "practice", None)):
                p_cur = getattr(bk_obj, "pos", None)
                if p_cur and (p_cur.get("live_opened") or p_cur.get("live_entry_unknown") or p_cur.get("sl_order_id")):
                    return 409, {
                        "error": "Flatten your open Angel One live position first before switching back to Paper/Shadow."
                    }

        if mode == "shadow":
            if scalp_engine is not None:
                _detach_live_adapter(scalp_engine)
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
                _detach_live_adapter(scalp_engine)
                with scalp_engine.lock:
                    scalp_engine.shadow_only = False
                    scalp_engine.paper.shadow_only = False
                    scalp_engine.practice.shadow_only = False
                    scalp_engine.paper.live_adapter = None
                    scalp_engine.practice.live_adapter = None
            practice_cfg["on"] = True
            practice_cfg["mode"] = "discovery"
            if not _cfg.is_test_runner():
                try:
                    (_cfg.BASE_DIR / "practice_mode.json").write_text(
                        json.dumps({"on": True, "mode": "discovery", "paper_lots": int(practice_cfg.get("paper_lots") or 5)})
                    )
                except OSError as exc_pm:
                    log.warning("Could not persist practice_mode.json: %s", exc_pm)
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

        ev_ok, ev = (evidence_fn or (lambda eng: live_evidence_check(eng, max_age_s=0.0)))(scalp_engine)   # always fresh
        if not ev_ok and allow_pilot_override and write_confirm:
            _RUNTIME_EXEC["override_day"] = str(_cfg.today_ist())   # a person chose to trade without the evidence today
        if not ev_ok and not allow_pilot_override:
            return 409, {
                "error": "Live refused - the strategy has not proven an edge in forward testing yet: " + str(ev.get("why")),
                "evidence": ev,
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
            from .worker_service import verify_live_worker_authorization, write_live_confirm_token

            if write_confirm and not _cfg.is_test_runner():
                write_live_confirm_token(data_dir=_cfg.BASE_DIR, today=_cfg.today_ist())

            def _ui_mac_readiness(data_dir: Any = None, env: Any = None, broker: Any = None) -> Dict[str, Any]:
                from .mac_guard import check_mac_live_readiness

                rep = check_mac_live_readiness(data_dir=data_dir, env=env, broker=broker)
                hard_keys = {"internet_up", "clock_synced", "broker_logged_in", "disk_space_ok", "docker_macos"}
                failed_all = list(rep.get("failed") or [])
                hard_failed = [k for k in failed_all if k in hard_keys]
                soft_failed = [k for k in failed_all if k not in hard_keys]
                if soft_failed:
                    log.warning("[ANGEL LIVE] Interactive UI Mac advisories (non-blocking): %s", soft_failed)
                return {**rep, "ok": len(hard_failed) == 0, "failed": hard_failed}

            def _ui_live_auth(brk: Any = None) -> None:
                verify_live_worker_authorization(
                    live=True, auto=False, mac_readiness_fn=_ui_mac_readiness, broker=brk,
                )

            factory = adapter_factory or (
                lambda: create_live_scalp_adapter(
                    broker_name="angel",
                    pilot_max_lots=lots_clamped,
                    auth_check_fn=_ui_live_auth,
                    allow_raise=True,
                )
            )
            adapter = factory()
            adapter.mirror_practice = bool(mirror_practice)
            if scalp_engine is not None:
                rec = adapter.reconcile_on_startup(
                    scalp_engine.paper,
                    lot_size=_cfg.CFG.options.lot_size,
                    spot_fn=lambda: getattr(scalp_engine, "last_px", None),
                )
                log.info("[ANGEL LIVE] Runtime reconciliation on mode switch: %s", rec)
                _detach_live_adapter(scalp_engine)
                with scalp_engine.lock:
                    scalp_engine.shadow_only = False
                    scalp_engine.paper.shadow_only = False
                    scalp_engine.practice.shadow_only = False
                    scalp_engine.paper.live_adapter = adapter
                    scalp_engine.practice.live_adapter = adapter if mirror_practice else None
            practice_cfg["on"] = True
            if mirror_practice:
                practice_cfg["mode"] = "discovery"
                if not _cfg.is_test_runner():
                    try:
                        (_cfg.BASE_DIR / "practice_mode.json").write_text(
                            json.dumps({"on": True, "mode": "discovery", "paper_lots": int(practice_cfg.get("paper_lots") or 5)})
                        )
                    except OSError as exc_pm:
                        log.warning("Could not persist practice_mode.json: %s", exc_pm)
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
            auto_lbl = f" · 8-Playbook Auto-Trades ON ({lots_clamped}L Learner)" if mirror_practice else ""
            return 200, {
                "ok": True,
                "note": f"LIVE on Angel One ({_mask_client(c_code)}) · Max {lots_clamped}L NFO INTRADAY + SL-L{auto_lbl}",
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


def restore_execution_mode_state(
    scalp_engine: Any,
    practice_cfg: Dict[str, Any],
    *,
    adapter_factory: Any = None,
) -> Dict[str, Any]:
    """Re-apply the saved execution mode at startup.
    If saved mode is `angel_live`, attempt to auto-connect Angel One Live; on any error,
    record `last_error` for the UI popup and fall back safely to `paper` mode."""
    try:
        saved = json.loads(EXEC_MODE_FILE.read_text()) if EXEC_MODE_FILE.exists() else {}
    except Exception as exc:
        log.warning("Could not read execution_mode.json (%s) - starting in paper mode", exc)
        saved = {}
    want = str(saved.get("mode") or "paper")
    _RUNTIME_EXEC["live_lots"] = max(1, min(10, int(saved.get("live_lots") or 1)))
    if "mirror_practice" in saved:
        _RUNTIME_EXEC["mirror_practice"] = bool(saved["mirror_practice"])
    _RUNTIME_EXEC["override_day"] = str(saved.get("override_day") or "")
    prev_practice_on = practice_cfg.get("on")

    if want == "angel_live" and os.environ.get("ANGEL_AUTOCONNECT_LIVE", "1").strip() == "0":
        # Safety switch for servers/CI: a saved "angel_live" must never silently place real orders after a restart.
        log.warning("Saved mode is angel_live but ANGEL_AUTOCONNECT_LIVE=0 - staying in PAPER (switch to live by hand).")
        _RUNTIME_EXEC["last_error"] = "Live auto-connect is disabled on this machine (ANGEL_AUTOCONNECT_LIVE=0) - started in PAPER."
        switch_execution_mode("paper", scalp_engine, practice_cfg)
        if prev_practice_on is not None:
            practice_cfg["on"] = bool(prev_practice_on)
        return {"saved_mode": want, "restored_mode": "paper", "code": 200, "note": "live auto-connect disabled"}

    today_s = str(_cfg.today_ist())
    confirmed_today = (Path(_cfg.BASE_DIR) / f"LIVE_CONFIRMED_{today_s}").exists()
    if want == "angel_live" and not confirmed_today and not _cfg.is_test_runner():
        # A restart must never start real-money trading on its own: live resumes only on a day a person already
        # switched to live in the dashboard (that switch writes today's LIVE_CONFIRMED file).
        log.warning("Saved mode is angel_live but live was not confirmed today - starting in PAPER.")
        _RUNTIME_EXEC["last_error"] = "Live trading needs your confirmation each day - switch to Angel live in the dashboard."
        switch_execution_mode("paper", scalp_engine, practice_cfg)
        if prev_practice_on is not None:
            practice_cfg["on"] = bool(prev_practice_on)
        return {"saved_mode": want, "restored_mode": "paper", "code": 200, "note": "live not confirmed today"}

    if want == "angel_live":
        code, out = switch_execution_mode(
            "angel_live",
            scalp_engine,
            practice_cfg,
            confirm_live=True,
            live_lots=_RUNTIME_EXEC["live_lots"],
            mirror_practice=_RUNTIME_EXEC["mirror_practice"],
            # The evidence gate is skipped after a restart only if a person chose to skip it today.
            allow_pilot_override=_RUNTIME_EXEC.get("override_day") == today_s,
            adapter_factory=adapter_factory,
            write_confirm=False,
        )
        if code == 200:
            log.info("Auto-connected Angel One LIVE on startup: %s", out.get("note"))
            return {"saved_mode": want, "restored_mode": "angel_live", "code": 200, "note": out.get("note")}
        err_msg = str(out.get("error") or f"Angel One auto-connect failed (HTTP {code})")
        log.warning("Angel One auto-connect on startup failed (%s) - falling back to PAPER mode.", err_msg)
        p_code, p_out = switch_execution_mode("paper", scalp_engine, practice_cfg)
        if prev_practice_on is not None:
            practice_cfg["on"] = bool(prev_practice_on)
        _RUNTIME_EXEC["last_error"] = f"Auto-connect failed: {err_msg}"
        return {
            "saved_mode": want,
            "restored_mode": "paper",
            "code": p_code,
            "note": p_out.get("note"),
            "error": _RUNTIME_EXEC["last_error"],
        }

    target = "paper"
    code, out = switch_execution_mode(target, scalp_engine, practice_cfg)
    if prev_practice_on is not None:
        practice_cfg["on"] = bool(prev_practice_on)   # keep the user's saved practice on/off choice
    return {"saved_mode": want, "restored_mode": target, "code": code, "note": out.get("note")}

