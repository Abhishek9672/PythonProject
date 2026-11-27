"""Logging (with credential masking).

Part of the niftybot package - every module sees every name, exactly as when this
was one file (see niftybot/__init__.py)."""
from __future__ import annotations

from .config import *  # noqa: F401,F403


# ---------------------------------------------------------------------------
# LOGGING
# ---------------------------------------------------------------------------

from logging.handlers import RotatingFileHandler  # noqa: E402

SECRET_ENV_KEYS = ("ANGEL_API_KEY", "ANGEL_PIN", "ANGEL_TOTP_SECRET", "ANGEL_CLIENT_CODE",
                   "KITE_API_KEY", "KITE_ACCESS_TOKEN", "TELEGRAM_BOT_TOKEN")


def redact(text: str) -> str:
    for k in SECRET_ENV_KEYS:
        v = os.getenv(k)
        if v and len(v) >= 4:
            text = text.replace(v, "***")
    return text


class RedactingFormatter(logging.Formatter):
    """Masks credentials in the FULL output - message, arguments and any traceback."""

    def format(self, record):
        return redact(super().format(record))


class _JsonFormatter(logging.Formatter):
    def format(self, r):
        d = {"ts": datetime.fromtimestamp(r.created, IST).isoformat(timespec="seconds"),
             "level": r.levelname, "msg": r.getMessage()}
        if r.exc_info:
            d["exc"] = self.formatException(r.exc_info)
        return redact(json.dumps(d))


_FMT = "%(asctime)s | %(levelname)-7s | %(message)s"
log = logging.getLogger("nifty50_bot")
log.setLevel(logging.INFO)
log.propagate = False
_console = logging.StreamHandler(sys.stdout)
_console.setFormatter(RedactingFormatter(_FMT))
log.addHandler(_console)


def setup_file_logging(text_path: Path, json_path: Path):
    """(Re)attach rotating file logs - called again with live paths in live mode."""
    for h in list(log.handlers):
        if isinstance(h, RotatingFileHandler):
            log.removeHandler(h)
            h.close()
    th = RotatingFileHandler(text_path, maxBytes=5_000_000, backupCount=5)
    th.setFormatter(RedactingFormatter(_FMT))
    jh = RotatingFileHandler(json_path, maxBytes=5_000_000, backupCount=5)
    jh.setFormatter(_JsonFormatter())
    log.addHandler(th)
    log.addHandler(jh)


setup_file_logging(LOG_FILE, JSON_LOG_FILE)


__all__ = [_k for _k in list(globals()) if not _k.startswith("__")]
