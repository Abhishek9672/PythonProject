"""Logging with credential masking (explicit-import module)."""
from __future__ import annotations

import json
import logging
import os
import re
import sys
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Tuple

from .config import IST, JSON_LOG_FILE, LOG_FILE

SECRET_ENV_KEYS: Tuple[str, ...] = (
    "ANGEL_API_KEY",
    "ANGEL_PIN",
    "ANGEL_TOTP_SECRET",
    "ANGEL_CLIENT_CODE",
    "KITE_API_KEY",
    "KITE_ACCESS_TOKEN",
    "TELEGRAM_BOT_TOKEN",
)


def redact(text: str) -> str:
    for k in SECRET_ENV_KEYS:
        v = os.getenv(k)
        if v and len(v) >= 4:
            text = text.replace(v, "***")
    # ANGEL_APPS="Name=API_KEY@ip,ip;..." - mask every per-app API key too
    for part in re.split(r"[;=@,\s]+", os.getenv("ANGEL_APPS") or ""):
        if len(part) >= 6 and not re.fullmatch(r"[0-9.]+", part) and "=" not in part:
            if any(c.isdigit() for c in part) and any(c.isalpha() for c in part):
                text = text.replace(part, "***")
    return text


class RedactingFormatter(logging.Formatter):
    """Masks credentials in the FULL output - message, arguments and any traceback."""

    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record))


class _JsonFormatter(logging.Formatter):
    def format(self, r: logging.LogRecord) -> str:
        d = {
            "ts": datetime.fromtimestamp(r.created, IST).isoformat(timespec="seconds"),
            "level": r.levelname,
            "msg": r.getMessage(),
        }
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


def setup_file_logging(text_path: Path, json_path: Path) -> None:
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

__all__ = [
    "RedactingFormatter",
    "SECRET_ENV_KEYS",
    "log",
    "redact",
    "setup_file_logging",
]
