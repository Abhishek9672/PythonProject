"""Execution database and alerts."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

from .config import DB_FILE, IST, today_ist
from .logs import log

# ---------------------------------------------------------------------------
# EXECUTION DATABASE (every order intent, broker response and state change)
# ---------------------------------------------------------------------------


ORDER_STATES = ["CREATED", "SUBMITTED", "OPEN", "PARTIALLY_FILLED", "COMPLETE",
                "CANCEL_PENDING", "CANCELLED", "REJECTED", "FAILED", "UNKNOWN"]
TERMINAL_STATES = {"COMPLETE", "CANCELLED", "REJECTED", "FAILED"}
UNRESOLVED_STATES = ("CREATED", "SUBMITTED", "OPEN", "PARTIALLY_FILLED", "CANCEL_PENDING", "UNKNOWN")
ALLOWED_TRANSITIONS = {
    "CREATED": {"SUBMITTED", "COMPLETE", "FAILED", "REJECTED", "UNKNOWN"},   # COMPLETE = paper fill
    "SUBMITTED": {"OPEN", "PARTIALLY_FILLED", "COMPLETE", "CANCEL_PENDING", "CANCELLED",
                  "REJECTED", "FAILED", "UNKNOWN"},
    "OPEN": {"PARTIALLY_FILLED", "COMPLETE", "CANCEL_PENDING", "CANCELLED", "REJECTED", "UNKNOWN"},
    "PARTIALLY_FILLED": {"PARTIALLY_FILLED", "COMPLETE", "CANCEL_PENDING", "CANCELLED", "UNKNOWN"},
    "CANCEL_PENDING": {"CANCEL_PENDING", "CANCELLED", "COMPLETE", "UNKNOWN"},
    "UNKNOWN": set(ORDER_STATES),            # resolved later from the broker's records
}
SCHEMA_VERSION = 6
SCALP_EXTRA_SCHEMA_COLS: tuple[tuple[str, str], ...] = (
    ("vwap_dist_atr", "REAL"),
    ("entry_iv", "REAL"),
    ("iv_chg", "REAL"),
    ("peak_opt_pts", "REAL"),
    ("peak_rs", "REAL"),
    ("capture_pct", "REAL"),
    ("trigger", "TEXT"),
)


class ExecDB:
    """
    SQLite = the authoritative execution record.
    orders: one row per order with its current state. events: append-only audit trail
    (database triggers refuse UPDATE/DELETE). Illegal state changes are refused and logged.
    """

    def __init__(self, path: Path | None = None):
        self.path = path or DB_FILE
        self.con = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        self.con.execute("PRAGMA journal_mode=WAL")
        self.con.executescript("""
        CREATE TABLE IF NOT EXISTS orders(
            id TEXT PRIMARY KEY, created TEXT, mode TEXT, asset TEXT, symbol TEXT, side TEXT,
            qty INTEGER, expected_price REAL, limit_price REAL, purpose TEXT,
            broker_order_id TEXT, status TEXT, filled_qty INTEGER DEFAULT 0, avg_price REAL,
            updated TEXT, note TEXT);
        CREATE TABLE IF NOT EXISTS events(
            seq INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, order_id TEXT, event TEXT, detail TEXT);
        CREATE TRIGGER IF NOT EXISTS events_no_update BEFORE UPDATE ON events
            BEGIN SELECT RAISE(ABORT, 'events are append-only'); END;
        CREATE TRIGGER IF NOT EXISTS events_no_delete BEFORE DELETE ON events
            BEGIN SELECT RAISE(ABORT, 'events are append-only'); END;
        CREATE TABLE IF NOT EXISTS risk_checks(
            ts TEXT, approval_id TEXT, asset TEXT, symbol TEXT, qty INTEGER, ok INTEGER, detail TEXT);
        CREATE TABLE IF NOT EXISTS snapshots(ts TEXT, kind TEXT, data TEXT);
        CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE IF NOT EXISTS scalp_trades(
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            kind TEXT, side TEXT, entry_time TEXT, entry REAL, target REAL, stop REAL, exit_by TEXT,
            exit_time TEXT, exit REAL, reason TEXT, nifty_pts REAL, option_pts REAL, rs_lot REAL,
            regime TEXT, ev REAL, lots REAL, premium REAL, used REAL, rs REAL, config_id TEXT,
            quality_score REAL, fill_ratio REAL, slippage_pts REAL, spread_pts REAL, valid INTEGER,
            vwap_dist_atr REAL, entry_iv REAL, iv_chg REAL, peak_opt_pts REAL, peak_rs REAL, capture_pct REAL
        );
        CREATE TABLE IF NOT EXISTS scalp_trades_archive(
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            kind TEXT, side TEXT, entry_time TEXT, entry REAL, target REAL, stop REAL, exit_by TEXT,
            exit_time TEXT, exit REAL, reason TEXT, nifty_pts REAL, option_pts REAL, rs_lot REAL,
            regime TEXT, ev REAL, lots REAL, premium REAL, used REAL, rs REAL, config_id TEXT,
            quality_score REAL, fill_ratio REAL, slippage_pts REAL, spread_pts REAL, valid INTEGER,
            vwap_dist_atr REAL, entry_iv REAL, iv_chg REAL, peak_opt_pts REAL, peak_rs REAL, capture_pct REAL,
            archived_at TEXT
        );
        CREATE TABLE IF NOT EXISTS scalp_open_pos(
            slot TEXT PRIMARY KEY, pos_json TEXT, unrealised_rs REAL, ts REAL
        );
        """)
        self._migrate()

    def _migrate(self):
        row = self.con.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
        ver = int(row[0]) if row else 1
        if ver < 2:
            cols = {r[1] for r in self.con.execute("PRAGMA table_info(orders)")}
            for col, typ in (("remaining_qty", "INTEGER"), ("tracked_qty", "INTEGER DEFAULT 0")):
                if col not in cols:
                    self.con.execute(f"ALTER TABLE orders ADD COLUMN {col} {typ}")
            self.con.execute("UPDATE orders SET status='CREATED' WHERE status='INTENT'")
            self.con.execute("UPDATE orders SET status='CANCELLED' WHERE status='PARTIAL'")
        if ver < 3:
            cols = {r[1] for r in self.con.execute("PRAGMA table_info(orders)")}
            if "tag" not in cols:
                self.con.execute("ALTER TABLE orders ADD COLUMN tag TEXT")
            ecols = {r[1] for r in self.con.execute("PRAGMA table_info(events)")}
            # hash-chain every audit event (one-time rewrite, triggers lifted only for this)
            self.con.execute("DROP TRIGGER IF EXISTS events_no_update")
            self.con.execute("DROP TRIGGER IF EXISTS events_no_delete")
            for col in ("prev_hash", "hash"):
                if col not in ecols:
                    self.con.execute(f"ALTER TABLE events ADD COLUMN {col} TEXT")
            prev = "GENESIS"
            for seq, ts, oid, ev, det in self.con.execute(
                    "SELECT seq, ts, order_id, event, detail FROM events ORDER BY seq").fetchall():
                h = self._hash(prev, ts, oid, ev, det)
                self.con.execute("UPDATE events SET prev_hash=?, hash=? WHERE seq=?", (prev, h, seq))
                prev = h
            self.con.executescript("""
            CREATE TRIGGER IF NOT EXISTS events_no_update BEFORE UPDATE ON events
                BEGIN SELECT RAISE(ABORT, 'events are append-only'); END;
            CREATE TRIGGER IF NOT EXISTS events_no_delete BEFORE DELETE ON events
                BEGIN SELECT RAISE(ABORT, 'events are append-only'); END;
            """)
        if ver < 4:
            cols = {r[1] for r in self.con.execute("PRAGMA table_info(orders)")}
            if "stop_price" not in cols:
                self.con.execute("ALTER TABLE orders ADD COLUMN stop_price REAL")
        for tbl_name in ("scalp_trades", "scalp_trades_archive"):
            existing_sc = {r[1] for r in self.con.execute(f"PRAGMA table_info({tbl_name})")}
            for col_n, col_t in SCALP_EXTRA_SCHEMA_COLS:
                if col_n not in existing_sc:
                    self.con.execute(f"ALTER TABLE {tbl_name} ADD COLUMN {col_n} {col_t}")
        if ver < SCHEMA_VERSION:
            self.con.execute("INSERT OR REPLACE INTO meta VALUES('schema_version', ?)", (str(SCHEMA_VERSION),))
            self.event("-", "SCHEMA_MIGRATED", f"{ver} -> {SCHEMA_VERSION}")

    def close(self) -> None:
        try:
            self.con.close()
        except Exception as e:
            log.debug("ExecDB close failed: %s", e)

    def __enter__(self) -> ExecDB:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self):
        self.close()

    @staticmethod
    def _now():
        return datetime.now(IST).isoformat(timespec="seconds")

    @staticmethod
    def _hash(prev, ts, oid, ev, det) -> str:
        return hashlib.sha256("|".join(str(x) for x in (prev, ts, oid, ev, det)).encode()).hexdigest()

    def last_hash(self) -> str:
        r = self.con.execute("SELECT hash FROM events ORDER BY seq DESC LIMIT 1").fetchone()
        return (r[0] if r and r[0] else "GENESIS")

    def event(self, order_id: str, event: str, detail: object = ""):
        ts, det = self._now(), str(detail)[:2000]
        prev = self.last_hash()
        self.con.execute("INSERT INTO events(ts, order_id, event, detail, prev_hash, hash) VALUES (?,?,?,?,?,?)",
                         (ts, order_id, event, det, prev, self._hash(prev, ts, order_id, event, det)))

    def verify_chain(self) -> tuple[bool, str]:
        """Recompute the hash chain. Any edited, deleted or inserted event breaks it."""
        prev, n = "GENESIS", 0
        for seq, ts, oid, ev, det, ph, h in self.con.execute(
                "SELECT seq, ts, order_id, event, detail, prev_hash, hash FROM events ORDER BY seq"):
            if ph != prev or h != self._hash(prev, ts, oid, ev, det):
                return False, f"chain broken at event #{seq} ({ev})"
            prev, n = h, n + 1
        return True, f"{n} events verified, head {prev[:16]}"

    def snapshot(self, kind: str, data):
        self.con.execute("INSERT INTO snapshots VALUES (?,?,?)",
                         (self._now(), kind, json.dumps(data, default=str)[:20000]))

    def last_snapshot(self, kind: str):
        r = self.con.execute("SELECT ts, data FROM snapshots WHERE kind=? ORDER BY rowid DESC LIMIT 1",
                             (kind,)).fetchone()
        return (r[0], json.loads(r[1])) if r else (None, None)

    def new_order(self, mode, asset, symbol, side, qty, expected, purpose,
                  stop_price: float | None = None) -> str:
        oid = uuid.uuid4().hex[:12]
        self.con.execute("INSERT INTO orders(id, created, mode, asset, symbol, side, qty, expected_price,"
                         " purpose, status, remaining_qty, updated, tag, stop_price) "
                         "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                         (oid, self._now(), mode, asset, symbol, side, qty, expected, purpose,
                          "CREATED", qty, self._now(), oid, stop_price))
        self.event(oid, "CREATED", f"{side} {qty} {symbol} @~{expected:.2f} ({purpose})")
        return oid

    def update(self, oid: str, **f):
        if not f:
            return
        cur = self.get(oid)
        if cur and "status" in f and f["status"] != cur["status"]:
            if cur["status"] in TERMINAL_STATES or \
                    f["status"] not in ALLOWED_TRANSITIONS.get(cur["status"], set()):
                self.event(oid, "ILLEGAL_TRANSITION_REFUSED", f"{cur['status']} -> {f['status']}")
                log.error("Order %s: refused illegal state change %s -> %s", oid, cur["status"], f["status"])
                f.pop("status")
        if cur and "filled_qty" in f and f["filled_qty"] is not None:
            f["remaining_qty"] = max(0, int(cur["qty"]) - int(f["filled_qty"]))
        if not f:
            return
        f["updated"] = self._now()
        cols = ", ".join(f"{k}=?" for k in f)
        self.con.execute(f"UPDATE orders SET {cols} WHERE id=?", (*f.values(), oid))
        self.event(oid, f"UPDATE {f.get('status', '')}".strip(),
                   json.dumps({k: v for k, v in f.items() if k != "updated"}, default=str))

    def get(self, oid: str) -> dict | None:
        cur = self.con.execute("SELECT * FROM orders WHERE id=?", (oid,))
        row = cur.fetchone()
        return dict(zip([c[0] for c in cur.description], row)) if row else None

    def by_broker_id(self, boid: str) -> dict | None:
        cur = self.con.execute("SELECT * FROM orders WHERE broker_order_id=? ORDER BY created DESC", (boid,))
        row = cur.fetchone()
        return dict(zip([c[0] for c in cur.description], row)) if row else None

    def known_broker_ids(self) -> set[str]:
        return {r[0] for r in self.con.execute(
            "SELECT broker_order_id FROM orders WHERE broker_order_id IS NOT NULL")}

    def unresolved(self, mode: str | None = None) -> list[dict]:
        q = f"SELECT * FROM orders WHERE status IN ({','.join('?' * len(UNRESOLVED_STATES))})"
        args = list(UNRESOLVED_STATES)
        if mode:
            q += " AND mode=?"
            args.append(mode)
        cur = self.con.execute(q, args)
        cols = [c[0] for c in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]

    def backup(self, folder: Path, keep: int = 30) -> Path:
        folder.mkdir(exist_ok=True)
        dest = folder / f"{self.path.stem}_{today_ist().isoformat()}.db"
        with sqlite3.connect(dest) as out:
            self.con.backup(out)
        for old in sorted(folder.glob(f"{self.path.stem}_*.db"))[:-keep]:
            old.unlink()
        return dest

    # ---- Transactional Scalp Trade & Open Position Store (Item #43) ----
    def get_meta(self, key: str) -> str | None:
        r = self.con.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return str(r[0]) if r and r[0] is not None else None

    def set_meta(self, key: str, value: str) -> None:
        self.con.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (key, value))

    def insert_scalp_trade(self, row: dict, cols: list[str], csv_mtime_ns: int | None = None) -> None:
        placeholders = ",".join("?" * len(cols))
        col_list = ",".join(cols)
        vals = tuple(None if row.get(c) == "" else row.get(c) for c in cols)
        self.con.execute("BEGIN IMMEDIATE")
        try:
            self.con.execute(f"INSERT INTO scalp_trades({col_list}) VALUES ({placeholders})", vals)
            if csv_mtime_ns is not None:
                self.con.execute(
                    "INSERT OR REPLACE INTO meta(key, value) VALUES ('scalp_trades_csv_mtime', ?)",
                    (str(csv_mtime_ns),),
                )
            self.con.execute("COMMIT")
        except Exception:
            self.con.execute("ROLLBACK")
            raise

    def replace_scalp_trades(self, rows: list[dict], cols: list[str], csv_mtime_ns: int | None = None) -> None:
        placeholders = ",".join("?" * len(cols))
        col_list = ",".join(cols)
        self.con.execute("BEGIN IMMEDIATE")
        try:
            self.con.execute("DELETE FROM scalp_trades")
            if rows:
                batch = [tuple(None if r.get(c) == "" else r.get(c) for c in cols) for r in rows]
                self.con.executemany(f"INSERT INTO scalp_trades({col_list}) VALUES ({placeholders})", batch)
            if csv_mtime_ns is not None:
                self.con.execute(
                    "INSERT OR REPLACE INTO meta(key, value) VALUES ('scalp_trades_csv_mtime', ?)",
                    (str(csv_mtime_ns),),
                )
            self.con.execute("COMMIT")
        except Exception:
            self.con.execute("ROLLBACK")
            raise

    def fetch_scalp_trades(self, cols: list[str]) -> list[dict]:
        col_list = ",".join(cols)
        cur = self.con.execute(f"SELECT {col_list} FROM scalp_trades ORDER BY seq ASC")
        return [dict(zip(cols, r)) for r in cur.fetchall()]

    def archive_invalid_manual_scalp_trades(self, cols: list[str], archived_at: str) -> tuple[int, int]:
        """Point 20: Move off-hours `valid == 0` manual rows from `scalp_trades` into `scalp_trades_archive`."""
        col_list = ",".join(cols)
        self.con.execute("BEGIN IMMEDIATE")
        try:
            rows = self.con.execute(
                f"SELECT {col_list} FROM scalp_trades WHERE kind='manual' AND COALESCE(valid, 1) = 0 ORDER BY seq ASC"
            ).fetchall()
            archived_n = len(rows)
            if archived_n > 0:
                arch_cols = f"{col_list},archived_at"
                placeholders = ",".join("?" * (len(cols) + 1))
                batch = [(*r, archived_at) for r in rows]
                self.con.executemany(
                    f"INSERT INTO scalp_trades_archive({arch_cols}) VALUES ({placeholders})", batch
                )
                self.con.execute("DELETE FROM scalp_trades WHERE kind='manual' AND COALESCE(valid, 1) = 0")
            kept_row = self.con.execute("SELECT COUNT(*) FROM scalp_trades").fetchone()
            kept_n = int(kept_row[0]) if kept_row else 0
            self.con.execute("COMMIT")
            return archived_n, kept_n
        except Exception:
            self.con.execute("ROLLBACK")
            raise

    def fetch_archived_scalp_trades(self, cols: list[str]) -> list[dict]:
        arch_cols = [*cols, "archived_at"]
        col_list = ",".join(arch_cols)
        cur = self.con.execute(f"SELECT {col_list} FROM scalp_trades_archive ORDER BY seq ASC")
        return [dict(zip(arch_cols, r)) for r in cur.fetchall()]

    def upsert_scalp_open_pos(
        self, pos: dict | None, unrealised_rs: float = 0.0, ts: float | None = None, file_mtime_ns: int | None = None
    ) -> None:
        use_ts = float(ts if ts is not None else time.time())
        self.con.execute("BEGIN IMMEDIATE")
        try:
            if pos is None:
                self.con.execute("DELETE FROM scalp_open_pos WHERE slot='exec'")
            else:
                self.con.execute(
                    "INSERT OR REPLACE INTO scalp_open_pos(slot, pos_json, unrealised_rs, ts) VALUES ('exec', ?, ?, ?)",
                    (json.dumps(pos, default=str), round(float(unrealised_rs), 2), use_ts),
                )
            self.con.execute("COMMIT")
        except Exception:
            self.con.execute("ROLLBACK")
            raise

    def fetch_scalp_open_pos(self) -> dict | None:
        r = self.con.execute(
            "SELECT pos_json, unrealised_rs, ts FROM scalp_open_pos WHERE slot='exec'"
        ).fetchone()
        if not r or not r[0]:
            return None
        return {"pos": json.loads(r[0]), "unrealised_rs": float(r[1] or 0.0), "ts": float(r[2] or 0.0)}


# ---------------------------------------------------------------------------
# ALERTS (log + Mac notification + optional Telegram)
# ---------------------------------------------------------------------------


class Alerter:
    """
    Telegram: set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID (create a bot with @BotFather).
    Mac pop-up notifications are on by default (set NOTIFY_MAC=0 to turn off).
    """

    def __init__(self):
        self.recent: dict[str, float] = {}

    def __call__(self, msg: str, level: str = "INFO"):
        getattr(log, "warning" if level != "INFO" else "info")("ALERT: %s", msg)
        if time.time() - self.recent.get(msg, 0) < 600:   # same alert at most every 10 min
            return
        self.recent[msg] = time.time()
        if sys.platform == "darwin" and os.getenv("NOTIFY_MAC", "1") != "0":
            try:
                # message passed as an argument, never spliced into AppleScript source
                subprocess.run(["osascript", "-e", "on run argv",
                                "-e", "display notification (item 1 of argv) with title (item 2 of argv)",
                                "-e", "end run", msg[:200], f"Nifty bot {level}"],
                               timeout=5, capture_output=True)
            except Exception as e:
                log.warning("macOS notification delivery failed: %s", e)
        tok, chat = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
        if tok and chat:
            try:
                import requests
                requests.post(f"https://api.telegram.org/bot{tok}/sendMessage",
                              data={"chat_id": chat, "text": f"[{level}] {msg}"}, timeout=10)
            except Exception as e:
                log.warning("Telegram alert failed: %s", e)
        webhook = os.getenv("NIFTYBOT_WEBHOOK_URL")
        if webhook:
            try:
                import requests
                requests.post(webhook, json={"level": level, "text": msg}, timeout=8)
            except Exception as e:
                log.warning("Webhook alert failed: %s", e)


class HoldingsUnavailable(Exception):
    """The broker did not return a usable holdings/positions answer - never treat as 'zero shares'."""


class OrderStatusUnknown(Exception):
    """We cannot tell whether an order reached the broker - never resubmit blindly."""


class RiskViolation(Exception):
    """An order tried to go out without a valid Risk Manager approval."""


STOP_REQUESTED = threading.Event()   # set by SIGTERM/SIGINT; the loop exits at a safe point


class PendingExit(Exception):
    """A sell order was sent but is not confirmed filled yet."""

    def __init__(self, broker_order_id: str):
        super().__init__(broker_order_id)
        self.broker_order_id = broker_order_id
