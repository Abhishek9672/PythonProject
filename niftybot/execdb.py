"""Execution database and alerts.

Part of the niftybot package - every module sees every name, exactly as when this
was one file (see niftybot/__init__.py)."""
from __future__ import annotations

from .config import *  # noqa: F401,F403
from .logs import *  # noqa: F401,F403
from .indicators import *  # noqa: F401,F403
from .data import *  # noqa: F401,F403
from .signals import *  # noqa: F401,F403
from .options import *  # noqa: F401,F403
from .sizing import *  # noqa: F401,F403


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
SCHEMA_VERSION = 4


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
        if ver < SCHEMA_VERSION:
            self.con.execute("INSERT OR REPLACE INTO meta VALUES('schema_version', ?)", (str(SCHEMA_VERSION),))
            self.event("-", "SCHEMA_MIGRATED", f"{ver} -> {SCHEMA_VERSION}")

    def __del__(self):
        try:
            self.con.close()
        except Exception as e:
            log.debug("ExecDB close during GC failed: %s", e)

    @staticmethod
    def _now():
        return datetime.now(IST).isoformat(timespec="seconds")

    @staticmethod
    def _hash(prev, ts, oid, ev, det) -> str:
        return hashlib.sha256("|".join(str(x) for x in (prev, ts, oid, ev, det)).encode()).hexdigest()

    def last_hash(self) -> str:
        r = self.con.execute("SELECT hash FROM events ORDER BY seq DESC LIMIT 1").fetchone()
        return (r[0] if r and r[0] else "GENESIS")

    def event(self, order_id: str, event: str, detail: str = ""):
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


__all__ = [_k for _k in list(globals()) if not _k.startswith("__")]
