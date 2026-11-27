"""Bot state, trade log and the risk manager.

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
from .execdb import *  # noqa: F401,F403
from .brokers import *  # noqa: F401,F403


# ---------------------------------------------------------------------------
# STATE
# ---------------------------------------------------------------------------


@dataclass
class Position:
    symbol: str
    qty: int
    entry: float
    entry_date: str
    stop_loss: float
    target: float
    breakeven_done: bool = False
    gtt_id: int | str | list | None = None   # Zerodha: one id, Angel: [sl_id, tgt_id]
    entry_order: str = ""          # internal order id (trading.db)
    expected_entry: float = 0.0    # price when the decision was made (for slippage)
    exit_order: str = ""           # broker id of a sell that is sent but not yet confirmed
    protected: bool = False        # broker confirmed the stop-loss/target GTTs are active
    exit_since: float = 0.0        # epoch seconds when the pending sell started
    pending_cancel_gtts: list = field(default_factory=list)  # superseded GTT IDs still awaiting confirmed cancel


@dataclass
class OptionPosition:
    kind: str          # CE or PE
    strike: float
    expiry: str        # ISO date
    lots: int
    qty: int
    entry: float
    entry_date: str
    target: float
    stop_loss: float
    source: str        # 'NSE' price or 'estimate'
    entry_order: str = ""
    entry_spot: float = 0.0   # Nifty at entry (underlying-based exits)
    short_strike: float | None = None
    structure: str = "SINGLE"
    long_entry: float = 0.0
    short_entry: float = 0.0

    @property
    def name(self) -> str:
        exp_s = f"{date.fromisoformat(self.expiry):%d%b%y}"
        if self.short_strike:
            return f"NIFTY {exp_s} {self.strike:.0f}/{self.short_strike:.0f} {self.kind}"
        return f"NIFTY {exp_s} {self.strike:.0f} {self.kind}"


class State:
    def __init__(self, path: Path | None = None):
        self.path = path or STATE_FILE
        self.positions: dict[str, Position] = {}
        self.options: dict[str, OptionPosition] = {}
        self.realised_today: float = 0.0
        self.trades_today: int = 0
        self.option_trades_today: int = 0
        self.exited_today: list[str] = []   # no re-entry in the same stock on the same day
        self.day: str = today_ist().isoformat()
        self.realised_total: float = 0.0
        self.load()

    def load(self):
        if self.path.exists():
            d = json.loads(self.path.read_text())
            self.positions = {k: Position(**v) for k, v in d.get("positions", {}).items()}
            self.options = {k: OptionPosition(**v) for k, v in d.get("options", {}).items()}
            self.realised_total = d.get("realised_total", 0.0)
            if d.get("day") == today_ist().isoformat():
                self.realised_today = d.get("realised_today", 0.0)
                self.trades_today = d.get("trades_today", 0)
                self.option_trades_today = d.get("option_trades_today", 0)
                self.exited_today = d.get("exited_today", [])

    def save(self):
        tmp = self.path.with_suffix(".tmp")   # atomic: never leave a half-written state file
        tmp.write_text(json.dumps({
            "positions": {k: asdict(v) for k, v in self.positions.items()},
            "options": {k: asdict(v) for k, v in self.options.items()},
            "realised_today": self.realised_today, "trades_today": self.trades_today,
            "option_trades_today": self.option_trades_today, "exited_today": self.exited_today,
            "realised_total": self.realised_total, "day": today_ist().isoformat(),
        }, indent=2))
        os.replace(tmp, self.path)

    def roll_day(self):
        today = today_ist().isoformat()
        if today != self.day:
            self.day, self.realised_today, self.trades_today = today, 0.0, 0
            self.option_trades_today, self.exited_today = 0, []


TRADE_COLS = ["symbol", "asset", "qty", "entry", "entry_date", "exit", "exit_time", "reason",
              "gross_pnl", "costs", "pnl", "pnl_pct", "entry_slippage", "exit_slippage",
              "entry_order", "exit_order"]


def log_trade(row: dict):
    """pnl = net of estimated charges. Older logs with other columns are kept aside."""
    if TRADE_LOG.exists():
        head = TRADE_LOG.read_text().split("\n", 1)[0].split(",")
        if head != TRADE_COLS:
            TRADE_LOG.rename(TRADE_LOG.with_name(f"{TRADE_LOG.stem}_old_{int(time.time())}.csv"))
    df = pd.DataFrame([{c: row.get(c, "") for c in TRADE_COLS}])
    df.to_csv(TRADE_LOG, mode="a", header=not TRADE_LOG.exists(), index=False)


# ---------------------------------------------------------------------------
# RISK MANAGER - every entry order needs its approval
# ---------------------------------------------------------------------------


@dataclass
class Approval:
    id: str
    asset: str
    symbol: str
    qty: int
    ok: bool
    reasons: list
    expires: float
    stop_price: float | None = None

    def valid_for(self, asset: str, symbol: str, qty: int) -> bool:
        return (self.ok and self.asset == asset and self.symbol == symbol
                and qty <= self.qty and time.time() < self.expires)


class RiskManager:
    """
    Central gatekeeper. Strategies ask approve(); Bot.execute() refuses any BUY
    without a valid, unexpired approval. Every decision is stored in trading.db.
    """
    LOCKABLE = ("Weekly loss limit", "Monthly loss limit", "Max drawdown")

    def __init__(self, bot: "Bot"):
        self.bot = bot

    def unrealized_by_asset(self) -> tuple[float, float]:
        """Return `(stock_unrealized_net, option_unrealized_net)` separately for accurate per-book P&L."""
        b, stk_tot, opt_tot = self.bot, 0.0, 0.0
        for p in b.state.positions.values():
            px = b.last_px.get(p.symbol, p.entry)
            stk_tot += (px - p.entry) * p.qty - trade_costs("stock", p.entry * p.qty, px * p.qty)
        for o in b.state.options.values():
            px = b.last_px.get(o.name, o.entry)
            if o.short_strike:
                est_c = 2.0 * trade_costs("option", o.entry * o.qty, px * o.qty)
            else:
                est_c = trade_costs("option", o.entry * o.qty, px * o.qty)
            opt_tot += (px - o.entry) * o.qty - est_c
        return float(stk_tot), float(opt_tot)

    def unrealized_net(self) -> float:
        """Open P&L after the charges it would cost to exit now."""
        s_u, o_u = self.unrealized_by_asset()
        return s_u + o_u

    def account_checks(self) -> list[tuple[str, bool, str]]:
        checks = risk_limit_checks(self.bot.state, self.unrealized_net())
        for n, ok, d in checks:
            if not ok and n in self.LOCKABLE and not RISK_LOCK_FILE.exists():
                RISK_LOCK_FILE.write_text(json.dumps({"time": datetime.now(IST).isoformat(timespec="seconds"),
                                                      "reason": f"{n}: {d}"}))
                self.bot.db.event("-", "RISK_LOCK", f"{n}: {d}")
                self.bot.alert(f"RISK LOCK: {n} breached ({d}). No new trades until you review "
                               "and run: python nifty50_bot.py resume", "CRITICAL")
        return checks

    def pending_entries(self) -> tuple[float, float]:
        """(value, risk) of entry orders sent but not finished - counted as exposure using planned stop."""
        val = risk = 0.0
        for o in self.bot.db.unresolved():
            if o["side"] == "BUY":
                left = (o["remaining_qty"] if o["remaining_qty"] is not None else o["qty"]) or 0
                px = float(o["expected_price"] or 0)
                val += left * px
                planned_stop = o.get("stop_price")
                if planned_stop is not None and float(planned_stop) > 0:
                    risk += left * max(0.0, px - float(planned_stop))
                else:
                    sl = CFG.options.premium_hard_stop_pct if o["asset"] == "option" else CFG.risk.stop_loss_pct
                    risk += left * px * sl / 100
        return val, risk

    def approve(self, asset: str, symbol: str, price: float, qty: int, stop: float) -> Approval:
        from . import governance as _gov
        from . import dashboard as _dash
        b, rc, st = self.bot, CFG.risk, self.bot.state
        # Perform ALL live broker/network calls BEFORE taking cross_process_risk_lock so exits never stall
        live_cash = b.available_funds(fresh=True) if (b.broker.live and asset == "stock") else None
        cap = b.effective_capital()

        try:
            with _gov.cross_process_risk_lock():
                reasons = [f"{n}: {d}" for n, ok, d in self.account_checks() if not ok]
                reasons += [f"startup check: {x}" for x in b.startup_blocks]
                if not b.reconcile_ok:
                    reasons.append("positions do not match broker")
                if b.broker.live and b.db.unresolved("live"):
                    reasons.append(f"{len(b.db.unresolved('live'))} order(s) with unresolved status")

                book_name = "swing_options" if asset == "option" else "swing_stocks"
                kill_chk = _gov.evaluate_book_kill_rules(book_name)
                if kill_chk.get("killed"):
                    reasons.extend(kill_chk.get("reasons") or [])

                new_value, new_risk = price * qty, max(0.0, price - stop) * qty
                per_trade = (CFG.options.max_risk_pct if asset == "option" else rc.risk_per_trade_pct)
                if cap <= 0:
                    reasons.append("capital unknown - broker funds could not be read")
                elif new_risk > cap * per_trade / 100 * 1.05:
                    reasons.append(f"trade risk Rs {new_risk:,.0f} > {per_trade}% of capital Rs {cap:,.0f}")
                if b.broker.live and asset == "stock":
                    if live_cash is None:
                        reasons.append("broker funds unavailable")
                    elif new_value > live_cash:
                        reasons.append(f"order value Rs {new_value:,.0f} > available cash Rs {live_cash:,.0f}")
                pv, pr = self.pending_entries()
                unresolved_oids = [str(o["id"]) for o in b.db.unresolved() if o.get("side") == "BUY"]
                excl_res: set[str] = set()
                if unresolved_oids:
                    ph = ",".join("?" * len(unresolved_oids))
                    rows_ev = b.db.con.execute(
                        f"SELECT detail FROM events WHERE event='RISK_APPROVAL' AND order_id IN ({ph})",
                        unresolved_oids,
                    ).fetchall()
                    excl_res = {str(r[0]) for r in rows_ev if r and r[0]}
                stk_u, opt_u = self.unrealized_by_asset()
                shared = _gov.RISK_BUDGET.exposure(
                    scalp_engine=getattr(_dash, "_ACTIVE_SCALP", None),
                    state=st,
                    swing_unrealized=stk_u + opt_u,
                    swing_stock_unrealized=stk_u,
                    swing_option_unrealized=opt_u,
                    pending_val=pv,
                    pending_risk=pr,
                    exclude_reservation_ids=excl_res,
                )
                if not shared.get("ledger_ok", True):
                    reasons.append("cross-book P&L unreadable: " + "; ".join(shared.get("ledger_errors") or []))
                open_risk = float(shared["open_risk_rs"])
                if open_risk + new_risk > cap * rc.max_open_risk_pct / 100:
                    reasons.append(f"total open risk across books would be Rs {open_risk + new_risk:,.0f} "
                                   f"(limit Rs {cap * rc.max_open_risk_pct / 100:,.0f})")
                used = float(shared["used_rs"])
                if used + new_value > cap * rc.max_capital_use_pct / 100:
                    reasons.append(f"capital in use across books would be Rs {used + new_value:,.0f} of Rs {cap:,.0f}")
                if asset == "stock":
                    sec = NIFTY50_SECTORS.get(symbol)
                    if sec:
                        sec_cnt = int((shared.get("sector_counts") or {}).get(sec, 0))
                        sec_used = float((shared.get("sector_used_rs") or {}).get(sec, 0.0))
                        max_sec_pos = int(getattr(rc, "max_sector_positions", 2))
                        max_sec_pct = float(getattr(rc, "max_sector_pct", 35.0))
                        if sec_cnt >= max_sec_pos:
                            reasons.append(f"sector cap: already holding {sec_cnt} {sec} stock(s)")
                        if cap > 0 and sec_used + new_value > cap * max_sec_pct / 100.0:
                            reasons.append(f"sector exposure in {sec} would be Rs {sec_used + new_value:,.0f} "
                                           f"(limit {max_sec_pct:.0f}% of capital)")
                    max_beta_pct = float(getattr(rc, "max_portfolio_beta_pct", 150.0))
                    if cap > 0 and abs(float(shared.get("net_beta_rs", 0.0)) + new_value) > cap * max_beta_pct / 100.0:
                        reasons.append(f"portfolio Nifty-beta exposure would exceed {max_beta_pct:.0f}% cap")
                    if len(st.positions) >= rc.max_open_positions:
                        reasons.append(f"already {len(st.positions)} open stock positions")
                    if st.trades_today >= rc.max_new_trades_per_day:
                        reasons.append("daily stock entry limit reached")
                else:
                    opt_prem = float(shared["option_prem_rs"])
                    opt_cap = cap * float(_gov.PROD_SCALP_CONFIG["portfolio_max_option_prem_pct"]) / 100.0
                    if opt_prem + new_value > opt_cap:
                        reasons.append(f"portfolio option premium Rs {opt_prem + new_value:,.0f} > Rs {opt_cap:,.0f}")
                    if st.options:
                        reasons.append("an option position is already open")
                    if st.option_trades_today >= rc.max_option_trades_per_day:
                        reasons.append("daily option entry limit reached")
                a = Approval(uuid.uuid4().hex[:10], asset, symbol, qty, not reasons, reasons,
                             time.time() + 60, stop_price=float(stop))
                _gov.RISK_BUDGET.record_decision("swing_" + asset, symbol, a.ok, new_risk, new_value)
                b.db.con.execute("BEGIN IMMEDIATE")
                try:
                    b.db.con.execute("INSERT INTO risk_checks VALUES (?,?,?,?,?,?,?)",
                                     (datetime.now(IST).isoformat(timespec="seconds"), a.id, asset, symbol, qty,
                                      int(a.ok), "; ".join(reasons) or "approved"))
                    b.db.con.execute("COMMIT")
                except Exception:
                    b.db.con.execute("ROLLBACK")
                    raise
                if a.ok:
                    opt_dir = ("CALL" if " CE" in symbol or symbol.endswith("CE") else
                               "PUT" if " PE" in symbol or symbol.endswith("PE") else "") if asset == "option" else ""
                    _gov.write_risk_reservation(
                        a.id, book=book_name, asset=asset, symbol=symbol, qty=qty,
                        value_rs=new_value, risk_rs=new_risk, direction=opt_dir, ttl_s=60.0,
                    )
                return a
        except _gov.RiskLockTimeoutError as exc:
            aid_err = uuid.uuid4().hex[:10]
            return Approval(aid_err, asset, symbol, qty, False, [str(exc)], time.time() + 5, stop_price=float(stop))


__all__ = [_k for _k in list(globals()) if not _k.startswith("__")]
