import { fmtRs, pnlCls } from "../gates";
import type { DayLockState } from "../types";

/** One-line view of today's money, shown at the top of every desk. Tap it to open the Today desk. */
export function DayLockBar({ lock, onOpen }: { lock: DayLockState | null | undefined; onOpen?: () => void }) {
  if (!lock || !lock.settings) return null;
  const s = lock.settings;
  const net = lock.net_rs ?? 0;
  const tone = lock.halted ? "stopped" : lock.locked ? "locked" : !lock.pnl_ok && lock.source === "broker" ? "unknown" : "open";
  const status = !s.enabled
    ? "Lock off"
    : lock.halted
      ? "Stopped for today"
      : lock.paused_until
        ? `Paused to ${lock.paused_until.slice(11, 16)}`
        : lock.locked
          ? "Profit locked"
          : tone === "unknown"
            ? "Angel P&L unavailable"
            : "Trading";
  const pct = s.target_rs > 0 ? Math.max(0, Math.min(100, (net / s.target_rs) * 100)) : 0;
  return (
    <button type="button" className={`dlb ${tone}`} onClick={onOpen} data-testid="day-lock-bar"
      title={lock.reason || "Today's money and the day profit lock"}>
      <span className="dlb-net tabular">
        <span className="dlb-k">Today</span>
        <strong className={pnlCls(net)}>{lock.net_rs == null ? "—" : fmtRs(net)}</strong>
      </span>
      <span className="dlb-track" aria-hidden="true">
        <span className="dlb-fill" style={{ width: `${pct}%` }} />
      </span>
      <span className="dlb-k tabular">
        {lock.locked && lock.floor_rs != null
          ? `₹${Math.round(lock.floor_rs).toLocaleString("en-IN")} kept`
          : `goal ₹${Math.round(s.target_rs).toLocaleString("en-IN")}`}
      </span>
      <span className="dlb-k tabular">
        {lock.risk_budget_rs == null ? "" : `risk left ₹${Math.round(lock.risk_budget_rs).toLocaleString("en-IN")}`}
      </span>
      <span className={`dlb-status ${tone}`}>{status}</span>
    </button>
  );
}
