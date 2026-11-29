import { fmtRs, fmtSgn, pnlCls, type GateCheckResult } from "../gates";
import type { ArmedOrder, ScalpPosition, ScalpReading, ScalpState } from "../types";
import { ContextFilterCard } from "./ContextFilterCard";

interface ScalpTicketProps {
  D: ScalpState | null | undefined;
  R: ScalpReading | null;
  C: ScalpReading | null;
  P: ScalpPosition | null;
  M: ScalpState["model"];
  edgeProven: boolean;
  gates: GateCheckResult;
  armed: ArmedOrder | null;
  cancelArm: () => void;
  nowMs: number;
  armManual: (side: "CALL" | "PUT") => Promise<void>;
  confirmManual: () => Promise<void>;
  scalpAct: (payload: Record<string, unknown>, okMsg?: string) => Promise<void>;
}

export function ScalpTicket({
  D,
  R,
  C,
  P,
  M,
  edgeProven,
  gates,
  armed,
  cancelArm,
  nowMs,
  armManual,
  confirmManual,
  scalpAct,
}: ScalpTicketProps) {
  const peakRs = P ? (P.peak_net_rs ?? P.rs) : 0;
  const stopCapRs = P ? Math.round(Math.max(2000, (P.risk_rs || 0) * 1.15)) : 2000;
  const armRs = P
    ? Math.round(Math.max(400, (P.atr_pts ?? 10) * (P.delta ?? 0.5) * 65 * Math.max(1, P.lots || 1)))
    : 650;
  const trailArmed = Boolean(P && (P.scaled_trailed || P.rupee_trailed || peakRs >= armRs));
  const givebackRatio = peakRs >= armRs * 3 ? 0.2 : peakRs >= armRs * 2 ? 0.3 : 0.4;
  const lockedFloorRs = P
    ? P.profit_floor_opt != null
      ? Math.round(P.profit_floor_opt * 65 * Math.max(1, P.lots || 1))
      : trailArmed
        ? Math.round(P.scaled_trailed || !P.rupee_trailed ? peakRs * (1 - givebackRatio) : peakRs - 2000)
        : -stopCapRs
    : -2000;
  const gaugeSpan = Math.max(1000, stopCapRs + Math.max(armRs * 2, peakRs));
  const trailGaugePct = P
    ? Math.min(100, Math.max(4, Math.round(((P.rs + stopCapRs) / gaugeSpan) * 100)))
    : 0;

  return (
    <section className="card">
      <div className="sec-bar">
        <span className="sec-title">Scalp Execution Ticket</span>
        <span className={`chip ${edgeProven ? "ok" : "warn"}`}>
          {edgeProven ? "Edge proven" : "Shadow mode"}
        </span>
      </div>

      <div className="ticket-pad">
        <div className="sig-box">
          <div>
            <div className="mut" style={{ fontSize: 11.5, fontWeight: 600 }}>
              {D?.open ? `Live Bar · ${C?.bar || "—"}` : `Last Session Close · ${C?.bar || "—"}`}
            </div>
            <div
              className={`sig-big ${
                C?.signal === "BUY CALL" ? "up" : C?.signal === "BUY PUT" ? "down" : ""
              }`}
            >
              {!M?.ok ? "Calibrating…" : D?.drift?.shadow_active ? "Shadow Wait" : C?.signal || "Wait"}
            </div>
            <div className="mut tabular" style={{ fontSize: 12 }}>
              {R
                ? `${R.best} Live EV ${fmtSgn(R.ev_live ?? R.ev_best, 2)}p (${fmtRs(R.ev_rs_lot)}/lot)`
                : M?.reason || "Training…"}
            </div>
          </div>
          <div className="conv-badge tabular">
            <div className="mut" style={{ fontSize: 10.5, fontWeight: 600 }}>Conviction</div>
            <div style={{ fontSize: 18, fontWeight: 850 }}>{R?.conviction ?? 50}%</div>
          </div>
        </div>

        {R?.quality && (
          <div className="tabular" style={{ fontSize: 12 }}>
            <div style={{ display: "flex", justifyContent: "space-between" }}>
              <span className="mut">Entry Quality (min {R.quality.min_score})</span>
              <span className={R.quality.ok ? "up" : "warn"} style={{ fontWeight: 700 }}>{R.quality.score} / 100</span>
            </div>
            {R.quote?.bid && (
              <div className="mut" style={{ fontSize: 11.5, marginTop: 3 }}>
                ATM {R.quote.strike} {R.quote.leg} · Bid ₹{R.quote.bid} / Ask ₹{R.quote.ask} · Spread {R.quote.spread_pts}p
              </div>
            )}
          </div>
        )}

        <ContextFilterCard context={D?.context} />

        <div className="gate-grid" id="ticketGates">
          {gates.list.map((g) => (
            <span
              key={g.id}
              title={g.reason}
              className={`gate-pill ${g.ok ? "ok" : g.blocks_manual === false ? "warn" : "bad"}`}
            >
              {g.ok ? "✓ " : g.blocks_manual === false ? "⚡ " : "✗ "}
              {g.label}
            </span>
          ))}
        </div>

        {!gates.canArm && gates.blockReason && (
          <div className="why-note" data-testid="ticket-block-reason">
            <strong style={{ color: "var(--ink-2)" }}>Gate:</strong> {gates.blockReason}
          </div>
        )}

        <div className="order-row">
          <button
            className="order-btn call"
            disabled={!gates.canArmCall}
            title={gates.callReason || "Arm CALL order"}
            onClick={() => void armManual("CALL")}
          >
            <span>{!gates.sessionOk ? "Market Closed" : gates.cd > 0 ? `Wait ${gates.cd}s` : "▲ Arm Call"}</span>
            <span className="tabular" style={{ fontSize: 11, opacity: 0.9 }}>
              {R ? `Win ${Math.round(R.sides.CALL.p_win * 100)}% · [C]` : "[C]"}
            </span>
          </button>
          <button
            className="order-btn put"
            disabled={!gates.canArmPut}
            title={gates.putReason || "Arm PUT order"}
            onClick={() => void armManual("PUT")}
          >
            <span>{!gates.sessionOk ? "Market Closed" : gates.cd > 0 ? `Wait ${gates.cd}s` : "▼ Arm Put"}</span>
            <span className="tabular" style={{ fontSize: 11, opacity: 0.9 }}>
              {R ? `Win ${Math.round(R.sides.PUT.p_win * 100)}% · [P]` : "[P]"}
            </span>
          </button>
        </div>

        {armed && (
          <div className="confirm-box tabular">
            <div style={{ display: "flex", justifyContent: "space-between", fontWeight: 800 }} className="warn">
              <span>CONFIRM {armed.side} × {armed.lots}L</span>
              <span>{Math.max(0, Math.ceil((armed.expiresAtMs - nowMs) / 1000))}s</span>
            </div>
            <div style={{ fontSize: 12, margin: "6px 0", color: "var(--ink-2)" }}>
              Strike {armed.strike} {armed.leg} @ ₹{armed.ask} · Stop Risk ₹{armed.risk_rs.toLocaleString("en-IN")}
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
              <button className="btn call-btn" onClick={() => void confirmManual()}>
                ✓ CONFIRM [Enter]
              </button>
              <button className="btn" onClick={cancelArm}>
                ✕ Cancel [Esc]
              </button>
            </div>
          </div>
        )}

        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
          <button
            className="btn warn-btn"
            disabled={!P}
            onClick={() => void scalpAct({ action: "close" }, "Position flattened")}
          >
            ✕ FLATTEN [X]
          </button>
          <button className="btn" onClick={() => void scalpAct({ action: "toggle_trail" })}>
            {D?.trail ? "🔒 Trail Lock ON" : "🔓 Trail OFF"}
          </button>
        </div>

        {P && (
          <div className="pos-box tabular" data-testid="open-scalp-box">
            <div style={{ display: "flex", justifyContent: "space-between", fontWeight: 800 }}>
              <span className={P.side === "CALL" ? "up" : "down"}>
                {P.kind.toUpperCase()} {P.side} × {P.lots}L
              </span>
              <span className={pnlCls(P.rs)}>
                {fmtRs(P.rs)} ({fmtSgn(P.option_pts, 1)}p)
              </span>
            </div>
            <div className="mut" style={{ fontSize: 11.5, marginTop: 4 }}>
              In {P.entry} → Target {P.target} / Stop {P.stop} {P.trailed ? "🔒" : ""}{P.target_runner ? " 🏃" : ""} · til {P.exit_by.slice(11, 16)}
            </div>
            <div style={{ marginTop: 8 }}>
              <div className="meter-track">
                <div
                  className="meter-fill"
                  style={{
                    width: `${trailGaugePct}%`,
                    background: trailArmed ? "var(--up)" : P.rs < 0 ? "var(--down)" : "var(--accent)",
                  }}
                />
              </div>
              <div
                style={{ display: "flex", justifyContent: "space-between", fontSize: 11, marginTop: 4 }}
                className="mut"
              >
                <span>Stop −₹{stopCapRs.toLocaleString("en-IN")}</span>
                <span>Peak {fmtRs(peakRs)}</span>
                <span className={trailArmed ? "up" : ""} style={{ fontWeight: trailArmed ? 700 : 500 }}>
                  {trailArmed ? `Locked ≥ ${fmtRs(lockedFloorRs)}` : `1×ATR Trail +₹${armRs.toLocaleString("en-IN")}`}
                </span>
              </div>
            </div>
          </div>
        )}

        {C?.why && C.why.length > 0 && (
          <div className="why-note">
            <strong style={{ color: "var(--ink-2)" }}>Signal notes:</strong> {C.why.slice(0, 3).join(" · ")}
          </div>
        )}
      </div>
    </section>
  );
}
