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
  const defaultArmRs = R
    ? Math.round(Math.max(400, (R.atr_pts || 10) * (R.delta || 0.5) * 65))
    : 650;
  const armRs = P
    ? (P.trail_arm_rs ??
      Math.round(Math.max(400, (P.atr_pts ?? 10) * (P.delta ?? 0.5) * 65 * Math.max(1, P.lots || 1))))
    : defaultArmRs;
  const trailArmed = Boolean(P && (P.scaled_trailed || P.rupee_trailed || peakRs >= armRs));
  const givebackRatio = peakRs >= armRs * 3 ? 0.2 : peakRs >= armRs * 2 ? 0.3 : 0.4;
  const givebackPct = P?.giveback_pct ?? Math.round(givebackRatio * 100);
  const lockedFloorRs = P
    ? P.locked_rs != null && trailArmed
      ? Math.round(P.locked_rs)
      : P.profit_floor_opt != null
        ? Math.round(P.profit_floor_opt * 65 * Math.max(1, P.lots || 1))
        : trailArmed
          ? Math.round(P.scaled_trailed || !P.rupee_trailed ? peakRs * (1 - givebackRatio) : peakRs - 2000)
          : -stopCapRs
    : -2000;
  const gaugeSpan = Math.max(1000, stopCapRs + Math.max(armRs * 2, peakRs));
  const trailGaugePct = P
    ? Math.min(100, Math.max(4, Math.round(((P.rs + stopCapRs) / gaugeSpan) * 100)))
    : 0;

  const activeTf = R?.tf || M?.tf || D?.spec_freeze?.tf || "5m";
  const specId = D?.spec_freeze?.spec_id || M?.spec_id || D?.config_id || "unverified";
  const isSpecFrozen = Boolean(D?.spec_freeze?.frozen);
  const dayCtx = D?.day_context;
  const dayCtxInfoOnly = dayCtx ? dayCtx.validated !== true : true;
  const callDisabled = M?.ok === true && (M?.tradable_sides?.CALL === false || R?.sides?.CALL?.tradable === false);
  const putDisabled = M?.ok === true && (M?.tradable_sides?.PUT === false || R?.sides?.PUT?.tradable === false);

  const sigLabel = !M?.ok
    ? "Calibrating…"
    : D?.drift?.shadow_active
      ? "Shadow Wait"
      : C?.signal || "WAIT";

  return (
    <section className="card">
      <div className="sec-bar">
        <div>
          <span className="sec-title">Scalp Execution Ticket</span>
          <div className="sec-sub mono" data-testid="ticket-spec-meta">
            {activeTf} bars · Spec #{specId.slice(0, 12)} ({isSpecFrozen ? "Frozen" : "Unfrozen"})
          </div>
        </div>
        <span className={`chip ${edgeProven ? "ok" : "warn"}`}>
          {edgeProven ? "Edge proven" : "Shadow mode"}
        </span>
      </div>

      <div className="ticket-pad">
        <div className="sig-box">
          <div>
            <div className="mut" style={{ fontSize: 11.5, fontWeight: 600 }}>
              {D?.open
                ? `Live ${activeTf} Bar · ${C?.bar || R?.bar || "—"}`
                : `Last ${activeTf} Close · ${C?.bar || R?.bar || "—"}`}
            </div>
            <div
              className={`sig-big ${
                C?.signal === "BUY CALL" ? "up" : C?.signal === "BUY PUT" ? "down" : ""
              }`}
            >
              {sigLabel}
            </div>
            <div className="mut tabular" style={{ fontSize: 12 }}>
              {R
                ? `${R.best} Live EV ${fmtSgn(R.ev_live ?? R.ev_best, 2)}p (${fmtRs(R.ev_rs_lot)}/lot)`
                : M?.reason || "Training…"}
            </div>
          </div>
          <div className="conv-badge tabular" title="Single calibrated setup win probability for the preferred side">
            <div className="mut" style={{ fontSize: 10.5, fontWeight: 600 }}>Setup Win</div>
            <div style={{ fontSize: 18, fontWeight: 850 }}>{R?.conviction ?? 50}%</div>
          </div>
        </div>

        {/* Point 24: Explicitly label Day Context & FII bias as Information Only until validated on history */}
        {dayCtx && (
          <div className="why-note tabular" data-testid="day-context-banner">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6, marginBottom: 2 }}>
              <strong style={{ color: "var(--ink)" }}>Day Context &amp; FII Flow</strong>
              <span className={`chip ${dayCtxInfoOnly ? "warn" : "ok"}`} style={{ fontSize: 10, padding: "1px 6px", margin: 0 }}>
                {dayCtxInfoOnly ? "Information only · Unvalidated" : "Validated"}
              </span>
            </div>
            <div>{dayCtx.summary}</div>
          </div>
        )}

        {/* Point 26 & Point 8: Single confidence number above — popover shows EV & quote points without competing % or next1 */}
        {R && (
          <details className="details-popover tabular">
            <summary>
              <span>Side EV &amp; Quote Details</span>
              <span className="mut">
                CALL {fmtSgn(R.sides.CALL.ev, 2)}p · PUT {fmtSgn(R.sides.PUT.ev, 2)}p
              </span>
            </summary>
            <div className="details-popover-body">
              <div className="popover-row">
                <span>▲ CALL Net EV</span>
                <span>
                  {fmtSgn(R.sides.CALL.ev, 2)}p (Exp Nifty {fmtSgn(R.sides.CALL.exp_nifty_pts, 1)}p)
                  {R.sides.CALL.blocked_wrong_way ? " · Blocked against trend" : ""}
                </span>
              </div>
              <div className="popover-row">
                <span>▼ PUT Net EV</span>
                <span>
                  {fmtSgn(R.sides.PUT.ev, 2)}p (Exp Nifty {fmtSgn(R.sides.PUT.exp_nifty_pts, 1)}p)
                  {R.sides.PUT.blocked_wrong_way ? " · Blocked against trend" : ""}
                </span>
              </div>
              {R.quality && (
                <div className="popover-row">
                  <span>Entry Quality (min {R.quality.min_score})</span>
                  <span className={R.quality.ok ? "up" : "warn"} style={{ fontWeight: 700 }}>
                    {R.quality.score} / 100
                  </span>
                </div>
              )}
              {R.quote?.bid && (
                <div className="popover-row">
                  <span>ATM {R.quote.strike} {R.quote.leg}</span>
                  <span>
                    Bid ₹{R.quote.bid} / Ask ₹{R.quote.ask} (Spread {R.quote.spread_pts}p)
                  </span>
                </div>
              )}
            </div>
          </details>
        )}

        <ContextFilterCard context={D?.context} />

        {/* Live 8-Playbook Paper Discovery Lab Pulse */}
        {D?.practice?.on && D.practice.check && (
          <div className="lab-pulse-box tabular">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
              <span style={{ fontWeight: 750, fontSize: 11.5, color: "var(--ink)" }}>
                ⚡ 8-Playbook Paper Lab ({D.practice.paper_lots || 5}L)
              </span>
              <span className={`chip ${D.practice.check.ok ? "ok" : ""}`} style={{ margin: 0, fontSize: 10.5, padding: "1px 7px" }}>
                {D.practice.check.ok
                  ? `ACTIVE · ${D.practice.check.strategy || D.practice.check.side}`
                  : `SCANNING · ${D.practice.mode.toUpperCase()}`}
              </span>
            </div>
            {Array.isArray(D.practice.check.checks) && D.practice.check.checks[1] && (
              <div className="mut" style={{ fontSize: 11, marginTop: 4 }}>
                {D.practice.check.checks[1].detail}
              </div>
            )}
          </div>
        )}

        {/* Ordered 6-Stage Trade Pipeline Checklist (Items #12 & #51) */}
        {D?.pipeline?.stages && D.pipeline.stages.length > 0 && (
          <details className="details-popover pipeline-box tabular" open={Boolean(D?.open)} data-testid="six-stage-pipeline">
            <summary>
              <span>6-Stage Trade Pipeline</span>
              <span className={`pipeline-score-pill ${D.pipeline.ok ? "ok" : ""}`}>
                {D.pipeline.stages.filter((s) => s.ok).length} / {D.pipeline.stages.length} passed
              </span>
            </summary>
            <div className="details-popover-body pipeline-steps-list">
              {D.pipeline.stages.map((st) => (
                <div key={st.id} className={`stage-step-card ${st.ok ? "pass" : "wait"}`}>
                  <span className={`stage-step-title ${st.ok ? "up" : "warn"}`}>
                    {st.ok ? "✓" : "✗"} {st.num}. {st.label}
                  </span>
                  <span className="stage-step-desc">
                    {st.summary}
                  </span>
                  {st.reasons && st.reasons.length > 0 && (
                    <ul className={`stage-reasons ${st.ok ? "" : "fail"}`}>
                      {st.reasons.map((r, i) => (
                        <li key={i} className={r.includes("✗") ? "bad" : ""}>{r}</li>
                      ))}
                    </ul>
                  )}
                </div>
              ))}
            </div>
          </details>
        )}

        {/* Collapse noisy red ✗ gate chips when market is closed; show full grid during market hours */}
        {gates.sessionOk ? (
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
        ) : (
          <details className="closed-gates-box" id="ticketGates">
            <summary>
              <span>⏸ Market closed – next session 09:15 IST</span>
              <span className="mut" style={{ fontSize: 11 }}>Inspect {gates.list.length || 8} gates</span>
            </summary>
            {gates.list.length > 0 && (
              <div className="gate-grid" style={{ marginTop: 8 }}>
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
            )}
          </details>
        )}

        {gates.sessionOk && !gates.canArm && gates.blockReason && (
          <div className="why-note" data-testid="ticket-block-reason">
            <strong style={{ color: "var(--ink-2)" }}>Gate:</strong> {gates.blockReason}
          </div>
        )}

        {(callDisabled || putDisabled) && (
          <div className="why-note" data-testid="ticket-side-disabled-banner" style={{ borderColor: "var(--warn)" }}>
            <strong className="warn">
              {callDisabled && putDisabled
                ? "CALL & PUT disabled – no proven edge"
                : callDisabled
                  ? "CALL disabled – no proven edge"
                  : "PUT disabled – no proven edge"}
            </strong>
          </div>
        )}

        <div className="order-row">
          <button
            className="order-btn call"
            disabled={!gates.canArmCall || callDisabled}
            title={callDisabled ? "CALL disabled – no proven edge" : gates.callReason || "Arm CALL order"}
            onClick={() => void armManual("CALL")}
          >
            <span>
              {callDisabled
                ? "CALL disabled – no proven edge"
                : !gates.sessionOk
                  ? "Market Closed"
                  : gates.cd > 0
                    ? `Wait ${gates.cd}s`
                    : "▲ Arm Call"}
            </span>
            <span className="tabular" style={{ fontSize: 11, opacity: 0.9 }}>
              {callDisabled ? "Disabled" : R ? `EV ${fmtSgn(R.sides.CALL.ev, 2)}p · [C]` : "[C]"}
            </span>
          </button>
          <button
            className="order-btn put"
            disabled={!gates.canArmPut || putDisabled}
            title={putDisabled ? "PUT disabled – no proven edge" : gates.putReason || "Arm PUT order"}
            onClick={() => void armManual("PUT")}
          >
            <span>
              {putDisabled
                ? "PUT disabled – no proven edge"
                : !gates.sessionOk
                  ? "Market Closed"
                  : gates.cd > 0
                    ? `Wait ${gates.cd}s`
                    : "▼ Arm Put"}
            </span>
            <span className="tabular" style={{ fontSize: 11, opacity: 0.9 }}>
              {putDisabled ? "Disabled" : R ? `EV ${fmtSgn(R.sides.PUT.ev, 2)}p · [P]` : "[P]"}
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
          <button
            className="btn"
            onClick={() => void scalpAct({ action: "toggle_trail" })}
            title="Scaled 1×ATR profit trail: arms at ~1×ATR net move and tightens giveback from 40% → 30% → 20%"
          >
            {D?.trail
              ? `🔒 Trail ON (+₹${armRs.toLocaleString("en-IN")} · ${givebackPct}% giveback)`
              : "🔓 Trail OFF"}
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
          <div className="why-note list-scroll" style={{ maxHeight: 112 }}>
            <strong style={{ color: "var(--ink-2)" }}>Signal notes:</strong> {C.why.join(" · ")}
          </div>
        )}
      </div>
    </section>
  );
}
