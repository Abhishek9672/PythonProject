import { fmtSgn } from "../gates";
import type { GateCheckResult } from "../gates";
import type { ScalpPosition, ScalpReading, ScalpState } from "../types";

interface DecisionBarProps {
  D: ScalpState | null | undefined;
  R: ScalpReading | null;
  C: ScalpReading | null;
  P: ScalpPosition | null;
  M: ScalpState["model"];
  edgeProven: boolean;
  gates: GateCheckResult;
}

export function DecisionBar({ D, R, C, P, M, edgeProven, gates }: DecisionBarProps) {
  const activeR = C || R;
  const backendDec = D?.decision;
  const rawSig = backendDec?.state
    ? backendDec.state
    : !M?.ok
      ? "WAIT"
      : D?.drift?.shadow_active
        ? "WAIT"
        : activeR?.signal === "BUY CALL" || activeR?.signal === "BUY PUT"
          ? activeR.signal
          : "WAIT";

  const stateCls = rawSig === "BUY CALL" ? "call" : rawSig === "BUY PUT" ? "put" : "wait";

  const bestSide = activeR?.best || "CALL";
  const evNow = activeR ? (activeR.ev_live ?? activeR.ev_best) : null;
  const thrNeed = activeR?.thr ?? M?.thr ?? 0;
  const regime = activeR?.regime || "RANGE";

  // 1) Plain-language reason (authoritative from backend `D.decision`, with instant boot fallback)
  let plainReason = backendDec?.reason || "Calibrating 15-minute model on session history…";
  if (!backendDec) {
    if (P) {
      const lockTxt = P.trailed ? `trail stop locked at ${P.stop}` : `initial stop at ${P.stop}`;
      plainReason = `Holding ${P.side} × ${P.lots}L from ${P.entry} (${lockTxt}) — managing live exit.`;
    } else if (!D?.open) {
      const evPart =
        evNow !== null
          ? ` · Last bar (${activeR?.bar || "15:15"}) leaned ${bestSide} (${fmtSgn(evNow, 2)} pts vs ${fmtSgn(thrNeed, 2)} needed)`
          : "";
      plainReason = `Market closed${evPart}.`;
    } else if (rawSig !== "WAIT" && activeR) {
      plainReason = `Market ${regime.toLowerCase()}, ${bestSide} expected profit ${fmtSgn(evNow, 2)} pts clears ${fmtSgn(thrNeed, 2)} pts hurdle${
        edgeProven ? "." : " (Shadow mode until forward-test gate clears)."
      }`;
    } else if (activeR) {
      const regPhrase =
        regime === "DOWN" ? "Market down" : regime === "UP" ? "Market up" : `Market ${regime.toLowerCase()}`;
      if (evNow !== null && evNow < thrNeed) {
        plainReason = `${regPhrase}, but ${bestSide} expected profit ${fmtSgn(evNow, 2)} pts is below ${fmtSgn(thrNeed, 2)} pts needed after costs.`;
      } else if (activeR.why && activeR.why.length > 0) {
        plainReason = `${regPhrase} — ${activeR.why[0]}.`;
      } else if (!gates.canArm && gates.blockReason) {
        plainReason = `${regPhrase} — ${gates.blockReason}.`;
      } else {
        plainReason = `${regPhrase} — waiting for confirmed candle setup.`;
      }
    }
  }

  // 2) Point 23: Never invent fallback triggers ("sellers > 65%", 0.35*ATR levels); show "No trigger available" if backend sends none.
  const triggerText = backendDec?.trigger?.trim() ? backendDec.trigger : "No trigger available";
  const callDisabled = M?.ok === true && M?.tradable_sides?.CALL === false;
  const putDisabled = M?.ok === true && M?.tradable_sides?.PUT === false;
  const disabledBanner =
    callDisabled && putDisabled
      ? "CALL & PUT disabled – no proven edge"
      : callDisabled
        ? "CALL disabled – no proven edge"
        : putDisabled
          ? "PUT disabled – no proven edge"
          : null;

  return (
    <section className={`decision-bar ${stateCls}`} data-testid="decision-bar">
      <div className="decision-left">
        <div className={`decision-pill ${stateCls}`}>
          <span className="decision-pill-sub">ACTION</span>
          <span>{rawSig}</span>
        </div>
        <div className="decision-copy">
          <div className="decision-reason">
            {plainReason}
            {disabledBanner && (
              <span className="chip warn" style={{ marginLeft: 8, fontSize: 11 }} data-testid="disabled-side-badge">
                {disabledBanner}
              </span>
            )}
          </div>
          <div className="decision-trigger">
            <span className="trigger-kicker">What changes it:</span> {triggerText}
          </div>
        </div>
      </div>

      {activeR && (
        <div className="decision-conf tabular" title="Calibrated win probability of the active setup on out-of-sample history">
          <span className="decision-conf-lbl">Setup Win Chance ({bestSide})</span>
          <span className="decision-conf-val">{activeR.conviction}%</span>
          <div className="decision-conf-bar">
            <div
              style={{
                width: `${Math.min(100, Math.max(8, activeR.conviction || 0))}%`,
                background: bestSide === "CALL" ? "var(--up)" : "var(--down)",
              }}
            />
          </div>
        </div>
      )}
    </section>
  );
}
