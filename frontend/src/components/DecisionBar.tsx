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

  const conv = Math.min(100, Math.max(0, Number(activeR?.conviction || 0)));
  const ringC = 2 * Math.PI * 22;

  return (
    <section className={`sig ${stateCls}`} data-testid="decision-bar">
      <div className="sig-state">
        <span className="sig-kicker">Action</span>
        <span className="sig-word">{rawSig}</span>
      </div>
      <div className="sig-copy">
        <div className="sig-reason">
          {plainReason}
          {disabledBanner && (
            <span className="chip warn sig-badge" data-testid="disabled-side-badge">
              {disabledBanner}
            </span>
          )}
        </div>
        <div className="sig-trigger">
          <span className="sig-trigger-k">What changes it:</span> {triggerText}
        </div>
      </div>
      {activeR && (
        <div className="sig-conf tabular" title="Calibrated win probability of the active setup on out-of-sample history">
          <svg width="56" height="56" viewBox="0 0 56 56" aria-hidden="true">
            <circle cx="28" cy="28" r="22" fill="none" stroke="var(--border-hi)" strokeWidth="5" />
            <circle
              cx="28" cy="28" r="22" fill="none" strokeWidth="5" strokeLinecap="round"
              stroke={bestSide === "CALL" ? "var(--up)" : "var(--down)"}
              strokeDasharray={ringC} strokeDashoffset={ringC * (1 - conv / 100)} transform="rotate(-90 28 28)"
              style={{ transition: "stroke-dashoffset 500ms cubic-bezier(.22,1,.36,1)" }}
            />
          </svg>
          <div>
            <div className="sig-conf-val">{activeR.conviction}%</div>
            <div className="sig-conf-lbl">Setup Win Chance ({bestSide})</div>
          </div>
        </div>
      )}
    </section>
  );
}
