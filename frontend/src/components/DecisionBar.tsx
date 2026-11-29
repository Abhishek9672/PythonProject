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
  let plainReason = backendDec?.reason || "Calibrating 1-minute model on session history…";
  if (!backendDec) {
    if (P) {
      const lockTxt = P.trailed ? `trail stop locked at ${P.stop}` : `initial stop at ${P.stop}`;
      plainReason = `Holding ${P.side} × ${P.lots}L from ${P.entry} (${lockTxt}) — managing live exit.`;
    } else if (!D?.open) {
      const evPart =
        evNow !== null
          ? ` · Last bar (${activeR?.bar || "15:29"}) leaned ${bestSide} (${fmtSgn(evNow, 2)} pts vs ${fmtSgn(thrNeed, 2)} needed)`
          : "";
      plainReason = `Market closed${evPart}.`;
    } else if (rawSig !== "WAIT" && activeR) {
      plainReason = `Market ${regime.toLowerCase()}, ${bestSide} expected profit ${fmtSgn(evNow, 2)} pts clears ${fmtSgn(thrNeed, 2)} pts hurdle${
        edgeProven ? "." : " (Shadow mode until holdout gate clears)."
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

  // 2) Plain-language "What would change it" trigger (authoritative from backend `D.decision`)
  let triggerText = backendDec?.trigger || "Waiting for live market session (09:20–15:10 IST).";
  if (!backendDec) {
    if (P) {
      const revCount = P.reversal?.flipped_count ?? 0;
      const revNeed = P.reversal?.needed ?? 2;
      triggerText = `Exits on target ${P.target}, trail stop ${P.stop}, or ${revNeed - revCount} more reversal signal(s) (${revCount}/${revNeed} flipped).`;
    } else if (!D?.open) {
      const basePx = activeR?.vwap || activeR?.price;
      const atr = activeR?.atr_pts || 10;
      if (basePx) {
        const callLvl = Math.round(basePx + 0.4 * atr).toLocaleString("en-IN");
        const putLvl = Math.round(basePx - 0.4 * atr).toLocaleString("en-IN");
        triggerText = `Next session 09:15 IST · CALL above ${callLvl} (buyers > 60%) or PUT below ${putLvl} (sellers > 60%).`;
      } else {
        triggerText = "Next NSE session opens 09:15 IST (scalp window 09:20–15:10 IST).";
      }
    } else if (rawSig !== "WAIT") {
      triggerText = edgeProven
        ? `Signal active — invalidates if spot crosses VWAP ${activeR?.vwap ?? "—"} or spread widens.`
        : "Recorded in Shadow Telemetry (needs ≥100 holdout trades & 95% DSR for auto live sizing).";
    } else if (activeR) {
      const refVwap = activeR.vwap ?? activeR.price;
      const atr = Math.max(4, activeR.atr_pts || 10);
      if (bestSide === "PUT" || regime === "DOWN") {
        const trigLvl = Math.round(Math.min(activeR.price, refVwap) - 0.35 * atr).toLocaleString("en-IN");
        triggerText = `Needs price below ${trigLvl} with sellers > 65% & live EV ≥ ${fmtSgn(thrNeed, 2)} pts.`;
      } else {
        const trigLvl = Math.round(Math.max(activeR.price, refVwap) + 0.35 * atr).toLocaleString("en-IN");
        triggerText = `Needs price above ${trigLvl} with buyers > 60% & live EV ≥ ${fmtSgn(thrNeed, 2)} pts.`;
      }
    }
  }

  return (
    <section className={`decision-bar ${stateCls}`} data-testid="decision-bar">
      <div className="decision-left">
        <div className={`decision-pill ${stateCls}`}>{rawSig}</div>
        <div className="decision-copy">
          <div className="decision-reason">{plainReason}</div>
          <div className="decision-trigger">
            <strong>What changes it:</strong> {triggerText}
          </div>
        </div>
      </div>

      {activeR && (
        <div className="decision-conf tabular" title="Calibrated win probability of the active setup on out-of-sample history">
          <span className="decision-conf-lbl">Setup Win Chance ({bestSide})</span>
          <span className="decision-conf-val">{activeR.conviction}%</span>
        </div>
      )}
    </section>
  );
}
