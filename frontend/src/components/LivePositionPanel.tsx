import { fmtRs, fmtSgn, pnlCls } from "../gates";
import type { ScalpPosition } from "../types";
import { InfoTip } from "./InfoTip";

interface LivePositionPanelProps {
  P: ScalpPosition;
  nowMs: number;
  scalpAct: (payload: Record<string, unknown>, okMsg?: string) => Promise<void>;
}

function formatHoldCountdown(P: ScalpPosition, nowMs: number): string {
  // Prefer client-ticking countdown anchored to exit_by when parseable, falling back to server remaining_sec
  const raw = P.exit_by;
  if (raw && raw.length >= 16) {
    const iso = raw.replace(" ", "T") + "+05:30";
    const endMs = Date.parse(iso);
    if (!Number.isNaN(endMs)) {
      const diffS = Math.max(0, Math.floor((endMs - nowMs) / 1000));
      const mm = Math.floor(diffS / 60);
      const ss = diffS % 60;
      return `${String(mm).padStart(2, "0")}:${String(ss).padStart(2, "0")}`;
    }
  }
  const rem = Math.max(0, Math.floor(P.remaining_sec ?? 0));
  return `${String(Math.floor(rem / 60)).padStart(2, "0")}:${String(rem % 60).padStart(2, "0")}`;
}

export function LivePositionPanel({ P, nowMs, scalpAct }: LivePositionPanelProps) {
  const peakRs = P.peak_net_rs ?? P.rs;
  const armRs =
    P.trail_arm_rs ??
    Math.round(Math.max(400, (P.atr_pts ?? 10) * (P.delta ?? 0.5) * 65 * Math.max(1, P.lots || 1)));
  const trailArmed = Boolean(P.trailed || P.scaled_trailed || P.rupee_trailed || peakRs >= armRs);
  const givebackPct = P.giveback_pct ?? (peakRs >= armRs * 3 ? 20 : peakRs >= armRs * 2 ? 30 : 40);
  const lockedRs =
    P.locked_rs ??
    (trailArmed ? Math.round(peakRs * (1 - givebackPct / 100)) : -Math.round(Math.max(2000, (P.risk_rs || 0) * 1.15)));
  const givenBackRs = P.giveback_from_peak_rs ?? Math.max(0, Math.round(peakRs - P.rs));
  const liveBid = P.live_bid ?? Math.max(0.05, Number((P.premium + P.option_pts).toFixed(2)));
  const curSpot = P.side === "CALL" ? P.entry + P.nifty_pts : P.entry - P.nifty_pts;
  const tgtDist = P.target_dist_pts ?? Math.max(0, Number(Math.abs(P.target - curSpot).toFixed(1)));
  const slDist = P.stop_dist_pts ?? Math.max(0, Number(Math.abs(curSpot - P.stop).toFixed(1)));

  const rev = P.reversal ?? {
    flipped_count: 0,
    needed: 2,
    signals: [
      { id: "depth", label: "Order-book depth", flipped: false, detail: "Standby" },
      { id: "flow", label: "1m Buying share", flipped: false, detail: "Standby" },
      { id: "vwap", label: "Session VWAP", flipped: false, detail: "Holding" },
    ],
  };
  const countdown = formatHoldCountdown(P, nowMs);

  return (
    <section className="card live-pos-panel tabular" data-testid="live-position-panel">
      <div className="sec-bar">
        <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
          <span className={`chip ${P.side === "CALL" ? "ok" : "bad"}`} style={{ fontWeight: 800 }}>
            {P.side === "CALL" ? "▲ OPEN CALL" : "▼ OPEN PUT"} × {P.lots}L ({P.kind.toUpperCase()})
          </span>
          <span className="sec-sub">
            Spot Entry <strong>{P.entry.toFixed(1)}</strong> · Option Entry <strong>₹{P.premium.toFixed(1)}</strong> → Live Bid{" "}
            <strong style={{ color: "var(--ink)" }}>₹{liveBid.toFixed(1)}</strong>
          </span>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
          <span className="chip" title="Remaining hold window before time exit (extends automatically while trailing in profit)">
            ⏱ Hold {countdown} {P.time_extended ? "· Extended" : ""}
          </span>
          <span className={`live-pnl-hero ${pnlCls(P.rs)}`}>
            {fmtRs(P.rs)} ({fmtSgn(P.option_pts, 1)}p)
          </span>
        </div>
      </div>

      <div className="card-body">
        <div className="live-pos-grid">
          <div className="stat-tile">
            <div className="mut" style={{ fontSize: 11 }}>Peak Profit</div>
            <div className={`mono ${pnlCls(peakRs)}`} style={{ fontWeight: 800, fontSize: 15 }}>
              {fmtRs(peakRs)}
            </div>
            <div className="mut" style={{ fontSize: 11 }}>Given back: {fmtRs(-givenBackRs).replace("+₹0", "₹0")}</div>
          </div>

          <div className="stat-tile">
            <div className="mut" style={{ fontSize: 11 }}>Profit Locked by Trail</div>
            <div className={`mono ${trailArmed ? "up" : "mut"}`} style={{ fontWeight: 800, fontSize: 15 }}>
              {trailArmed ? `≥ ${fmtRs(lockedRs)}` : "Not armed yet"}
            </div>
            <div className="mut" style={{ fontSize: 11 }}>
              Arms +{fmtRs(armRs).replace("+", "")} · Gives back {givebackPct}%
            </div>
          </div>

          <div className="stat-tile">
            <div className="mut" style={{ fontSize: 11 }}>Current Trail Stop</div>
            <div className="mono" style={{ fontWeight: 800, fontSize: 15 }}>
              {P.stop.toFixed(1)} {P.trailed ? "🔒" : ""}
            </div>
            <div className="mut" style={{ fontSize: 11 }}>{slDist.toFixed(1)}p cushion from spot</div>
          </div>

          <div className="stat-tile">
            <div className="mut" style={{ fontSize: 11 }}>Target / Runner</div>
            <div className="mono up" style={{ fontWeight: 800, fontSize: 15 }}>
              {P.target.toFixed(1)} {P.target_runner ? "🏃" : ""}
            </div>
            <div className="mut" style={{ fontSize: 11 }}>
              {P.target_runner ? "Runner active (20% trail)" : `${tgtDist.toFixed(1)}p to target`}
            </div>
          </div>
        </div>

        {/* 3-Light Reversal-Risk Meter */}
        <div className="rev-meter-box" data-testid="reversal-risk-meter">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
            <strong style={{ fontSize: 12 }}>
              Reversal-Risk Meter:{" "}
              <span className={rev.flipped_count >= rev.needed ? "down" : rev.flipped_count > 0 ? "warn" : "up"}>
                {rev.flipped_count} of 3 flipped
              </span>
              <span className="mut" style={{ fontWeight: 500 }}> (exits at {rev.needed} of 3)</span>
            </strong>
            <div className="rev-lights">
              {rev.signals.map((s) => (
                <span
                  key={s.id}
                  className={`rev-light ${s.flipped ? "flipped" : "ok"}`}
                  title={`${s.label}: ${s.detail}`}
                >
                  <span className="rev-dot" />
                  <span>{s.label}</span>
                  <span className="mut mono">({s.detail})</span>
                  {s.id === "depth" && (
                    <InfoTip text="Order-Book Imbalance (OBI): waiting buy vs sell quantity in Nifty futures; flips when opposite depth ≥ 0.18." />
                  )}
                </span>
              ))}
            </div>
          </div>
        </div>

        {/* Action Row: Large FLATTEN + Book 50% + Tighten Trail */}
        <div className="live-pos-actions">
          <button
            className="btn flatten-hero-btn"
            onClick={() => void scalpAct({ action: "close" }, "Position flattened")}
          >
            ✕ EXIT TRADE NOW [X]
          </button>
          <button
            className="btn"
            onClick={() =>
              void scalpAct(
                { action: "book_half" },
                P.lots >= 2 ? `Booked ${Math.floor(P.lots / 2)}L (50%)` : "1 lot open: locked 60% gain into trail stop",
              )
            }
            title={P.lots >= 2 ? "Close 50% of lots now and trail the rest at breakeven+" : "1 NSE lot cannot split — locks 60% of gain into stop"}
          >
            ◐ Book 50%
          </button>
          <button
            className="btn"
            onClick={() => void scalpAct({ action: "tighten_trail" }, "Trail stop tightened")}
            title="Ratchet stop halfway to current spot and activate tight 20% giveback tier"
          >
            ⇪ Tighten Trail
          </button>
        </div>
      </div>
    </section>
  );
}
