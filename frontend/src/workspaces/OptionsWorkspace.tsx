import { InfoTip } from "../components/InfoTip";
import { fmtSgn, isNoEdgeProbability, type GateCheckResult } from "../gates";
import type { OptionChainLadderRow, ScalpState } from "../types";

interface OptionsWorkspaceProps {
  D: ScalpState | null | undefined;
  S: Record<string, any> | null | undefined;
  gates: GateCheckResult;
  pos30Act: (payload: Record<string, unknown>) => Promise<void>;
}

export function OptionsWorkspace({ D, S, gates, pos30Act }: OptionsWorkspaceProps) {
  const bestSide = (D?.live || D?.signal)?.best || "CALL";
  const ch = D?.chain;
  const greeks = ch?.greeks?.[bestSide] || ch?.greeks?.CALL;
  const isSnapshot = Boolean(!D?.open || ch?.cached);
  const callOiChg = Number(ch?.near_call_oi_chg || 0);
  const putOiChg = Number(ch?.near_put_oi_chg || 0);
  const oiBias =
    putOiChg > callOiChg * 1.15
      ? "Put writers building support (Bullish OI)"
      : callOiChg > putOiChg * 1.15
        ? "Call writers building resistance (Bearish OI)"
        : "Balanced near-ATM OI build-up";

  return (
    <div className="grid-2">
      <section className="card">
        <div className="sec-bar">
          <div>
            <div className="sec-title">
              {isSnapshot ? "Last Session Option-Chain Snapshot" : "NSE Option Chain & Greeks"}
            </div>
            <div className="sec-sub">
              {isSnapshot && ch?.date
                ? `Recorded close ${ch.date} ${ch.time || "15:29"} · Next-session planning levels`
                : "Live depth of market, OI walls, Max Pain & ATM Greeks"}
            </div>
          </div>
          <span className={`chip tabular ${isSnapshot ? "warn" : "ok"}`}>
            ATM {ch?.atm ?? "—"} · PCR {ch?.pcr ?? "—"} · IV {ch?.atm_iv ?? "—"}%
          </span>
        </div>
        <div className="card-body tabular">
          {ch && (
            <div className="live-pos-grid" style={{ marginBottom: 12 }}>
              <div className="stat-tile">
                <div className="mut" style={{ fontSize: 11 }}>
                  Max Pain / Straddle{" "}
                  <InfoTip text="Max Pain is the strike where option buyers lose the most at expiry; Straddle is ATM CE + PE combined premium." />
                </div>
                <div style={{ fontWeight: 800, fontSize: 14 }}>
                  {ch.max_pain ?? ch.atm ?? "—"} · {ch.straddle ? `₹${Number(ch.straddle).toFixed(0)}` : "—"}
                </div>
              </div>
              <div className="stat-tile">
                <div className="mut" style={{ fontSize: 11 }}>Call Wall / Put Wall</div>
                <div style={{ fontWeight: 800, fontSize: 14 }}>
                  <span className="down">{ch.call_wall ?? "—"}</span> / <span className="up">{ch.put_wall ?? "—"}</span>
                </div>
              </div>
              <div className="stat-tile">
                <div className="mut" style={{ fontSize: 11 }}>Near Call ΔOI</div>
                <div style={{ fontWeight: 800, fontSize: 14 }}>
                  {callOiChg ? `${fmtSgn(callOiChg / 1000, 0)}k` : "0k"}
                </div>
              </div>
              <div className="stat-tile">
                <div className="mut" style={{ fontSize: 11 }}>Near Put ΔOI</div>
                <div style={{ fontWeight: 800, fontSize: 14 }}>
                  {putOiChg ? `${fmtSgn(putOiChg / 1000, 0)}k` : "0k"}
                </div>
              </div>
            </div>
          )}

          {ch && (
            <div className="why-note" style={{ marginBottom: 12 }}>
              <strong style={{ color: "var(--ink)" }}>OI Build-Up Read (5s Sync):</strong>{" "}
              {ch.oi_pulse || oiBias}
              {ch.expiry ? ` · Expiry ${ch.expiry}` : ""}
            </div>
          )}

          {greeks && (
            <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 8, marginBottom: 14 }}>
              {[
                ["Delta (Δ)", greeks.signed_delta],
                ["Gamma (Γ)", greeks.gamma],
                ["Theta/hr (Θ)", greeks.theta_hr],
                ["Vega (ν)", greeks.vega],
              ].map(([k, v]) => (
                <div key={String(k)} className="stat-tile">
                  <div className="mut" style={{ fontSize: 11 }}>{k}</div>
                  <div style={{ fontWeight: 800, fontSize: 14, marginTop: 2 }}>{String(v ?? "—")}</div>
                </div>
              ))}
            </div>
          )}

          {ch?.ladder?.length ? (
            <div className="table-scroll tall">
              <table>
                <thead>
                  <tr>
                    <th className="r">CE OI</th>
                    <th className="r">CE 5m Δ</th>
                    <th className="r">CE ₹</th>
                    <th>Strike</th>
                    <th className="r">PE ₹</th>
                    <th className="r">PE 5m Δ</th>
                    <th className="r">PE OI</th>
                  </tr>
                </thead>
                <tbody>
                  {(ch.ladder as OptionChainLadderRow[]).map((r) => {
                    const c5 = Number(r.ce_oi_5m ?? r.ce_doi ?? 0);
                    const p5 = Number(r.pe_oi_5m ?? r.pe_doi ?? 0);
                    const fk = (v: number) => `${v >= 0 ? "+" : ""}${Math.round(v / 1000)}k`;
                    return (
                      <tr
                        key={r.strike}
                        style={r.strike === ch?.atm ? { background: "var(--accent-dim)", fontWeight: 750 } : undefined}
                      >
                        <td className="r">{Math.round((r.ce_oi || 0) / 1000)}k</td>
                        <td className={`r mono ${c5 > 0 ? "down" : c5 < 0 ? "up" : "mut"}`}>{c5 ? fk(c5) : "0k"}</td>
                        <td className="r up" style={{ fontWeight: 650 }}>{r.ce_ltp ? r.ce_ltp.toFixed(1) : "—"}</td>
                        <td className="mono">{r.strike}</td>
                        <td className="r down" style={{ fontWeight: 650 }}>{r.pe_ltp ? r.pe_ltp.toFixed(1) : "—"}</td>
                        <td className={`r mono ${p5 > 0 ? "up" : p5 < 0 ? "down" : "mut"}`}>{p5 ? fk(p5) : "0k"}</td>
                        <td className="r">{Math.round((r.pe_oi || 0) / 1000)}k</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="mut">No recorded NSE option-chain CSV on disk yet — populates automatically on next session open.</div>
          )}
        </div>
      </section>

      <section className="card">
        <div className="sec-bar">
          <div>
            <div className="sec-title">30-Minute Advisor &amp; Orderflow</div>
            <div className="sec-sub">Multi-indicator checklist &amp; 50-stock cash/futures breadth</div>
          </div>
          <span className={`chip ${gates.sessionOk ? "ok" : ""}`}>
            {gates.sessionOk ? "✓ 09:20–15:10 Open" : "Last Session Snapshot"}
          </span>
        </div>
        <div className="card-body">
          {S?.option ? (
            <div style={{ marginBottom: 16 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <strong style={{ fontSize: 14 }}>
                  30-Min View:{" "}
                  {isNoEdgeProbability(Math.round(S.option.prob * 100), 3)
                    ? `No edge (${Math.round(S.option.prob * 100)}%)`
                    : `${S.option.lean} (${Math.round(S.option.prob * 100)}%)`}
                </strong>
                <span className={`chip ${S.option.verdict === "NO TRADE" ? "warn" : "ok"}`}>{S.option.verdict}</span>
              </div>
              <div className="mut" style={{ marginTop: 4 }}>{S.option.strength}</div>
              {S.position ? (
                <div className="pos-box tabular" style={{ marginTop: 10 }}>
                  <div style={{ display: "flex", justifyContent: "space-between" }}>
                    <strong>30m {S.position.side} × {S.position.lots || 1}L: {S.position.action}</strong>
                    <span>{S.position.time_left_min}m left</span>
                  </div>
                  <button
                    className="btn warn-btn"
                    style={{ width: "100%", marginTop: 10 }}
                    onClick={() => void pos30Act({ action: "close" })}
                  >
                    Close 30m Paper Position
                  </button>
                </div>
              ) : (
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10, marginTop: 12 }}>
                  <button
                    className="btn call-btn"
                    disabled={!gates.sessionOk || !gates.feedOk}
                    onClick={() => void pos30Act({ action: "open", side: "CALL" })}
                  >
                    ▲ Track 30m CALL
                  </button>
                  <button
                    className="btn put-btn"
                    disabled={!gates.sessionOk || !gates.feedOk}
                    onClick={() => void pos30Act({ action: "open", side: "PUT" })}
                  >
                    ▼ Track 30m PUT
                  </button>
                </div>
              )}
            </div>
          ) : (
            <div className="mut">Loading 30-minute view…</div>
          )}

          <div className="why-note">
            <strong style={{ color: "var(--ink)" }}>
              {D?.flow?.cached ? (
                <>Last Session Cash &amp; Futures Flow Snapshot:</>
              ) : (
                <>50-Stock Cash &amp; Futures Flow:</>
              )}
            </strong>{" "}
            {D?.flow?.lean?.label || (D?.open ? "Standby" : "Market closed — resumes 09:15 IST")}
            {D?.flow?.cached && D?.flow?.saved_date ? ` (${D.flow.saved_date} ${D.flow.saved_time || "close"})` : ""} · Breadth{" "}
            {D?.flow?.adv ?? "—"} advancing / {D?.flow?.dec ?? "—"} declining ·{" "}
            <span>
              OBI {D?.flow?.obi != null ? fmtSgn(Number(D.flow.obi), 2) : "—"}{" "}
              <InfoTip text="Order-Book Imbalance (OBI): waiting buy vs sell quantity in Nifty futures (+0.15+ = buyers stacked, −0.15− = sellers stacked)." />
            </span>
            {D?.flow?.sectors && (
              <div className="mut tabular" style={{ marginTop: 6, fontSize: 11.5 }}>
                <strong>Sector Breadth:</strong>{" "}
                Financials {D.flow.sectors.financials?.adv ?? 0}/{D.flow.sectors.financials?.total ?? 0} (
                {D.flow.sectors.financials?.lean || "NEUTRAL"}) · IT {D.flow.sectors.it?.adv ?? 0}/
                {D.flow.sectors.it?.total ?? 0} ({D.flow.sectors.it?.lean || "NEUTRAL"}) · Top-10 Heavyweights{" "}
                {D.flow.sectors.top10?.adv ?? 0}/{D.flow.sectors.top10?.total ?? 0} (
                {D.flow.sectors.top10?.lean || "NEUTRAL"})
              </div>
            )}
          </div>
        </div>
      </section>
    </div>
  );
}
