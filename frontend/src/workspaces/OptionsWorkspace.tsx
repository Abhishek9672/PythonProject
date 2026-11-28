import { isNoEdgeProbability, type GateCheckResult } from "../gates";
import type { OptionChainLadderRow, ScalpState } from "../types";

interface OptionsWorkspaceProps {
  D: ScalpState | null | undefined;
  S: Record<string, any> | null | undefined;
  gates: GateCheckResult;
  pos30Act: (payload: Record<string, unknown>) => Promise<void>;
}

export function OptionsWorkspace({ D, S, gates, pos30Act }: OptionsWorkspaceProps) {
  const bestSide = (D?.live || D?.signal)?.best || "CALL";
  const greeks = D?.chain?.greeks?.[bestSide] || D?.chain?.greeks?.CALL;

  return (
    <div className="grid-2">
      <section className="card">
        <div className="sec-bar">
          <div>
            <div className="sec-title">NSE Option Chain &amp; Greeks</div>
            <div className="sec-sub">Live depth of market around ATM strike</div>
          </div>
          <span className="chip tabular">
            ATM {D?.chain?.atm ?? "—"} · PCR {D?.chain?.pcr ?? "—"} · IV {D?.chain?.atm_iv ?? "—"}%
          </span>
        </div>
        <div className="card-body tabular">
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

          {D?.chain?.ladder?.length ? (
            <table>
              <thead>
                <tr>
                  <th className="r">CE OI</th>
                  <th className="r">CE ₹</th>
                  <th>Strike</th>
                  <th className="r">PE ₹</th>
                  <th className="r">PE OI</th>
                </tr>
              </thead>
              <tbody>
                {(D.chain.ladder as OptionChainLadderRow[]).map((r) => (
                  <tr
                    key={r.strike}
                    style={r.strike === D.chain?.atm ? { background: "var(--accent-dim)", fontWeight: 750 } : undefined}
                  >
                    <td className="r">{Math.round((r.ce_oi || 0) / 1000)}k</td>
                    <td className="r up" style={{ fontWeight: 650 }}>{r.ce_ltp ? r.ce_ltp.toFixed(1) : "—"}</td>
                    <td className="mono">{r.strike}</td>
                    <td className="r down" style={{ fontWeight: 650 }}>{r.pe_ltp ? r.pe_ltp.toFixed(1) : "—"}</td>
                    <td className="r">{Math.round((r.pe_oi || 0) / 1000)}k</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <div className="mut">Live NSE option chain populates automatically during trading hours.</div>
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
            {gates.sessionOk ? "✓ 09:20–15:10 Open" : "Outside session"}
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
            <strong style={{ color: "var(--ink)" }}>50-Stock Cash &amp; Futures Flow:</strong>{" "}
            {D?.flow?.lean?.label || "Standby"} · Breadth {D?.flow?.adv ?? "—"} advancing / {D?.flow?.dec ?? "—"} declining
          </div>
        </div>
      </section>
    </div>
  );
}
