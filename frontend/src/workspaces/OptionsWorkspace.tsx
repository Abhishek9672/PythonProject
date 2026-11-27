import { isNoEdgeProbability, type GateCheckResult } from "../gates";
import type { ScalpState } from "../types";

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
      <div className="card">
        <div className="sec-bar">
          <span className="sec-title">NSE OPTION CHAIN DOM &amp; BLACK-SCHOLES GREEKS</span>
          <span className="mono mut" style={{ fontSize: 11 }}>
            ATM {D?.chain?.atm ?? "—"} · PCR {D?.chain?.pcr ?? "—"} · IV {D?.chain?.atm_iv ?? "—"}%
          </span>
        </div>
        <div className="card-body mono">
          {greeks && (
            <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 6, marginBottom: 10 }}>
              {[
                ["DELTA (Δ)", greeks.signed_delta],
                ["GAMMA (Γ)", greeks.gamma],
                ["THETA/HR (Θ)", greeks.theta_hr],
                ["VEGA (ν)", greeks.vega],
              ].map(([k, v]) => (
                <div key={String(k)} style={{ background: "var(--bg-2)", padding: "6px 8px", borderRadius: 6, textAlign: "center" }}>
                  <div className="mut" style={{ fontSize: 10 }}>{k}</div>
                  <div style={{ fontWeight: 800, marginTop: 2 }}>{String(v ?? "—")}</div>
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
                {D.chain.ladder.map((r: any) => (
                  <tr
                    key={r.strike}
                    style={r.strike === D.chain?.atm ? { background: "var(--accent-dim)", fontWeight: 800 } : undefined}
                  >
                    <td className="r">{Math.round((r.ce_oi || 0) / 1000)}k</td>
                    <td className="r up">{r.ce_ltp ? r.ce_ltp.toFixed(1) : "—"}</td>
                    <td>{r.strike}</td>
                    <td className="r down">{r.pe_ltp ? r.pe_ltp.toFixed(1) : "—"}</td>
                    <td className="r">{Math.round((r.pe_oi || 0) / 1000)}k</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <div className="mut">Live NSE option chain populates automatically during trading hours.</div>
          )}
        </div>
      </div>

      <div className="card">
        <div className="sec-bar">
          <span className="sec-title">30-MIN ADVISOR &amp; 50-STOCK ORDERFLOW</span>
          <span className="mono mut" style={{ fontSize: 11 }}>
            {gates.sessionOk ? "✓ 09:20–15:10 Open" : "✗ Locked outside session"}
          </span>
        </div>
        <div className="card-body">
          {S?.option ? (
            <div style={{ marginBottom: 14 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <strong>
                  30-Min:{" "}
                  {isNoEdgeProbability(Math.round(S.option.prob * 100), 3)
                    ? `No edge (${Math.round(S.option.prob * 100)}%)`
                    : `${S.option.lean} (${Math.round(S.option.prob * 100)}%)`}
                </strong>
                <span className={`chip ${S.option.verdict === "NO TRADE" ? "warn" : "ok"}`}>{S.option.verdict}</span>
              </div>
              <div className="mut" style={{ marginTop: 4 }}>{S.option.strength}</div>
              {S.position ? (
                <div className="pos-box mono">
                  <div style={{ display: "flex", justifyContent: "space-between" }}>
                    <strong>30m {S.position.side} × {S.position.lots || 1}L: {S.position.action}</strong>
                    <span>{S.position.time_left_min}m left</span>
                  </div>
                  <button
                    className="btn warn-btn"
                    style={{ width: "100%", marginTop: 8 }}
                    onClick={() => void pos30Act({ action: "close" })}
                  >
                    Close 30m Paper Position
                  </button>
                </div>
              ) : (
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8, marginTop: 10 }}>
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

          <div className="sec-title" style={{ margin: "14px 0 6px" }}>50-STOCK CASH &amp; FUTURES FLOW</div>
          <div className="mono mut">
            Verdict: <strong>{D?.flow?.lean?.label || "STANDBY"}</strong> · Breadth {D?.flow?.adv ?? "—"} ▲ / {D?.flow?.dec ?? "—"} ▼
          </div>
        </div>
      </div>
    </div>
  );
}
