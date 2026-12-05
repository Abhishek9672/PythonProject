import { InfoTip } from "../components/InfoTip";
import { fmtRs, fmtSgn, pnlCls } from "../gates";
import type { DashState, GlobalAssetRow, NewsWireItem, PortfolioExposure, SwingPositionRow } from "../types";

interface SwingWorkspaceProps {
  port: PortfolioExposure | null | undefined;
  dash: DashState | null | undefined;
}

export function SwingWorkspace({ port, dash }: SwingWorkspaceProps) {
  const S = dash?.struct;
  return (
    <div className="grid-2">
      <section className="card">
        <div className="sec-bar">
          <div>
            <div className="sec-title">Cross-Book Shared Risk &amp; Reservations</div>
            <div className="sec-sub">Unified capital ledger across swing, options, scalper &amp; 30m books</div>
          </div>
          <span className="chip tabular">
            Net Beta {fmtSgn(port?.net_beta_pct || 0, 0)}% β{" "}
            <InfoTip text="Net Beta: net directional Nifty 50 exposure across open stocks & options (+ = net long, − = net short, capped at ±60% of capital)." />{" "}
            · Reservations: {port?.reservations_count || 0} (₹{Math.round(port?.reserved_risk_rs || 0).toLocaleString("en-IN")})
          </span>
        </div>
        <div className="card-body tabular">
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Book</th>
                  <th>Scope</th>
                  <th className="r">Open</th>
                  <th className="r">Open Risk ₹</th>
                  <th className="r">Today Net ₹</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(port?.books || {}).map(([k, v]) => {
                  const net = (v.realised_today_rs || 0) + (v.unrealised_rs || 0);
                  return (
                    <tr key={k}>
                      <td style={{ fontWeight: 650 }}>{k}{v.stale_open_pos ? " (stale P&L zeroed)" : ""}</td>
                      <td className={v.execution ? "up" : "mut"} style={{ fontWeight: 650 }}>
                        {v.execution ? "Execution" : "Research"}
                      </td>
                      <td className="r">{v.open_count || 0}</td>
                      <td className="r">₹{Math.round(v.open_risk_rs || 0).toLocaleString("en-IN")}</td>
                      <td className={`r ${pnlCls(net)}`} style={{ fontWeight: 700 }}>{fmtRs(net)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {(S?.global || []).length > 0 && (
            <div style={{ marginTop: 18 }}>
              <div className="sec-title" style={{ marginBottom: 8 }}>Global Cross-Asset Matrix</div>
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr><th>Asset</th><th className="r">30m</th><th className="r">24h</th><th className="r">Last</th></tr>
                  </thead>
                  <tbody>
                    {((S?.global || []) as GlobalAssetRow[]).map((g) => (
                      <tr key={g.name}>
                        <td style={{ fontWeight: 600 }}>{g.name}</td>
                        <td className={`r ${pnlCls(g.m30)}`}>{fmtSgn(g.m30, 1)}%</td>
                        <td className={`r ${pnlCls(g.m24)}`}>{g.m24 === null ? "—" : `${fmtSgn(g.m24, 1)}%`}</td>
                        <td className="r mut mono">{g.last}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      </section>

      <section className="card">
        <div className="sec-bar">
          <div>
            <div className="sec-title">Swing Positions &amp; India/Macro Financial Wire</div>
            <div className="sec-sub">Market-filtered headlines · Tagged Neutral unless high-confidence directional</div>
          </div>
          <span className="chip">{dash?.bot_owner || "Idle"}</span>
        </div>
        <div className="card-body tabular">
          {(dash?.bot?.positions || []).length === 0 && (dash?.bot?.options || []).length === 0 ? (
            <div className="mut">No open swing stock or option positions.</div>
          ) : (
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>Symbol</th>
                    <th className="r">Qty</th>
                    <th className="r">Entry</th>
                    <th className="r">Stop</th>
                    <th className="r">Target</th>
                  </tr>
                </thead>
                <tbody>
                  {((dash?.bot?.positions || []) as SwingPositionRow[]).map((p) => (
                    <tr key={p.symbol}>
                      <td style={{ fontWeight: 700 }}>{p.symbol}</td>
                      <td className="r">{p.qty}</td>
                      <td className="r">{p.entry}</td>
                      <td className="r">{p.stop}</td>
                      <td className="r">{p.target}</td>
                    </tr>
                  ))}
                  {((dash?.bot?.options || []) as SwingPositionRow[]).map((o) => (
                    <tr key={o.name}>
                      <td style={{ fontWeight: 700 }}>{o.name}</td>
                      <td className="r">{o.qty}</td>
                      <td className="r">{o.entry}</td>
                      <td className="r">{o.stop}</td>
                      <td className="r">{o.target}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {(S?.news?.items || []).length > 0 && (
            <div style={{ marginTop: 18 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
                <span className="sec-title">6-Hour Market-Relevant Wire ({(S?.news?.items || []).length})</span>
                {S?.news?.information_only !== false && (
                  <span className="chip warn" style={{ fontSize: 10.5, padding: "1px 7px" }}>
                    Information only · Excluded from decisions
                  </span>
                )}
              </div>
              <div className="list-scroll">
                {((S?.news?.items || []) as NewsWireItem[]).map((item, idx: number) => {
                  const badge = item.side === "CALL" ? "CALL" : item.side === "PUT" ? "PUT" : "Neutral";
                  const cls = item.side === "CALL" ? "ok" : item.side === "PUT" ? "bad" : "";
                  return (
                    <div key={idx} style={{ padding: "7px 0", borderBottom: "1px solid var(--border)", fontSize: 12.5 }}>
                      <span className={`chip ${cls}`}>{badge}</span>
                      {item.classification_source === "llm" && (
                        <span className="chip ok" style={{ fontSize: 10, padding: "1px 6px" }}>LLM</span>
                      )}
                      <span>{item.title}</span>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
