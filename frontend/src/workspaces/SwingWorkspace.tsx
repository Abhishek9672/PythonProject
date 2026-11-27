import { fmtRs, fmtSgn, pnlCls } from "../gates";
import type { DashState, PortfolioExposure } from "../types";

interface SwingWorkspaceProps {
  port: PortfolioExposure | null | undefined;
  dash: DashState | null | undefined;
}

export function SwingWorkspace({ port, dash }: SwingWorkspaceProps) {
  const S = dash?.struct;
  return (
    <div className="grid-2">
      <div className="card">
        <div className="sec-bar">
          <span className="sec-title">CROSS-BOOK SHARED RISK &amp; PENDING RESERVATIONS</span>
          <span className="mono mut" style={{ fontSize: 11 }}>
            Reservations: {port?.reservations_count || 0} (₹{Math.round(port?.reserved_risk_rs || 0).toLocaleString("en-IN")})
          </span>
        </div>
        <div className="card-body mono">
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
                    <td>{k}{v.stale_open_pos ? " (stale P&L zeroed)" : ""}</td>
                    <td className={v.execution ? "up" : "mut"}>{v.execution ? "EXECUTION" : "RESEARCH"}</td>
                    <td className="r">{v.open_count || 0}</td>
                    <td className="r">₹{Math.round(v.open_risk_rs || 0).toLocaleString("en-IN")}</td>
                    <td className={`r ${pnlCls(net)}`}>{fmtRs(net)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>

          {(S?.global || []).length > 0 && (
            <>
              <div className="sec-title" style={{ margin: "14px 0 6px" }}>GLOBAL CROSS-ASSET MATRIX</div>
              <table>
                <thead>
                  <tr><th>Asset</th><th className="r">30m</th><th className="r">24h</th><th className="r">Last</th></tr>
                </thead>
                <tbody>
                  {(S?.global || []).slice(0, 6).map((g: any) => (
                    <tr key={g.name}>
                      <td>{g.name}</td>
                      <td className={`r ${pnlCls(g.m30)}`}>{fmtSgn(g.m30, 1)}%</td>
                      <td className={`r ${pnlCls(g.m24)}`}>{g.m24 === null ? "—" : `${fmtSgn(g.m24, 1)}%`}</td>
                      <td className="r mut">{g.last}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </>
          )}
        </div>
      </div>

      <div className="card">
        <div className="sec-bar">
          <span className="sec-title">SWING BOT POSITIONS, TRADES &amp; WIRE</span>
          <span className="mono mut" style={{ fontSize: 11 }}>{dash?.bot_owner || "—"}</span>
        </div>
        <div className="card-body mono">
          {(dash?.bot?.positions || []).length === 0 && (dash?.bot?.options || []).length === 0 ? (
            <div className="mut">No open swing stock or option positions.</div>
          ) : (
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
                {(dash?.bot?.positions || []).map((p: any) => (
                  <tr key={p.symbol}>
                    <td>{p.symbol}</td>
                    <td className="r">{p.qty}</td>
                    <td className="r">{p.entry}</td>
                    <td className="r">{p.stop}</td>
                    <td className="r">{p.target}</td>
                  </tr>
                ))}
                {(dash?.bot?.options || []).map((o: any) => (
                  <tr key={o.name}>
                    <td>{o.name}</td>
                    <td className="r">{o.qty}</td>
                    <td className="r">{o.entry}</td>
                    <td className="r">{o.stop}</td>
                    <td className="r">{o.target}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}

          {(S?.news?.items || []).length > 0 && (
            <>
              <div className="sec-title" style={{ margin: "14px 0 6px" }}>UNIFIED 6-HOUR FINANCIAL WIRE</div>
              {(S?.news?.items || []).slice(0, 6).map((item: any, idx: number) => (
                <div key={idx} style={{ padding: "5px 0", borderBottom: "1px solid var(--border)", fontSize: 11.5 }}>
                  <span className={`chip ${item.side === "CALL" ? "ok" : item.side === "PUT" ? "bad" : ""}`}>
                    {item.side}
                  </span>
                  <span>{item.title}</span>
                </div>
              ))}
            </>
          )}
        </div>
      </div>
    </div>
  );
}
