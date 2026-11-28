import { PriceChart } from "../components/PriceChart";
import { ScalpTicket } from "../components/ScalpTicket";
import { fmtRs, fmtSgn, isNoEdgeProbability, pnlCls, type GateCheckResult } from "../gates";
import type {
  ArmedOrder,
  BarPoint,
  HorizonForecast,
  ScalpClosedTradeRow,
  ScalpPosition,
  ScalpReading,
  ScalpState,
} from "../types";

interface TradeWorkspaceProps {
  D: ScalpState | null | undefined;
  S: Record<string, any> | null | undefined;
  R: ScalpReading | null;
  C: ScalpReading | null;
  P: ScalpPosition | null;
  M: ScalpState["model"];
  bars: BarPoint[];
  chartTf: "1m" | "5m";
  setChartTf: (tf: "1m" | "5m") => void;
  theme: "dark" | "light";
  livePrice: number | null;
  sseConnected: boolean;
  sharedEq: number;
  edgeProven: boolean;
  gates: GateCheckResult;
  armed: ArmedOrder | null;
  setArmed: (a: ArmedOrder | null) => void;
  nowMs: number;
  armManual: (side: "CALL" | "PUT") => Promise<void>;
  confirmManual: () => Promise<void>;
  scalpAct: (payload: Record<string, unknown>, okMsg?: string) => Promise<void>;
}

export function TradeWorkspace({
  D,
  S,
  R,
  C,
  P,
  M,
  bars,
  chartTf,
  setChartTf,
  theme,
  livePrice,
  sseConnected,
  sharedEq,
  edgeProven,
  gates,
  armed,
  setArmed,
  nowMs,
  armManual,
  confirmManual,
  scalpAct,
}: TradeWorkspaceProps) {
  return (
    <div className="trade-layout">
      <div className="trade-main">
        {/* CHART + MULTI-HORIZON FORECAST CARD */}
        <section className="card">
          <div className="sec-bar">
            <div>
              <div className="sec-title">Price Action &amp; Session VWAP</div>
              <div className="sec-sub">{D?.history_days || 0} days 1m history · Real-time VWAP &amp; EMA 20 structure</div>
            </div>
            <div className="seg">
              <button className={chartTf === "1m" ? "on" : ""} onClick={() => setChartTf("1m")}>
                1m Micro
              </button>
              <button className={chartTf === "5m" ? "on" : ""} onClick={() => setChartTf("5m")}>
                5m Session
              </button>
            </div>
          </div>

          <PriceChart
            bars={bars}
            tf={chartTf}
            theme={theme}
            livePrice={livePrice}
            openPosition={P}
          />

          {/* 4-Horizon Forecast Cards */}
          <div className="hz-strip tabular">
            <div className="hz-cell">
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11.5 }}>
                <span style={{ fontWeight: 700 }}>1m Micro</span>
                <span className="mut mono">{R?.bar || "—"}</span>
              </div>
              {R ? (
                (() => {
                  const up = Math.round(R.next1.p_up * 100);
                  const dn = 100 - up;
                  const noEdge = isNoEdgeProbability(up, 2);
                  return (
                    <>
                      <div className="prob-bar">
                        {noEdge ? (
                          <div className="n">No edge ({dn}% / {up}%)</div>
                        ) : (
                          <>
                            <div className="d" style={{ width: `${Math.min(74, Math.max(26, dn))}%` }}>▼ {dn}%</div>
                            <div className="u" style={{ width: `${100 - Math.min(74, Math.max(26, dn))}%` }}>▲ {up}%</div>
                          </>
                        )}
                      </div>
                      <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11.5 }}>
                        <span className="mut">±{R.next1.move_pts}p typ</span>
                        <span className={pnlCls(R.ev_best)} style={{ fontWeight: 700 }}>
                          {R.best} {fmtSgn(R.ev_best, 2)}p
                        </span>
                      </div>
                    </>
                  );
                })()
              ) : (
                <div className="prob-bar"><div className="n">Calibrating…</div></div>
              )}
            </div>

            {((S?.horizons || []) as HorizonForecast[]).slice(0, 3).map((h) => {
              const dn = Math.round((h.p_down ?? 0.5) * 100);
              const up = 100 - dn;
              const noEdge = h.key !== "NOW" && isNoEdgeProbability(up, 2);
              return (
                <div className="hz-cell" key={h.key}>
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11.5 }}>
                    <span style={{ fontWeight: 700 }}>5m · {h.key}</span>
                    <span className="mut mono">{h.window}</span>
                  </div>
                  {h.late ? (
                    <div className="prob-bar"><div className="n">Closed · 09:15 AM</div></div>
                  ) : (
                    <div className="prob-bar">
                      {noEdge ? (
                        <div className="n">No edge ({dn}% / {up}%)</div>
                      ) : (
                        <>
                          <div className="d" style={{ width: `${Math.min(74, Math.max(26, dn))}%` }}>▼ {dn}%</div>
                          <div className="u" style={{ width: `${100 - Math.min(74, Math.max(26, dn))}%` }}>▲ {up}%</div>
                        </>
                      )}
                    </div>
                  )}
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11.5 }} className="mut">
                    <span>Exp {fmtSgn(h.exp_pts || 0, 0)}p</span>
                        <span>{h.lo && h.hi ? `${Math.round(h.lo)}–${Math.round(h.hi)}` : "—"}</span>
                  </div>
                </div>
              );
            })}
          </div>
        </section>

        {/* UNIFIED EXECUTION & SHADOW LEDGER CARD */}
        <section className="card">
          <div className="sec-bar">
            <span className="sec-title">Paper Scalps &amp; Shadow Telemetry</span>
            <span className="sec-sub tabular">
              Shared Portfolio Equity ₹{Math.round(sharedEq).toLocaleString("en-IN")} (1 Pool)
            </span>
          </div>
          <div className="card-body">
            {["signal", "manual", "shadow"].map((bk) => {
              const t = D?.today?.[bk];
              if (!t) return null;
              const title =
                bk === "signal"
                  ? "Verified Signals (Execution)"
                  : bk === "manual"
                    ? "Confirmed Manual (Execution)"
                    : "Shadow Telemetry (Zero Capital)";
              return (
                <div key={bk} style={{ marginBottom: 14 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
                    <span style={{ fontWeight: 700 }}>
                      {title}{" "}
                      <span className="mut" style={{ fontWeight: 500 }}>
                        · {t.trades} tr ({t.wins}W, PF {t.profit_factor ?? "—"})
                      </span>
                    </span>
                    <span className={`tabular ${pnlCls(t.rs)}`} style={{ fontWeight: 700 }}>
                      Today {fmtRs(t.rs)} · Pool ₹{Math.round(t.balance).toLocaleString("en-IN")}
                    </span>
                  </div>
                  {t.last?.length > 0 && (
                    <table className="tabular">
                      <thead>
                        <tr>
                          <th>Side</th>
                          <th>In</th>
                          <th>Out</th>
                          <th>Exit</th>
                          <th className="r">Lots</th>
                          <th className="r">Opt Pts</th>
                          <th className="r">P&amp;L ₹</th>
                          <th className="r">Pool Balance ₹</th>
                        </tr>
                      </thead>
                      <tbody>
                        {(t.last as ScalpClosedTradeRow[]).slice(0, 8).map((r, idx: number) => (
                          <tr key={idx}>
                            <td className={r.side === "CALL" ? "up" : "down"} style={{ fontWeight: 700 }}>
                              {r.side === "CALL" ? "▲ CALL" : "▼ PUT"}
                            </td>
                            <td className="mono">{r.entry_time}</td>
                            <td className="mono">{r.exit_time}</td>
                            <td>{r.reason}</td>
                            <td className="r">{r.lots}</td>
                            <td className={`r ${pnlCls(r.option_pts)}`}>{fmtSgn(r.option_pts, 1)}</td>
                            <td className={`r ${pnlCls(r.rs)}`} style={{ fontWeight: 700 }}>{fmtRs(r.rs)}</td>
                            <td className="r">₹{Math.round(r.balance).toLocaleString("en-IN")}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  )}
                </div>
              );
            })}
            {!D?.today?.signal && !D?.today?.manual && !D?.today?.shadow && (
              <div className="mut">No valid-session paper scalps closed yet today.</div>
            )}
          </div>
        </section>
      </div>

      {/* RIGHT COLUMN: ORDER TICKET CARD + LIVE TAPE CARD */}
      <aside className="trade-ticket" id="scalpTop">
        <ScalpTicket
          D={D}
          R={R}
          C={C}
          P={P}
          M={M}
          edgeProven={edgeProven}
          gates={gates}
          armed={armed}
          setArmed={setArmed}
          nowMs={nowMs}
          armManual={armManual}
          confirmManual={confirmManual}
          scalpAct={scalpAct}
        />

        <section className="card">
          <div className="sec-bar">
            <span className="sec-title">Live Index Tape</span>
            <span className={`chip ${sseConnected ? "ok" : ""}`}>{sseConnected ? "SSE Live" : "Polling"}</span>
          </div>
          <div className="card-body mono">
            {(D?.tape || []).length === 0 ? (
              <div className="mut" style={{ fontFamily: "inherit" }}>Waiting for live NSE ticks…</div>
            ) : (
              (D?.tape || []).slice(0, 10).map((tk, i) => (
                <div
                  key={i}
                  style={{
                    display: "grid",
                    gridTemplateColumns: "68px 1fr auto",
                    padding: "4px 0",
                    borderBottom: i === Math.min((D?.tape?.length || 1) - 1, 9) ? 0 : "1px solid var(--border)",
                    fontSize: 12,
                  }}
                >
                  <span className="mut">{tk.t}</span>
                  <span className={pnlCls(tk.d)} style={{ fontWeight: 650 }}>{tk.p.toFixed(2)}</span>
                  <span className={pnlCls(tk.d)}>
                    {tk.d ? `${tk.d > 0 ? "▲ " : "▼ "}${fmtSgn(tk.d, 2)}` : "·"}
                  </span>
                </div>
              ))
            )}
          </div>
        </section>
      </aside>
    </div>
  );
}
