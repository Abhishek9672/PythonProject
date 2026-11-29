import { DecisionBar } from "../components/DecisionBar";
import { LivePositionPanel } from "../components/LivePositionPanel";
import { PriceChart } from "../components/PriceChart";
import { ScalpTicket } from "../components/ScalpTicket";
import { fmtRs, fmtSgn, isNoEdgeProbability, pnlCls, type GateCheckResult } from "../gates";
import type {
  ArmedOrder,
  BarPoint,
  DailySummaryCardData,
  HorizonForecast,
  ScalpClosedTradeRow,
  ScalpPosition,
  ScalpReading,
  ScalpState,
} from "../types";

interface TradeWorkspaceProps {
  D: ScalpState | null | undefined;
  S: Record<string, unknown> | null | undefined;
  R: ScalpReading | null;
  C: ScalpReading | null;
  P: ScalpPosition | null;
  M: ScalpState["model"];
  bars: BarPoint[];
  chartTf: "1m" | "5m" | "15m";
  setChartTf: (tf: "1m" | "5m" | "15m") => void;
  theme: "dark" | "light";
  livePrice: number | null;
  sseConnected: boolean;
  sharedEq: number;
  edgeProven: boolean;
  gates: GateCheckResult;
  armed: ArmedOrder | null;
  cancelArm: () => void;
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
  edgeProven,
  gates,
  armed,
  cancelArm,
  nowMs,
  armManual,
  confirmManual,
  scalpAct,
}: TradeWorkspaceProps) {
  const recentAll = ((D?.today?.recent_all || []) as ScalpClosedTradeRow[]);
  const summaryCard = (D?.today?.summary_card || null) as DailySummaryCardData | null;
  const horizons = ((S?.horizons || []) as HorizonForecast[]).slice(0, 3);

  const isFeedLive = Boolean(D?.open && gates.feedOk && sseConnected);
  const lastBarTime = R?.bar || C?.bar || (bars.length > 0 ? bars[bars.length - 1].label : null);
  const lastSessDate = D?.last_tick_label || (D?.bars_1m_date ? `${D.bars_1m_date.slice(5)} ${lastBarTime || "15:29"}` : lastBarTime || "15:29");
  const tapeBadgeText = isFeedLive
    ? "● Live Feed"
    : D?.open
      ? `last tick ${lastSessDate} · feed stale`
      : `last tick ${lastSessDate} · feed idle`;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      {/* 1. PUT THE DECISION FIRST */}
      <DecisionBar D={D} R={R} C={C} P={P} M={M} edgeProven={edgeProven} gates={gates} />

      {/* 2. PROMINENT LIVE POSITION PANEL WHILE A TRADE IS OPEN */}
      {P && <LivePositionPanel P={P} nowMs={nowMs} scalpAct={scalpAct} />}

      <div className="trade-layout">
        <div className="trade-main">
          {/* 3. CHART + OPTIONAL MULTI-HORIZON POPOVER */}
          <section className="card">
            <div className="sec-bar">
              <div>
                <div className="sec-title">Price Action, Regime Shading &amp; Trade Markers</div>
                <div className="sec-sub">
                  {D?.history_days || 0}d history · Session VWAP, EMA {chartTf === "15m" ? 8 : chartTf === "5m" ? 12 : 20}, Prev Close, Day Open &amp; Entry/Exit markers
                </div>
              </div>
              <div className="seg">
                <button className={chartTf === "5m" ? "on" : ""} onClick={() => setChartTf("5m")}>
                  5m Decision
                </button>
                <button className={chartTf === "15m" ? "on" : ""} onClick={() => setChartTf("15m")}>
                  15m Context
                </button>
                <button className={chartTf === "1m" ? "on" : ""} onClick={() => setChartTf("1m")}>
                  1m Micro
                </button>
              </div>
            </div>

            <PriceChart
              bars={bars}
              tf={chartTf}
              theme={theme}
              livePrice={livePrice}
              openPosition={P}
              recentTrades={recentAll}
            />

            {horizons.length > 0 && (
              <details className="hz-details tabular">
                <summary>
                  <span>Multi-Horizon Context (5m · 10m · 30m Cones)</span>
                  <span className="mut">Click to inspect secondary horizon probabilities</span>
                </summary>
                <div className="hz-strip">
                  {horizons.map((h) => {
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
                          <div className="prob-bar">
                            <div className="n">Closed · 09:15 AM</div>
                          </div>
                        ) : (
                          <div className="prob-bar">
                            {noEdge ? (
                              <div className="n">No edge ({dn}% / {up}%)</div>
                            ) : (
                              <>
                                <div className="d" style={{ width: `${Math.min(74, Math.max(26, dn))}%` }}>
                                  ▼ {dn}%
                                </div>
                                <div className="u" style={{ width: `${100 - Math.min(74, Math.max(26, dn))}%` }}>
                                  ▲ {up}%
                                </div>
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
              </details>
            )}
          </section>

          {/* 6.3 DAILY / SESSION PROFIT-CAPTURE SUMMARY CARD */}
          {summaryCard && (
            <section className="card tabular" data-testid="daily-summary-card">
              <div className="sec-bar">
                <div>
                  <div className="sec-title">
                    {summaryCard.is_today ? "Today's Profit-Capture Summary" : `Latest Session Summary (${summaryCard.session_date})`}
                  </div>
                  <div className="sec-sub">
                    {summaryCard.scope} · CALL vs PUT mix, ₹ captured vs peak available &amp; exit reasons
                  </div>
                </div>
                <span className={`chip ${pnlCls(summaryCard.net_rs)}`} style={{ fontWeight: 750 }}>
                  Net {fmtRs(summaryCard.net_rs)}
                </span>
              </div>
              <div className="card-body">
                <div className="live-pos-grid" style={{ marginBottom: 10 }}>
                  <div className="stat-tile">
                    <div className="mut" style={{ fontSize: 11 }}>Trades (CALL / PUT)</div>
                    <div style={{ fontWeight: 800, fontSize: 15 }}>
                      {summaryCard.total_trades} ({summaryCard.calls}C / {summaryCard.puts}P)
                    </div>
                  </div>
                  <div className="stat-tile">
                    <div className="mut" style={{ fontSize: 11 }}>Win Rate</div>
                    <div style={{ fontWeight: 800, fontSize: 15 }}>{summaryCard.win_pct}%</div>
                  </div>
                  <div className="stat-tile">
                    <div className="mut" style={{ fontSize: 11 }}>₹ Captured vs Peak</div>
                    <div className="up" style={{ fontWeight: 800, fontSize: 15 }}>
                      {fmtRs(summaryCard.captured_rs)} / {fmtRs(summaryCard.peak_available_rs)} ({summaryCard.capture_pct}%)
                    </div>
                  </div>
                  <div className="stat-tile">
                    <div className="mut" style={{ fontSize: 11 }}>Left Behind From Peak</div>
                    <div className="warn" style={{ fontWeight: 800, fontSize: 15 }}>
                      ₹{Math.round(summaryCard.left_behind_rs).toLocaleString("en-IN")}
                    </div>
                  </div>
                </div>
                {summaryCard.top_exits.length > 0 && (
                  <div style={{ fontSize: 12 }} className="mut">
                    <strong style={{ color: "var(--ink-2)" }}>Most common exits:</strong>{" "}
                    {summaryCard.top_exits.map((e) => `${e.reason} (${e.count})`).join(" · ")}
                  </div>
                )}
              </div>
            </section>
          )}

          {/* 4. UNIFIED LEDGER + RECENT TRADES ON MAIN TAB (NO FAKE SHADOW POOL BALANCE) */}
          <section className="card">
            <div className="sec-bar">
              <div>
                <span className="sec-title">Paper Scalps &amp; Recent Trade Tape</span>
                {D?.spec_freeze && (
                  <div className="sec-sub tabular">
                    Spec {D.spec_freeze.version} frozen since {D.spec_freeze.frozen_date} · Forward proof{" "}
                    <strong>
                      {D.spec_freeze.forward_trades} / {D.spec_freeze.target_trades} trades
                    </strong>{" "}
                    ({D.spec_freeze.progress_pct}%)
                  </div>
                )}
              </div>
              <span className="sec-sub tabular">
                SQLite ExecDB · Single Shared Capital Pool
              </span>
            </div>
            <div className="card-body">
              {["signal", "manual", "shadow"].map((bk) => {
                const t = D?.today?.[bk];
                if (!t || !t.trades) return null;
                const isExec = bk === "signal" || bk === "manual";
                const title =
                  bk === "signal"
                    ? "Verified Signals (Execution)"
                    : bk === "manual"
                      ? "Confirmed Manual (Execution)"
                      : "Shadow Telemetry (Zero Capital · Hypothetical)";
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
                        {isExec ? `Today ${fmtRs(t.rs)}` : `Hypothetical ${fmtRs(t.rs)}`}
                      </span>
                    </div>
                    {t.last?.length > 0 && (
                      <table className="tabular">
                        <thead>
                          <tr>
                            <th>Side</th>
                            <th>In</th>
                            <th>Out</th>
                            <th>Exit Reason</th>
                            <th className="r">Lots</th>
                            <th className="r">Opt Pts</th>
                            <th className="r">P&amp;L ₹</th>
                          </tr>
                        </thead>
                        <tbody>
                          {(t.last as ScalpClosedTradeRow[]).slice(0, 6).map((r, idx: number) => (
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
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    )}
                  </div>
                );
              })}

              {/* Compact Recent Trades list across books so main tab is never blank when today == 0 */}
              {recentAll.length > 0 ? (
                <div>
                  <div className="sec-title" style={{ fontSize: 12.5, marginBottom: 8 }}>
                    Recent Closed Scalps (All Books)
                  </div>
                  <table className="tabular">
                    <thead>
                      <tr>
                        <th>Book</th>
                        <th>Side</th>
                        <th>Session</th>
                        <th>Exit Reason</th>
                        <th className="r">Opt Pts</th>
                        <th className="r">P&amp;L ₹</th>
                      </tr>
                    </thead>
                    <tbody>
                      {recentAll.slice(0, 8).map((r, idx) => {
                        const isExec = r.kind === "signal" || r.kind === "manual";
                        return (
                          <tr key={idx}>
                            <td>
                              <span className={`chip ${isExec ? "ok" : ""}`} style={{ fontSize: 10.5, padding: "1px 7px" }}>
                                {r.kind || "signal"}
                              </span>
                            </td>
                            <td className={r.side === "CALL" ? "up" : "down"} style={{ fontWeight: 700 }}>
                              {r.side === "CALL" ? "▲ CALL" : "▼ PUT"}
                            </td>
                            <td className="mono mut">
                              {r.date ? `${r.date.slice(5)} ` : ""}
                              {r.entry_time}→{r.exit_time}
                            </td>
                            <td>{r.reason}</td>
                            <td className={`r ${pnlCls(r.option_pts)}`}>{fmtSgn(r.option_pts, 1)}</td>
                            <td className={`r ${pnlCls(r.rs)}`} style={{ fontWeight: 700 }}>{fmtRs(r.rs)}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              ) : (
                !D?.today?.signal?.trades &&
                !D?.today?.manual?.trades && (
                  <div className="mut">No closed paper or shadow scalps recorded yet.</div>
                )
              )}
            </div>
          </section>
        </div>

        {/* RIGHT COLUMN: ORDER TICKET + HONEST INDEX TAPE */}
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
            cancelArm={cancelArm}
            nowMs={nowMs}
            armManual={armManual}
            confirmManual={confirmManual}
            scalpAct={scalpAct}
          />

          <section className="card">
            <div className="sec-bar">
              <span className="sec-title">Index Tick Tape</span>
              <span className={`chip ${isFeedLive ? "ok" : ""}`} data-testid="tape-status-chip">
                {tapeBadgeText}
              </span>
            </div>
            <div className="card-body mono">
              {(D?.tape || []).length === 0 ? (
                <div className="mut" style={{ fontFamily: "inherit" }}>
                  {D?.open
                    ? "Waiting for live NSE ticks…"
                    : `Market closed · Last session close ${R?.price ? R.price.toFixed(2) : "—"} (${lastSessDate})`}
                </div>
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
    </div>
  );
}
