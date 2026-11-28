import { PriceChart } from "../components/PriceChart";
import { fmtRs, fmtSgn, isNoEdgeProbability, pnlCls, type GateCheckResult } from "../gates";
import type { ArmedOrder, BarPoint, ScalpPosition, ScalpReading, ScalpState } from "../types";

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

            {(S?.horizons || []).slice(0, 3).map((h: any) => {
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
                    <span>{h.lo ? `${Math.round(h.lo)}–${Math.round(h.hi)}` : "—"}</span>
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
                        {t.last.slice(0, 8).map((r: any, idx: number) => (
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
        <section className="card">
          <div className="sec-bar">
            <span className="sec-title">Scalp Execution Ticket</span>
            <span className={`chip ${edgeProven ? "ok" : "warn"}`}>
              {edgeProven ? "Edge proven" : "Shadow mode"}
            </span>
          </div>

          <div className="ticket-pad">
            <div className="sig-box">
              <div>
                <div className="mut" style={{ fontSize: 11.5, fontWeight: 600 }}>
                  {D?.open ? `Live Bar · ${C?.bar || "—"}` : `Last Session Close · ${C?.bar || "—"}`}
                </div>
                <div
                  className={`sig-big ${
                    C?.signal === "BUY CALL" ? "up" : C?.signal === "BUY PUT" ? "down" : ""
                  }`}
                >
                  {!M?.ok ? "Calibrating…" : D?.drift?.shadow_active ? "Shadow Wait" : C?.signal || "Wait"}
                </div>
                <div className="mut tabular" style={{ fontSize: 12 }}>
                  {R
                    ? `${R.best} Live EV ${fmtSgn(R.ev_live ?? R.ev_best, 2)}p (${fmtRs(R.ev_rs_lot)}/lot)`
                    : M?.reason || "Training…"}
                </div>
              </div>
              <div className="conv-badge tabular">
                <div className="mut" style={{ fontSize: 10.5, fontWeight: 600 }}>Conviction</div>
                <div style={{ fontSize: 18, fontWeight: 850 }}>{R?.conviction ?? 50}%</div>
              </div>
            </div>

            {R?.quality && (
              <div className="tabular" style={{ fontSize: 12 }}>
                <div style={{ display: "flex", justifyContent: "space-between" }}>
                  <span className="mut">Entry Quality (min {R.quality.min_score})</span>
                  <span className={R.quality.ok ? "up" : "warn"} style={{ fontWeight: 700 }}>{R.quality.score} / 100</span>
                </div>
                {R.quote?.bid && (
                  <div className="mut" style={{ fontSize: 11.5, marginTop: 3 }}>
                    ATM {R.quote.strike} {R.quote.leg} · Bid ₹{R.quote.bid} / Ask ₹{R.quote.ask} · Spread {R.quote.spread_pts}p
                  </div>
                )}
              </div>
            )}

            {D?.context && D.context.source !== "uninitialized" && (
              <div className="why-note tabular">
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 3 }}>
                  <strong style={{ color: "var(--ink)" }}>
                    {D.context.source === "anthropic_claude" ? "Claude Analyst" : "Context Analyst"}:{" "}
                    <span
                      className={
                        D.context.decision === "BUY_CE"
                          ? "up"
                          : D.context.decision === "BUY_PE"
                            ? "down"
                            : "mut"
                      }
                    >
                      {D.context.decision}
                    </span>
                  </strong>
                  <span>
                    Conf {D.context.confidence}% · Rev {D.context.reversal_risk}
                  </span>
                </div>
                <div>
                  {(D.context.confirming_signals?.[0] || D.context.contradicting_signals?.[0]) ?? "60s pre-trade bias active"}
                </div>
              </div>
            )}

            <div className="gate-grid" id="ticketGates">
              {gates.list.map((g) => (
                <span
                  key={g.id}
                  title={g.reason}
                  className={`gate-pill ${g.ok ? "ok" : g.blocks_manual === false ? "warn" : "bad"}`}
                >
                  {g.ok ? "✓ " : g.blocks_manual === false ? "⚡ " : "✗ "}
                  {g.label}
                </span>
              ))}
            </div>

            {!gates.canArm && gates.blockReason && (
              <div className="why-note" data-testid="ticket-block-reason">
                <strong style={{ color: "var(--ink-2)" }}>Gate:</strong> {gates.blockReason}
              </div>
            )}

            <div className="order-row">
              <button
                className="order-btn call"
                disabled={!gates.canArmCall}
                title={gates.callReason || "Arm CALL order"}
                onClick={() => void armManual("CALL")}
              >
                <span>{!gates.sessionOk ? "Market Closed" : gates.cd > 0 ? `Wait ${gates.cd}s` : "▲ Arm Call"}</span>
                <span className="tabular" style={{ fontSize: 11, opacity: 0.9 }}>
                  {R ? `Win ${Math.round(R.sides.CALL.p_win * 100)}% · [C]` : "[C]"}
                </span>
              </button>
              <button
                className="order-btn put"
                disabled={!gates.canArmPut}
                title={gates.putReason || "Arm PUT order"}
                onClick={() => void armManual("PUT")}
              >
                <span>{!gates.sessionOk ? "Market Closed" : gates.cd > 0 ? `Wait ${gates.cd}s` : "▼ Arm Put"}</span>
                <span className="tabular" style={{ fontSize: 11, opacity: 0.9 }}>
                  {R ? `Win ${Math.round(R.sides.PUT.p_win * 100)}% · [P]` : "[P]"}
                </span>
              </button>
            </div>

            {armed && (
              <div className="confirm-box tabular">
                <div style={{ display: "flex", justifyContent: "space-between", fontWeight: 800 }} className="warn">
                  <span>CONFIRM {armed.side} × {armed.lots}L</span>
                  <span>{Math.max(0, Math.ceil((armed.expiresAtMs - nowMs) / 1000))}s</span>
                </div>
                <div style={{ fontSize: 12, margin: "6px 0", color: "var(--ink-2)" }}>
                  Strike {armed.strike} {armed.leg} @ ₹{armed.ask} · Stop Risk ₹{armed.risk_rs.toLocaleString("en-IN")}
                </div>
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
                  <button className="btn call-btn" onClick={() => void confirmManual()}>
                    ✓ CONFIRM [Enter]
                  </button>
                  <button className="btn" onClick={() => setArmed(null)}>
                    ✕ Cancel [Esc]
                  </button>
                </div>
              </div>
            )}

            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
              <button
                className="btn warn-btn"
                disabled={!P}
                onClick={() => void scalpAct({ action: "close" }, "Position flattened")}
              >
                ✕ FLATTEN [X]
              </button>
              <button className="btn" onClick={() => void scalpAct({ action: "toggle_trail" })}>
                {D?.trail ? "🔒 Trail Lock ON" : "🔓 Trail OFF"}
              </button>
            </div>

            {P && (
              <div className="pos-box tabular">
                <div style={{ display: "flex", justifyContent: "space-between", fontWeight: 800 }}>
                  <span className={P.side === "CALL" ? "up" : "down"}>
                    {P.kind.toUpperCase()} {P.side} × {P.lots}L
                  </span>
                  <span className={pnlCls(P.rs)}>
                    {fmtRs(P.rs)} ({fmtSgn(P.option_pts, 1)}p)
                  </span>
                </div>
                <div className="mut" style={{ fontSize: 11.5, marginTop: 4 }}>
                  In {P.entry} → Target {P.target} / Stop {P.stop} {P.trailed ? "🔒" : ""} · til {P.exit_by.slice(11, 16)}
                  {P.peak_net_rs !== undefined && (
                    <span>
                      {" "}· Peak {fmtRs(P.peak_net_rs)} {P.rupee_trailed ? "(₹2k Trail Active)" : "(Stop −₹2,000)"}
                    </span>
                  )}
                </div>
              </div>
            )}

            {C?.why && C.why.length > 0 && (
              <div className="why-note">
                <strong style={{ color: "var(--ink-2)" }}>Signal notes:</strong> {C.why.slice(0, 3).join(" · ")}
              </div>
            )}
          </div>
        </section>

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
