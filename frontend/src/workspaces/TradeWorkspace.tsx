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
        <div className="sec-bar">
          <span className="sec-title">
            PRICE ACTION &amp; SESSION VWAP · {D?.history_days || 0}d 1m history
          </span>
          <div className="seg">
            <button className={chartTf === "1m" ? "on" : ""} onClick={() => setChartTf("1m")}>
              1M Scalper
            </button>
            <button className={chartTf === "5m" ? "on" : ""} onClick={() => setChartTf("5m")}>
              5M Session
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

        {/* 4-HORIZON BAR WITH HONEST "NO EDGE" NEAR 50/50 */}
        <div className="hz-strip mono">
          <div className="hz-cell">
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11 }}>
              <strong>1M · MICRO</strong>
              <span className="mut">{R?.bar || "—"}</span>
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
                    <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11 }}>
                      <span className="mut">±{R.next1.move_pts}p typ</span>
                      <span className={pnlCls(R.ev_best)}>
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
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11 }}>
                  <strong>5M · {h.key}</strong>
                  <span className="mut">{h.window}</span>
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
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11 }} className="mut">
                  <span>Exp {fmtSgn(h.exp_pts || 0, 0)}p</span>
                  <span>{h.lo ? `${Math.round(h.lo)}–${Math.round(h.hi)}` : "—"}</span>
                </div>
              </div>
            );
          })}
        </div>

        {/* UNIFIED EXECUTION & SHADOW LEDGER */}
        <div className="sec-bar">
          <span className="sec-title">
            PAPER SCALPS · SHARED PORTFOLIO EQUITY ₹{Math.round(sharedEq).toLocaleString("en-IN")} (1 POOL)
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
                <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }} className="mono">
                  <strong>
                    {title}: {t.trades} tr ({t.wins}W, PF {t.profit_factor ?? "—"})
                  </strong>
                  <span className={pnlCls(t.rs)}>
                    Today {fmtRs(t.rs)} · Pool Balance ₹{Math.round(t.balance).toLocaleString("en-IN")}
                  </span>
                </div>
                {t.last?.length > 0 && (
                  <table className="mono">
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
                          <td className={r.side === "CALL" ? "up" : "down"}>
                            {r.side === "CALL" ? "▲ CALL" : "▼ PUT"}
                          </td>
                          <td>{r.entry_time}</td>
                          <td>{r.exit_time}</td>
                          <td>{r.reason}</td>
                          <td className="r">{r.lots}</td>
                          <td className={`r ${pnlCls(r.option_pts)}`}>{fmtSgn(r.option_pts, 1)}</td>
                          <td className={`r ${pnlCls(r.rs)}`}>{fmtRs(r.rs)}</td>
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
      </div>

      {/* RIGHT COLUMN: PERSISTENT ORDER TICKET WITH GATE CHECKLIST */}
      <aside className="trade-ticket" id="scalpTop">
        <div className="sec-bar">
          <span className="sec-title">⚡ SCALP EXECUTION TICKET</span>
          <span className="mono mut" style={{ fontSize: 11 }}>
            {edgeProven ? "Edge proven" : "Edge unproven · shadow"}
          </span>
        </div>

        <div className="ticket-pad">
          <div className="sig-box">
            <div>
              <div className="mono mut" style={{ fontSize: 11 }}>
                {D?.open ? `LIVE BAR · ${C?.bar || "—"}` : `LAST CLOSE · ${C?.bar || "—"}`}
              </div>
              <div
                className={`sig-big ${
                  C?.signal === "BUY CALL" ? "up" : C?.signal === "BUY PUT" ? "down" : "mut"
                }`}
              >
                {!M?.ok ? "CALIBRATING" : D?.drift?.shadow_active ? "SHADOW WAIT" : C?.signal || "WAIT"}
              </div>
              <div className="mono mut" style={{ fontSize: 11.5 }}>
                {R
                  ? `${R.best} Live EV ${fmtSgn(R.ev_live ?? R.ev_best, 2)}p (${fmtRs(R.ev_rs_lot)}/lot)`
                  : M?.reason || "Training…"}
              </div>
            </div>
            <div className="mono" style={{ fontSize: 18, fontWeight: 850 }}>
              {R?.conviction ?? 50}%
            </div>
          </div>

          {R?.quality && (
            <div style={{ marginTop: 8 }} className="mono">
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11.5 }}>
                <span className="mut">Entry Quality (min {R.quality.min_score})</span>
                <span className={R.quality.ok ? "up" : "warn"}>{R.quality.score} / 100</span>
              </div>
              {R.quote?.bid && (
                <div className="mut" style={{ fontSize: 11, marginTop: 3 }}>
                  ATM {R.quote.strike} {R.quote.leg} ₹{R.quote.bid}/{R.quote.ask} · Spd {R.quote.spread_pts}p
                </div>
              )}
            </div>
          )}

          <div className="gate-grid mono" id="ticketGates">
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
            <div className="mono mut" style={{ fontSize: 11, marginTop: 6 }} data-testid="ticket-block-reason">
              Gate: {gates.blockReason}
            </div>
          )}

          <div className="order-row">
            <button
              className="order-btn call"
              disabled={!gates.canArmCall}
              title={gates.callReason || "Arm CALL order"}
              onClick={() => void armManual("CALL")}
            >
              <span>{!gates.sessionOk ? "MARKET CLOSED" : gates.cd > 0 ? `WAIT ${gates.cd}s` : "▲ ARM CALL"}</span>
              <span className="mono" style={{ fontSize: 10.5 }}>
                {R ? `Win ${Math.round(R.sides.CALL.p_win * 100)}% · [C]` : "[C]"}
              </span>
            </button>
            <button
              className="order-btn put"
              disabled={!gates.canArmPut}
              title={gates.putReason || "Arm PUT order"}
              onClick={() => void armManual("PUT")}
            >
              <span>{!gates.sessionOk ? "MARKET CLOSED" : gates.cd > 0 ? `WAIT ${gates.cd}s` : "▼ ARM PUT"}</span>
              <span className="mono" style={{ fontSize: 10.5 }}>
                {R ? `Win ${Math.round(R.sides.PUT.p_win * 100)}% · [P]` : "[P]"}
              </span>
            </button>
          </div>

          {armed && (
            <div className="confirm-box mono">
              <div style={{ display: "flex", justifyContent: "space-between", fontWeight: 800 }} className="warn">
                <span>CONFIRM {armed.side} × {armed.lots}L</span>
                <span>{Math.max(0, Math.ceil((armed.expiresAtMs - nowMs) / 1000))}s</span>
              </div>
              <div className="mut" style={{ fontSize: 11.5, margin: "6px 0" }}>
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

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8, marginTop: 8 }}>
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
            <div className="pos-box mono">
              <div style={{ display: "flex", justifyContent: "space-between", fontWeight: 800 }}>
                <span className={P.side === "CALL" ? "up" : "down"}>
                  {P.kind.toUpperCase()} {P.side} × {P.lots}L
                </span>
                <span className={pnlCls(P.rs)}>
                  {fmtRs(P.rs)} ({fmtSgn(P.option_pts, 1)}p)
                </span>
              </div>
              <div className="mut" style={{ fontSize: 11.5, marginTop: 4 }}>
                In {P.entry} → Tgt {P.target} / SL {P.stop} {P.trailed ? "🔒" : ""} · til {P.exit_by.slice(11, 16)}
              </div>
            </div>
          )}

          {C?.why && C.why.length > 0 && (
            <div style={{ marginTop: 8 }}>
              {C.why.slice(0, 4).map((w, idx) => (
                <span key={idx} className="chip warn">{w}</span>
              ))}
            </div>
          )}
        </div>

        <div className="card-body mono" style={{ flex: 1 }}>
          <div className="sec-title" style={{ marginBottom: 6 }}>
            LIVE INDEX TAPE · {sseConnected ? "SSE PUSH" : "POLLING"}
          </div>
          {(D?.tape || []).slice(0, 10).map((tk, i) => (
            <div
              key={i}
              style={{
                display: "grid",
                gridTemplateColumns: "64px 1fr auto",
                padding: "3px 0",
                borderBottom: "1px solid var(--border)",
                fontSize: 11.5,
              }}
            >
              <span className="mut">{tk.t}</span>
              <span className={pnlCls(tk.d)}>{tk.p.toFixed(2)}</span>
              <span className={pnlCls(tk.d)}>
                {tk.d ? `${tk.d > 0 ? "▲ " : "▼ "}${fmtSgn(tk.d, 2)}` : "·"}
              </span>
            </div>
          ))}
        </div>
      </aside>
    </div>
  );
}
