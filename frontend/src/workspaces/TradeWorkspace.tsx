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

          {/* LIVE 5-SECOND OI VELOCITY & STRIKE MAGNETS (SYNCED WITH MARKET MOVES) */}
          {D?.chain && (() => {
            const ch = D.chain;
            const ce1m = Number(ch.ce_oi_1m || 0);
            const pe1m = Number(ch.pe_oi_1m || 0);
            const ce5m = Number(ch.ce_oi_5m || 0);
            const pe5m = Number(ch.pe_oi_5m || 0);
            const ceDay = Number(ch.near_call_oi_chg || 0);
            const peDay = Number(ch.near_put_oi_chg || 0);
            const use5m = Boolean(ce5m || pe5m);
            const activeCe = use5m ? ce5m : ceDay;
            const activePe = use5m ? pe5m : peDay;
            const bullMag = Math.max(0, activePe) + Math.max(0, -activeCe);
            const bearMag = Math.max(0, activeCe) + Math.max(0, -activePe);
            const totMag = Math.max(1, bullMag + bearMag);
            const bullShare = Math.min(92, Math.max(8, Math.round((bullMag / totMag) * 100)));
            const oiLean = String(ch.oi_lean || (bullMag > bearMag * 1.15 ? "CALL" : bearMag > bullMag * 1.15 ? "PUT" : "NEUTRAL"));
            const leanCls = oiLean === "CALL" ? "ok" : oiLean === "PUT" ? "bad" : "";
            const futOi5m = Number(D?.flow?.oi_chg_5m || 0);
            const fmtK = (v: number) => `${v >= 0 ? "+" : ""}${Math.round(v / 1000)}k`;
            return (
              <section className="card tabular" data-testid="live-oi-pulse-card">
                <div className="sec-bar">
                  <div>
                    <div className="sec-title">
                      Live OI Velocity &amp; Strike Flow
                    </div>
                    <div className="sec-sub">
                      {ch.cached || !D.open
                        ? `Recorded ${ch.date || ""} ${ch.time || "close"} · Resumes 5s real-time sync at 09:15 IST`
                        : `5s Real-Time Sync (age ${ch.age_s ?? 0}s) · Exact strike-matched Call vs Put OI flow`}
                    </div>
                  </div>
                  <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                    <span className={`chip ${leanCls}`} style={{ fontWeight: 750 }}>
                      {oiLean === "CALL" ? "▲ OI Supports CALL" : oiLean === "PUT" ? "▼ OI Supports PUT" : "● OI Balanced"}
                    </span>
                    <span className="chip mono">
                      ATM {ch.atm ?? "—"} · PCR {ch.pcr ?? "—"}
                    </span>
                  </div>
                </div>
                <div className="card-body">
                  <div className="oi-tug-head">
                    <span className="up">▲ PUT WRITER FLOOR · BULLISH SUPPORT</span>
                    <span className="down">CALL WRITER CEILING · BEARISH SUPPLY ▼</span>
                  </div>
                  <div className="prob-bar oi-flow-bar" style={{ height: 32, marginTop: 0, marginBottom: 12 }}>
                    <div className="u oi-side-put" style={{ width: `${bullShare}%`, justifyContent: "flex-start" }}>
                      <span>Put Support {fmtK(activePe)} ({bullShare}%)</span>
                    </div>
                    <div className="oi-split-pin" aria-hidden="true" />
                    <div className="d oi-side-call" style={{ width: `${100 - bullShare}%`, justifyContent: "flex-end" }}>
                      <span>Call Supply {fmtK(activeCe)} ({100 - bullShare}%)</span>
                    </div>
                  </div>
                  <div className="why-note oi-pulse-callout" style={{ marginBottom: 12 }}>
                    <strong style={{ color: "var(--ink)" }}>Live OI Read:</strong>{" "}
                    {ch.oi_pulse || `Near Put ΔOI ${fmtK(peDay)} vs Near Call ΔOI ${fmtK(ceDay)}`}
                    {futOi5m !== 0 ? ` · Futures 5m OI ${fmtK(futOi5m)}` : ""}
                  </div>
                  <div className="live-pos-grid" style={{ marginBottom: ch.ladder?.length ? 10 : 0 }}>
                    <div className="stat-tile">
                      <div className="mut" style={{ fontSize: 11 }}>1m Fast ΔOI (PE / CE)</div>
                      <div className="mono" style={{ fontWeight: 800, fontSize: 13.5 }}>
                        <span className="up">{fmtK(pe1m)}</span> / <span className="down">{fmtK(ce1m)}</span>
                      </div>
                    </div>
                    <div className="stat-tile">
                      <div className="mut" style={{ fontSize: 11 }}>5m Move ΔOI (PE / CE)</div>
                      <div className="mono" style={{ fontWeight: 800, fontSize: 13.5 }}>
                        <span className="up">{fmtK(pe5m)}</span> / <span className="down">{fmtK(ce5m)}</span>
                      </div>
                    </div>
                    <div className="stat-tile">
                      <div className="mut" style={{ fontSize: 11 }}>Where Put OI Going</div>
                      <div className="mono up" style={{ fontWeight: 800, fontSize: 13.5 }}>
                        {ch.hot_pe_strike ?? ch.put_wall ?? "—"} PE ({fmtK(Number(ch.hot_pe_5m || peDay))})
                      </div>
                    </div>
                    <div className="stat-tile">
                      <div className="mut" style={{ fontSize: 11 }}>Where Call OI Going</div>
                      <div className="mono down" style={{ fontWeight: 800, fontSize: 13.5 }}>
                        {ch.hot_ce_strike ?? ch.call_wall ?? "—"} CE ({fmtK(Number(ch.hot_ce_5m || ceDay))})
                      </div>
                    </div>
                  </div>
                  {Array.isArray(ch.ladder) && ch.ladder.length > 0 && (
                    <div className="table-scroll" style={{ maxHeight: 215 }}>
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
                          {ch.ladder.map((r: any) => {
                            const c5 = Number(r.ce_oi_5m ?? r.ce_doi ?? 0);
                            const p5 = Number(r.pe_oi_5m ?? r.pe_doi ?? 0);
                            return (
                              <tr
                                key={r.strike}
                                style={r.strike === ch.atm ? { background: "var(--accent-dim)", fontWeight: 750 } : undefined}
                              >
                                <td className="r">{Math.round((r.ce_oi || 0) / 1000)}k</td>
                                <td className={`r mono ${c5 > 0 ? "down" : c5 < 0 ? "up" : "mut"}`}>{c5 ? fmtK(c5) : "0k"}</td>
                                <td className="r up" style={{ fontWeight: 650 }}>{r.ce_ltp ? Number(r.ce_ltp).toFixed(1) : "—"}</td>
                                <td className="mono">{r.strike}{r.strike === ch.atm ? " ★" : ""}</td>
                                <td className="r down" style={{ fontWeight: 650 }}>{r.pe_ltp ? Number(r.pe_ltp).toFixed(1) : "—"}</td>
                                <td className={`r mono ${p5 > 0 ? "up" : p5 < 0 ? "down" : "mut"}`}>{p5 ? fmtK(p5) : "0k"}</td>
                                <td className="r">{Math.round((r.pe_oi || 0) / 1000)}k</td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              </section>
            );
          })()}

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
                    <div className="meter-track" style={{ marginTop: 6 }}>
                      <div className="meter-fill" style={{ width: `${Math.min(100, Math.max(4, summaryCard.capture_pct || 0))}%`, background: "var(--up)" }} />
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
                  <div className="exit-chip-row">
                    <strong style={{ color: "var(--ink-2)", fontSize: 11.5 }}>Most common exits:</strong>
                    {summaryCard.top_exits.map((e) => (
                      <span key={e.reason} className="chip" style={{ fontSize: 11, margin: 0 }}>
                        {e.reason} ({e.count})
                      </span>
                    ))}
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
              <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                {D?.practice && (
                  <span className={`chip tabular ${D.practice.paper_lots ? "ok" : "warn"}`}>
                    {D.practice.paper_lots
                      ? `${D.practice.paper_lots} Lots Standard (${D.practice.paper_lots * 65} qty)`
                      : "1 Lot (Old Server in RAM — run ./bot restart)"}
                  </span>
                )}
                <span className="sec-sub tabular">
                  SQLite ExecDB · Single Shared Capital Pool
                </span>
              </div>
            </div>
            <div className="card-body">
              {(["signal", "manual", "paper_lab"] as const).map((bk) => {
                const t =
                  bk === "paper_lab"
                    ? (() => {
                        const pr = D?.today?.practice;
                        const sh = D?.today?.shadow;
                        const trades = Number(pr?.trades || 0) + Number(sh?.trades || 0);
                        if (!trades) return null;
                        const wins = Number(pr?.wins || 0) + Number(sh?.wins || 0);
                        const rs = Number(pr?.rs || 0) + Number(sh?.rs || 0);
                        const last = [...((pr?.last as ScalpClosedTradeRow[]) || []), ...((sh?.last as ScalpClosedTradeRow[]) || [])].sort(
                          (a, b) => String(b.entry_time || "").localeCompare(String(a.entry_time || "")),
                        );
                        const gp = last.filter((x) => x.rs > 0).reduce((s, x) => s + x.rs, 0);
                        const gl = Math.abs(last.filter((x) => x.rs <= 0).reduce((s, x) => s + x.rs, 0));
                        const pf = gl > 0 ? Number((gp / gl).toFixed(2)) : gp > 0 ? 99 : 0;
                        return { trades, wins, rs, profit_factor: pf, last };
                      })()
                    : D?.today?.[bk];
                if (!t || !t.trades) return null;
                const isExec = bk === "signal" || bk === "manual";
                const title =
                  bk === "signal"
                    ? "Verified Signals (Execution)"
                    : bk === "manual"
                      ? "Confirmed Manual (Execution)"
                      : "Paper Mode · Hit & Try Lab (8 Playbooks + Discovery)";
                return (
                  <div key={bk} className="book-ledger-panel">
                    <div className="book-ledger-head">
                      <span style={{ fontWeight: 750 }}>
                        {title}{" "}
                        <span className="mut" style={{ fontWeight: 500 }}>
                          · {t.trades} tr ({t.wins}W, PF {t.profit_factor ?? "—"})
                        </span>
                      </span>
                      <span className={`chip tabular ${pnlCls(t.rs) === "up" ? "ok" : pnlCls(t.rs) === "down" ? "bad" : ""}`} style={{ fontWeight: 800, margin: 0 }}>
                        {isExec ? `Today ${fmtRs(t.rs)}` : `Paper Lab ${fmtRs(t.rs)}`}
                      </span>
                    </div>
                    {t.last?.length > 0 && (
                      <>
                        <div className="table-scroll">
                          <table className="tabular">
                            <thead>
                              <tr>
                                <th>Side</th>
                                <th>Strategy</th>
                                <th>In</th>
                                <th>Out</th>
                                <th>Exit Reason</th>
                                <th className="r">Lots</th>
                                <th className="r">Opt Pts</th>
                                <th className="r">P&amp;L ₹</th>
                              </tr>
                            </thead>
                            <tbody>
                              {(t.last as ScalpClosedTradeRow[]).map((r, idx: number) => (
                                <tr key={idx}>
                                  <td className={r.side === "CALL" ? "up" : "down"} style={{ fontWeight: 700 }}>
                                    {r.side === "CALL" ? "▲ CALL" : "▼ PUT"}
                                  </td>
                                  <td className="mono mut" style={{ fontSize: 11.5 }}>{r.trigger || "—"}</td>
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
                        </div>
                        {t.last.length > 8 && (
                          <div className="scroll-hint">
                            Showing all {t.last.length} trades · scroll for earlier entries
                          </div>
                        )}
                      </>
                    )}
                  </div>
                );
              })}

              {Array.isArray(D?.today?.strategy_leaderboard) && D.today.strategy_leaderboard.length > 0 && (
                <div style={{ marginBottom: 14 }}>
                  <div className="sec-title" style={{ fontSize: 12.5, marginBottom: 8 }}>
                    Strategy Discovery Leaderboard (What Works)
                  </div>
                  <div className="table-scroll">
                    <table className="tabular">
                      <thead>
                        <tr>
                          <th>Strategy</th>
                          <th className="r">Trades</th>
                          <th className="r">Win %</th>
                          <th className="r">PF</th>
                          <th className="r">Avg Opt Pts</th>
                          <th className="r">Net P&amp;L ₹</th>
                        </tr>
                      </thead>
                      <tbody>
                        {D.today.strategy_leaderboard.map((st: any) => (
                          <tr key={st.strategy}>
                            <td className="mono" style={{ fontWeight: 600 }}>{st.strategy}</td>
                            <td className="r">{st.trades}</td>
                            <td className="r">{st.win_pct}%</td>
                            <td className="r">{st.profit_factor}</td>
                            <td className={`r ${pnlCls(st.avg_opt_pts)}`}>{fmtSgn(st.avg_opt_pts, 2)}</td>
                            <td className={`r ${pnlCls(st.net_rs)}`} style={{ fontWeight: 700 }}>{fmtRs(st.net_rs)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {/* Scrollable Recent Trades list across books so main tab is never blank when today == 0 */}
              {recentAll.length > 0 ? (
                <div>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
                    <div className="sec-title" style={{ fontSize: 12.5 }}>
                      Recent Closed Scalps (All Books){" "}
                      <span className="mut" style={{ fontWeight: 500 }}>· {recentAll.length}</span>
                    </div>
                    {recentAll.length > 8 && <span className="mut" style={{ fontSize: 11 }}>Scroll to view all</span>}
                  </div>
                  <div className="table-scroll tall">
                    <table className="tabular">
                      <thead>
                        <tr>
                          <th>Book</th>
                          <th>Contract &amp; Index</th>
                          <th className="r">Buy → Sell</th>
                          <th>Strategy</th>
                          <th>Session</th>
                          <th>Exit Reason</th>
                          <th className="r">Lots</th>
                          <th className="r">Opt Pts</th>
                          <th className="r">P&amp;L ₹</th>
                        </tr>
                      </thead>
                      <tbody>
                        {recentAll.map((r, idx) => {
                          const isExec = r.kind === "signal" || r.kind === "manual";
                          const strikeNum =
                            r.strike != null
                              ? r.strike
                              : r.entry != null && r.entry > 0
                                ? Math.round(r.entry / 50) * 50
                                : null;
                          const optCode = r.side === "CALL" ? "CE" : "PE";
                          const contractLbl = strikeNum ? `${strikeNum} ${optCode}` : r.side;
                          const buyPx = r.premium != null && r.premium > 0 ? r.premium : null;
                          const sellPx =
                            r.sell_premium != null
                              ? r.sell_premium
                              : buyPx != null
                                ? Number((buyPx + (r.option_pts || 0)).toFixed(2))
                                : null;
                          return (
                            <tr key={idx}>
                              <td>
                                <span className={`chip ${isExec ? "ok" : ""}`} style={{ fontSize: 10.5, padding: "1px 7px" }}>
                                  {r.kind || "signal"}
                                </span>
                              </td>
                              <td>
                                <div className={r.side === "CALL" ? "up" : "down"} style={{ fontWeight: 750 }}>
                                  {r.side === "CALL" ? "▲" : "▼"} {contractLbl}
                                </div>
                                {r.entry != null && (
                                  <div className="mono mut" style={{ fontSize: 10.5 }}>
                                    Nifty {Math.round(r.entry)}→{r.exit != null ? Math.round(r.exit) : "—"}
                                  </div>
                                )}
                              </td>
                              <td className="r mono" style={{ fontSize: 11.5, whiteSpace: "nowrap" }}>
                                {buyPx != null ? (
                                  <>
                                    ₹{buyPx.toFixed(1)} →{" "}
                                    <span className={pnlCls(r.option_pts)}>
                                      ₹{sellPx != null ? sellPx.toFixed(1) : "—"}
                                    </span>
                                  </>
                                ) : (
                                  <span className="mut">—</span>
                                )}
                              </td>
                              <td className="mono mut" style={{ fontSize: 11.5 }}>{r.trigger || "—"}</td>
                              <td className="mono mut">
                                {r.date ? `${r.date.slice(5)} ` : ""}
                                {r.entry_time}→{r.exit_time}
                              </td>
                              <td>{r.reason}</td>
                              <td className="r">{r.lots ?? 1}</td>
                              <td className={`r ${pnlCls(r.option_pts)}`}>{fmtSgn(r.option_pts, 1)}</td>
                              <td className={`r ${pnlCls(r.rs)}`} style={{ fontWeight: 700 }}>{fmtRs(r.rs)}</td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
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
                <div className="list-scroll">
                  {(D?.tape || []).map((tk, i, arr) => (
                    <div
                      key={i}
                      style={{
                        display: "grid",
                        gridTemplateColumns: "68px 1fr auto",
                        padding: "4px 0",
                        borderBottom: i === arr.length - 1 ? 0 : "1px solid var(--border)",
                        fontSize: 12,
                      }}
                    >
                      <span className="mut">{tk.t}</span>
                      <span className={pnlCls(tk.d)} style={{ fontWeight: 650 }}>{tk.p.toFixed(2)}</span>
                      <span className={pnlCls(tk.d)}>
                        {tk.d ? `${tk.d > 0 ? "▲ " : "▼ "}${fmtSgn(tk.d, 2)}` : "·"}
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </section>
        </aside>
      </div>
    </div>
  );
}
