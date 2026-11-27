import { useCallback, useEffect, useMemo, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  fetchBars,
  fetchDashState,
  fetchHealth,
  fetchLakehouse,
  fetchReconcile,
  fetchScalpState,
  postJson,
  useLiveTerminalStream,
} from "./api";
import { PriceChart } from "./components/PriceChart";
import type { ArmedOrder, WorkspaceTab } from "./types";

function fmtRs(n: number | null | undefined): string {
  if (n === null || n === undefined || Number.isNaN(Number(n))) return "—";
  const v = Math.round(Number(n));
  const abs = Math.abs(v).toLocaleString("en-IN");
  return (v > 0 ? "+₹" : v < 0 ? "−₹" : "₹") + abs;
}

function fmtSgn(n: number | null | undefined, dec = 1): string {
  if (n === null || n === undefined || Number.isNaN(Number(n))) return "—";
  const v = Number(n);
  return (v > 0 ? "+" : "") + v.toFixed(dec);
}

function pnlCls(n: number | null | undefined): string {
  if (!n) return "mut";
  return n > 0 ? "up" : n < 0 ? "down" : "mut";
}

export function App() {
  const qc = useQueryClient();
  const [tab, setTab] = useState<WorkspaceTab>("trade");
  const [chartTf, setChartTf] = useState<"1m" | "5m">("1m");
  const [theme, setTheme] = useState<"dark" | "light">("dark");
  const [armed, setArmed] = useState<ArmedOrder | null>(null);
  const [toast, setToast] = useState<string>("");
  const [nowMs, setNowMs] = useState<number>(() => Date.now());

  const showToast = useCallback((msg: string) => {
    setToast(msg);
    window.setTimeout(() => setToast((cur) => (cur === msg ? "" : cur)), 3200);
  }, []);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  useEffect(() => {
    const id = window.setInterval(() => setNowMs(Date.now()), 500);
    return () => window.clearInterval(id);
  }, []);

  const stateQ = useQuery({ queryKey: ["state"], queryFn: fetchDashState, refetchInterval: 4000 });
  const scalpQ = useQuery({ queryKey: ["scalp"], queryFn: fetchScalpState, refetchInterval: 2500 });
  const barsQ = useQuery({
    queryKey: ["bars", chartTf],
    queryFn: () => fetchBars(chartTf, 180),
    refetchInterval: 4000,
  });
  const healthQ = useQuery({ queryKey: ["health"], queryFn: fetchHealth, refetchInterval: 6000 });
  const reconcileQ = useQuery({
    queryKey: ["reconcile"],
    queryFn: fetchReconcile,
    enabled: tab === "quant",
    refetchInterval: 15000,
  });
  const lakeQ = useQuery({
    queryKey: ["lakehouse"],
    queryFn: fetchLakehouse,
    enabled: tab === "quant",
    refetchInterval: 15000,
  });

  const token = stateQ.data?.token || "";
  const liveTick = useLiveTerminalStream(token);

  const D = scalpQ.data;
  const S = stateQ.data?.struct;
  const H = healthQ.data;
  const M = D?.model;
  const R = D?.live || D?.signal || null;
  const C = D?.signal || null;
  const P = D?.position || null;
  const port = D?.portfolio || H?.portfolio;

  const spotPrice = liveTick.price ?? R?.price ?? S?.close ?? null;

  // Ticket gate checklist evaluation
  const gates = useMemo(() => {
    const sessionOk = Boolean(D?.open);
    const feedOk = sessionOk && !(D?.feed_gate && !D.feed_gate.ok);
    const quoteOk = sessionOk && Boolean(R && (!R.quote || R.quote.ok));
    const cap = port?.capital || 100000;
    const riskOk =
      port?.ledger_ok !== false &&
      (port?.net_today_rs === undefined || port.net_today_rs > -cap * 0.02);
    const cd = D?.manual_cooldown_s || 0;
    const cdOk = cd <= 0;
    const list: Array<{ label: string; ok: boolean }> = [
      { label: "Session 09:20–15:10", ok: sessionOk },
      { label: "Feeds Fresh", ok: feedOk },
      { label: "Quote & Spread", ok: quoteOk },
      { label: "Shared Risk", ok: riskOk },
      { label: cd > 0 ? `Cooldown ${cd}s` : "No Cooldown", ok: cdOk },
    ];
    const canArm = !P && Boolean(M?.ok) && list.every((g) => g.ok);
    return { list, canArm, sessionOk, feedOk, cd };
  }, [D, M, P, R, port]);

  const armManual = useCallback(
    async (side: "CALL" | "PUT") => {
      if (!token) return;
      const { status, data } = await postJson<{ ok?: boolean; error?: string; armed?: Omit<ArmedOrder, "expiresAtMs"> }>(
        "/api/scalp/action",
        { action: "arm_manual", side },
        token,
      );
      if (status === 200 && data.armed) {
        setArmed({ ...data.armed, expiresAtMs: Date.now() + data.armed.ttl_s * 1000 });
      } else {
        showToast(data.error || "Order gate blocked");
      }
    },
    [showToast, token],
  );

  const confirmManual = useCallback(async () => {
    if (!armed || !token) return;
    const { status, data } = await postJson<{ ok?: boolean; error?: string }>(
      "/api/scalp/action",
      { action: "open", side: armed.side, confirm_token: armed.confirm_token },
      token,
    );
    setArmed(null);
    if (status === 200) {
      showToast(`Confirmed ${armed.side} × ${armed.lots}L`);
      void qc.invalidateQueries({ queryKey: ["scalp"] });
    } else {
      showToast(data.error || "Confirmation rejected");
    }
  }, [armed, qc, showToast, token]);

  const scalpAct = useCallback(
    async (payload: Record<string, unknown>, okMsg?: string) => {
      if (!token) return;
      const { status, data } = await postJson<{ ok?: boolean; error?: string }>("/api/scalp/action", payload, token);
      if (status === 200) {
        if (okMsg) showToast(okMsg);
        void qc.invalidateQueries({ queryKey: ["scalp"] });
        void qc.invalidateQueries({ queryKey: ["health"] });
      } else {
        showToast(data.error || "Action rejected");
      }
    },
    [qc, showToast, token],
  );

  const pos30Act = useCallback(
    async (payload: Record<string, unknown>) => {
      if (!token) return;
      const { status, data } = await postJson<{ error?: string }>("/api/position", payload, token);
      if (status === 200) {
        showToast("30-min tracker updated");
        void qc.invalidateQueries({ queryKey: ["state"] });
      } else {
        showToast(data.error || "30-min tracker blocked");
      }
    },
    [qc, showToast, token],
  );

  const resumeWatchdog = useCallback(async () => {
    if (!token) return;
    const { status } = await postJson("/api/watchdog/resume", {}, token);
    if (status === 200) {
      showToast("Watchdog resumed & reset");
      void qc.invalidateQueries({ queryKey: ["health"] });
      void qc.invalidateQueries({ queryKey: ["state"] });
    }
  }, [qc, showToast, token]);

  // Keyboard shortcuts on Trade workspace
  useEffect(() => {
    const onKey = (ev: KeyboardEvent) => {
      if (ev.target instanceof HTMLInputElement || ev.target instanceof HTMLTextAreaElement) return;
      const k = ev.key.toLowerCase();
      if (k === "t") setTheme((cur) => (cur === "dark" ? "light" : "dark"));
      if (tab !== "trade") return;
      if (k === "c" && gates.canArm) void armManual("CALL");
      if (k === "p" && gates.canArm) void armManual("PUT");
      if (k === "x" && P) void scalpAct({ action: "close" }, "Position flattened");
      if (ev.key === "Enter" && armed) void confirmManual();
      if (ev.key === "Escape" && armed) setArmed(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [P, armManual, armed, confirmManual, gates.canArm, scalpAct, tab]);

  useEffect(() => {
    if (armed && nowMs > armed.expiresAtMs) setArmed(null);
  }, [armed, nowMs]);

  const cap = port?.capital || 100000;
  const sharedEq = port?.portfolio_equity_rs ?? cap + (port?.net_today_rs || 0);
  const edgeProven = Boolean(M?.ok && M?.gate?.ok);
  const degradedReasons = [
    ...(D?.feed_gate?.degraded ? D.feed_gate.reasons || [] : []),
    ...(D?.drift?.shadow_active ? D.drift.reasons || [] : []),
    ...(H?.degraded ? H.degraded_reasons || [] : []),
  ];

  return (
    <div>
      {/* TOP BAR + 4 FOCUSED WORKSPACES */}
      <header className="app-header">
        <div className="brand-row">
          <div className="brand-badge">N50</div>
          <div>
            <div style={{ fontSize: 11, fontWeight: 800, color: "var(--muted)" }}>NIFTY 50 · PRO STACK</div>
            <div style={{ display: "flex", alignItems: "baseline", gap: 8 }}>
              <span className="spot-px mono">{spotPrice ? spotPrice.toFixed(1) : "—"}</span>
              {liveTick.chg !== 0 && (
                <span className={`mono ${pnlCls(liveTick.chg)}`} style={{ fontSize: 12, fontWeight: 750 }}>
                  {liveTick.chg > 0 ? "▲ " : "▼ "}
                  {fmtSgn(liveTick.chg, 2)}
                </span>
              )}
            </div>
          </div>
          <div className="hdr-kv mono">
            <div>
              <span className="k">Regime</span>
              <span className={`v ${R?.regime === "UP" ? "up" : R?.regime === "DOWN" ? "down" : ""}`}>
                {R?.regime || "—"}
              </span>
            </div>
            <div>
              <span className="k">VWAP Δ</span>
              <span className={`v ${R?.vwap ? pnlCls(R.price - R.vwap) : ""}`}>
                {R?.vwap ? `${fmtSgn(R.price - R.vwap, 1)}p` : "—"}
              </span>
            </div>
            <div>
              <span className="k">1m ATR / Cost</span>
              <span className="v">
                {R ? `${R.atr_pts}p / ${R.live_cost_pts ?? R.cost_pts}p` : "—"}
              </span>
            </div>
            <div>
              <span className="k">Model Latency</span>
              <span className="v">
                {R?.latency_ms !== undefined ? `model ${R.latency_ms.toFixed(1)}ms` : "—"}
              </span>
            </div>
          </div>
        </div>

        <nav className="ws-tabs" aria-label="4 Primary Workspaces">
          <button className={`ws-btn ${tab === "trade" ? "on" : ""}`} onClick={() => setTab("trade")}>
            ⚡ 1. Trade {P ? "•" : ""}
          </button>
          <button className={`ws-btn ${tab === "options" ? "on" : ""}`} onClick={() => setTab("options")}>
            ⛓ 2. Options &amp; Flow
          </button>
          <button className={`ws-btn ${tab === "swing" ? "on" : ""}`} onClick={() => setTab("swing")}>
            ◈ 3. Swing &amp; Portfolio
          </button>
          <button className={`ws-btn ${tab === "quant" ? "on" : ""}`} onClick={() => setTab("quant")}>
            🛡 4. Quant &amp; Ops
          </button>
        </nav>

        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <span className={`status-pill mono ${stateQ.data?.error ? "err" : D?.open ? "live" : ""}`}>
            {stateQ.data?.status || "connecting…"} · {edgeProven ? "Edge proven" : "Edge unproven (shadow)"}
          </span>
          <button className="btn" onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))} title="Theme [T]">
            {theme === "dark" ? "☀" : "☾"}
          </button>
        </div>
      </header>

      {/* PERSISTENT SHARED CROSS-BOOK RISK BAR (VISIBLE ACROSS ALL 4 WORKSPACES) */}
      <div className="risk-strip mono" id="sharedRiskBar">
        <div className="risk-cell">
          <span className="rk">Shared Equity (1 Pool)</span>
          <span className={`rv ${pnlCls(sharedEq - cap)}`}>₹{Math.round(sharedEq).toLocaleString("en-IN")}</span>
        </div>
        <div className="risk-cell">
          <span className="rk">Day Net / Cap</span>
          <span className={`rv ${pnlCls(port?.net_today_rs)}`}>
            {fmtRs(port?.net_today_rs || 0)} / −₹{Math.round(cap * 0.02).toLocaleString("en-IN")}
          </span>
        </div>
        <div className="risk-cell">
          <span className="rk">Open Risk (incl. Resv)</span>
          <span className="rv">
            ₹{Math.round(port?.open_risk_rs || 0).toLocaleString("en-IN")} / ₹{Math.round(cap * 0.05).toLocaleString("en-IN")}
          </span>
        </div>
        <div className="risk-cell">
          <span className="rk">Option Outlay</span>
          <span className="rv">
            ₹{Math.round(port?.option_prem_rs || 0).toLocaleString("en-IN")} / ₹{Math.round(cap * 0.35).toLocaleString("en-IN")}
          </span>
        </div>
        <div className="risk-cell">
          <span className="rk">Net Nifty Beta</span>
          <span className="rv">{fmtSgn(port?.net_beta_pct || 0, 0)}% β</span>
        </div>
        <div className="risk-cell">
          <span className="rk">Data &amp; Ledger Gate</span>
          <span className={`rv ${!D?.open ? "mut" : gates.feedOk && port?.ledger_ok !== false ? "up" : "down"}`}>
            {port?.ledger_ok === false
              ? "✗ LEDGER ERROR"
              : !D?.open
                ? "Closed (09:20–15:10)"
                : gates.feedOk
                  ? "✓ Feeds Fresh"
                  : "✗ Feed Stale"}
          </span>
        </div>
      </div>

      {degradedReasons.length > 0 && (
        <div className="degraded-banner mono">
          <span>⚠ SAFETY GATE ACTIVE: {Array.from(new Set(degradedReasons)).slice(0, 3).join(" | ")}</span>
          <span>New entries gated · Open stops active</span>
        </div>
      )}

      {/* ==================== WORKSPACE 1: TRADE ==================== */}
      {tab === "trade" && (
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
              bars={barsQ.data || []}
              tf={chartTf}
              theme={theme}
              livePrice={liveTick.price}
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
                    const noEdge = Math.abs(up - 50) <= 2;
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
                const noEdge = h.key !== "NOW" && Math.abs(up - 50) <= 2;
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
              {D?.today?.manual && (
                <button className="btn" onClick={() => void scalpAct({ action: "clear_manual" }, "Cleared manual trades")}>
                  Clear Manual Test Trades
                </button>
              )}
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

              {/* EXPLICIT PRE-TRADE GATE CHECKLIST */}
              <div className="gate-grid mono" id="ticketGates">
                {gates.list.map((g) => (
                  <span key={g.label} className={`gate-pill ${g.ok ? "ok" : "bad"}`}>
                    {g.ok ? "✓ " : "✗ "}
                    {g.label}
                  </span>
                ))}
              </div>

              <div className="order-row">
                <button
                  className="order-btn call"
                  disabled={!gates.canArm}
                  onClick={() => void armManual("CALL")}
                >
                  <span>{!gates.sessionOk ? "MARKET CLOSED" : gates.cd > 0 ? `WAIT ${gates.cd}s` : "▲ ARM CALL"}</span>
                  <span className="mono" style={{ fontSize: 10.5 }}>
                    {R ? `Win ${Math.round(R.sides.CALL.p_win * 100)}% · [C]` : "[C]"}
                  </span>
                </button>
                <button
                  className="order-btn put"
                  disabled={!gates.canArm}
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
                LIVE INDEX TAPE · {liveTick.sseConnected ? "SSE PUSH" : "POLLING"}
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
      )}

      {/* ==================== WORKSPACE 2: OPTIONS & FLOW ==================== */}
      {tab === "options" && (
        <div className="grid-2">
          <div className="card">
            <div className="sec-bar">
              <span className="sec-title">NSE OPTION CHAIN DOM &amp; BLACK-SCHOLES GREEKS</span>
              <span className="mono mut" style={{ fontSize: 11 }}>
                ATM {D?.chain?.atm ?? "—"} · PCR {D?.chain?.pcr ?? "—"} · IV {D?.chain?.atm_iv ?? "—"}%
              </span>
            </div>
            <div className="card-body mono">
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
                      <tr key={r.strike} style={r.strike === D.chain?.atm ? { background: "var(--accent-dim)", fontWeight: 800 } : undefined}>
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
                      30-Min: {Math.abs(Math.round(S.option.prob * 100) - 50) <= 3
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
      )}

      {/* ==================== WORKSPACE 3: SWING & PORTFOLIO ==================== */}
      {tab === "swing" && (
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
            </div>
          </div>

          <div className="card">
            <div className="sec-bar">
              <span className="sec-title">SWING BOT POSITIONS &amp; 15-MIN DECISIONS</span>
              <span className="mono mut" style={{ fontSize: 11 }}>{stateQ.data?.bot_owner || "—"}</span>
            </div>
            <div className="card-body mono">
              {(stateQ.data?.bot?.positions || []).length === 0 && (stateQ.data?.bot?.options || []).length === 0 ? (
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
                    {(stateQ.data?.bot?.positions || []).map((p: any) => (
                      <tr key={p.symbol}>
                        <td>{p.symbol}</td>
                        <td className="r">{p.qty}</td>
                        <td className="r">{p.entry}</td>
                        <td className="r">{p.stop}</td>
                        <td className="r">{p.target}</td>
                      </tr>
                    ))}
                    {(stateQ.data?.bot?.options || []).map((o: any) => (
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
            </div>
          </div>
        </div>
      )}

      {/* ==================== WORKSPACE 4: QUANT & OPS ==================== */}
      {tab === "quant" && (
        <div className="grid-3">
          <div className="card">
            <div className="sec-bar">
              <span className="sec-title">PURGED WALK-FORWARD &amp; DSR PROOF</span>
              <span className={`chip ${edgeProven ? "ok" : "warn"}`}>
                {edgeProven ? "Edge proven" : "Edge unproven · shadow"}
              </span>
            </div>
            <div className="card-body mono">
              <div className="mut" style={{ marginBottom: 8 }}>{M?.gate?.why || "Model not trained"}</div>
              {M?.report?.bias_audit && (
                <table>
                  <tbody>
                    <tr><td>Trials Audited</td><td className="r">{M.report.bias_audit.n_trials}</td></tr>
                    <tr><td>Deflated Sharpe (DSR)</td><td className="r">{M.report.bias_audit.dsr_prob}</td></tr>
                    <tr><td>PBO Overfitting</td><td className="r">{M.report.bias_audit.pbo_pct}%</td></tr>
                    <tr>
                      <td>Holdout 95% CI</td>
                      <td className="r">
                        [{fmtSgn(M.report.bias_audit.holdout_ci95_pts?.[0], 2)}p, {fmtSgn(M.report.bias_audit.holdout_ci95_pts?.[1], 2)}p]
                      </td>
                    </tr>
                    <tr><td>Holdout Profit Factor</td><td className="r">{M.report.holdout?.profit_factor ?? "—"}</td></tr>
                  </tbody>
                </table>
              )}
            </div>
          </div>

          <div className="card">
            <div className="sec-bar">
              <span className="sec-title">DUCKDB + PARQUET LAKEHOUSE</span>
              <span className="mono mut" style={{ fontSize: 11 }}>{lakeQ.data?.engine || "duckdb"}</span>
            </div>
            <div className="card-body mono">
              <table>
                <thead>
                  <tr>
                    <th>Parquet Table</th>
                    <th className="r">Rows</th>
                    <th className="r">Size KB</th>
                  </tr>
                </thead>
                <tbody>
                  {(lakeQ.data?.tables || []).map((t) => (
                    <tr key={t.name}>
                      <td>{t.parquet_file}</td>
                      <td className="r">{t.rows.toLocaleString("en-IN")}</td>
                      <td className="r">{t.size_kb}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {(lakeQ.data?.book_rollup || []).length > 0 && (
                <>
                  <div className="sec-title" style={{ margin: "12px 0 6px" }}>SQL BOOK ROLLUP (VALID ROWS)</div>
                  <table>
                    <thead>
                      <tr><th>Book</th><th className="r">Trades</th><th className="r">Win %</th><th className="r">Total ₹</th></tr>
                    </thead>
                    <tbody>
                      {lakeQ.data?.book_rollup.map((r) => (
                        <tr key={r.book}>
                          <td>{r.book}</td>
                          <td className="r">{r.trades}</td>
                          <td className="r">{r.win_pct}%</td>
                          <td className={`r ${pnlCls(r.total_rs)}`}>{fmtRs(r.total_rs)}</td>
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
              <span className="sec-title">SUPERVISOR WATCHDOG, APSCHEDULER &amp; RECONCILE</span>
              <button className="btn warn-btn" onClick={() => void resumeWatchdog()}>
                ↻ Resume Watchdog
              </button>
            </div>
            <div className="card-body mono">
              <table>
                <tbody>
                  <tr><td>Runtime Stack</td><td className="r">{H?.stack || "FastAPI"}</td></tr>
                  <tr>
                    <td>Watchdog State</td>
                    <td className={`r ${H?.workers?.watchdog_halted ? "down" : "up"}`}>
                      {H?.workers?.watchdog_halted ? "HALTED (3 restarts)" : `OK (pid ${H?.workers?.order_bot_pid ?? "—"})`}
                    </td>
                  </tr>
                  <tr>
                    <td>APScheduler Jobs</td>
                    <td className="r">{H?.scheduler?.job_count ?? 0} active</td>
                  </tr>
                  <tr>
                    <td>Paper vs Holdout Win%</td>
                    <td className="r">
                      {reconcileQ.data?.paper_vs_backtest?.paper?.win_pct ?? "—"}% vs{" "}
                      {reconcileQ.data?.paper_vs_backtest?.backtest_holdout?.win_pct ?? "—"}%
                    </td>
                  </tr>
                  <tr>
                    <td>Blocked Signals Today</td>
                    <td className="r">{reconcileQ.data?.blocked_trades?.total ?? 0}</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {toast && <div className="toast mono">{toast}</div>}
    </div>
  );
}
