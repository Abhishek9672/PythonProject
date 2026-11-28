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
import { evaluateTicketGates, fmtRs, fmtSgn, pnlCls } from "./gates";
import type { ArmedOrder, WorkspaceTab } from "./types";
import { OptionsWorkspace } from "./workspaces/OptionsWorkspace";
import { QuantWorkspace } from "./workspaces/QuantWorkspace";
import { SwingWorkspace } from "./workspaces/SwingWorkspace";
import { TradeWorkspace } from "./workspaces/TradeWorkspace";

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
  const gates = useMemo(() => evaluateTicketGates(D), [D]);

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

  useEffect(() => {
    const onKey = (ev: KeyboardEvent) => {
      if (ev.target instanceof HTMLInputElement || ev.target instanceof HTMLTextAreaElement) return;
      const k = ev.key.toLowerCase();
      if (k === "t") setTheme((cur) => (cur === "dark" ? "light" : "dark"));
      if (k === "1") setTab("trade");
      if (k === "2") setTab("options");
      if (k === "3") setTab("swing");
      if (k === "4") setTab("quant");
      if (tab !== "trade") return;
      if (k === "c" && gates.canArmCall) void armManual("CALL");
      if (k === "p" && gates.canArmPut) void armManual("PUT");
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

  const cap = port?.capital ?? 0;
  const sharedEq = port?.portfolio_equity_rs ?? (cap ? cap + (port?.net_today_rs || 0) : 0);
  const lims = port?.limits;
  const edgeProven = Boolean(M?.ok && M?.gate?.ok);
  const degradedReasons = [
    ...(D?.feed_gate?.degraded ? D.feed_gate.reasons || [] : []),
    ...(D?.drift?.shadow_active ? D.drift.reasons || [] : []),
    ...(H?.degraded ? H.degraded_reasons || [] : []),
  ];

  return (
    <div>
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
              <span className="v">{R ? `${R.atr_pts}p / ${R.live_cost_pts ?? R.cost_pts}p` : "—"}</span>
            </div>
            <div>
              <span className="k">Model Latency</span>
              <span className="v">{R?.latency_ms !== undefined ? `model ${R.latency_ms.toFixed(1)}ms` : "—"}</span>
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

      <div className="risk-strip mono" id="sharedRiskBar">
        <div className="risk-cell">
          <span className="rk">Shared Equity (1 Pool)</span>
          <span className={`rv ${pnlCls(sharedEq - cap)}`}>₹{Math.round(sharedEq).toLocaleString("en-IN")}</span>
        </div>
        <div className="risk-cell">
          <span className="rk">Day Net / Cap</span>
          <span className={`rv ${pnlCls(port?.net_today_rs)}`}>
            {fmtRs(port?.net_today_rs || 0)} /{" "}
            {lims ? `−₹${Math.round(lims.daily_loss_cap_rs).toLocaleString("en-IN")}` : "—"}
          </span>
        </div>
        <div className="risk-cell">
          <span className="rk">Open Risk (incl. Resv)</span>
          <span className="rv">
            ₹{Math.round(port?.open_risk_rs || 0).toLocaleString("en-IN")} /{" "}
            {lims ? `₹${Math.round(lims.max_open_risk_rs).toLocaleString("en-IN")}` : "—"}
          </span>
        </div>
        <div className="risk-cell">
          <span className="rk">Option Outlay</span>
          <span className="rv">
            ₹{Math.round(port?.option_prem_rs || 0).toLocaleString("en-IN")} /{" "}
            {lims ? `₹${Math.round(lims.max_option_prem_rs).toLocaleString("en-IN")}` : "—"}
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

      {tab === "trade" && (
        <TradeWorkspace
          D={D}
          S={S}
          R={R}
          C={C}
          P={P}
          M={M}
          bars={barsQ.data || []}
          chartTf={chartTf}
          setChartTf={setChartTf}
          theme={theme}
          livePrice={liveTick.price}
          sseConnected={liveTick.sseConnected}
          sharedEq={sharedEq}
          edgeProven={edgeProven}
          gates={gates}
          armed={armed}
          setArmed={setArmed}
          nowMs={nowMs}
          armManual={armManual}
          confirmManual={confirmManual}
          scalpAct={scalpAct}
        />
      )}

      {tab === "options" && <OptionsWorkspace D={D} S={S} gates={gates} pos30Act={pos30Act} />}

      {tab === "swing" && <SwingWorkspace port={port} dash={stateQ.data} />}

      {tab === "quant" && (
        <QuantWorkspace
          D={D}
          M={M}
          H={H}
          lake={lakeQ.data}
          reconcile={reconcileQ.data}
          edgeProven={edgeProven}
          resumeWatchdog={resumeWatchdog}
          scalpAct={scalpAct}
        />
      )}

      <footer className="app-footer mono">
        <span>
          NIFTY 50 Pro Terminal · Capital {cap ? `₹${Math.round(cap).toLocaleString("en-IN")}` : "—"} · FastAPI + DuckDB/Parquet + React
        </span>
        <span>
          Charts powered by{" "}
          <a href="https://www.tradingview.com/" target="_blank" rel="noopener noreferrer">
            TradingView Lightweight Charts™
          </a>
        </span>
      </footer>

      {toast && <div className="toast mono">{toast}</div>}
    </div>
  );
}
