import { useCallback, useEffect, useMemo, useRef, useState } from "react";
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
import {
  evaluateTicketGates,
  fmtSgn,
  isInteractiveShortcutTarget,
  pnlCls,
  shouldIgnoreGlobalShortcut,
} from "./gates";
import { RiskStrip } from "./components/RiskStrip";
import type { ArmedOrder, WorkspaceTab } from "./types";
import { OptionsWorkspace } from "./workspaces/OptionsWorkspace";
import { QuantWorkspace } from "./workspaces/QuantWorkspace";
import { SwingWorkspace } from "./workspaces/SwingWorkspace";
import { TradeWorkspace } from "./workspaces/TradeWorkspace";

function initialTheme(): "dark" | "light" {
  if (typeof window === "undefined") return "dark";
  const saved = window.localStorage.getItem("nifty50_theme");
  if (saved === "light" || saved === "dark") return saved;
  return window.matchMedia?.("(prefers-color-scheme: light)").matches ? "light" : "dark";
}

export function App() {
  const qc = useQueryClient();
  const [tab, setTab] = useState<WorkspaceTab>("trade");
  const [chartTf, setChartTf] = useState<"1m" | "5m">("1m");
  const [theme, setTheme] = useState<"dark" | "light">(initialTheme);
  const [armed, setArmed] = useState<ArmedOrder | null>(null);
  const confirmingRef = useRef(false);
  const [toast, setToast] = useState<string>("");
  const [nowMs, setNowMs] = useState<number>(() => Date.now());

  const showToast = useCallback((msg: string) => {
    setToast(msg);
    window.setTimeout(() => setToast((cur) => (cur === msg ? "" : cur)), 3200);
  }, []);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    window.localStorage.setItem("nifty50_theme", theme);
  }, [theme]);

  useEffect(() => {
    const id = window.setInterval(() => setNowMs(Date.now()), 500);
    return () => window.clearInterval(id);
  }, []);

  const liveTick = useLiveTerminalStream();
  const sseOn = liveTick.sseConnected;
  const stateQ = useQuery({
    queryKey: ["state"],
    queryFn: fetchDashState,
    refetchInterval: sseOn ? 25000 : 4000,
  });
  const scalpQ = useQuery({
    queryKey: ["scalp"],
    queryFn: fetchScalpState,
    refetchInterval: sseOn ? 20000 : 2500,
  });
  const barsQ = useQuery({
    queryKey: ["bars", chartTf],
    queryFn: () => fetchBars(chartTf, 180),
    refetchInterval: sseOn ? 15000 : 4000,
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

  const cancelArm = useCallback(() => {
    setArmed(null);
    if (token) void postJson("/api/scalp/action", { action: "cancel_arm" }, token);
  }, [token]);

  const confirmManual = useCallback(async () => {
    if (!armed || !token || confirmingRef.current) return;
    confirmingRef.current = true;
    try {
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
    } finally {
      confirmingRef.current = false;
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
      if (shouldIgnoreGlobalShortcut(ev)) return;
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
      if (ev.key === "Enter" && armed && !isInteractiveShortcutTarget(ev)) {
        ev.preventDefault();
        void confirmManual();
      }
      if (ev.key === "Escape" && armed) cancelArm();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [P, armManual, armed, cancelArm, confirmManual, gates.canArmCall, gates.canArmPut, scalpAct, tab]);

  useEffect(() => {
    if (armed && nowMs > armed.expiresAtMs) setArmed(null);
  }, [armed, nowMs]);

  const cap = port?.capital ?? 0;
  const sharedEq = port?.portfolio_equity_rs ?? (cap ? cap + (port?.net_today_rs || 0) : 0);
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
            <div style={{ fontSize: 11.5, fontWeight: 650, color: "var(--muted)" }}>NIFTY 50 · Pro Terminal</div>
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <span className="spot-px mono">{spotPrice ? spotPrice.toFixed(1) : "—"}</span>
              {liveTick.chg !== 0 && (
                <span className={`spot-chg mono ${pnlCls(liveTick.chg)}`}>
                  {liveTick.chg > 0 ? "▲ " : "▼ "}
                  {fmtSgn(liveTick.chg, 2)}
                </span>
              )}
            </div>
          </div>

          <div className="hdr-kv tabular">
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
              <span className="k">Inference</span>
              <span className="v">{R?.latency_ms !== undefined ? `${R.latency_ms.toFixed(1)} ms` : "—"}</span>
            </div>
          </div>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <span className={`status-pill ${stateQ.data?.error ? "err" : D?.open ? "live" : ""}`}>
            <span>●</span>
            <span>{stateQ.data?.status || "Connecting…"}</span>
            <span className="mut">·</span>
            <span>{edgeProven ? "Edge proven" : "Shadow mode"}</span>
          </span>

          <div className="theme-switch" role="group" aria-label="Color theme">
            <button className={theme === "light" ? "on" : ""} onClick={() => setTheme("light")} title="Light Mode [T]">
              ☀ Light
            </button>
            <button className={theme === "dark" ? "on" : ""} onClick={() => setTheme("dark")} title="Dark Mode [T]">
              ☾ Dark
            </button>
          </div>
        </div>
      </header>

      <div className="nordic-shell">
        <aside className="nordic-rail">
          <nav className="ws-nav" aria-label="4 Primary Workspaces">
            <button className={`ws-btn ${tab === "trade" ? "on" : ""}`} onClick={() => setTab("trade")}>
              <span>⚡ Scalp &amp; Chart {P ? "•" : ""}</span>
              <span className="ws-hk mono">1</span>
            </button>
            <button className={`ws-btn ${tab === "options" ? "on" : ""}`} onClick={() => setTab("options")}>
              <span>⛓ Options &amp; Flow</span>
              <span className="ws-hk mono">2</span>
            </button>
            <button className={`ws-btn ${tab === "swing" ? "on" : ""}`} onClick={() => setTab("swing")}>
              <span>◈ Swing Portfolio</span>
              <span className="ws-hk mono">3</span>
            </button>
            <button className={`ws-btn ${tab === "quant" ? "on" : ""}`} onClick={() => setTab("quant")}>
              <span>🛡 Quant &amp; Audit</span>
              <span className="ws-hk mono">4</span>
            </button>
          </nav>

          <div className="rail-health tabular">
            <div style={{ fontWeight: 750, marginBottom: 2 }}>Session &amp; Risk Gate</div>
            <div className="rail-health-row">
              <span className="mut">Feeds</span>
              <span className={!D?.open ? "mut" : gates.feedOk && port?.ledger_ok !== false ? "up" : "down"}>
                {port?.ledger_ok === false ? "✗ Ledger Err" : !D?.open ? "Closed" : gates.feedOk ? "✓ Fresh" : "✗ Stale"}
              </span>
            </div>
            <div className="rail-health-row">
              <span className="mut">Net Beta</span>
              <span style={{ fontWeight: 700 }}>{fmtSgn(port?.net_beta_pct || 0, 0)}% β</span>
            </div>
            <div className="rail-health-row">
              <span className="mut">Model Gate</span>
              <span className={edgeProven ? "up" : "warn"}>{edgeProven ? "Live-Ready" : "Shadow"}</span>
            </div>
          </div>
        </aside>

        <main className="nordic-stage">
          <RiskStrip port={port} sharedEq={sharedEq} cap={cap} />

          {degradedReasons.length > 0 && (
            <div className="degraded-banner">
              <span>⚠ Safety Gate Active: {Array.from(new Set(degradedReasons)).slice(0, 3).join(" · ")}</span>
              <span>New entries paused · Open stops remain active</span>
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
              cancelArm={cancelArm}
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
        </main>
      </div>

      <footer className="app-footer">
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

      {toast && <div className="toast">{toast}</div>}
    </div>
  );
}
