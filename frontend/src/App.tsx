import { DARK_PALETTES, DEFAULT_PALETTE, applyDarkPalette } from "./theme";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { flushSync } from "react-dom";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  fetchBars,
  fetchDashState,
  fetchHealth,
  fetchLakehouse,
  fetchPerformanceAnalytics,
  fetchReconcile,
  fetchScalpState,
  postJson,
  useLiveTerminalStream,
} from "./api";
import { AngelModeSwitch } from "./components/AngelModeSwitch";
import { InfoTip, useTradeAlerts } from "./components/InfoTip";
import { DayLockBar } from "./components/DayLockBar";
import { RiskStrip } from "./components/RiskStrip";
import {
  evaluateTicketGates,
  fmtSgn,
  isInteractiveShortcutTarget,
  pnlCls,
  shouldIgnoreGlobalShortcut,
} from "./gates";
import type { ArmedOrder, WorkspaceTab } from "./types";
import { AnalyticsWorkspace } from "./workspaces/AnalyticsWorkspace";
import { OptionsWorkspace } from "./workspaces/OptionsWorkspace";
import { QuantWorkspace } from "./workspaces/QuantWorkspace";
import { SwingWorkspace } from "./workspaces/SwingWorkspace";
import { TargetWorkspace } from "./workspaces/TargetWorkspace";
import { TodayWorkspace } from "./workspaces/TodayWorkspace";
import { TradeWorkspace } from "./workspaces/TradeWorkspace";

function initialTheme(): "dark" | "light" {
  if (typeof window === "undefined") return "dark";
  const saved = window.localStorage.getItem("nifty50_theme");
  if (saved === "light" || saved === "dark") return saved;
  return window.matchMedia?.("(prefers-color-scheme: light)").matches ? "light" : "dark";
}

function initialBool(key: string, fallback: boolean): boolean {
  if (typeof window === "undefined") return fallback;
  const v = window.localStorage.getItem(key);
  return v === null ? fallback : v === "1";
}

type NavIcon = "today" | "trade" | "options" | "swing" | "quant" | "analytics" | "target";

const NAV_ITEMS: Array<{ id: WorkspaceTab; label: string; short: string; title: string; key: string; group: "trade" | "review" }> = [
  { id: "today", label: "Today", short: "Today", title: "Today: money, goal and day lock", key: "0", group: "trade" },
  { id: "trade", label: "Scalp & chart", short: "Trade", title: "Scalp & Chart", key: "1", group: "trade" },
  { id: "options", label: "Options & flow", short: "Options", title: "Options & Flow", key: "2", group: "trade" },
  { id: "analytics", label: "Analytics & P&L", short: "P&L", title: "Analytics & Performance", key: "5", group: "review" },
  { id: "target", label: "Target AIM", short: "Goal", title: "Target AIM", key: "6", group: "review" },
  { id: "swing", label: "Swing portfolio", short: "Swing", title: "Swing Portfolio", key: "3", group: "review" },
  { id: "quant", label: "Quant & audit", short: "Audit", title: "Quant & Audit", key: "4", group: "review" },
];
const NAV_GROUPS: Array<{ id: "trade" | "review"; label: string }> = [
  { id: "trade", label: "Trade" },
  { id: "review", label: "Review" },
];

function HxIcon({ name }: { name: "bell" | "bell-off" | "sun" | "moon" | "panel" }) {
  const p: Record<string, JSX.Element> = {
    bell: <path d="M6 8a6 6 0 1 1 12 0c0 7 3 8 3 8H3s3-1 3-8M10 20a2 2 0 0 0 4 0" />,
    "bell-off": <path d="M6 8a6 6 0 0 1 9.5-4.9M18 8c0 7 3 8 3 8H8M3 16s3-1 3-8M10 20a2 2 0 0 0 4 0M3 3l18 18" />,
    sun: <><circle cx="12" cy="12" r="4" /><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" /></>,
    moon: <path d="M20 14.5A8 8 0 0 1 9.5 4 8 8 0 1 0 20 14.5z" />,
    panel: <><rect x="3" y="4" width="18" height="16" rx="3" /><path d="M9 4v16" /></>,
  };
  return (
    <svg className="hx-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {p[name]}
    </svg>
  );
}


/** 18px stroke icons for the workspace rail (replaces emoji, which render inconsistently and ignore theme colour). */
function WsIcon({ name }: { name: NavIcon }) {
  const paths: Record<NavIcon, JSX.Element> = {
    today: <><circle cx="12" cy="12" r="8" /><path d="M12 8v4l3 2" /></>,
    trade: <path d="M3 17l5-6 4 3 7-9M15 5h4v4" />,
    options: (
      <>
        <path d="M4 7h10M4 12h16M4 17h7" />
        <circle cx="18" cy="7" r="2" />
        <circle cx="15" cy="17" r="2" />
      </>
    ),
    swing: <path d="M3 15c3-7 6-7 9 0s6 7 9 0" />,
    quant: <path d="M12 3l7 3v5c0 4.5-3 8-7 10-4-2-7-5.5-7-10V6l7-3zM9 12l2 2 4-4" />,
    analytics: <path d="M4 20V10M10 20V4M16 20v-7M22 20H2" />,
    target: (
      <>
        <circle cx="12" cy="12" r="8" />
        <circle cx="12" cy="12" r="4" />
        <path d="M12 12l7-7" />
      </>
    ),
  };
  return (
    <svg className="ws-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {paths[name]}
    </svg>
  );
}

export function App() {
  const qc = useQueryClient();
  const [tab, setTab] = useState<WorkspaceTab>("today");
  const [analyticsDays, setAnalyticsDays] = useState<number>(30);
  const [chartTf, setChartTf] = useState<"1m" | "5m" | "15m">("5m");
  const [theme, setTheme] = useState<"dark" | "light">(initialTheme);
  const [palette] = useState<string>(() => {
    const s = typeof window !== "undefined" ? window.localStorage.getItem("nifty50_palette") : null;
    return s && DARK_PALETTES[s] ? s : DEFAULT_PALETTE;
  });
  applyDarkPalette(palette, theme);
  const [railCollapsed, setRailCollapsed] = useState<boolean>(() => initialBool("nifty50_rail_collapsed", false));
  const [alertsOn, setAlertsOn] = useState<boolean>(() => initialBool("nifty50_alerts_on", true));
  const [armed, setArmed] = useState<ArmedOrder | null>(null);
  const confirmingRef = useRef(false);
  const [toast, setToast] = useState<string>("");
  const [nowMs, setNowMs] = useState<number>(() => Date.now());

  const showToast = useCallback((msg: string) => {
    setToast(msg);
    window.setTimeout(() => setToast((cur) => (cur === msg ? "" : cur)), 3400);
  }, []);

  // Theme change: circular reveal from the pressed control via the View Transitions API (falls back to instant).
  const switchTheme = useCallback((next: "dark" | "light", origin?: { x: number; y: number }) => {
    const doc = document as Document & { startViewTransition?: (cb: () => void) => unknown };
    const reduce = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
    if (!doc.startViewTransition || reduce) {
      setTheme(next);
      return;
    }
    const root = document.documentElement;
    const x = origin?.x ?? window.innerWidth - 80;
    const y = origin?.y ?? 32;
    root.style.setProperty("--vt-x", `${x}px`);
    root.style.setProperty("--vt-y", `${y}px`);
    root.style.setProperty("--vt-r", `${Math.hypot(Math.max(x, window.innerWidth - x), Math.max(y, window.innerHeight - y))}px`);
    doc.startViewTransition(() => {
      flushSync(() => setTheme(next));
      root.setAttribute("data-theme", next);
    });
  }, []);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    window.localStorage.setItem("nifty50_theme", theme);
    window.localStorage.setItem("nifty50_palette", palette);
    document.documentElement.setAttribute("data-palette", palette);
    applyDarkPalette(palette, theme);
  }, [theme, palette]);

  useEffect(() => {
    window.localStorage.setItem("nifty50_rail_collapsed", railCollapsed ? "1" : "0");
  }, [railCollapsed]);

  const toggleAlerts = useCallback(() => {
    setAlertsOn((cur) => {
      const next = !cur;
      window.localStorage.setItem("nifty50_alerts_on", next ? "1" : "0");
      if (next && typeof window !== "undefined" && "Notification" in window && window.Notification.permission === "default") {
        void window.Notification.requestPermission().catch(() => {});
      }
      return next;
    });
  }, []);

  useEffect(() => {
    const id = window.setInterval(() => setNowMs(Date.now()), 500);
    return () => window.clearInterval(id);
  }, []);

  const liveTick = useLiveTerminalStream();
  const sseOn = liveTick.sseConnected;
  const stateQ = useQuery({ queryKey: ["state"], queryFn: fetchDashState, refetchInterval: sseOn ? 25000 : 4000 });
  const scalpQ = useQuery({ queryKey: ["scalp"], queryFn: fetchScalpState, refetchInterval: sseOn ? 20000 : 2500 });
  const barsQ = useQuery({ queryKey: ["bars", chartTf], queryFn: () => fetchBars(chartTf, 180), refetchInterval: sseOn ? 15000 : 4000 });
  const healthQ = useQuery({ queryKey: ["health"], queryFn: fetchHealth, refetchInterval: 6000 });
  const reconcileQ = useQuery({ queryKey: ["reconcile"], queryFn: fetchReconcile, enabled: tab === "quant", refetchInterval: 15000 });
  const lakeQ = useQuery({ queryKey: ["lakehouse"], queryFn: fetchLakehouse, enabled: tab === "quant", refetchInterval: 15000 });
  const analyticsQ = useQuery({
    queryKey: ["analytics-perf", analyticsDays],
    queryFn: () => fetchPerformanceAnalytics(analyticsDays),
    enabled: tab === "analytics",
    refetchInterval: 10000,
  });

  const targetQ = useQuery({
    queryKey: ["analytics-perf", 365],
    queryFn: () => fetchPerformanceAnalytics(365),
    enabled: tab === "target",
    refetchInterval: 15000,
  });

  const token = stateQ.data?.token || "";
  const D = scalpQ.data;
  const S = stateQ.data?.struct;
  const H = healthQ.data;
  const M = D?.model;
  const R = D?.live || D?.signal || null;
  const C = D?.signal || null;
  const isLiveMoney = H?.mode === "LIVE" || D?.execution_mode?.mode === "angel_live";
  const P = D?.position || (!isLiveMoney ? D?.practice?.position : null) || null;
  const rawPort = D?.portfolio || H?.portfolio;
  const port = useMemo(() => {
    if (!rawPort || isLiveMoney || !D?.practice?.on) return rawPort;
    const labAll = rawPort.paper_lab_all_time_rs || 0;
    const labToday = rawPort.paper_lab_today_rs || 0;
    const labUnreal = rawPort.paper_lab_unrealised_rs || 0;
    const labRisk = rawPort.paper_lab_open_risk_rs || 0;
    const labPrem = rawPort.paper_lab_option_prem_rs || 0;
    if (!labAll && !labToday && !labUnreal && !labRisk && !labPrem) return rawPort;
    const baseCap = rawPort.capital || 500000;
    const execAll = rawPort.all_time_realised_rs || 0;
    const execToday = rawPort.realised_today_rs || 0;
    const execUnreal = rawPort.unrealised_rs || 0;
    const totAll = execAll + labAll;
    const totToday = execToday + labToday;
    const totUnreal = execUnreal + labUnreal;
    return {
      ...rawPort,
      portfolio_equity_rs: baseCap + totAll + totUnreal,
      change_vs_capital_rs: totAll + totUnreal,
      change_vs_day_open_rs: totToday + totUnreal,
      realised_today_rs: totToday,
      unrealised_rs: totUnreal,
      net_today_rs: totToday + Math.min(0, totUnreal),
      open_risk_rs: (rawPort.open_risk_rs || 0) + labRisk,
      option_prem_rs: (rawPort.option_prem_rs || 0) + labPrem,
    };
  }, [rawPort, isLiveMoney, D?.practice?.on]);

  useTradeAlerts(P, alertsOn, showToast);

  const spotPrice = liveTick.price ?? R?.price ?? S?.close ?? null;
  // Change since today's market open (9:15 open carried on every 1-min bar), not tick-to-tick
  const dayOpen = useMemo(() => {
    const b1 = D?.bars_1m;
    const bl = b1 && b1.length ? b1[b1.length - 1] : null;
    if (bl?.day_open && bl.day_open > 0) return bl.day_open;
    const bs = barsQ.data;
    const last = bs && bs.length ? bs[bs.length - 1] : null;
    return last?.day_open ?? last?.open ?? null;
  }, [D?.bars_1m, barsQ.data]);
  const dayChg = spotPrice != null && dayOpen ? spotPrice - dayOpen : null;
  const dayChgPct = dayChg != null && dayOpen ? (dayChg / dayOpen) * 100 : null;

  // Brief green/red flash on the hero price whenever a new tick changes it (keyed remount restarts the animation)
  const prevPxRef = useRef<number | null>(null);
  const [tick, setTick] = useState<{ dir: "" | "tick-up" | "tick-down"; n: number }>({ dir: "", n: 0 });
  useEffect(() => {
    if (spotPrice == null) return;
    const prev = prevPxRef.current;
    prevPxRef.current = spotPrice;
    if (prev == null || Math.abs(spotPrice - prev) < 0.005) return;
    setTick((t) => ({ dir: spotPrice > prev ? "tick-up" : "tick-down", n: t.n + 1 }));
  }, [spotPrice]);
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
      const { status, data } = await postJson<{ ok?: boolean; error?: string; note?: string }>("/api/scalp/action", payload, token);
      if (status === 200) {
        if (data.note || okMsg) showToast(data.note || okMsg || "Updated");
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
      if (k === "t") switchTheme(document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark");
      if (k === "0") setTab("today");
      if (k === "1") setTab("trade");
      if (k === "2") setTab("options");
      if (k === "3") setTab("swing");
      if (k === "4") setTab("quant");
      if (k === "5") setTab("analytics");
      if (k === "6") setTab("target");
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

  const cap = port?.capital ?? 100000;
  const sharedEq = port?.portfolio_equity_rs ?? cap + (port?.net_today_rs || 0);
  const edgeProven = Boolean((M?.ok && M?.gate?.ok) || D?.spec_freeze?.forward_gate?.ok);

  const activeTf = R?.tf || M?.tf || D?.spec_freeze?.tf || "5m";
  const lastTickTime = D?.last_tick_label || R?.bar || C?.bar || "15:29";
  const isLiveFresh = Boolean(D?.open && gates.feedOk && sseOn);
  const statusPillCls = stateQ.data?.error
    ? "err"
    : isLiveFresh
      ? "live"
      : D?.open && !gates.feedOk
        ? "err"
        : "";
  const statusPillText = stateQ.data?.error
    ? "Feed Error"
    : isLiveFresh
      ? "Market Open · Live"
      : D?.open
        ? `last tick ${lastTickTime} · feed stale`
        : stateQ.data || D
          ? `last tick ${lastTickTime} · feed idle`
          : "Connecting…";

  const degradedReasons = [
    ...(D?.feed_gate?.degraded ? D.feed_gate.reasons || [] : []),
    ...(D?.drift?.shadow_active ? D.drift.reasons || [] : []),
    ...(H?.degraded ? H.degraded_reasons || [] : []),
  ];

  return (
    <div>
      <header className={`hx ${railCollapsed ? "rail-collapsed" : ""}`}>
        <div className="hx-brand">
          <div className="hx-mark" aria-hidden="true">N50</div>
          {!railCollapsed && (
            <div className="hx-brand-txt">
              <strong>Nifty desk</strong>
              <span>Scalp terminal</span>
            </div>
          )}
          <button
            type="button"
            className="hx-icon-btn hx-collapse"
            aria-expanded={!railCollapsed}
            onClick={() => setRailCollapsed((c) => !c)}
            title={railCollapsed ? "Expand sidebar" : "Collapse sidebar for a wider chart"}
            aria-label={railCollapsed ? "Expand sidebar" : "Collapse sidebar"}
          >
            <HxIcon name="panel" />
          </button>
        </div>

        <div className="hx-quote">
          <div className="hx-sym">
            <span className={`hx-live-dot ${statusPillCls}`} aria-hidden="true" />
            <span>NIFTY 50</span>
            <span className={`hx-feed-txt ${statusPillCls}`} data-testid="header-feed-status" title={statusPillText}>
              {statusPillText}
            </span>
          </div>
          <div className="hx-px-row">
            <span key={tick.n} className={`spot-px hx-px ${tick.dir}`}>{spotPrice ? spotPrice.toFixed(1) : "—"}</span>
            {dayChg != null && (
              <span className={`hx-chg tabular ${pnlCls(dayChg)}`} title={`Since today's open ${dayOpen?.toFixed(1)}`}>
                {dayChg > 0 ? "▲ " : dayChg < 0 ? "▼ " : ""}
                {fmtSgn(dayChg, 1)}
                {dayChgPct != null && ` (${dayChgPct >= 0 ? "+" : ""}${dayChgPct.toFixed(2)}%)`}
              </span>
            )}
          </div>
        </div>

        {/* Point 28: Equity lives solely in RiskStrip so there is only ONE equity figure on screen */}
        <dl className="hx-metrics tabular">
          <div>
            <dt>Trend</dt>
            <dd className={R?.regime === "UP" ? "up" : R?.regime === "DOWN" ? "down" : ""}>{R?.regime || "—"}</dd>
          </div>
          <div>
            <dt>Price vs VWAP</dt>
            <dd className={R?.vwap ? pnlCls(R.price - R.vwap) : ""}>{R?.vwap ? `${fmtSgn(R.price - R.vwap, 1)}p` : "—"}</dd>
          </div>
          <div>
            <dt>{activeTf} move / cost</dt>
            <dd>{R ? `${R.atr_pts}p / ${R.live_cost_pts ?? R.cost_pts}p` : "—"}</dd>
          </div>
          {D?.chain?.pcr != null && (
            <div>
              <dt>Put/call ratio</dt>
              <dd className={D.chain.oi_lean === "CALL" ? "up" : D.chain.oi_lean === "PUT" ? "down" : ""}>
                {D.chain.pcr} · {D.chain.oi_lean || "BAL"}
              </dd>
            </div>
          )}
        </dl>

        <div className="hx-actions">
          <AngelModeSwitch
            execStatus={D?.execution_mode}
            isLiveBackend={isLiveMoney}
            paperLots={D?.practice?.paper_lots || 5}
            token={token}
            onUpdated={(note) => {
              if (note) showToast(note);
              void qc.invalidateQueries({ queryKey: ["scalp"] });
              void qc.invalidateQueries({ queryKey: ["health"] });
              void qc.invalidateQueries({ queryKey: ["state"] });
            }}
          />
          <button
            type="button"
            className={`hx-icon-btn ${alertsOn ? "on" : ""}`}
            onClick={toggleAlerts}
            aria-pressed={alertsOn}
            aria-label={alertsOn ? "Alerts on" : "Alerts muted"}
            title={`${alertsOn ? "Alerts on" : "Alerts muted"} — sound + notification on entry, exit, trail arm and reversal`}
          >
            <HxIcon name={alertsOn ? "bell" : "bell-off"} />
          </button>
          <button
            type="button"
            className="hx-icon-btn"
            onClick={(e) => switchTheme(theme === "dark" ? "light" : "dark", { x: e.clientX, y: e.clientY })}
            aria-label={theme === "dark" ? "Light mode" : "Dark mode"}
            title={`${theme === "dark" ? "Light" : "Dark"} mode [T]`}
          >
            <HxIcon name={theme === "dark" ? "sun" : "moon"} />
          </button>
        </div>
      </header>

      <div className={`sx-shell ${railCollapsed ? "collapsed" : ""}`}>
        <aside className="sb" aria-label="Workspaces">
          <nav className="sb-nav" aria-label="Primary workspaces">
            {NAV_GROUPS.map((g) => (
              <div key={g.id} className="sb-group">
                {!railCollapsed && <div className="sb-group-label">{g.label}</div>}
                {NAV_ITEMS.filter((it) => it.group === g.id).map((it) => (
                  <button
                    key={it.id}
                    type="button"
                    className={`sb-item ${tab === it.id ? "on" : ""}`}
                    aria-current={tab === it.id ? "page" : undefined}
                    onClick={() => setTab(it.id)}
                    title={`${it.title} [${it.key}]`}
                  >
                    <WsIcon name={it.id} />
                    {!railCollapsed && <span className="sb-label">{it.label}</span>}
                    {!railCollapsed && it.id === "trade" && P && <span className="sb-badge" title="Open position">LIVE</span>}
                    {!railCollapsed && <kbd className="sb-kbd">{it.key}</kbd>}
                    {railCollapsed && it.id === "trade" && P && <span className="sb-dot" aria-label="Open position" />}
                  </button>
                ))}
              </div>
            ))}
          </nav>

          <div className={`sb-session tabular ${railCollapsed ? "mini" : ""}`}>
            {!railCollapsed && <div className="sb-session-title">Session</div>}
            {[
              {
                k: "Feeds",
                v: port?.ledger_ok === false ? "Ledger error" : !D?.open ? "Closed" : gates.feedOk ? "Fresh" : "Stale",
                tone: port?.ledger_ok === false ? "bad" : !D?.open ? "idle" : gates.feedOk ? "ok" : "bad",
              },
              {
                k: "Net beta",
                v: `${fmtSgn(port?.net_beta_pct || 0, 0)}%`,
                tone: Math.abs(Number(port?.net_beta_pct || 0)) > 45 ? "warn" : "idle",
              },
              { k: "Model gate", v: edgeProven ? "Live-ready" : "Paper", tone: edgeProven ? "ok" : "warn" },
            ].map((row) => (
              <div key={row.k} className="sb-session-row" title={`${row.k}: ${row.v}`}>
                <span className={`sb-tone ${row.tone}`} aria-hidden="true" />
                {!railCollapsed && (
                  <>
                    <span className="sb-k">
                      {row.k}
                      {row.k === "Net beta" && (
                        <InfoTip text="Net directional Nifty exposure across open stocks & options (+ = bullish, − = bearish, capped at ±60%)." />
                      )}
                    </span>
                    <span className="sb-v">{row.v}</span>
                  </>
                )}
              </div>
            ))}
          </div>

          {!railCollapsed && <div className="sb-foot">0–6 switch desks · T theme</div>}
        </aside>

        <main className="nordic-stage tab-enter" key={tab}>
          {tab !== "today" && <DayLockBar lock={D?.day_lock} onOpen={() => setTab("today")} />}
          {tab !== "today" && <RiskStrip port={port} sharedEq={sharedEq} cap={cap} />}

          {degradedReasons.length > 0 && D?.open && (
            <div className="degraded-banner">
              <span>Safety pause: {Array.from(new Set(degradedReasons)).slice(0, 3).join(" · ")}</span>
              <span style={{ display: "inline-flex", alignItems: "center", gap: 10 }}>
                <span>No new trades for now · open stops stay in place</span>
                {degradedReasons.some((r) => r.toLowerCase().includes("watchdog")) && (
                  <button type="button" className="btn btn-sm" onClick={() => void resumeWatchdog()}>
                    Resume bot
                  </button>
                )}
              </span>
            </div>
          )}

          {tab === "today" && (
            <TodayWorkspace
              D={D} token={token} isLiveMoney={isLiveMoney}
              onSaved={(note) => {
                showToast(note);
                void qc.invalidateQueries({ queryKey: ["scalp"] });
              }}
              openTrade={() => setTab("trade")}
            />
          )}
          {tab === "trade" && (
            <TradeWorkspace
              key={theme + palette}
              D={D} S={S} R={R} C={C} P={P} M={M} bars={barsQ.data || []} chartTf={chartTf} setChartTf={setChartTf}
              theme={theme} livePrice={liveTick.price} sseConnected={liveTick.sseConnected} sharedEq={sharedEq}
              edgeProven={edgeProven} gates={gates} armed={armed} cancelArm={cancelArm} nowMs={nowMs}
              armManual={armManual} confirmManual={confirmManual} scalpAct={scalpAct}
            />
          )}
          {tab === "options" && <OptionsWorkspace D={D} S={S} gates={gates} pos30Act={pos30Act} />}
          {tab === "swing" && <SwingWorkspace port={port} dash={stateQ.data} />}
          {tab === "quant" && (
            <QuantWorkspace
              D={D} M={M} H={H} lake={lakeQ.data} reconcile={reconcileQ.data}
              edgeProven={edgeProven} resumeWatchdog={resumeWatchdog} scalpAct={scalpAct}
            />
          )}
          {tab === "analytics" && (
            <AnalyticsWorkspace
              data={analyticsQ.data}
              loading={analyticsQ.isFetching}
              days={analyticsDays}
              onDaysChange={setAnalyticsDays}
              defaultMode={isLiveMoney ? "real" : "paper"}
            />
          )}
          {tab === "target" && (
            <TargetWorkspace
              data={targetQ.data}
              loading={targetQ.isFetching}
              capital={cap}
              defaultMode={isLiveMoney ? "real" : "paper"}
            />
          )}
        </main>
      </div>

      <nav className="mb-nav" aria-label="Workspaces">
        {NAV_ITEMS.map((it) => (
          <button
            key={it.id}
            type="button"
            className={`mb-item ${tab === it.id ? "on" : ""}`}
            aria-current={tab === it.id ? "page" : undefined}
            onClick={() => setTab(it.id)}
            title={it.title}
          >
            <WsIcon name={it.id} />
            <span>{it.short}</span>
            {it.id === "trade" && P && <span className="mb-dot" aria-label="Open position" />}
          </button>
        ))}
      </nav>
      <footer className="app-footer">
        <span>Capital ₹{Math.round(cap).toLocaleString("en-IN")}</span>
        <span>
          Charts by{" "}
          <a href="https://www.tradingview.com/" target="_blank" rel="noopener noreferrer">
            TradingView Lightweight Charts™
          </a>
        </span>
      </footer>

      {toast && <div className="toast">{toast}</div>}
    </div>
  );
}
