import { useEffect, useMemo, useState } from "react";
import { PageHeader } from "../components/PageHeader";
import type {
  AnalyticsBucket,
  AnalyticsDailyPoint,
  AnalyticsEquityPoint,
  AnalyticsTradeRow,
  PerformanceAnalytics,
} from "../types";

interface Props {
  data?: PerformanceAnalytics | null;
  loading?: boolean;
  days: number;
  onDaysChange: (d: number) => void;
  defaultMode?: "real" | "paper";
}

const EMPTY_BUCKET: AnalyticsBucket = {
  trades: 0,
  wins: 0,
  losses: 0,
  win_rate: 0,
  net_rs: 0,
  gross_profit: 0,
  gross_loss: 0,
  profit_factor: 0,
  expectancy_rs: 0,
  payoff_ratio: 0,
  best_trade_rs: 0,
  worst_trade_rs: 0,
  avg_win: 0,
  avg_loss: 0,
  avg_opt_pts: 0,
  avg_capture_pct: 0,
  avg_peak_rs: 0,
  avg_giveback_rs: 0,
  max_drawdown: 0,
  total_lots: 0,
  call_trades: 0,
  put_trades: 0,
  call_net_rs: 0,
  put_net_rs: 0,
};

function fmtRs(v: number): string {
  const n = Math.round(v || 0);
  const abs = Math.abs(n).toLocaleString("en-IN");
  return n > 0 ? `+₹${abs}` : n < 0 ? `-₹${abs}` : "₹0";
}

function fmtPlainRs(v: number): string {
  return `₹${Math.abs(Math.round(v || 0)).toLocaleString("en-IN")}`;
}

function useAnimatedNumber(target: number, durationMs = 520): number {
  const [val, setVal] = useState(target);
  useEffect(() => {
    const start = val;
    const diff = target - start;
    if (Math.abs(diff) < 0.5) {
      setVal(target);
      return;
    }
    let raf = 0;
    const t0 = performance.now();
    const tick = (now: number) => {
      const p = Math.min(1, (now - t0) / durationMs);
      const eased = 1 - Math.pow(1 - p, 3);
      setVal(start + diff * eased);
      if (p < 1) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [target, durationMs]);
  return val;
}

function WinRing({ pct, color }: { pct: number; color: string }) {
  const r = 19;
  const c = 2 * Math.PI * r;
  const clamped = Math.max(0, Math.min(100, pct));
  const offset = c * (1 - clamped / 100);
  return (
    <svg className="an-ring" width="48" height="48" viewBox="0 0 48 48" aria-hidden="true">
      <circle cx="24" cy="24" r={r} fill="none" stroke="var(--border-hi)" strokeWidth="4.5" />
      <circle
        cx="24"
        cy="24"
        r={r}
        fill="none"
        stroke={color}
        strokeWidth="4.5"
        strokeLinecap="round"
        strokeDasharray={c}
        strokeDashoffset={offset}
        transform="rotate(-90 24 24)"
        style={{ transition: "stroke-dashoffset 680ms cubic-bezier(.22,1,.36,1)" }}
      />
      <text x="24" y="27.5" textAnchor="middle" fontSize="10.5" fontWeight="800" fill="var(--ink)">
        {Math.round(clamped)}%
      </text>
    </svg>
  );
}

interface FlowNode {
  id: string;
  step: string;
  icon: string;
  title: string;
  metric: string;
  sub: string;
  tone: "blue" | "purple" | "cyan" | "amber" | "green" | "red";
  detail: string;
}

function ExecutionFlowDiagram({
  selectedMode,
  bucket,
  tel,
}: {
  selectedMode: "real" | "paper";
  bucket: AnalyticsBucket;
  tel: PerformanceAnalytics["protection_telemetry"];
}) {
  const [activeId, setActiveId] = useState<string>("outcome");

  const nodes: FlowNode[] = useMemo(() => {
    const isReal = selectedMode === "real";
    return [
      {
        id: "signal",
        step: "01",
        icon: "⚡",
        title: isReal ? "Playbook & Signal Gate" : "Unified Hit & Try Lab",
        metric: `${bucket.trades} Trades`,
        sub: `${bucket.call_trades}C · ${bucket.put_trades}P`,
        tone: "blue",
        detail: isReal
          ? `Mirrored 8-Playbook + Verified S1 signals routed to Angel One (${bucket.call_trades} CALL, ${bucket.put_trades} PUT).`
          : `Paper Mode merges Frozen S1, Manual, 8-Playbook Hit & Try, and Discovery (${bucket.trades} total simulated trades).`,
      },
      {
        id: "sizing",
        step: "02",
        icon: "⚖️",
        title: "Regime & Lot Sizing",
        metric: `${bucket.total_lots} Lots`,
        sub: `${tel.volatile_trades} VOLATILE (½L)`,
        tone: "purple",
        detail: `VOLATILE regime auto-scales live entries to half lots (5L → 2L) & 60% rupee risk cap. Total traded volume: ${bucket.total_lots} lots.`,
      },
      {
        id: "entry",
        step: "03",
        icon: "🎯",
        title: isReal ? "Broker Entry & SL-L" : "Simulated Fill",
        metric: isReal ? `${tel.live_entries} Live / ${tel.sl_placed} SL` : `${bucket.avg_opt_pts >= 0 ? "+" : ""}${bucket.avg_opt_pts.toFixed(1)}p Avg`,
        sub: isReal ? "NFO INTRADAY + SL-L" : `Peak Avg ${fmtPlainRs(bucket.avg_peak_rs)}`,
        tone: "cyan",
        detail: isReal
          ? `${tel.live_entries} confirmed Angel One BUY fills, ${tel.sl_placed} exchange STOPLOSS_LIMIT orders armed immediately on fill.`
          : `Average option move captured: ${bucket.avg_opt_pts >= 0 ? "+" : ""}${bucket.avg_opt_pts.toFixed(2)} pts with ${fmtPlainRs(bucket.avg_peak_rs)} mean MFE peak.`,
      },
      {
        id: "protect",
        step: "04",
        icon: "🛡️",
        title: "Trail & Target OCO",
        metric: isReal ? `${tel.sl_ratcheted} Ratchet · ${tel.target_placed} Tgt` : `${bucket.avg_capture_pct.toFixed(0)}% Capture`,
        sub: "3.5% Cushion + LIMIT",
        tone: "amber",
        detail: isReal
          ? `${tel.sl_ratcheted} SL-L profit ratchets (with max(₹2, 3.5%) breathing cushion), ${tel.target_placed} resting Target LIMIT SELLs placed (${tel.target_rejected} margin fallbacks).`
          : `1×ATR trail + target exits captured ${bucket.avg_capture_pct.toFixed(1)}% of peak profit (avg giveback ${fmtPlainRs(bucket.avg_giveback_rs)}).`,
      },
      {
        id: "outcome",
        step: "05",
        icon: bucket.net_rs >= 0 ? "💰" : "📉",
        title: "Net Realized Outcome",
        metric: fmtRs(bucket.net_rs),
        sub: `${bucket.wins}W/${bucket.losses}L · PF ${bucket.profit_factor.toFixed(2)}`,
        tone: bucket.net_rs >= 0 ? "green" : "red",
        detail: `Net ${fmtRs(bucket.net_rs)} across ${bucket.trades} trades (${bucket.win_rate}% WR, Expectancy ${fmtRs(bucket.expectancy_rs)}/tr, Max DD -${fmtPlainRs(bucket.max_drawdown)}).`,
      },
    ];
  }, [selectedMode, bucket, tel]);

  const activeNode = nodes.find((n) => n.id === activeId) ?? nodes[nodes.length - 1];

  return (
    <div className="an-card an-flow-card an-fade-up" style={{ animationDelay: "60ms" }}>
      <div className="an-card-hdr" style={{ marginBottom: 10 }}>
        <div>
          <div className="an-card-title">Live Execution &amp; Risk-Protection Pipeline</div>
          <div className="an-card-sub">Interactive architecture flow — hover or click any stage box to inspect live metrics</div>
        </div>
        <span className="an-flow-pill">
          <span className="an-pulse-dot" />
          {selectedMode === "real" ? "Angel One OCO Pipeline" : "Unified Paper Pipeline"}
        </span>
      </div>

      <div className="an-flow-track">
        {nodes.map((node, idx) => (
          <div key={node.id} className="an-flow-item">
            <button
              type="button"
              className={`an-flow-node tone-${node.tone} ${activeId === node.id ? "active" : ""}`}
              onMouseEnter={() => setActiveId(node.id)}
              onClick={() => setActiveId(node.id)}
            >
              <div className="an-fn-head">
                <span className="an-fn-step">{node.step}</span>
                <span className="an-fn-icon">{node.icon}</span>
              </div>
              <div className="an-fn-title">{node.title}</div>
              <div className="an-fn-metric tabular">{node.metric}</div>
              <div className="an-fn-sub tabular">{node.sub}</div>
            </button>
            {idx < nodes.length - 1 && (
              <div className="an-flow-conn" aria-hidden="true">
                <svg viewBox="0 0 36 16" className="an-flow-arrow">
                  <line x1="2" y1="8" x2="28" y2="8" className="an-flow-dash" />
                  <polyline points="24,4 30,8 24,12" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" />
                </svg>
              </div>
            )}
          </div>
        ))}
      </div>

      <div className="an-flow-detail">
        <span className={`an-flow-badge tone-${activeNode.tone}`}>
          Stage {activeNode.step} · {activeNode.title}
        </span>
        <span className="an-flow-desc">{activeNode.detail}</span>
      </div>
    </div>
  );
}

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

/** "12-07 14:35" -> "7 Dec" */
function dayLabel(ts: string): string {
  const m = Number(ts.slice(0, 2));
  const d = Number(ts.slice(3, 5));
  return m >= 1 && m <= 12 && d > 0 ? `${d} ${MONTHS[m - 1]}` : ts.slice(0, 5);
}

/** Round axis step: 1, 2, 2.5 or 5 x 10^n, aiming for about `target` intervals. */
function niceStep(span: number, target: number): number {
  const raw = Math.max(1, span) / Math.max(1, target);
  const p = 10 ** Math.floor(Math.log10(raw));
  const m = raw / p;
  return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 2.5 ? 2.5 : m <= 5 ? 5 : 10) * p;
}

function fmtAxisRs(v: number): string {
  if (v === 0) return "₹0";
  const a = Math.abs(v);
  const body = a >= 100000 ? `${(a / 100000).toFixed(a % 100000 === 0 ? 0 : 1)}L` : a >= 1000 ? `${(a / 1000).toFixed(a % 1000 === 0 ? 0 : 1)}k` : `${a}`;
  return `${v < 0 ? "−" : "+"}₹${body}`;
}

/**
 * Equity curve + underwater (drawdown-from-peak) strip sharing one x-axis.
 * The curve starts at ₹0 before the first trade; only the latest value and the peak are marked,
 * every trade is inspectable on hover.
 */
function EquityAreaChart({
  points,
  accent,
  modeLabel,
}: {
  points: AnalyticsEquityPoint[];
  accent: string;
  modeLabel: string;
}) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const [hoverPctX, setHoverPctX] = useState<number>(50);

  const W = 880;
  const H = 346;
  const PAD = { l: 58, r: 86, t: 18 };
  const EQ_H = 196; // equity panel height
  const GAP = 32;
  const DD_H = 62; // underwater panel height
  const eqTop = PAD.t;
  const eqBot = eqTop + EQ_H;
  const ddTop = eqBot + GAP;
  const ddBot = ddTop + DD_H;
  const plotW = W - PAD.l - PAD.r;

  // Series with an origin at ₹0 so the first trade shows as a move, not a starting level
  const series = useMemo(() => [0, ...points.map((p) => p.cum_rs)], [points]);
  const ddSeries = useMemo(() => [0, ...points.map((p) => -Math.max(0, p.drawdown_rs))], [points]);

  const stats = useMemo(() => {
    let peak = 0;
    let peakAt = 0;
    let maxDd = 0;
    series.forEach((v, i) => {
      if (v > peak) {
        peak = v;
        peakAt = i;
      }
    });
    for (const p of points) maxDd = Math.max(maxDd, p.drawdown_rs);
    const net = series[series.length - 1] ?? 0;
    const lo = Math.min(0, ...series);
    const hi = Math.max(0, ...series);
    const step = niceStep(Math.max(1000, hi - lo), 3);
    const yLo = Math.floor(lo / step) * step;
    const yHi = Math.ceil(hi / step) * step;
    const ddStep = niceStep(Math.max(500, maxDd), 2);
    const ddLo = -Math.max(ddStep, Math.ceil(maxDd / ddStep) * ddStep);
    return { peak, peakAt, maxDd, net, step, yLo, yHi: Math.max(yHi, step), ddStep, ddLo };
  }, [series, points]);

  const n = series.length;
  const toX = (i: number) => (n <= 1 ? PAD.l + plotW / 2 : PAD.l + (i / (n - 1)) * plotW);
  const toY = (v: number) => eqTop + (1 - (v - stats.yLo) / Math.max(1, stats.yHi - stats.yLo)) * EQ_H;
  const toDdY = (v: number) => ddTop + (v / Math.min(-1, stats.ddLo)) * DD_H;
  const zeroY = toY(0);
  const zeroPct = Math.max(0, Math.min(100, ((zeroY - eqTop) / EQ_H) * 100));

  const yTicks = useMemo(() => {
    const out: number[] = [];
    for (let v = stats.yHi; v >= stats.yLo - 1e-6; v -= stats.step) out.push(Math.round(v));
    return out;
  }, [stats]);

  // Day markers: one label where the trading day changes
  const dayTicks = useMemo(() => {
    const out: { i: number; label: string }[] = [];
    let prev = "";
    points.forEach((p, k) => {
      const d = p.ts.slice(0, 5);
      if (d !== prev) {
        out.push({ i: k + 1, label: dayLabel(p.ts) });
        prev = d;
      }
    });
    return out;
  }, [points]);

  const lineD = useMemo(
    () => series.map((v, i) => `${i === 0 ? "M" : "L"}${toX(i).toFixed(1)},${toY(v).toFixed(1)}`).join(" "),
    [series, stats],
  );
  const areaD = `${lineD} L${toX(n - 1).toFixed(1)},${zeroY.toFixed(1)} L${toX(0).toFixed(1)},${zeroY.toFixed(1)} Z`;
  const ddLineD = ddSeries.map((v, i) => `${i === 0 ? "M" : "L"}${toX(i).toFixed(1)},${toDdY(v).toFixed(1)}`).join(" ");
  const ddAreaD = `${ddLineD} L${toX(n - 1).toFixed(1)},${ddTop} L${toX(0).toFixed(1)},${ddTop} Z`;

  const hoverPt = hoverIdx !== null && points[hoverIdx] ? points[hoverIdx] : null;
  const hx = hoverIdx !== null ? toX(hoverIdx + 1) : 0;
  const netCls = stats.net > 0 ? "pos" : stats.net < 0 ? "neg" : "";
  const lastY = toY(stats.net);
  const lastLbl = fmtRs(stats.net);
  const lblW = lastLbl.length * 7.2 + 14;

  return (
    <div className="an-card an-eq-card an-fade-up" style={{ animationDelay: "120ms" }}>
      <div className="an-eq-head">
        <div>
          <div className="an-card-title">Equity curve</div>
          <div className="an-card-sub">{modeLabel} · cumulative P&amp;L after each closed trade</div>
        </div>
        {points.length > 0 && (
          <div className="an-eq-figures tabular">
            <div className="an-eq-net">
              <strong className={netCls}>{fmtRs(stats.net)}</strong>
              <span>net over {points.length} trade{points.length === 1 ? "" : "s"}</span>
            </div>
            <dl className="an-eq-meta">
              <div>
                <dt>Peak</dt>
                <dd className={stats.peak > 0 ? "pos" : ""}>{fmtRs(stats.peak)}</dd>
              </div>
              <div>
                <dt>Max drawdown</dt>
                <dd className={stats.maxDd > 0 ? "neg" : ""}>{stats.maxDd > 0 ? `−${fmtPlainRs(stats.maxDd)}` : "₹0"}</dd>
              </div>
            </dl>
          </div>
        )}
      </div>

      {points.length === 0 ? (
        <div className="an-empty">No closed trades in {modeLabel} for this period yet.</div>
      ) : (
        <div className="an-svg-wrap">
          <svg
            viewBox={`0 0 ${W} ${H}`}
            className="an-svg an-eq-svg"
            role="img"
            aria-label={`Equity curve: net ${fmtRs(stats.net)}, peak ${fmtRs(stats.peak)}, max drawdown ${fmtPlainRs(stats.maxDd)}`}
            onMouseLeave={() => setHoverIdx(null)}
            onMouseMove={(e) => {
              const rect = e.currentTarget.getBoundingClientRect();
              const pct = ((e.clientX - rect.left) / Math.max(1, rect.width)) * 100;
              setHoverPctX(Math.max(18, Math.min(82, pct)));
              const rx = (pct / 100) * W;
              const rel = Math.max(0, Math.min(1, (rx - PAD.l) / Math.max(1, plotW)));
              const si = Math.round(rel * (n - 1));
              setHoverIdx(si >= 1 ? si - 1 : null);
            }}
          >
            <defs>
              <linearGradient id="anEqFill" x1="0" y1={eqTop} x2="0" y2={eqBot} gradientUnits="userSpaceOnUse">
                <stop offset="0%" style={{ stopColor: "var(--up)", stopOpacity: 0.22 }} />
                <stop offset={`${zeroPct.toFixed(2)}%`} style={{ stopColor: "var(--up)", stopOpacity: 0.02 }} />
                <stop offset={`${zeroPct.toFixed(2)}%`} style={{ stopColor: "var(--down)", stopOpacity: 0.02 }} />
                <stop offset="100%" style={{ stopColor: "var(--down)", stopOpacity: 0.2 }} />
              </linearGradient>
              <linearGradient id="anEqStroke" x1="0" y1={eqTop} x2="0" y2={eqBot} gradientUnits="userSpaceOnUse">
                <stop offset={`${zeroPct.toFixed(2)}%`} style={{ stopColor: "var(--up)" }} />
                <stop offset={`${zeroPct.toFixed(2)}%`} style={{ stopColor: "var(--down)" }} />
              </linearGradient>
              <linearGradient id="anDdFill" x1="0" y1={ddTop} x2="0" y2={ddBot} gradientUnits="userSpaceOnUse">
                <stop offset="0%" style={{ stopColor: "var(--down)", stopOpacity: 0.08 }} />
                <stop offset="100%" style={{ stopColor: "var(--down)", stopOpacity: 0.32 }} />
              </linearGradient>
            </defs>

            {/* Equity grid: round values, zero as a solid baseline */}
            {yTicks.map((gv) => (
              <g key={`y-${gv}`}>
                <line
                  x1={PAD.l}
                  x2={W - PAD.r}
                  y1={toY(gv)}
                  y2={toY(gv)}
                  stroke={gv === 0 ? "var(--border-hi)" : "var(--border)"}
                  strokeDasharray={gv === 0 ? undefined : "1 5"}
                  strokeLinecap="round"
                />
                <text x={PAD.l - 10} y={toY(gv) + 4} textAnchor="end" className={`an-eq-axis ${gv === 0 ? "zero" : ""}`}>
                  {fmtAxisRs(gv)}
                </text>
              </g>
            ))}

            {/* Peak high-water mark */}
            {stats.peak > 0 && (
              <g className="an-eq-peak">
                <line x1={toX(stats.peakAt)} x2={W - PAD.r} y1={toY(stats.peak)} y2={toY(stats.peak)} />
                <circle cx={toX(stats.peakAt)} cy={toY(stats.peak)} r="3.5" />
                <text x={toX(stats.peakAt)} y={toY(stats.peak) - 9} textAnchor="middle">
                  Peak
                </text>
              </g>
            )}

            <path d={areaD} fill="url(#anEqFill)" className="an-fade-area" />
            <path
              key={modeLabel + points.length}
              d={lineD}
              fill="none"
              stroke="url(#anEqStroke)"
              strokeWidth="2.25"
              strokeLinecap="round"
              strokeLinejoin="round"
              className="an-draw-line"
            />

            {/* Latest value, labelled at the end of the line */}
            <circle cx={toX(n - 1)} cy={lastY} r="4" className={`an-eq-last-dot ${netCls}`} />
            <g transform={`translate(${toX(n - 1) + 10}, ${lastY - 11})`}>
              <rect width={lblW} height="22" rx="6" className={`an-eq-last-pill ${netCls}`} />
              <text x={lblW / 2} y="15" textAnchor="middle" className="an-eq-last-txt">
                {lastLbl}
              </text>
            </g>

            {/* Underwater strip: how far below the running peak equity has been */}
            <text x={PAD.l - 10} y={ddTop + 4} textAnchor="end" className="an-eq-axis">
              ₹0
            </text>
            <text x={PAD.l - 10} y={ddBot + 3} textAnchor="end" className="an-eq-axis">
              {fmtAxisRs(stats.ddLo)}
            </text>
            <line x1={PAD.l} x2={W - PAD.r} y1={ddTop} y2={ddTop} stroke="var(--border-hi)" />
            <line x1={PAD.l} x2={W - PAD.r} y1={ddBot} y2={ddBot} stroke="var(--border)" strokeDasharray="1 5" strokeLinecap="round" />
            <path d={ddAreaD} fill="url(#anDdFill)" className="an-fade-area" />
            <path d={ddLineD} fill="none" stroke="var(--down)" strokeWidth="1.4" strokeLinejoin="round" opacity="0.85" />
            <text x={W - PAD.r + 10} y={ddTop + DD_H / 2 + 4} className="an-eq-strip-lbl">
              Drawdown
            </text>

            {/* Day markers on the shared x-axis */}
            {dayTicks.map((t) => (
              <g key={`d-${t.i}`}>
                <line x1={toX(t.i)} x2={toX(t.i)} y1={eqTop} y2={ddBot} stroke="var(--border)" strokeDasharray="1 5" strokeLinecap="round" />
                <text x={toX(t.i)} y={ddBot + 20} textAnchor="middle" className="an-eq-axis day">
                  {t.label}
                </text>
              </g>
            ))}

            {hoverPt && hoverIdx !== null && (
              <g className="an-eq-hover">
                <line x1={hx} x2={hx} y1={eqTop} y2={ddBot} stroke={accent} />
                <circle cx={hx} cy={toY(hoverPt.cum_rs)} r="5" fill={accent} stroke="var(--bg-1)" strokeWidth="2" />
                {hoverPt.drawdown_rs > 0 && (
                  <circle cx={hx} cy={toDdY(-hoverPt.drawdown_rs)} r="3.5" fill="var(--down)" stroke="var(--bg-1)" strokeWidth="1.5" />
                )}
              </g>
            )}
          </svg>

          {hoverPt && (
            <div className="an-float-tip tabular" style={{ left: `${hoverPctX}%` }}>
              <div className="an-tip-head">
                <span className="an-tip-idx">Trade {hoverPt.idx} · {hoverPt.ts}</span>
                <span className={`an-side-pill ${hoverPt.side === "CALL" ? "call" : "put"}`}>
                  {hoverPt.side === "CALL" ? "▲ Call" : "▼ Put"} × {hoverPt.lots}L
                </span>
              </div>
              <div className="an-tip-grid">
                <div><span>Strategy</span><strong>{hoverPt.strategy}</strong></div>
                <div><span>Regime / exit</span><strong>{hoverPt.regime} · {hoverPt.reason}</strong></div>
                <div>
                  <span>Trade P&amp;L</span>
                  <strong className={hoverPt.rs >= 0 ? "pos" : "neg"}>
                    {fmtRs(hoverPt.rs)} ({hoverPt.option_pts >= 0 ? "+" : ""}{hoverPt.option_pts.toFixed(1)}p)
                  </strong>
                </div>
                <div>
                  <span>Peak / capture</span>
                  <strong>{fmtPlainRs(hoverPt.peak_rs)} · {hoverPt.capture_pct.toFixed(0)}%</strong>
                </div>
                <div>
                  <span>Equity after trade</span>
                  <strong className={hoverPt.cum_rs >= 0 ? "pos" : "neg"}>{fmtRs(hoverPt.cum_rs)}</strong>
                </div>
                <div>
                  <span>Below peak</span>
                  <strong className={hoverPt.drawdown_rs > 0 ? "neg" : ""}>
                    {hoverPt.drawdown_rs > 0 ? `−${fmtPlainRs(hoverPt.drawdown_rs)}` : "At peak"}
                  </strong>
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export function AnalyticsWorkspace({ data, loading, days, onDaysChange, defaultMode = "paper" }: Props) {
  const [selectedMode, setSelectedMode] = useState<"real" | "paper">(defaultMode);
  const [sideFilter, setSideFilter] = useState<"ALL" | "CALL" | "PUT">("ALL");
  const [hoverDay, setHoverDay] = useState<AnalyticsDailyPoint | null>(null);
  const [hoverRegime, setHoverRegime] = useState<(AnalyticsBucket & { regime: string }) | null>(null);
  const [hoverExit, setHoverExit] = useState<(AnalyticsBucket & { reason: string }) | null>(null);
  const [hoverStrat, setHoverStrat] = useState<(AnalyticsBucket & { strategy: string }) | null>(null);
  const [hoverTrade, setHoverTrade] = useState<AnalyticsTradeRow | null>(null);

  useEffect(() => {
    setSelectedMode(defaultMode);
  }, [defaultMode]);

  const modeView = data?.modes?.[selectedMode];
  const bucket = modeView?.summary ?? EMPTY_BUCKET;
  const todayB = modeView?.today ?? EMPTY_BUCKET;
  const otherBucket = data?.modes?.[selectedMode === "real" ? "paper" : "real"]?.summary ?? EMPTY_BUCKET;
  const tel = data?.protection_telemetry ?? {
    live_entries: 0, sl_placed: 0, sl_ratcheted: 0, sl_filled: 0,
    target_placed: 0, target_filled: 0, target_rejected: 0, live_exits: 0, volatile_trades: 0,
  };

  const animNet = useAnimatedNumber(bucket.net_rs);
  const animToday = useAnimatedNumber(todayB.net_rs);
  const animExp = useAnimatedNumber(bucket.expectancy_rs);
  const animPeak = useAnimatedNumber(bucket.avg_peak_rs);
  const animDd = useAnimatedNumber(bucket.max_drawdown);

  const accent = selectedMode === "real" ? "var(--down)" : "var(--up)";
  const modeLabel = selectedMode === "real" ? "Real Market (Angel One)" : "Paper Mode (Hit & Try + Signals)";

  const grossTotal = Math.max(1, bucket.gross_profit + bucket.gross_loss);
  const gpPct = Math.round((bucket.gross_profit / grossTotal) * 100);

  const sideTotalAbs = Math.max(1, Math.abs(bucket.call_net_rs) + Math.abs(bucket.put_net_rs));
  const callSharePct = Math.round((Math.abs(bucket.call_net_rs) / sideTotalAbs) * 100);

  const dailyRows = modeView?.daily_pnl ?? [];
  const maxAbsDaily = useMemo(
    () => Math.max(500, ...dailyRows.map((d) => Math.abs(d.net_rs))),
    [dailyRows],
  );

  const regimeRows = modeView?.by_regime ?? [];
  const maxAbsRegime = useMemo(
    () => Math.max(500, ...regimeRows.map((r) => Math.abs(r.net_rs))),
    [regimeRows],
  );

  const exitRows = modeView?.by_exit_reason ?? [];
  const maxAbsExit = useMemo(
    () => Math.max(500, ...exitRows.map((r) => Math.abs(r.net_rs))),
    [exitRows],
  );

  const filteredTrades = useMemo(() => {
    const rows = modeView?.recent_trades ?? [];
    if (sideFilter === "ALL") return rows;
    return rows.filter((r) => r.side === sideFilter);
  }, [modeView?.recent_trades, sideFilter]);

  return (
    <div className="nx-shell">
      <PageHeader
        title="Analytics & P&L"
        status={`${selectedMode === "real" ? "Real broker ledger" : "Paper ledger"} · ${bucket.trades} trades · ${selectedMode === "real" ? "Paper" : "Real"} has ${otherBucket.trades} tr (${fmtRs(otherBucket.net_rs)})${loading ? " · syncing…" : ""}`}
        tone={selectedMode === "real" ? "bad" : "ok"}
        stats={[{ label: "Net P&L", value: fmtRs(bucket.net_rs), cls: bucket.net_rs > 0 ? "up" : bucket.net_rs < 0 ? "down" : "" }]}
        right={
          <>
            <div className="nx-filter-bar" role="group" aria-label="Execution Mode">
              <button type="button" className={`nx-filter-pill ${selectedMode === "paper" ? "on" : ""}`} onClick={() => setSelectedMode("paper")}>
                Paper
              </button>
              <button type="button" className={`nx-filter-pill ${selectedMode === "real" ? "on" : ""}`} onClick={() => setSelectedMode("real")}>
                Real (Angel One)
              </button>
            </div>
            <div className="nx-filter-bar" role="group" aria-label="Analytics Timeframe">
              {[
                { d: 1, lbl: "Today" },
                { d: 7, lbl: "7D" },
                { d: 30, lbl: "30D" },
                { d: 0, lbl: "All" },
              ].map((opt) => (
                <button key={opt.d} type="button" className={`nx-filter-pill ${days === opt.d ? "on" : ""}`} onClick={() => onDaysChange(opt.d)}>
                  {opt.lbl}
                </button>
              ))}
            </div>
          </>
        }
      />

      {/* 6 Rich Number KPI Cards */}
      <div className="an-kpi-grid">
        <div className="an-hero-card an-fade-up" style={{ animationDelay: "0ms", ["--an-accent" as string]: accent }}>
          <div className="an-hero-top">
            <div>
              <div className="an-hero-title">
                <span className="an-dot" style={{ background: accent }} />
                Net Realized P&amp;L
              </div>
              <div className="an-hero-sub">{bucket.trades} closed trades · {bucket.total_lots} lots</div>
            </div>
            <span className={`an-delta-pill tabular ${todayB.net_rs > 0 ? "pos" : todayB.net_rs < 0 ? "neg" : ""}`}>
              Today {fmtRs(animToday)} ({todayB.trades}tr)
            </span>
          </div>
          <div className={`an-hero-pnl tabular ${bucket.net_rs > 0 ? "pos" : bucket.net_rs < 0 ? "neg" : ""}`}>
            {fmtRs(animNet)}
          </div>
          <div className="an-split-bar">
            <div className="an-split-pos" style={{ width: `${gpPct}%` }} />
          </div>
          <div className="an-hero-foot tabular">
            <span className="pos">Gross +{fmtPlainRs(bucket.gross_profit)}</span>
            <span className="neg">Loss -{fmtPlainRs(bucket.gross_loss)}</span>
          </div>
        </div>

        <div className="an-hero-card an-fade-up" style={{ animationDelay: "40ms", ["--an-accent" as string]: "var(--cat-3)" }}>
          <div className="an-hero-top">
            <div>
              <div className="an-hero-title">
                <span className="an-dot" style={{ background: "var(--cat-3)" }} />
                Win Rate &amp; Accuracy
              </div>
              <div className="an-hero-sub">Avg Opt Move: {bucket.avg_opt_pts >= 0 ? "+" : ""}{bucket.avg_opt_pts.toFixed(2)} pts</div>
            </div>
            <WinRing pct={bucket.win_rate} color="var(--cat-3)" />
          </div>
          <div className="an-hero-pnl tabular">
            <span className="pos">{bucket.wins}W</span>
            <span className="an-slash"> / </span>
            <span className="neg">{bucket.losses}L</span>
          </div>
          <div className="an-hero-foot tabular">
            <span>Avg Win <strong className="pos">{fmtRs(bucket.avg_win)}</strong></span>
            <span>Avg Loss <strong className="neg">{fmtRs(bucket.avg_loss)}</strong></span>
          </div>
        </div>

        <div className="an-hero-card an-fade-up" style={{ animationDelay: "80ms", ["--an-accent" as string]: "var(--cat-2)" }}>
          <div className="an-hero-top">
            <div>
              <div className="an-hero-title">
                <span className="an-dot" style={{ background: "var(--cat-2)" }} />
                Trade Expectancy &amp; PF
              </div>
              <div className="an-hero-sub">Net edge per executed scalp</div>
            </div>
            <span className="an-badge-num tabular">PF {bucket.profit_factor.toFixed(2)}</span>
          </div>
          <div className={`an-hero-pnl tabular ${bucket.expectancy_rs > 0 ? "pos" : bucket.expectancy_rs < 0 ? "neg" : ""}`}>
            {fmtRs(animExp)}<span className="an-unit"> / trade</span>
          </div>
          <div className="an-hero-foot tabular">
            <span>Payoff Ratio <strong>{bucket.payoff_ratio.toFixed(2)}×</strong></span>
            <span>Today WR <strong>{todayB.win_rate.toFixed(0)}%</strong></span>
          </div>
        </div>

        <div className="an-hero-card an-fade-up" style={{ animationDelay: "120ms", ["--an-accent" as string]: "var(--cat-1)" }}>
          <div className="an-hero-top">
            <div>
              <div className="an-hero-title">
                <span className="an-dot" style={{ background: "var(--cat-1)" }} />
                Peak Profit Capture
              </div>
              <div className="an-hero-sub">Trail &amp; Target efficiency</div>
            </div>
            <span className="an-badge-num tabular">{bucket.avg_capture_pct.toFixed(1)}%</span>
          </div>
          <div className="an-hero-pnl tabular">
            {fmtPlainRs(animPeak)}<span className="an-unit"> avg peak</span>
          </div>
          <div className="an-split-bar">
            <div className="an-split-cyan" style={{ width: `${Math.min(100, Math.max(4, bucket.avg_capture_pct))}%` }} />
          </div>
          <div className="an-hero-foot tabular">
            <span>Captured <strong>{bucket.avg_capture_pct.toFixed(1)}%</strong></span>
            <span>Giveback <strong className="neg">-{fmtPlainRs(bucket.avg_giveback_rs)}</strong></span>
          </div>
        </div>

        <div className="an-hero-card an-fade-up" style={{ animationDelay: "160ms", ["--an-accent" as string]: "var(--cat-4)" }}>
          <div className="an-hero-top">
            <div>
              <div className="an-hero-title">
                <span className="an-dot" style={{ background: "var(--cat-4)" }} />
                Drawdown &amp; Extremes
              </div>
              <div className="an-hero-sub">Peak-to-valley risk control</div>
            </div>
            <span className="an-badge-num tabular">{bucket.total_lots}L Vol</span>
          </div>
          <div className={`an-hero-pnl tabular ${bucket.max_drawdown > 0 ? "neg" : ""}`}>
            {bucket.max_drawdown > 0 ? `-${fmtPlainRs(animDd)}` : "₹0"}<span className="an-unit"> max DD</span>
          </div>
          <div className="an-hero-foot tabular">
            <span>Best <strong className="pos">{fmtRs(bucket.best_trade_rs)}</strong></span>
            <span>Worst <strong className="neg">{fmtRs(bucket.worst_trade_rs)}</strong></span>
          </div>
        </div>

        <div className="an-hero-card an-fade-up" style={{ animationDelay: "200ms", ["--an-accent" as string]: "var(--cat-5)" }}>
          <div className="an-hero-top">
            <div>
              <div className="an-hero-title">
                <span className="an-dot" style={{ background: "var(--cat-5)" }} />
                CALL vs PUT Edge
              </div>
              <div className="an-hero-sub">Directional side profitability</div>
            </div>
            <span className="an-badge-num tabular">{bucket.call_trades}C · {bucket.put_trades}P</span>
          </div>
          <div className="an-side-nums tabular">
            <div>
              <span className="an-mini-lbl">▲ CALL ({bucket.call_trades})</span>
              <strong className={bucket.call_net_rs >= 0 ? "pos" : "neg"}>{fmtRs(bucket.call_net_rs)}</strong>
            </div>
            <div>
              <span className="an-mini-lbl">▼ PUT ({bucket.put_trades})</span>
              <strong className={bucket.put_net_rs >= 0 ? "pos" : "neg"}>{fmtRs(bucket.put_net_rs)}</strong>
            </div>
          </div>
          <div className="an-split-bar">
            <div className="an-split-pos" style={{ width: `${callSharePct}%` }} />
          </div>
          <div className="an-hero-foot tabular">
            <span>CALL share {callSharePct}%</span>
            <span>PUT share {100 - callSharePct}%</span>
          </div>
        </div>
      </div>

      {/* Animated Execution & Protection Flow Diagram */}
      <ExecutionFlowDiagram selectedMode={selectedMode} bucket={bucket} tel={tel} />

      {/* Mode-Scoped Equity Area Chart */}
      <EquityAreaChart points={modeView?.equity_curve ?? []} accent={accent} modeLabel={modeLabel} />

      {/* Daily P&L + Regime + Exit Attribution */}
      <div className="an-mid-grid">
        <div className="an-card an-fade-up" style={{ animationDelay: "160ms" }}>
          <div className="an-card-hdr">
            <div>
              <div className="an-card-title">Session-by-Session Daily P&amp;L</div>
              <div className="an-card-sub">Hover any day bar for Win%, Gross +₹ / -₹ &amp; trade count</div>
            </div>
          </div>
          {dailyRows.length === 0 ? (
            <div className="an-empty">No daily sessions recorded yet.</div>
          ) : (
            <>
              <div className="an-daily-zero-wrap" onMouseLeave={() => setHoverDay(null)}>
                {dailyRows.map((d) => {
                  const hPct = Math.min(100, Math.max(10, Math.round((Math.abs(d.net_rs) / maxAbsDaily) * 100)));
                  const isUp = d.net_rs >= 0;
                  return (
                    <div
                      key={d.date}
                      className={`an-zday-col ${hoverDay?.date === d.date ? "active" : ""}`}
                      onMouseEnter={() => setHoverDay(d)}
                    >
                      <div className="an-zday-up">
                        {isUp && <div className="an-zday-bar pos" style={{ height: `${hPct}%` }} />}
                      </div>
                      <div className="an-zday-axis" />
                      <div className="an-zday-dn">
                        {!isUp && <div className="an-zday-bar neg" style={{ height: `${hPct}%` }} />}
                      </div>
                      <span className="an-day-lbl tabular">{d.date.slice(5)}</span>
                    </div>
                  );
                })}
              </div>
              <div className="an-hover-readout tabular">
                {hoverDay ? (
                  <>
                    <strong>{hoverDay.date}</strong>
                    <span className={hoverDay.net_rs >= 0 ? "pos" : "neg"}>Net {fmtRs(hoverDay.net_rs)}</span>
                    <span>{hoverDay.trades} tr ({hoverDay.wins}W · {hoverDay.win_rate}% WR)</span>
                    <span className="pos">+{fmtPlainRs(hoverDay.gross_profit)}</span>
                    <span className="neg">-{fmtPlainRs(hoverDay.gross_loss)}</span>
                  </>
                ) : (
                  <span className="mut">Hover a session bar above to inspect full daily breakdown</span>
                )}
              </div>
            </>
          )}
        </div>

        <div className="an-card an-fade-up" style={{ animationDelay: "200ms" }}>
          <div className="an-card-hdr">
            <div>
              <div className="an-card-title">Market Regime Attribution</div>
              <div className="an-card-sub">Hover a regime row for Expectancy, PF &amp; Capture %</div>
            </div>
          </div>
          {regimeRows.length === 0 ? (
            <div className="an-empty">No regime trades in {modeLabel}.</div>
          ) : (
            <>
              <div className="an-hbar-list" onMouseLeave={() => setHoverRegime(null)}>
                {regimeRows.map((r) => {
                  const wPct = Math.min(100, Math.round((Math.abs(r.net_rs) / maxAbsRegime) * 100));
                  const isPos = r.net_rs >= 0;
                  return (
                    <div
                      key={r.regime}
                      className={`an-hbar-row interactive ${hoverRegime?.regime === r.regime ? "active" : ""}`}
                      onMouseEnter={() => setHoverRegime(r)}
                    >
                      <div className="an-hbar-top tabular">
                        <span className="an-hbar-name">
                          <strong>{r.regime}</strong> · {r.trades}tr ({r.wins}W/{r.losses}L · {r.win_rate}%)
                        </span>
                        <strong className={isPos ? "pos" : "neg"}>{fmtRs(r.net_rs)}</strong>
                      </div>
                      <div className="an-hbar-track">
                        <div className={`an-hbar-fill ${isPos ? "pos" : "neg"}`} style={{ width: `${Math.max(4, wPct)}%` }} />
                      </div>
                    </div>
                  );
                })}
              </div>
              <div className="an-hover-readout tabular">
                {hoverRegime ? (
                  <>
                    <strong>{hoverRegime.regime}</strong>
                    <span>Exp <strong>{fmtRs(hoverRegime.expectancy_rs)}/tr</strong></span>
                    <span>PF <strong>{hoverRegime.profit_factor.toFixed(2)}</strong></span>
                    <span>Cap <strong>{hoverRegime.avg_capture_pct.toFixed(0)}%</strong></span>
                    <span>Max DD <strong>{fmtPlainRs(hoverRegime.max_drawdown)}</strong></span>
                  </>
                ) : (
                  <span className="mut">Hover a regime bar for Expectancy, PF &amp; Drawdown</span>
                )}
              </div>
            </>
          )}
        </div>

        <div className="an-card an-fade-up" style={{ animationDelay: "240ms" }}>
          <div className="an-card-hdr">
            <div>
              <div className="an-card-title">Exit Mechanism Attribution</div>
              <div className="an-card-sub">Hover an exit reason for Avg Win/Loss &amp; Capture %</div>
            </div>
          </div>
          {exitRows.length === 0 ? (
            <div className="an-empty">No exit records in {modeLabel}.</div>
          ) : (
            <>
              <div className="an-hbar-list" onMouseLeave={() => setHoverExit(null)}>
                {exitRows.map((r) => {
                  const wPct = Math.min(100, Math.round((Math.abs(r.net_rs) / maxAbsExit) * 100));
                  const isPos = r.net_rs >= 0;
                  return (
                    <div
                      key={r.reason}
                      className={`an-hbar-row interactive ${hoverExit?.reason === r.reason ? "active" : ""}`}
                      onMouseEnter={() => setHoverExit(r)}
                    >
                      <div className="an-hbar-top tabular">
                        <span className="an-hbar-name">
                          <code>{r.reason}</code> · {r.trades}tr · {r.win_rate}% WR
                        </span>
                        <strong className={isPos ? "pos" : "neg"}>{fmtRs(r.net_rs)}</strong>
                      </div>
                      <div className="an-hbar-track">
                        <div className={`an-hbar-fill ${isPos ? "pos" : "neg"}`} style={{ width: `${Math.max(4, wPct)}%` }} />
                      </div>
                    </div>
                  );
                })}
              </div>
              <div className="an-hover-readout tabular">
                {hoverExit ? (
                  <>
                    <code>{hoverExit.reason}</code>
                    <span>Avg <strong className={hoverExit.expectancy_rs >= 0 ? "pos" : "neg"}>{fmtRs(hoverExit.expectancy_rs)}</strong></span>
                    <span>Peak <strong>{fmtPlainRs(hoverExit.avg_peak_rs)}</strong></span>
                    <span>Cap <strong>{hoverExit.avg_capture_pct.toFixed(0)}%</strong></span>
                  </>
                ) : (
                  <span className="mut">Hover an exit reason for Average P&amp;L, Peak ₹ &amp; Capture %</span>
                )}
              </div>
            </>
          )}
        </div>
      </div>

      {/* Strategy Leaderboard & Recent Trades */}
      <div className="an-bot-grid">
        <div className="an-card an-fade-up" style={{ animationDelay: "260ms" }}>
          <div className="an-card-hdr">
            <div>
              <div className="an-card-title">Strategy &amp; Hit-and-Try Playbook Leaderboard</div>
              <div className="an-card-sub">Hover any strategy row for Best/Worst trade &amp; lot volume</div>
            </div>
          </div>
          <div className="an-table-wrap" onMouseLeave={() => setHoverStrat(null)}>
            <table className="an-table tabular">
              <thead>
                <tr>
                  <th>Strategy</th>
                  <th>Tr (W/L)</th>
                  <th>Win%</th>
                  <th>PF</th>
                  <th>Exp/Tr</th>
                  <th>Avg Opt</th>
                  <th>Cap%</th>
                  <th>Net P&amp;L</th>
                </tr>
              </thead>
              <tbody>
                {(modeView?.by_strategy ?? []).map((s) => (
                  <tr
                    key={s.strategy}
                    className={hoverStrat?.strategy === s.strategy ? "active" : ""}
                    onMouseEnter={() => setHoverStrat(s)}
                  >
                    <td><code>{s.strategy}</code></td>
                    <td>{s.trades} ({s.wins}/{s.losses})</td>
                    <td>{s.win_rate}%</td>
                    <td>{s.profit_factor.toFixed(2)}</td>
                    <td className={s.expectancy_rs >= 0 ? "pos" : "neg"}>{fmtRs(s.expectancy_rs)}</td>
                    <td className={s.avg_opt_pts >= 0 ? "pos" : "neg"}>
                      {s.avg_opt_pts >= 0 ? "+" : ""}{s.avg_opt_pts.toFixed(1)}p
                    </td>
                    <td>{s.avg_capture_pct.toFixed(0)}%</td>
                    <td className={s.net_rs >= 0 ? "pos" : "neg"}><strong>{fmtRs(s.net_rs)}</strong></td>
                  </tr>
                ))}
                {(modeView?.by_strategy ?? []).length === 0 && (
                  <tr><td colSpan={8} className="an-empty">No strategy trades recorded in {modeLabel}.</td></tr>
                )}
              </tbody>
            </table>
          </div>
          <div className="an-hover-readout tabular">
            {hoverStrat ? (
              <>
                <code>{hoverStrat.strategy}</code>
                <span>Best <strong className="pos">{fmtRs(hoverStrat.best_trade_rs)}</strong></span>
                <span>Worst <strong className="neg">{fmtRs(hoverStrat.worst_trade_rs)}</strong></span>
                <span>Peak Avg <strong>{fmtPlainRs(hoverStrat.avg_peak_rs)}</strong></span>
                <span>Volume <strong>{hoverStrat.total_lots}L</strong></span>
              </>
            ) : (
              <span className="mut">Hover a strategy row above to see Best, Worst &amp; Peak metrics</span>
            )}
          </div>
        </div>

        <div className="an-card an-fade-up" style={{ animationDelay: "300ms" }}>
          <div className="an-card-hdr">
            <div>
              <div className="an-card-title">{selectedMode === "real" ? "Real Broker Trade Tape" : "Paper & Hit-and-Try Trade Tape"}</div>
              <div className="an-card-sub">Hover any row for exact In/Out time, Peak ₹ &amp; Capture %</div>
            </div>
            <div className="nx-filter-bar">
              {(["ALL", "CALL", "PUT"] as const).map((f) => (
                <button
                  key={f}
                  type="button"
                  className={`nx-filter-pill ${sideFilter === f ? "on" : ""}`}
                  onClick={() => setSideFilter(f)}
                >
                  {f}
                </button>
              ))}
            </div>
          </div>
          <div className="an-table-wrap" onMouseLeave={() => setHoverTrade(null)}>
            <table className="an-table compact tabular">
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Side</th>
                  <th>Strategy</th>
                  <th>Regime</th>
                  <th>Lots</th>
                  <th>Exit</th>
                  <th>Opt</th>
                  <th>P&amp;L ₹</th>
                </tr>
              </thead>
              <tbody>
                {filteredTrades.slice(0, 30).map((t, i) => (
                  <tr
                    key={`${t.entry_time}-${i}`}
                    className={hoverTrade === t ? "active" : ""}
                    onMouseEnter={() => setHoverTrade(t)}
                  >
                    <td>{t.entry_time.slice(5, 16)}</td>
                    <td className={t.side === "CALL" ? "pos" : "neg"}>
                      <strong>{t.side === "CALL" ? "▲ CALL" : "▼ PUT"}</strong>
                    </td>
                    <td><code>{t.strategy}</code></td>
                    <td>{t.regime}</td>
                    <td>{t.lots}L</td>
                    <td><code>{t.reason}</code></td>
                    <td className={t.option_pts >= 0 ? "pos" : "neg"}>
                      {t.option_pts >= 0 ? "+" : ""}{t.option_pts.toFixed(1)}p
                    </td>
                    <td className={t.rs >= 0 ? "pos" : "neg"}><strong>{fmtRs(t.rs)}</strong></td>
                  </tr>
                ))}
                {filteredTrades.length === 0 && (
                  <tr><td colSpan={8} className="an-empty">No trades match this filter in {modeLabel}.</td></tr>
                )}
              </tbody>
            </table>
          </div>
          <div className="an-hover-readout tabular">
            {hoverTrade ? (
              <>
                <span><strong>{hoverTrade.entry_time.slice(11, 19)}</strong> → <strong>{hoverTrade.exit_time.slice(11, 19)}</strong></span>
                <span>Peak <strong>{fmtPlainRs(hoverTrade.peak_rs)}</strong></span>
                <span>Capture <strong>{hoverTrade.capture_pct.toFixed(1)}%</strong></span>
                <span className={hoverTrade.rs >= 0 ? "pos" : "neg"}><strong>{fmtRs(hoverTrade.rs)}</strong></span>
              </>
            ) : (
              <span className="mut">Hover a trade row above to inspect entry/exit times &amp; peak capture</span>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
