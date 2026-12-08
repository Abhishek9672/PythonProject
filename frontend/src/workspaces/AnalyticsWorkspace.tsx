import { useEffect, useMemo, useState } from "react";
import type { AnalyticsBucket, AnalyticsEquityPoint, PerformanceAnalytics } from "../types";

interface Props {
  data?: PerformanceAnalytics | null;
  loading?: boolean;
  days: number;
  onDaysChange: (d: number) => void;
}

function fmtRs(v: number): string {
  const n = Math.round(v || 0);
  const abs = Math.abs(n).toLocaleString("en-IN");
  return n > 0 ? `+₹${abs}` : n < 0 ? `-₹${abs}` : "₹0";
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
  const r = 17;
  const c = 2 * Math.PI * r;
  const clamped = Math.max(0, Math.min(100, pct));
  const offset = c * (1 - clamped / 100);
  return (
    <svg className="an-ring" width="44" height="44" viewBox="0 0 44 44" aria-hidden="true">
      <circle cx="22" cy="22" r={r} fill="none" stroke="var(--bdr)" strokeWidth="4" />
      <circle
        cx="22"
        cy="22"
        r={r}
        fill="none"
        stroke={color}
        strokeWidth="4"
        strokeLinecap="round"
        strokeDasharray={c}
        strokeDashoffset={offset}
        transform="rotate(-90 22 22)"
        style={{ transition: "stroke-dashoffset 650ms cubic-bezier(.22,1,.36,1)" }}
      />
      <text x="22" y="25.5" textAnchor="middle" fontSize="10" fontWeight="700" fill="var(--tx)">
        {Math.round(clamped)}%
      </text>
    </svg>
  );
}

function HeroBookCard({
  title,
  subtitle,
  bucket,
  todayBucket,
  accent,
  delayMs,
}: {
  title: string;
  subtitle: string;
  bucket: AnalyticsBucket;
  todayBucket: AnalyticsBucket;
  accent: string;
  delayMs: number;
}) {
  const animNet = useAnimatedNumber(bucket.net_rs);
  const animToday = useAnimatedNumber(todayBucket.net_rs);
  const netCls = bucket.net_rs > 0 ? "pos" : bucket.net_rs < 0 ? "neg" : "";
  const todayCls = todayBucket.net_rs > 0 ? "pos" : todayBucket.net_rs < 0 ? "neg" : "";

  return (
    <div
      className="an-hero-card an-fade-up"
      style={{ animationDelay: `${delayMs}ms`, ["--an-accent" as string]: accent }}
    >
      <div className="an-hero-top">
        <div>
          <div className="an-hero-title">
            <span className="an-dot" style={{ background: accent }} />
            {title}
          </div>
          <div className="an-hero-sub">{subtitle}</div>
        </div>
        <WinRing pct={bucket.win_rate} color={accent} />
      </div>

      <div className={`an-hero-pnl tabular ${netCls}`}>{fmtRs(animNet)}</div>

      <div className="an-hero-meta tabular">
        <span>
          Today: <strong className={todayCls}>{fmtRs(animToday)}</strong> ({todayBucket.trades}tr)
        </span>
        <span>
          {bucket.trades} tr · PF <strong>{bucket.profit_factor.toFixed(2)}</strong>
        </span>
      </div>

      <div className="an-hero-foot tabular">
        <span>Cap {bucket.avg_capture_pct.toFixed(0)}%</span>
        <span>Max DD ₹{Math.round(bucket.max_drawdown).toLocaleString("en-IN")}</span>
        <span>{bucket.total_lots}L</span>
      </div>
    </div>
  );
}

const SERIES_META = [
  { key: "cum_real" as const, label: "Real (Angel One)", color: "#ef4444" },
  { key: "cum_practice" as const, label: "Practice (8 Playbooks)", color: "#10b981" },
  { key: "cum_paper" as const, label: "Paper (S1)", color: "#3b82f6" },
  { key: "cum_shadow" as const, label: "Shadow", color: "#a855f7" },
];

function EquityCurveChart({ points }: { points: AnalyticsEquityPoint[] }) {
  const [visible, setVisible] = useState<Record<string, boolean>>({
    cum_real: true,
    cum_practice: true,
    cum_paper: true,
    cum_shadow: false,
  });
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);

  const W = 760;
  const H = 230;
  const PAD = { l: 56, r: 16, t: 16, b: 24 };
  const plotW = W - PAD.l - PAD.r;
  const plotH = H - PAD.t - PAD.b;

  const { minY, maxY } = useMemo(() => {
    let mn = 0;
    let mx = 0;
    for (const p of points) {
      for (const s of SERIES_META) {
        if (!visible[s.key]) continue;
        const v = p[s.key];
        if (v < mn) mn = v;
        if (v > mx) mx = v;
      }
    }
    const pad = Math.max(500, (mx - mn) * 0.12);
    return { minY: mn - pad, maxY: mx + pad };
  }, [points, visible]);

  const toX = (i: number) =>
    points.length <= 1 ? PAD.l + plotW / 2 : PAD.l + (i / (points.length - 1)) * plotW;
  const toY = (v: number) =>
    PAD.t + (1 - (v - minY) / Math.max(1, maxY - minY)) * plotH;

  const zeroY = toY(0);
  const hoverPt = hoverIdx !== null && points[hoverIdx] ? points[hoverIdx] : null;

  return (
    <div className="an-card an-fade-up" style={{ animationDelay: "120ms" }}>
      <div className="an-card-hdr">
        <div>
          <div className="an-card-title">Cumulative Equity Curves (Paper vs Practice vs Real)</div>
          <div className="an-card-sub">Animated progression across trade sequence — hover to inspect</div>
        </div>
        <div className="an-legend">
          {SERIES_META.map((s) => (
            <button
              key={s.key}
              type="button"
              className={`an-leg-btn ${visible[s.key] ? "on" : ""}`}
              onClick={() => setVisible((prev) => ({ ...prev, [s.key]: !prev[s.key] }))}
            >
              <span className="an-dot" style={{ background: s.color }} />
              {s.label}
            </button>
          ))}
        </div>
      </div>

      {points.length === 0 ? (
        <div className="an-empty">No closed trades in this window yet.</div>
      ) : (
        <div className="an-svg-wrap">
          <svg
            viewBox={`0 0 ${W} ${H}`}
            className="an-svg"
            onMouseLeave={() => setHoverIdx(null)}
            onMouseMove={(e) => {
              const rect = e.currentTarget.getBoundingClientRect();
              const rx = ((e.clientX - rect.left) / rect.width) * W;
              const rel = Math.max(0, Math.min(1, (rx - PAD.l) / Math.max(1, plotW)));
              setHoverIdx(Math.round(rel * (points.length - 1)));
            }}
          >
            {/* Zero line */}
            <line
              x1={PAD.l}
              x2={W - PAD.r}
              y1={zeroY}
              y2={zeroY}
              stroke="var(--bdr)"
              strokeDasharray="4 4"
            />
            <text x={PAD.l - 8} y={zeroY + 4} textAnchor="end" fontSize="10" fill="var(--tx3)">
              ₹0
            </text>
            <text x={PAD.l - 8} y={PAD.t + 10} textAnchor="end" fontSize="10" fill="var(--tx3)">
              {fmtRs(maxY)}
            </text>
            <text x={PAD.l - 8} y={H - PAD.b} textAnchor="end" fontSize="10" fill="var(--tx3)">
              {fmtRs(minY)}
            </text>

            {SERIES_META.map((s) => {
              if (!visible[s.key]) return null;
              const d = points
                .map((p, i) => `${i === 0 ? "M" : "L"}${toX(i).toFixed(1)},${toY(p[s.key]).toFixed(1)}`)
                .join(" ");
              return (
                <path
                  key={s.key}
                  d={d}
                  fill="none"
                  stroke={s.color}
                  strokeWidth="2.4"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  className="an-draw-line"
                />
              );
            })}

            {hoverPt && hoverIdx !== null && (
              <>
                <line
                  x1={toX(hoverIdx)}
                  x2={toX(hoverIdx)}
                  y1={PAD.t}
                  y2={H - PAD.b}
                  stroke="var(--tx3)"
                  strokeDasharray="2 2"
                />
                {SERIES_META.map((s) =>
                  visible[s.key] ? (
                    <circle
                      key={s.key}
                      cx={toX(hoverIdx)}
                      cy={toY(hoverPt[s.key])}
                      r="4"
                      fill={s.color}
                      stroke="var(--bg2)"
                      strokeWidth="1.5"
                    />
                  ) : null
                )}
              </>
            )}
          </svg>

          {hoverPt && (
            <div className="an-hover-strip tabular">
              <span>
                #{hoverPt.idx} · {hoverPt.ts} ({hoverPt.strategy} {hoverPt.side})
              </span>
              {SERIES_META.filter((s) => visible[s.key]).map((s) => (
                <span key={s.key} style={{ color: s.color }}>
                  {s.label.split(" ")[0]}: <strong>{fmtRs(hoverPt[s.key])}</strong>
                </span>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export function AnalyticsWorkspace({ data, loading, days, onDaysChange }: Props) {
  const [tapeFilter, setTapeFilter] = useState<"all" | "real" | "practice" | "paper" | "shadow">("all");

  const emptyBucket: AnalyticsBucket = {
    trades: 0, wins: 0, losses: 0, win_rate: 0, net_rs: 0, gross_profit: 0,
    gross_loss: 0, profit_factor: 0, avg_win: 0, avg_loss: 0, avg_opt_pts: 0,
    avg_capture_pct: 0, avg_peak_rs: 0, max_drawdown: 0, total_lots: 0,
  };

  const sum = data?.summary ?? {
    real: emptyBucket, paper: emptyBucket, practice: emptyBucket, shadow: emptyBucket, all: emptyBucket,
  };
  const tod = data?.today_summary ?? {
    real: emptyBucket, paper: emptyBucket, practice: emptyBucket, shadow: emptyBucket,
  };
  const tel = data?.protection_telemetry ?? {
    live_entries: 0, sl_placed: 0, sl_ratcheted: 0, sl_filled: 0,
    target_placed: 0, target_filled: 0, target_rejected: 0, live_exits: 0, volatile_trades: 0,
  };

  const filteredTrades = useMemo(() => {
    const rows = data?.recent_trades ?? [];
    if (tapeFilter === "all") return rows;
    if (tapeFilter === "real") return rows.filter((r) => r.is_live);
    if (tapeFilter === "paper") return rows.filter((r) => r.kind === "signal" || r.kind === "manual");
    return rows.filter((r) => r.kind === tapeFilter);
  }, [data?.recent_trades, tapeFilter]);

  const maxAbsDaily = useMemo(() => {
    let m = 1000;
    for (const d of data?.daily_pnl ?? []) {
      m = Math.max(m, Math.abs(d.real_rs), Math.abs(d.practice_rs), Math.abs(d.paper_rs));
    }
    return m;
  }, [data?.daily_pnl]);

  const maxAbsRegime = useMemo(
    () => Math.max(500, ...(data?.by_regime ?? []).map((r) => Math.abs(r.net_rs))),
    [data?.by_regime]
  );

  const maxAbsExit = useMemo(
    () => Math.max(500, ...(data?.by_exit_reason ?? []).map((r) => Math.abs(r.net_rs))),
    [data?.by_exit_reason]
  );

  return (
    <div className="an-wrap">
      {/* Header & Period Switcher */}
      <div className="an-top an-fade-up">
        <div>
          <h2 className="an-h2">Performance &amp; Execution Analytics</h2>
          <div className="an-sub">
            Real Angel One vs Paper S1 vs 8-Playbook Practice vs Shadow Telemetry · Protection &amp; Regime Attribution
          </div>
        </div>
        <div className="an-period">
          {[
            { d: 1, lbl: "Today" },
            { d: 7, lbl: "7D" },
            { d: 30, lbl: "30D" },
            { d: 0, lbl: "All" },
          ].map((opt) => (
            <button
              key={opt.d}
              type="button"
              className={`an-pill-btn ${days === opt.d ? "on" : ""}`}
              onClick={() => onDaysChange(opt.d)}
            >
              {opt.lbl}
            </button>
          ))}
          {loading && <span className="an-sync-tag">Syncing…</span>}
        </div>
      </div>

      {/* Hero KPI Cards */}
      <div className="an-hero-grid">
        <HeroBookCard
          title="Real Market (Angel One)"
          subtitle="Live broker-executed NFO orders"
          bucket={sum.real}
          todayBucket={tod.real}
          accent="#ef4444"
          delayMs={0}
        />
        <HeroBookCard
          title="Practice (8 Playbooks)"
          subtitle="Mirrored playbook engine"
          bucket={sum.practice}
          todayBucket={tod.practice}
          accent="#10b981"
          delayMs={50}
        />
        <HeroBookCard
          title="Paper (Frozen S1)"
          subtitle="Verified S1 signals & manual"
          bucket={sum.paper}
          todayBucket={tod.paper}
          accent="#3b82f6"
          delayMs={100}
        />
        <HeroBookCard
          title="Shadow Telemetry"
          subtitle="Blocked / hypothetical setups"
          bucket={sum.shadow}
          todayBucket={tod.shadow}
          accent="#a855f7"
          delayMs={150}
        />
      </div>

      {/* Upgrade & Protection Telemetry Strip */}
      <div className="an-tel-strip an-fade-up" style={{ animationDelay: "100ms" }}>
        {[
          { lbl: "Live Entries", val: tel.live_entries, tone: "blue" },
          { lbl: "SL-L Placed", val: tel.sl_placed, tone: "slate" },
          { lbl: "SL-L Ratcheted", val: tel.sl_ratcheted, tone: "green" },
          { lbl: "SL-L Fills", val: tel.sl_filled, tone: "amber" },
          { lbl: "Target Placed", val: tel.target_placed, tone: "blue" },
          { lbl: "Target Filled", val: tel.target_filled, tone: "green" },
          { lbl: "Target Rejected", val: tel.target_rejected, tone: "amber" },
          { lbl: "VOLATILE Trades (½ Lots)", val: tel.volatile_trades, tone: "purple" },
        ].map((item) => (
          <div key={item.lbl} className={`an-tel-chip tone-${item.tone}`}>
            <span className="an-tel-lbl">{item.lbl}</span>
            <strong className="an-tel-val tabular">{item.val}</strong>
          </div>
        ))}
      </div>

      {/* Equity Curve */}
      <EquityCurveChart points={data?.equity_curve ?? []} />

      {/* Daily P&L + Regime + Exit Reason */}
      <div className="an-mid-grid">
        {/* Daily P&L Comparison */}
        <div className="an-card an-fade-up" style={{ animationDelay: "160ms" }}>
          <div className="an-card-hdr">
            <div>
              <div className="an-card-title">Daily P&amp;L Comparison</div>
              <div className="an-card-sub">Real (red) · Practice (green) · Paper (blue)</div>
            </div>
          </div>
          {(data?.daily_pnl ?? []).length === 0 ? (
            <div className="an-empty">No daily P&amp;L history yet.</div>
          ) : (
            <div className="an-daily-bars">
              {(data?.daily_pnl ?? []).map((d) => (
                <div key={d.date} className="an-day-col" title={`${d.date}: Real ${fmtRs(d.real_rs)} | Prac ${fmtRs(d.practice_rs)} | Paper ${fmtRs(d.paper_rs)}`}>
                  <div className="an-day-bar-group">
                    {[
                      { v: d.real_rs, c: "#ef4444" },
                      { v: d.practice_rs, c: "#10b981" },
                      { v: d.paper_rs, c: "#3b82f6" },
                    ].map((b, bi) => {
                      const hPct = Math.min(100, Math.round((Math.abs(b.v) / maxAbsDaily) * 100));
                      return (
                        <div key={bi} className="an-day-slot">
                          <div
                            className={`an-day-bar ${b.v >= 0 ? "up" : "dn"}`}
                            style={{ height: `${Math.max(4, hPct)}%`, background: b.c, opacity: b.v === 0 ? 0.15 : 0.9 }}
                          />
                        </div>
                      );
                    })}
                  </div>
                  <span className="an-day-lbl tabular">{d.date.slice(5)}</span>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Regime Breakdown */}
        <div className="an-card an-fade-up" style={{ animationDelay: "200ms" }}>
          <div className="an-card-hdr">
            <div>
              <div className="an-card-title">Performance by Market Regime</div>
              <div className="an-card-sub">UP · DOWN · RANGE · VOLATILE (½ lot auto-risk)</div>
            </div>
          </div>
          {(data?.by_regime ?? []).length === 0 ? (
            <div className="an-empty">No regime data yet.</div>
          ) : (
            <div className="an-hbar-list">
              {(data?.by_regime ?? []).map((r) => {
                const wPct = Math.min(100, Math.round((Math.abs(r.net_rs) / maxAbsRegime) * 100));
                const isPos = r.net_rs >= 0;
                return (
                  <div key={r.regime} className="an-hbar-row">
                    <div className="an-hbar-top tabular">
                      <span className="an-hbar-name">
                        <strong>{r.regime}</strong> · {r.trades}tr · {r.win_rate}% WR · Cap {r.avg_capture_pct}%
                      </span>
                      <span className={isPos ? "pos" : "neg"}>{fmtRs(r.net_rs)}</span>
                    </div>
                    <div className="an-hbar-track">
                      <div
                        className={`an-hbar-fill ${isPos ? "pos" : "neg"}`}
                        style={{ width: `${Math.max(3, wPct)}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* Exit Reason Breakdown */}
        <div className="an-card an-fade-up" style={{ animationDelay: "240ms" }}>
          <div className="an-card-hdr">
            <div>
              <div className="an-card-title">Exit Reason Attribution</div>
              <div className="an-card-sub">Tracks broker_target_fill, profit_trail &amp; broker_sl_fill</div>
            </div>
          </div>
          {(data?.by_exit_reason ?? []).length === 0 ? (
            <div className="an-empty">No exit data yet.</div>
          ) : (
            <div className="an-hbar-list">
              {(data?.by_exit_reason ?? []).map((r) => {
                const wPct = Math.min(100, Math.round((Math.abs(r.net_rs) / maxAbsExit) * 100));
                const isPos = r.net_rs >= 0;
                return (
                  <div key={r.reason} className="an-hbar-row">
                    <div className="an-hbar-top tabular">
                      <span className="an-hbar-name">
                        <code>{r.reason}</code> · {r.trades}tr · {r.win_rate}% WR
                      </span>
                      <span className={isPos ? "pos" : "neg"}>{fmtRs(r.net_rs)}</span>
                    </div>
                    <div className="an-hbar-track">
                      <div
                        className={`an-hbar-fill ${isPos ? "pos" : "neg"}`}
                        style={{ width: `${Math.max(3, wPct)}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>

      {/* Strategy Leaderboard & Recent Trades */}
      <div className="an-bot-grid">
        <div className="an-card an-fade-up" style={{ animationDelay: "260ms" }}>
          <div className="an-card-hdr">
            <div className="an-card-title">Strategy / Playbook Leaderboard</div>
          </div>
          <div className="an-table-wrap">
            <table className="an-table tabular">
              <thead>
                <tr>
                  <th>Strategy</th>
                  <th>Trades</th>
                  <th>Win%</th>
                  <th>PF</th>
                  <th>Avg Opt</th>
                  <th>Cap%</th>
                  <th>Net P&amp;L</th>
                </tr>
              </thead>
              <tbody>
                {(data?.by_strategy ?? []).map((s) => (
                  <tr key={s.strategy}>
                    <td><code>{s.strategy}</code></td>
                    <td>{s.trades}</td>
                    <td>{s.win_rate}%</td>
                    <td>{s.profit_factor.toFixed(2)}</td>
                    <td className={s.avg_opt_pts >= 0 ? "pos" : "neg"}>
                      {s.avg_opt_pts >= 0 ? "+" : ""}{s.avg_opt_pts.toFixed(1)}p
                    </td>
                    <td>{s.avg_capture_pct.toFixed(0)}%</td>
                    <td className={s.net_rs >= 0 ? "pos" : "neg"}><strong>{fmtRs(s.net_rs)}</strong></td>
                  </tr>
                ))}
                {(data?.by_strategy ?? []).length === 0 && (
                  <tr><td colSpan={7} className="an-empty">No strategy trades recorded.</td></tr>
                )}
              </tbody>
            </table>
          </div>
        </div>

        <div className="an-card an-fade-up" style={{ animationDelay: "300ms" }}>
          <div className="an-card-hdr">
            <div className="an-card-title">Recent Executions Tape</div>
            <div className="an-period">
              {(["all", "real", "practice", "paper", "shadow"] as const).map((f) => (
                <button
                  key={f}
                  type="button"
                  className={`an-pill-btn sm ${tapeFilter === f ? "on" : ""}`}
                  onClick={() => setTapeFilter(f)}
                >
                  {f.toUpperCase()}
                </button>
              ))}
            </div>
          </div>
          <div className="an-table-wrap">
            <table className="an-table tabular">
              <thead>
                <tr>
                  <th>Time</th>
                  <th>Book</th>
                  <th>Side</th>
                  <th>Strategy</th>
                  <th>Regime</th>
                  <th>Exit</th>
                  <th>Opt</th>
                  <th>P&amp;L</th>
                </tr>
              </thead>
              <tbody>
                {filteredTrades.slice(0, 25).map((t, i) => (
                  <tr key={`${t.entry_time}-${i}`}>
                    <td>{t.entry_time.slice(5, 16)}</td>
                    <td>
                      <span className={`an-book-tag ${t.is_live ? "live" : t.kind}`}>
                        {t.is_live ? "REAL" : t.kind.toUpperCase()}
                      </span>
                    </td>
                    <td className={t.side === "CALL" ? "pos" : "neg"}>{t.side}</td>
                    <td><code>{t.strategy}</code></td>
                    <td>{t.regime}</td>
                    <td><code>{t.reason}</code></td>
                    <td className={t.option_pts >= 0 ? "pos" : "neg"}>
                      {t.option_pts >= 0 ? "+" : ""}{t.option_pts.toFixed(1)}p
                    </td>
                    <td className={t.rs >= 0 ? "pos" : "neg"}><strong>{fmtRs(t.rs)}</strong></td>
                  </tr>
                ))}
                {filteredTrades.length === 0 && (
                  <tr><td colSpan={8} className="an-empty">No trades match this filter.</td></tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
