import { useEffect, useMemo, useState } from "react";
import { PageHeader } from "../components/PageHeader";
import type { AnalyticsDailyPoint, PerformanceAnalytics } from "../types";

interface Props {
  data?: PerformanceAnalytics | null;
  loading?: boolean;
  capital: number;
  defaultMode: "real" | "paper";
}

const DAILY_TARGET = 3000;
const GOAL = 1_500_000;
const LS_KEY = "nifty50_target_aim";

interface Plan {
  daily: number;
  goal: number;
  start: string; // YYYY-MM-DD, first day that counts
}

function todayIso(): string {
  const d = new Date();
  const p = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}`;
}

function loadPlan(): Plan {
  const fallback: Plan = { daily: DAILY_TARGET, goal: GOAL, start: todayIso() };
  try {
    const raw = window.localStorage.getItem(LS_KEY);
    if (!raw) return fallback;
    const j = JSON.parse(raw) as Partial<Plan>;
    return {
      daily: Number(j.daily) > 0 ? Number(j.daily) : fallback.daily,
      goal: Number(j.goal) > 0 ? Number(j.goal) : fallback.goal,
      start: typeof j.start === "string" && /^\d{4}-\d{2}-\d{2}$/.test(j.start) ? j.start : fallback.start,
    };
  } catch {
    return fallback;
  }
}

const inr = (v: number) => `${v < 0 ? "-" : ""}₹${Math.round(Math.abs(v)).toLocaleString("en-IN")}`;
const sgn = (v: number) => `${v > 0 ? "+" : v < 0 ? "-" : ""}₹${Math.round(Math.abs(v)).toLocaleString("en-IN")}`;

/** Add n weekdays (Mon-Fri) to a date. NSE holidays are not modelled, so this is a close estimate. */
function addWeekdays(from: Date, n: number): Date {
  const d = new Date(from.getTime());
  let left = Math.max(0, Math.ceil(n));
  while (left > 0) {
    d.setDate(d.getDate() + 1);
    const w = d.getDay();
    if (w !== 0 && w !== 6) left -= 1;
  }
  return d;
}

const fmtDate = (d: Date) => d.toLocaleDateString("en-IN", { day: "2-digit", month: "short", year: "numeric" });

function PaceChart({ rows, daily, goal }: { rows: Array<{ date: string; cum: number }>; daily: number; goal: number }) {
  const W = 760;
  const H = 220;
  const padL = 56;
  const padR = 12;
  const padT = 12;
  const padB = 24;
  const n = Math.max(rows.length, 2);
  const planEnd = daily * n;
  const vals = [0, planEnd, ...rows.map((r) => r.cum)];
  const hi = Math.max(...vals, daily);
  const lo = Math.min(...vals, 0);
  const span = hi - lo || 1;
  const x = (i: number) => padL + (i / (n - 1)) * (W - padL - padR);
  const y = (v: number) => padT + (1 - (v - lo) / span) * (H - padT - padB);
  const actual = rows.map((r, i) => `${i === 0 ? "M" : "L"}${x(i).toFixed(1)},${y(r.cum).toFixed(1)}`).join(" ");
  const plan = `M${x(0).toFixed(1)},${y(0).toFixed(1)} L${x(n - 1).toFixed(1)},${y(planEnd).toFixed(1)}`;
  const ticks = [lo, lo + span / 2, hi];
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="tg-chart" role="img" aria-label={`Cumulative profit against the ${inr(daily)} per day pace, goal ${inr(goal)}`}>
      {ticks.map((t) => (
        <g key={t}>
          <line x1={padL} x2={W - padR} y1={y(t)} y2={y(t)} stroke="var(--border)" strokeWidth="1" />
          <text x={padL - 8} y={y(t) + 4} textAnchor="end" fontSize="10.5" fill="var(--muted)">{inr(t)}</text>
        </g>
      ))}
      {lo < 0 && <line x1={padL} x2={W - padR} y1={y(0)} y2={y(0)} stroke="var(--faint)" strokeDasharray="3 3" />}
      <path d={plan} fill="none" stroke="var(--muted)" strokeWidth="1.5" strokeDasharray="5 4" />
      {rows.length > 0 && <path d={actual} fill="none" stroke="var(--accent)" strokeWidth="2.2" strokeLinejoin="round" />}
      {rows.length > 0 && (
        <circle cx={x(rows.length - 1)} cy={y(rows[rows.length - 1].cum)} r="3.5" fill="var(--accent)" />
      )}
      {rows.length > 1 && (
        <>
          <text x={padL} y={H - 6} fontSize="10.5" fill="var(--muted)">{rows[0].date}</text>
          <text x={W - padR} y={H - 6} textAnchor="end" fontSize="10.5" fill="var(--muted)">{rows[rows.length - 1].date}</text>
        </>
      )}
    </svg>
  );
}

export function TargetWorkspace({ data, loading, capital, defaultMode }: Props) {
  const [mode, setMode] = useState<"real" | "paper">(defaultMode);
  const [plan, setPlan] = useState<Plan>(loadPlan);
  const [edit, setEdit] = useState(false);
  const [draft, setDraft] = useState({ daily: String(plan.daily), goal: String(plan.goal), start: plan.start });

  useEffect(() => {
    try {
      window.localStorage.setItem(LS_KEY, JSON.stringify(plan));
    } catch {
      /* storage can be unavailable; the plan then lasts for this visit only */
    }
  }, [plan]);

  const view = data?.modes?.[mode];
  const today = data?.today || todayIso();

  const days: AnalyticsDailyPoint[] = useMemo(
    () => (view?.daily_pnl ?? []).filter((d) => d.date >= plan.start).sort((a, b) => a.date.localeCompare(b.date)),
    [view?.daily_pnl, plan.start],
  );

  const calc = useMemo(() => {
    let cum = 0;
    const rows = days.map((d) => {
      cum += d.net_rs;
      return { date: d.date, net: d.net_rs, cum, hit: d.net_rs >= plan.daily, trades: d.trades };
    });
    const total = cum;
    const n = rows.length;
    const hits = rows.filter((r) => r.hit).length;
    const avg = n ? total / n : 0;
    let streak = 0;
    for (let i = rows.length - 1; i >= 0 && rows[i].hit; i--) streak += 1;
    let best = 0;
    let run = 0;
    let worstDd = 0;
    let peak = 0;
    for (const r of rows) {
      run = r.hit ? run + 1 : 0;
      best = Math.max(best, run);
      peak = Math.max(peak, r.cum);
      worstDd = Math.min(worstDd, r.cum - peak);
    }
    const remaining = Math.max(0, plan.goal - total);
    const daysAtTarget = remaining / plan.daily;
    const daysAtActual = avg > 0 ? remaining / avg : Infinity;
    const planned = plan.daily * n;
    return { rows, total, n, hits, avg, streak, best, worstDd, remaining, daysAtTarget, daysAtActual, planned, gap: total - planned };
  }, [days, plan.daily, plan.goal]);

  const todayNet = days.find((d) => d.date === today)?.net_rs ?? view?.today?.net_rs ?? 0;
  const todayTrades = days.find((d) => d.date === today)?.trades ?? view?.today?.trades ?? 0;
  const todayPct = Math.max(0, Math.min(100, (todayNet / plan.daily) * 100));
  const goalPct = Math.max(0, Math.min(100, (calc.total / plan.goal) * 100));
  const base = new Date();
  const etaTarget = fmtDate(addWeekdays(base, calc.daysAtTarget));
  const etaActual = Number.isFinite(calc.daysAtActual) ? fmtDate(addWeekdays(base, calc.daysAtActual)) : "needs a positive average";
  const totalDaysNeeded = Math.ceil(plan.goal / plan.daily);
  const pctOfCapital = capital > 0 ? (plan.daily / capital) * 100 : 0;
  const tone = calc.n === 0 ? "idle" : calc.gap >= 0 ? "ok" : "warn";

  const save = () => {
    const daily = Number(draft.daily);
    const goal = Number(draft.goal);
    if (!(daily > 0) || !(goal > 0) || !/^\d{4}-\d{2}-\d{2}$/.test(draft.start)) return;
    setPlan({ daily, goal, start: draft.start });
    setEdit(false);
  };

  return (
    <div className="nx-shell">
      <PageHeader
        title="Target AIM"
        status={
          calc.n === 0
            ? `Plan starts ${plan.start} · no trading days recorded yet`
            : `${calc.gap >= 0 ? "Ahead of" : "Behind"} plan by ${inr(Math.abs(calc.gap))} after ${calc.n} trading days`
        }
        tone={tone}
        stats={[
          { label: "Daily target", value: inr(plan.daily), tip: "Minimum net profit wanted on every market day." },
          { label: "Goal", value: inr(plan.goal) },
          { label: "Earned", value: sgn(calc.total), cls: calc.total >= 0 ? "up" : "down" },
          { label: "Left", value: inr(calc.remaining) },
        ]}
        right={
          <>
            <div className="tg-seg" role="group" aria-label="Money source">
              <button type="button" className={`btn btn-sm ${mode === "real" ? "on" : ""}`} aria-pressed={mode === "real"} onClick={() => setMode("real")}>Real (Angel)</button>
              <button type="button" className={`btn btn-sm ${mode === "paper" ? "on" : ""}`} aria-pressed={mode === "paper"} onClick={() => setMode("paper")}>Paper</button>
            </div>
            <button type="button" className="btn btn-sm" onClick={() => setEdit((v) => !v)}>{edit ? "Close" : "Edit plan"}</button>
          </>
        }
      />

      {edit && (
        <section className="nx-card">
          <div className="nx-card-hdr"><div className="nx-card-title">Plan settings</div><span className="mut dk-small">saved in this browser</span></div>
          <div className="nx-card-body tg-form">
            <label>Daily target (₹)<input type="number" min={1} value={draft.daily} onChange={(e) => setDraft({ ...draft, daily: e.target.value })} /></label>
            <label>Goal (₹)<input type="number" min={1} value={draft.goal} onChange={(e) => setDraft({ ...draft, goal: e.target.value })} /></label>
            <label>Count profit from<input type="date" value={draft.start} onChange={(e) => setDraft({ ...draft, start: e.target.value })} /></label>
            <button type="button" className="btn" onClick={save}>Save plan</button>
          </div>
        </section>
      )}

      <div className="dk-grid">
        <div className="dk-span-6 dk-col">
          <section className="nx-card">
            <div className="nx-card-hdr">
              <div className="nx-card-title">Today</div>
              <span className="mut dk-small tabular">{todayTrades} trades · {mode === "real" ? "real money" : "paper"}</span>
            </div>
            <div className="nx-card-body dk-stack">
              <div className="dk-progress-head">
                <span className={`dk-big tabular ${todayNet >= plan.daily ? "up" : todayNet < 0 ? "down" : ""}`}>{sgn(todayNet)}</span>
                <span className="mut tabular">of {inr(plan.daily)}</span>
              </div>
              <div className="tg-bar" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(todayPct)} aria-label="Today against the daily target">
                <span className={todayNet >= plan.daily ? "hit" : ""} style={{ width: `${todayPct}%` }} />
              </div>
              <div className="mut dk-small">
                {todayNet >= plan.daily
                  ? "Daily target reached. Protect it: the bot's profit lock does this, avoid adding extra trades."
                  : todayNet >= 0
                    ? `${inr(plan.daily - todayNet)} more to reach today's target.`
                    : `Down ${inr(-todayNet)} today. Tomorrow needs ${inr(plan.daily - todayNet)} to stay on plan.`}
              </div>
            </div>
          </section>

          <section className="nx-card">
            <div className="nx-card-hdr"><div className="nx-card-title">Road to {inr(plan.goal)}</div><span className="mut dk-small tabular">{goalPct.toFixed(2)}% done</span></div>
            <div className="nx-card-body dk-stack">
              <div className="tg-bar" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(goalPct)} aria-label="Progress to the goal">
                <span style={{ width: `${goalPct}%` }} />
              </div>
              <dl className="dk-kv tabular">
                <div><dt>Market days needed at {inr(plan.daily)}/day</dt><dd>{totalDaysNeeded.toLocaleString("en-IN")} (about {(totalDaysNeeded / 248).toFixed(1)} years)</dd></div>
                <div><dt>Days still to go at target pace</dt><dd>{Math.ceil(calc.daysAtTarget).toLocaleString("en-IN")}</dd></div>
                <div><dt>Finish date at target pace</dt><dd>{etaTarget}</dd></div>
                <div><dt>Average per day so far</dt><dd className={calc.avg >= plan.daily ? "up" : calc.avg < 0 ? "down" : ""}>{calc.n ? sgn(calc.avg) : "—"}</dd></div>
                <div><dt>Finish date at your actual average</dt><dd>{calc.n ? etaActual : "—"}</dd></div>
                <div><dt>Daily target as % of capital</dt><dd>{pctOfCapital.toFixed(2)}% of {inr(capital)}</dd></div>
              </dl>
              <div className="mut dk-small">Dates count Monday to Friday only; exchange holidays are not removed, so the real date can be a few weeks later.</div>
            </div>
          </section>
        </div>

        <div className="dk-span-6 dk-col">
          <section className="nx-card">
            <div className="nx-card-hdr"><div className="nx-card-title">Scorecard</div><span className="mut dk-small">since {plan.start}</span></div>
            <div className="dk-strip">
              <div className="dk-strip-cell"><div className="dk-strip-lbl">Target days hit</div><div className="dk-strip-val tabular">{calc.hits} / {calc.n}</div><div className="dk-strip-foot">{calc.n ? `${Math.round((calc.hits / calc.n) * 100)}% of days` : "no days yet"}</div></div>
              <div className="dk-strip-cell"><div className="dk-strip-lbl">Current streak</div><div className="dk-strip-val tabular">{calc.streak}</div><div className="dk-strip-foot">best {calc.best}</div></div>
              <div className="dk-strip-cell"><div className="dk-strip-lbl">Worst drawdown</div><div className="dk-strip-val tabular down">{inr(calc.worstDd)}</div><div className="dk-strip-foot">from the equity peak</div></div>
            </div>
            <div className="dk-foot mut">
              Plan to date {inr(calc.planned)} · actual {sgn(calc.total)} · {calc.gap >= 0 ? "ahead" : "behind"} by {inr(Math.abs(calc.gap))}.
            </div>
          </section>

          <section className="nx-card">
            <div className="nx-card-hdr"><div className="nx-card-title">Profit against the target pace</div><span className="mut dk-small">dashed line is {inr(plan.daily)} every day</span></div>
            <div className="nx-card-body">
              {calc.n < 2 ? <div className="dk-empty">{loading ? "Loading trades…" : "The chart appears after two trading days."}</div> : <PaceChart rows={calc.rows} daily={plan.daily} goal={plan.goal} />}
            </div>
          </section>
        </div>

        <div className="dk-span-12">
          <section className="nx-card">
            <div className="nx-card-hdr"><div className="nx-card-title">Daily log</div><span className="mut dk-small">latest 20 market days</span></div>
            <div className="nx-card-body">
              {calc.n === 0 ? (
                <div className="dk-empty">No closed trades since {plan.start} in {mode === "real" ? "real money" : "paper"} mode. Use Edit plan to change the start date.</div>
              ) : (
                <table className="dk-table tabular">
                  <thead><tr><th>Date</th><th className="r">Trades</th><th className="r">Net</th><th className="r">Vs target</th><th className="r">Total so far</th><th>Result</th></tr></thead>
                  <tbody>
                    {calc.rows.slice(-20).reverse().map((r) => (
                      <tr key={r.date}>
                        <td>{r.date}</td>
                        <td className="r">{r.trades}</td>
                        <td className={`r ${r.net >= 0 ? "up" : "down"}`}>{sgn(r.net)}</td>
                        <td className="r">{sgn(r.net - plan.daily)}</td>
                        <td className="r">{sgn(r.cum)}</td>
                        <td>{r.hit ? "Target hit" : r.net >= 0 ? "Profit, below target" : "Loss"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}
