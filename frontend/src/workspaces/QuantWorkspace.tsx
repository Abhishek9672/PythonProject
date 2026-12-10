import { InfoTip } from "../components/InfoTip";
import { PageHeader, StatStrip } from "../components/PageHeader";
import { fmtRs, fmtSgn, pnlCls } from "../gates";
import type { HealthData, LakehouseData, ScalpState } from "../types";

interface QuantWorkspaceProps {
  D: ScalpState | null | undefined;
  M: ScalpState["model"];
  H: HealthData | null | undefined;
  lake: LakehouseData | null | undefined;
  reconcile: Record<string, any> | null | undefined;
  edgeProven: boolean;
  resumeWatchdog: () => Promise<void>;
  scalpAct: (payload: Record<string, unknown>, okMsg?: string) => Promise<void>;
}

const PRACTICE_MODES: Array<{ id: string; label: string; desc: string; tip?: string }> = [
  { id: "discovery", label: "Discovery", desc: "All 8 setups, 10+ a day", tip: "10-14 paper trades/day testing all 8 setups side-by-side to see what works" },
  { id: "sniper", label: "Sniper", desc: "High-conviction only" },
  { id: "model", label: "Model", desc: "ML EV calibrated" },
  { id: "trend", label: "Trend ⚠", desc: "High-frequency stream", tip: "High-frequency trend stream (−1.65p/tr historical — keep off or use Discovery/Sniper)" },
  { id: "off", label: "Off", desc: "Paused" },
];

export function QuantWorkspace({ D, M, H, lake, reconcile, edgeProven, resumeWatchdog, scalpAct }: QuantWorkspaceProps) {
  const inf = H?.latency_ms?.inference || {};
  const t2s = H?.latency_ms?.tick_to_server || {};
  const sse = H?.latency_ms?.sse_delivery || {};

  const watchdogHalted = Boolean(H?.workers?.watchdog_halted);
  const botPid = H?.workers?.order_bot_pid;
  const botStatus = H?.workers?.order_bot_status || "standby";
  const watchdogLabel = !H
    ? "Standby · Connecting to supervisor"
    : watchdogHalted
      ? "✗ HALTED (3 restarts — click Resume)"
      : botPid
        ? `✓ Active · Monitoring PID ${botPid}`
        : `✓ Active · ${botStatus === "unstarted" ? "Embedded / Idle" : botStatus}`;

  const pvb = reconcile?.paper_vs_backtest;
  const fallbackExecTr = Number(D?.today?.signal?.all_time?.trades || 0) + Number(D?.today?.manual?.all_time?.trades || 0);
  const fallbackShadTr = Number(D?.today?.shadow?.all_time?.trades || 0) + Number(D?.today?.practice?.all_time?.trades || 0);
  const paperWin = pvb?.paper?.win_pct ?? D?.today?.signal?.win_pct;
  const paperN = Number(pvb?.paper?.trades ?? fallbackExecTr);
  const spWin = pvb?.shadow_practice?.win_pct ?? D?.today?.shadow?.win_pct ?? D?.today?.practice?.win_pct;
  const spN = Number(pvb?.shadow_practice?.trades ?? fallbackShadTr);
  const holdWin = pvb?.backtest_holdout?.win_pct ?? M?.report?.holdout?.win_pct;
  const paperVsHoldText =
    paperN > 0
      ? `${paperWin ?? "—"}% (${paperN} tr) vs ${holdWin ?? "—"}%`
      : spN > 0
        ? `0 exec (Shadow ${spWin ?? "—"}% on ${spN} tr) vs ${holdWin ?? "—"}%`
        : `0 paper tr yet vs ${holdWin ?? "—"}% holdout`;

  const blkToday = Number(reconcile?.blocked_trades?.total ?? 0);
  const blkAll = Number(reconcile?.blocked_trades?.all_time_total ?? 0);
  const topReasons = reconcile?.blocked_trades?.by_reason || reconcile?.blocked_trades?.all_time_by_reason || {};
  const topReasonKey = Object.keys(topReasons)[0];
  const blockedText = !reconcile
    ? D?.skipped?.why
      ? `Last skipped: ${D.skipped.why}`
      : "0 blocked today"
    : blkToday > 0
      ? `${blkToday} today${topReasonKey ? ` (${topReasonKey})` : ""}`
      : blkAll > 0
        ? `0 today (${blkAll} all-time · ${topReasonKey || "gated"})`
        : "0 blocked today";

  const curPracticeMode = D?.practice ? (D.practice.on ? D.practice.mode || "sniper" : "off") : "sniper";
  const bias = M?.report?.bias_audit;
  const maxTableKb = Math.max(1, ...(lake?.tables || []).map((t) => Number(t.size_kb || 0)));
  const sf = D?.spec_freeze;
  const curve = Array.isArray(M?.report?.ev_threshold_curve) ? M.report.ev_threshold_curve : [];
  const maxCurveTr = Math.max(0, ...curve.map((r: any) => Number(r.trades || 0)));
  const isAnecdotal = maxCurveTr < 50;
  const sideOff = M?.ok && (M?.tradable_sides?.CALL === false || M?.tradable_sides?.PUT === false);

  return (
    <div className="nx-shell">
      <PageHeader
        title="Quant & audit"
        status={edgeProven ? "Edge proven" : "Shadow mode · no proven edge yet"}
        tone={watchdogHalted ? "bad" : edgeProven ? "ok" : "warn"}
        stats={[
          {
            label: "Forward trades",
            value: sf ? `${sf.forward_trades} / ${sf.review_target_trades || 100}` : "—",
          },
          {
            label: "Deflated Sharpe",
            value: bias?.dsr_prob ?? "—",
            cls: bias && Number(bias.dsr_prob) >= 0.95 ? "up" : "warn",
            tip: "Chance the edge is genuine skill rather than luck across tested setups — needs ≥ 0.95 to unlock live auto-trading.",
          },
          {
            label: "Overfit (PBO)",
            value: bias?.pbo_pct != null ? `${bias.pbo_pct}%` : "—",
            cls: bias && Number(bias.pbo_pct) < 25 ? "up" : "warn",
            tip: "Probability of Backtest Overfitting. Lower (< 25%) is better.",
          },
          { label: "Holdout PF", value: M?.report?.holdout?.profit_factor ?? "—" },
        ]}
      />

      <div className="dk-grid">
        <section className="nx-card dk-span-8">
          <div className="nx-card-hdr">
            <div className="nx-card-title">Forward test</div>
            {sf && (
              <span className={`chip ${sf.frozen ? "ok" : "warn"}`}>
                {sf.frozen ? `Frozen since ${sf.frozen_date}` : "Spec modified"}
              </span>
            )}
          </div>
          <div className="nx-card-body dk-stack tabular">
            {sf && (
              <div data-testid="spec-freeze-card">
                <div className="dk-progress-head">
                  <span className="dk-big">
                    {sf.forward_trades}
                    <span className="mut"> / {sf.review_min_trades || 50}–{sf.review_target_trades || 100} trades</span>
                  </span>
                  <span className="mut dk-small">{sf.days_elapsed} days · {sf.forward_calls} CALL / {sf.forward_puts} PUT</span>
                </div>
                <div className="meter-track" style={{ marginTop: 8 }}>
                  <div className="meter-fill" style={{ width: `${Math.max(3, sf.progress_pct)}%`, background: sf.ready_for_review ? "var(--up)" : "var(--accent)" }} />
                </div>
                <div className="dk-row-between mut dk-small" style={{ marginTop: 6 }}>
                  <span>
                    {sf.tf || M?.tf || "15m"} · #{sf.spec_id.slice(0, 8)}
                    {sf.stability_audit?.stable ? ` · 3x Stable (${sf.stability_audit.sel_trades ?? "—"}tr)` : ""}
                  </span>
                  <span>
                    Capture {sf.forward_capture_pct != null ? `${sf.forward_capture_pct}%` : "—"} · Net{" "}
                    <strong className={pnlCls(sf.forward_net_rs)}>{fmtRs(sf.forward_net_rs)}</strong>
                  </span>
                </div>
              </div>
            )}

            {sideOff && (
              <div className="dk-alert warn" data-testid="quant-side-disabled">
                {M?.tradable_sides?.CALL === false && M?.tradable_sides?.PUT === false
                  ? "CALL & PUT disabled – no proven edge"
                  : M?.tradable_sides?.CALL === false
                    ? "CALL disabled – no proven edge"
                    : "PUT disabled – no proven edge"}
              </div>
            )}

            <dl className="dk-defs">
              <dt>Go-live gate</dt>
              <dd>{sf?.forward_gate?.why || M?.gate?.why || "Model not trained"}</dd>
              {sf?.forward_breakdown?.by_side && sf.forward_trades > 0 && (
                <>
                  <dt>By side</dt>
                  <dd>
                    {Object.entries(sf.forward_breakdown.by_side)
                      .map(([k, v]) => `${k} ${v.trades}tr (${fmtSgn(v.avg_pts, 1)}p)`)
                      .join(" · ")}
                  </dd>
                </>
              )}
              {sf?.forward_breakdown?.by_exit_reason && Object.keys(sf.forward_breakdown.by_exit_reason).length > 0 && (
                <>
                  <dt>Exits</dt>
                  <dd>
                    {Object.entries(sf.forward_breakdown.by_exit_reason)
                      .map(([k, v]) => `${k} ${v.trades}`)
                      .join(" · ")}
                  </dd>
                </>
              )}
              {sf?.forward_gate && M?.gate?.why && M.gate.why !== sf.forward_gate.why && (
                <>
                  <dt>Model</dt>
                  <dd>{M.gate.why}</dd>
                </>
              )}
            </dl>

            {D?.context_audit && D.context_audit.trades > 0 && (
              <div>
                <div className="dk-sub-title">Context Filter A/B Lift</div>
                <table className="dk-table tabular">
                  <tbody>
                    <tr>
                      <td>Approved Trades ({D.context_audit.approved_trades})</td>
                      <td className={`r ${pnlCls(D.context_audit.approved_net_rs)}`}>{fmtRs(D.context_audit.approved_net_rs)}</td>
                    </tr>
                    <tr>
                      <td>Blocked Trades ({D.context_audit.blocked_trades})</td>
                      <td className={`r ${pnlCls(D.context_audit.blocked_net_rs)}`}>{fmtRs(D.context_audit.blocked_net_rs)}</td>
                    </tr>
                    <tr className="dk-total">
                      <td>Net filter lift</td>
                      <td className={`r ${pnlCls(D.context_audit.net_lift_rs)}`}>{fmtRs(D.context_audit.net_lift_rs)}</td>
                    </tr>
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </section>

        <section className="nx-card dk-span-4">
          <div className="nx-card-hdr">
            <div className="nx-card-title">System health</div>
            <button
              type="button"
              className={`btn ${watchdogHalted ? "warn-btn" : ""}`}
              onClick={() => void resumeWatchdog()}
              title={watchdogHalted ? "Watchdog halted after 3 crashes — click to reset and resume" : "Watchdog is healthy (click only to clear restart counter)"}
            >
              {watchdogHalted ? "↻ Resume watchdog" : "✓ Healthy"}
            </button>
          </div>
          <dl className="dk-kv tabular">
            <div>
              <dt>Watchdog</dt>
              <dd className={watchdogHalted ? "down" : "up"}>{watchdogLabel}</dd>
            </div>
            <div>
              <dt>Scheduler jobs</dt>
              <dd>{H?.scheduler?.job_count ?? 0} active</dd>
            </div>
            <div>
              <dt>Tick → server</dt>
              <dd className="mono">{t2s.p50_ms ?? "—"} / {t2s.p99_ms ?? "—"} ms</dd>
            </div>
            <div>
              <dt>Model</dt>
              <dd className="mono">{inf.p50_ms ?? "—"} / {inf.p99_ms ?? "—"} ms</dd>
            </div>
            <div>
              <dt>Browser stream</dt>
              <dd className="mono">{sse.p50_ms ?? "—"} / {sse.p99_ms ?? "—"} ms</dd>
            </div>
            <div>
              <dt>Paper vs holdout win %</dt>
              <dd>{paperVsHoldText}</dd>
            </div>
            <div>
              <dt>Blocked signals</dt>
              <dd>{blockedText}</dd>
            </div>
          </dl>
          <div className="dk-foot mut">Latency shown as p50 / p99 · FastAPI + DuckDB</div>
        </section>

        {bias && (
          <section className="nx-card dk-span-5">
            <div className="nx-card-hdr">
              <div className="nx-card-title">Selection-bias audit</div>
              <InfoTip text="Penalises the edge for every setup and threshold that was tried, so luck is not mistaken for skill." />
            </div>
            <StatStrip
              items={[
                { label: "Trials audited", value: bias.n_trials, foot: "Multiple-test penalty" },
                { label: "Deflated Sharpe", value: bias.dsr_prob, cls: Number(bias.dsr_prob) >= 0.95 ? "up" : "warn", foot: "Needs ≥ 0.95" },
              ]}
            />
            <StatStrip
              items={[
                { label: "PBO overfitting", value: `${bias.pbo_pct}%`, cls: Number(bias.pbo_pct) < 25 ? "up" : "warn", foot: "Target < 25%" },
                {
                  label: "Holdout 95% CI",
                  value: `[${fmtSgn(bias.holdout_ci95_pts?.[0], 2)}p, ${fmtSgn(bias.holdout_ci95_pts?.[1], 2)}p]`,
                  foot: `PF ${M?.report?.holdout?.profit_factor ?? "—"} · both ends must be > 0`,
                },
              ]}
            />
          </section>
        )}

        {curve.length > 0 && (
          <section className={`nx-card ${bias ? "dk-span-7" : "dk-span-12"}`}>
            <div className="nx-card-hdr">
              <div className="nx-card-title">EV threshold sensitivity</div>
              <span className="chip warn dk-small">{isAnecdotal ? `Anecdotal on ${maxCurveTr} trades` : "Unproven until forward trades"}</span>
            </div>
            <table className="dk-table tabular">
              <thead>
                <tr>
                  <th>EV ≥</th>
                  <th className="r">Trades (C/P)</th>
                  <th className="r">Win %</th>
                  <th className="r">PF</th>
                  <th className="r">Avg pts</th>
                </tr>
              </thead>
              <tbody>
                {curve.map((r: any) => (
                  <tr key={String(r.thr)}>
                    <td className="mono">{fmtSgn(r.thr, 2)}p</td>
                    <td className="r">{r.trades} <span className="mut">({r.calls}C/{r.puts}P)</span></td>
                    <td className="r">{r.win_pct != null ? `${r.win_pct}%` : "—"}</td>
                    <td className="r">{r.profit_factor != null ? r.profit_factor : "—"}</td>
                    <td className={`r strong ${pnlCls(r.avg_pts || 0)}`}>{r.avg_pts != null ? `${fmtSgn(r.avg_pts, 2)}p` : "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            {(isAnecdotal || M?.report?.put_diagnostics?.note) && (
              <div className="dk-foot mut">
                {isAnecdotal && `⚠ Small sample (${maxCurveTr} trades) — treat EV curve as anecdotal until forward trades accumulate. `}
                {M?.report?.put_diagnostics?.note && `⚠ ${M.report.put_diagnostics.note}`}
              </div>
            )}
          </section>
        )}

        <section className="nx-card dk-span-12">
          <div className="nx-card-hdr">
            <div>
              <div className="nx-card-title">Practice stream</div>
              <div className="nx-card-sub">Paper-only strategy lab — what the bot tries, and mirrors to Angel when live</div>
            </div>
          </div>
          <div className="nx-card-body">
            <div className="dk-modes" role="radiogroup" aria-label="Practice mode">
              {PRACTICE_MODES.map((pm) => {
                const active = curPracticeMode === pm.id;
                return (
                  <button
                    key={pm.id}
                    type="button"
                    role="radio"
                    aria-checked={active}
                    className={`dk-mode ${active ? "on" : ""}`}
                    title={pm.tip}
                    onClick={() => void scalpAct({ action: "practice_mode", mode: pm.id }, `Practice: ${pm.id}`)}
                  >
                    <span className="dk-mode-title">{pm.label}</span>
                    <span className="dk-mode-desc">{pm.desc}</span>
                  </button>
                );
              })}
            </div>
            <div className="mut dk-small" style={{ marginTop: 10 }}>
              {D?.practice?.tested || "Positive-EV calibrated setups with realistic bid/ask/slippage parity (zero capital impact)."}
            </div>
          </div>
        </section>

        <section className="nx-card dk-span-6">
          <div className="nx-card-hdr">
            <div className="nx-card-title">Data lake</div>
            <span className="chip mono dk-small">{lake?.engine || "duckdb"}</span>
          </div>
          <table className="dk-table tabular">
            <tbody>
              {(lake?.tables || []).map((t) => {
                const pct = Math.max(4, Math.round((Number(t.size_kb || 0) / maxTableKb) * 100));
                return (
                  <tr key={t.name}>
                    <td className="mono strong">{t.parquet_file}</td>
                    <td className="r">{t.rows.toLocaleString("en-IN")} rows</td>
                    <td className="dk-risk-cell">
                      <span>{t.size_kb} KB</span>
                      <div className="nx-bar-track">
                        <div className="nx-bar-fill" style={{ width: `${pct}%` }} />
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </section>

        {(lake?.book_rollup || []).length > 0 && (
          <section className="nx-card dk-span-6">
            <div className="nx-card-hdr">
              <div className="nx-card-title">Results by book</div>
              <span className="mut dk-small">valid rows only</span>
            </div>
            <table className="dk-table tabular">
              <thead>
                <tr>
                  <th>Book</th>
                  <th className="r">Trades</th>
                  <th className="r">Win %</th>
                  <th className="r">Total</th>
                </tr>
              </thead>
              <tbody>
                {lake?.book_rollup.map((r) => (
                  <tr key={r.book}>
                    <td className="strong">{r.book}</td>
                    <td className="r">{r.trades}</td>
                    <td className="r">{r.win_pct}%</td>
                    <td className={`r strong ${pnlCls(r.total_rs)}`}>{fmtRs(r.total_rs)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        )}
      </div>
    </div>
  );
}
