import { InfoTip } from "../components/InfoTip";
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

export function QuantWorkspace({
  D,
  M,
  H,
  lake,
  reconcile,
  edgeProven,
  resumeWatchdog,
  scalpAct,
}: QuantWorkspaceProps) {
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

  return (
    <div className="grid-3">
      <section className="card">
        <div className="sec-bar">
          <div>
            <div className="sec-title">Walk-Forward &amp; DSR Audit</div>
            <div className="sec-sub">Purged out-of-sample selection proof</div>
          </div>
          <span className={`chip ${edgeProven ? "ok" : "warn"}`}>
            {edgeProven ? "Edge proven" : "Shadow mode"}
          </span>
        </div>
        <div className="card-body tabular">
          {D?.spec_freeze && (
            <div className="pos-box" style={{ marginBottom: 12 }} data-testid="spec-freeze-card">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                <strong style={{ fontSize: 12.5 }}>
                  Forward-Test Target ({D.spec_freeze.forward_trades} / {D.spec_freeze.review_min_trades || 50}–{D.spec_freeze.review_target_trades || 100} tr · {D.spec_freeze.days_elapsed}d)
                </strong>
                <span className={`chip ${D.spec_freeze.frozen ? "ok" : "warn"}`}>
                  {D.spec_freeze.frozen
                    ? `Frozen since ${D.spec_freeze.frozen_date}`
                    : "Spec modified"}
                </span>
              </div>
              <div className="meter-track" style={{ marginTop: 8 }}>
                <div
                  className="meter-fill"
                  style={{
                    width: `${Math.max(3, D.spec_freeze.progress_pct)}%`,
                    background: D.spec_freeze.ready_for_review ? "var(--up)" : "var(--accent)",
                  }}
                />
              </div>
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11, marginTop: 5 }} className="mut">
                <span>
                  {D.spec_freeze.tf || M?.tf || "15m"} · #{D.spec_freeze.spec_id.slice(0, 8)} · {D.spec_freeze.forward_calls}C / {D.spec_freeze.forward_puts}P
                  {D.spec_freeze.stability_audit?.stable ? ` · 3x Stable (${D.spec_freeze.stability_audit.sel_trades ?? "—"}tr)` : ""}
                </span>
                <span>
                  Capture {D.spec_freeze.forward_capture_pct != null ? `${D.spec_freeze.forward_capture_pct}%` : "—"} · Net {fmtRs(D.spec_freeze.forward_net_rs)}
                </span>
              </div>
              {D.spec_freeze.forward_gate && (
                <div className="mut" style={{ fontSize: 11, marginTop: 4 }}>
                  <strong>Go-Live Gate:</strong> {D.spec_freeze.forward_gate.why}
                </div>
              )}
              {D.spec_freeze.forward_breakdown?.by_side && D.spec_freeze.forward_trades > 0 && (
                <div className="mut" style={{ fontSize: 11, marginTop: 5 }}>
                  <strong>Forward Review (Side / Regime / Exit):</strong>{" "}
                  {Object.entries(D.spec_freeze.forward_breakdown.by_side)
                    .map(([k, v]) => `${k} ${v.trades}tr (${fmtSgn(v.avg_pts, 1)}p)`)
                    .join(" · ")}
                  {D.spec_freeze.forward_breakdown.by_exit_reason &&
                    Object.keys(D.spec_freeze.forward_breakdown.by_exit_reason).length > 0 &&
                    ` | Exits: ${Object.entries(D.spec_freeze.forward_breakdown.by_exit_reason)
                      .map(([k, v]) => `${k}:${v.trades}`)
                      .join(", ")}`}
                </div>
              )}
            </div>
          )}

          {M?.ok && (M?.tradable_sides?.CALL === false || M?.tradable_sides?.PUT === false) && (
            <div className="why-note" style={{ marginBottom: 10, borderColor: "var(--warn)" }} data-testid="quant-side-disabled">
              <strong className="warn">
                {M?.tradable_sides?.CALL === false && M?.tradable_sides?.PUT === false
                  ? "CALL & PUT disabled – no proven edge"
                  : M?.tradable_sides?.CALL === false
                    ? "CALL disabled – no proven edge"
                    : "PUT disabled – no proven edge"}
              </strong>
            </div>
          )}
          <div className="why-note" style={{ marginBottom: 12 }}>{M?.gate?.why || "Model not trained"}</div>
          {M?.report?.bias_audit && (
            <table className="wrap-table">
              <tbody>
                <tr>
                  <td>
                    Trials Audited{" "}
                    <InfoTip text="Total setup × threshold combinations + retrain peeks penalized for multiple testing." />
                  </td>
                  <td className="r">{M.report.bias_audit.n_trials}</td>
                </tr>
                <tr>
                  <td>
                    Deflated Sharpe (DSR){" "}
                    <InfoTip text="Chance the edge is genuine skill rather than luck across tested setups — needs ≥ 0.95 (95%) to unlock live auto-trading." />
                  </td>
                  <td className="r" style={{ fontWeight: 700 }}>
                    {M.report.bias_audit.dsr_prob}{" "}
                    <span className="mut" style={{ fontSize: 11 }}>(needs 0.95)</span>
                  </td>
                </tr>
                <tr>
                  <td>
                    PBO Overfitting{" "}
                    <InfoTip text="Probability of Backtest Overfitting: how often the best in-sample setup loses out-of-sample. Lower (< 25%) is better." />
                  </td>
                  <td className="r">{M.report.bias_audit.pbo_pct}%</td>
                </tr>
                <tr>
                  <td>
                    Holdout 95% CI{" "}
                    <InfoTip text="95% range of average option points per trade on untouched holdout days — both numbers must be > 0." />
                  </td>
                  <td className="r mono">
                    [{fmtSgn(M.report.bias_audit.holdout_ci95_pts?.[0], 2)}p, {fmtSgn(M.report.bias_audit.holdout_ci95_pts?.[1], 2)}p]
                  </td>
                </tr>
                <tr>
                  <td>Holdout Profit Factor</td>
                  <td className="r">{M.report.holdout?.profit_factor ?? "—"}</td>
                </tr>
              </tbody>
            </table>
          )}

          {Array.isArray(M?.report?.ev_threshold_curve) && M.report.ev_threshold_curve.length > 0 && (() => {
            const maxCurveTr = Math.max(0, ...M.report.ev_threshold_curve.map((r: any) => Number(r.trades || 0)));
            const isAnecdotal = maxCurveTr < 50;
            return (
              <div style={{ marginTop: 14 }}>
                <div className="sec-title" style={{ marginBottom: 6 }}>
                  EV Threshold Sensitivity (0–2 pts · {isAnecdotal ? `Anecdotal on ${maxCurveTr} trades` : "Unproven until forward trades"})
                </div>
                <div className="table-scroll">
                  <table className="wrap-table">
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
                      {M.report.ev_threshold_curve.map((r: any) => (
                        <tr key={String(r.thr)}>
                          <td className="mono">{fmtSgn(r.thr, 2)}p</td>
                          <td className="r">
                            {r.trades} ({r.calls}C/{r.puts}P)
                          </td>
                          <td className="r">{r.win_pct != null ? `${r.win_pct}%` : "—"}</td>
                          <td className="r">{r.profit_factor != null ? r.profit_factor : "—"}</td>
                          <td className={`r ${pnlCls(r.avg_pts || 0)}`}>{r.avg_pts != null ? `${fmtSgn(r.avg_pts, 2)}p` : "—"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
                {isAnecdotal && (
                  <div className="mut" style={{ fontSize: 11, marginTop: 4 }}>
                    ⚠ Small sample ({maxCurveTr} trades) — treat EV curve as anecdotal until forward trades accumulate.
                  </div>
                )}
                {M?.report?.put_diagnostics?.note && (
                  <div className="mut" style={{ fontSize: 11, marginTop: 4 }}>
                    ⚠ {M.report.put_diagnostics.note}
                  </div>
                )}
              </div>
            );
          })()}

          {D?.context_audit && D.context_audit.trades > 0 && (
            <div style={{ marginTop: 14 }}>
              <div className="sec-title" style={{ marginBottom: 6 }}>Context Filter A/B Lift</div>
              <table className="wrap-table">
                <tbody>
                  <tr><td>Approved Trades ({D.context_audit.approved_trades})</td><td className={`r ${pnlCls(D.context_audit.approved_net_rs)}`}>{fmtRs(D.context_audit.approved_net_rs)}</td></tr>
                  <tr><td>Blocked Trades ({D.context_audit.blocked_trades})</td><td className={`r ${pnlCls(D.context_audit.blocked_net_rs)}`}>{fmtRs(D.context_audit.blocked_net_rs)}</td></tr>
                  <tr><td>Net Filter Lift</td><td className={`r ${pnlCls(D.context_audit.net_lift_rs)}`} style={{ fontWeight: 700 }}>{fmtRs(D.context_audit.net_lift_rs)}</td></tr>
                </tbody>
              </table>
            </div>
          )}

          <div style={{ marginTop: 16 }}>
            <div className="sec-title" style={{ marginBottom: 6 }}>Practice Stream (Research Only · Multi-Strategy Lab)</div>
            <div className="seg" style={{ marginBottom: 8, flexWrap: "wrap" }}>
              {["discovery", "sniper", "model", "trend", "off"].map((pm) => {
                const active = curPracticeMode === pm;
                return (
                  <button
                    key={pm}
                    className={active ? "on" : ""}
                    title={
                      pm === "discovery"
                        ? "10-14 paper trades/day testing all 8 setups side-by-side to see what works"
                        : pm === "trend"
                        ? "High-frequency trend stream (−1.65p/tr historical — keep off or use Discovery/Sniper)"
                        : undefined
                    }
                    onClick={() => void scalpAct({ action: "practice_mode", mode: pm }, `Practice: ${pm}`)}
                  >
                    {pm === "discovery" ? "Discovery (10+/d)" : pm === "trend" ? "Trend ⚠" : pm.charAt(0).toUpperCase() + pm.slice(1)}
                  </button>
                );
              })}
            </div>
            <div className="mut" style={{ fontSize: 11.5 }}>
              {D?.practice?.tested || "Positive-EV calibrated setups with realistic bid/ask/slippage parity (zero capital impact)."}
            </div>
          </div>
        </div>
      </section>

      <section className="card">
        <div className="sec-bar">
          <div>
            <div className="sec-title">DuckDB + Parquet Lakehouse</div>
            <div className="sec-sub">Analytical columnar store &amp; SQL rollups</div>
          </div>
          <span className="chip mono">{lake?.engine || "duckdb"}</span>
        </div>
        <div className="card-body tabular">
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Parquet Table</th>
                  <th className="r">Rows</th>
                  <th className="r">Size KB</th>
                </tr>
              </thead>
              <tbody>
                {(lake?.tables || []).map((t) => (
                  <tr key={t.name}>
                    <td className="mono">{t.parquet_file}</td>
                    <td className="r">{t.rows.toLocaleString("en-IN")}</td>
                    <td className="r">{t.size_kb}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {(lake?.book_rollup || []).length > 0 && (
            <div style={{ marginTop: 16 }}>
              <div className="sec-title" style={{ marginBottom: 8 }}>SQL Book Rollup (Valid Rows)</div>
              <div className="table-scroll">
                <table>
                  <thead>
                    <tr><th>Book</th><th className="r">Trades</th><th className="r">Win %</th><th className="r">Total ₹</th></tr>
                  </thead>
                  <tbody>
                    {lake?.book_rollup.map((r) => (
                      <tr key={r.book}>
                        <td style={{ fontWeight: 600 }}>{r.book}</td>
                        <td className="r">{r.trades}</td>
                        <td className="r">{r.win_pct}%</td>
                        <td className={`r ${pnlCls(r.total_rs)}`} style={{ fontWeight: 700 }}>{fmtRs(r.total_rs)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      </section>

      <section className="card">
        <div className="sec-bar">
          <div>
            <div className="sec-title">Watchdog, Latency &amp; Reconcile</div>
            <div className="sec-sub">Supervisor status &amp; paper-vs-holdout audit</div>
          </div>
          <button
            className={`btn ${watchdogHalted ? "warn-btn" : ""}`}
            onClick={() => void resumeWatchdog()}
            title={watchdogHalted ? "Watchdog halted after 3 crashes — click to reset and resume" : "Watchdog is healthy (click only to clear restart counter)"}
          >
            {watchdogHalted ? "↻ Resume Watchdog" : "✓ Watchdog Healthy"}
          </button>
        </div>
        <div className="card-body tabular">
          <table className="wrap-table">
            <tbody>
              <tr>
                <td>Watchdog Status</td>
                <td className={`r ${watchdogHalted ? "down" : "up"}`} style={{ fontWeight: 700 }}>
                  {watchdogLabel}
                </td>
              </tr>
              <tr>
                <td>Runtime Stack</td>
                <td className="r mono">FastAPI + DuckDB</td>
              </tr>
              <tr>
                <td>APScheduler Jobs</td>
                <td className="r">{H?.scheduler?.job_count ?? 0} active</td>
              </tr>
              <tr>
                <td>Tick → Server p50/p99</td>
                <td className="r mono">{t2s.p50_ms ?? "—"} / {t2s.p99_ms ?? "—"} ms</td>
              </tr>
              <tr>
                <td>Model p50/p99</td>
                <td className="r mono">{inf.p50_ms ?? "—"} / {inf.p99_ms ?? "—"} ms</td>
              </tr>
              <tr>
                <td>SSE Wire p50/p99</td>
                <td className="r mono">{sse.p50_ms ?? "—"} / {sse.p99_ms ?? "—"} ms</td>
              </tr>
              <tr>
                <td>Paper vs Holdout Win%</td>
                <td className="r">{paperVsHoldText}</td>
              </tr>
              <tr>
                <td>Blocked Signals Today</td>
                <td className="r">{blockedText}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
