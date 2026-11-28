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
          <div className="why-note" style={{ marginBottom: 12 }}>{M?.gate?.why || "Model not trained"}</div>
          {M?.report?.bias_audit && (
            <table>
              <tbody>
                <tr><td>Trials Audited</td><td className="r">{M.report.bias_audit.n_trials}</td></tr>
                <tr><td>Deflated Sharpe (DSR)</td><td className="r" style={{ fontWeight: 700 }}>{M.report.bias_audit.dsr_prob}</td></tr>
                <tr><td>PBO Overfitting</td><td className="r">{M.report.bias_audit.pbo_pct}%</td></tr>
                <tr>
                  <td>Holdout 95% CI</td>
                  <td className="r mono">
                    [{fmtSgn(M.report.bias_audit.holdout_ci95_pts?.[0], 2)}p, {fmtSgn(M.report.bias_audit.holdout_ci95_pts?.[1], 2)}p]
                  </td>
                </tr>
                <tr><td>Holdout Profit Factor</td><td className="r">{M.report.holdout?.profit_factor ?? "—"}</td></tr>
              </tbody>
            </table>
          )}

          {D?.context_audit && D.context_audit.trades > 0 && (
            <div style={{ marginTop: 14 }}>
              <div className="sec-title" style={{ marginBottom: 6 }}>Context Filter A/B Lift</div>
              <table>
                <tbody>
                  <tr><td>Approved Trades ({D.context_audit.approved_trades})</td><td className={`r ${pnlCls(D.context_audit.approved_net_rs)}`}>{fmtRs(D.context_audit.approved_net_rs)}</td></tr>
                  <tr><td>Blocked Trades ({D.context_audit.blocked_trades})</td><td className={`r ${pnlCls(D.context_audit.blocked_net_rs)}`}>{fmtRs(D.context_audit.blocked_net_rs)}</td></tr>
                  <tr><td>Net Filter Lift</td><td className={`r ${pnlCls(D.context_audit.net_lift_rs)}`} style={{ fontWeight: 700 }}>{fmtRs(D.context_audit.net_lift_rs)}</td></tr>
                </tbody>
              </table>
            </div>
          )}

          <div style={{ marginTop: 16 }}>
            <div className="sec-title" style={{ marginBottom: 6 }}>Practice Stream (Research Only)</div>
            <div className="seg" style={{ marginBottom: 8 }}>
              {["sniper", "trend", "model", "off"].map((pm) => {
                const active = pm === "off" ? !D?.practice?.on : Boolean(D?.practice?.on && D.practice.mode === pm);
                return (
                  <button
                    key={pm}
                    className={active ? "on" : ""}
                    onClick={() => void scalpAct({ action: "practice_mode", mode: pm }, `Practice: ${pm}`)}
                  >
                    {pm.charAt(0).toUpperCase() + pm.slice(1)}
                  </button>
                );
              })}
            </div>
            <div className="mut" style={{ fontSize: 11.5 }}>{D?.practice?.tested || "Strictly isolated from execution books."}</div>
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
          {(lake?.book_rollup || []).length > 0 && (
            <div style={{ marginTop: 16 }}>
              <div className="sec-title" style={{ marginBottom: 8 }}>SQL Book Rollup (Valid Rows)</div>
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
          )}
        </div>
      </section>

      <section className="card">
        <div className="sec-bar">
          <div>
            <div className="sec-title">Watchdog, Latency &amp; Reconcile</div>
            <div className="sec-sub">Supervisor state &amp; wire percentiles</div>
          </div>
          <button className="btn warn-btn" onClick={() => void resumeWatchdog()}>
            ↻ Resume Watchdog
          </button>
        </div>
        <div className="card-body tabular">
          <table>
            <tbody>
              <tr><td>Runtime Stack</td><td className="r mono">{H?.stack || "FastAPI"}</td></tr>
              <tr>
                <td>Watchdog State</td>
                <td className={`r ${H?.workers?.watchdog_halted ? "down" : "up"}`} style={{ fontWeight: 700 }}>
                  {H?.workers?.watchdog_halted ? "HALTED (3 restarts)" : `OK (pid ${H?.workers?.order_bot_pid ?? "—"})`}
                </td>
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
                <td className="r">
                  {reconcile?.paper_vs_backtest?.paper?.win_pct ?? "—"}% vs{" "}
                  {reconcile?.paper_vs_backtest?.backtest_holdout?.win_pct ?? "—"}%
                </td>
              </tr>
              <tr>
                <td>Blocked Signals Today</td>
                <td className="r">{reconcile?.blocked_trades?.total ?? 0}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
