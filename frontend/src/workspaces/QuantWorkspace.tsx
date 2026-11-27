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

          {/* Quarantined Research-Only Practice Stream */}
          <div className="sec-title" style={{ margin: "14px 0 6px" }}>PRACTICE SCALPS (RESEARCH ONLY · ZERO CAPITAL)</div>
          <div className="seg" style={{ marginBottom: 6 }}>
            {["sniper", "trend", "model", "off"].map((pm) => {
              const active = pm === "off" ? !D?.practice?.on : Boolean(D?.practice?.on && D.practice.mode === pm);
              return (
                <button
                  key={pm}
                  className={active ? "on" : ""}
                  onClick={() => void scalpAct({ action: "practice_mode", mode: pm }, `Practice: ${pm}`)}
                >
                  {pm.toUpperCase()}
                </button>
              );
            })}
          </div>
          <div className="mut" style={{ fontSize: 11 }}>{D?.practice?.tested || "Strictly isolated from execution books."}</div>
        </div>
      </div>

      <div className="card">
        <div className="sec-bar">
          <span className="sec-title">DUCKDB + PARQUET LAKEHOUSE</span>
          <span className="mono mut" style={{ fontSize: 11 }}>{lake?.engine || "duckdb"}</span>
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
              {(lake?.tables || []).map((t) => (
                <tr key={t.name}>
                  <td>{t.parquet_file}</td>
                  <td className="r">{t.rows.toLocaleString("en-IN")}</td>
                  <td className="r">{t.size_kb}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {(lake?.book_rollup || []).length > 0 && (
            <>
              <div className="sec-title" style={{ margin: "12px 0 6px" }}>SQL BOOK ROLLUP (VALID ROWS)</div>
              <table>
                <thead>
                  <tr><th>Book</th><th className="r">Trades</th><th className="r">Win %</th><th className="r">Total ₹</th></tr>
                </thead>
                <tbody>
                  {lake?.book_rollup.map((r) => (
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
          <span className="sec-title">WATCHDOG, LATENCY &amp; RECONCILE</span>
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
                <td>Tick → Server p50/p99</td>
                <td className="r">{t2s.p50_ms ?? "—"} / {t2s.p99_ms ?? "—"} ms</td>
              </tr>
              <tr>
                <td>Model p50/p99</td>
                <td className="r">{inf.p50_ms ?? "—"} / {inf.p99_ms ?? "—"} ms</td>
              </tr>
              <tr>
                <td>SSE Wire p50/p99</td>
                <td className="r">{sse.p50_ms ?? "—"} / {sse.p99_ms ?? "—"} ms</td>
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
      </div>
    </div>
  );
}
