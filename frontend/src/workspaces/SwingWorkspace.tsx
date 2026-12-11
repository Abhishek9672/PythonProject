import { useState } from "react";
import { PageHeader } from "../components/PageHeader";
import { fmtRs, fmtSgn, pnlCls } from "../gates";
import { IntradayMoversCard } from "./IntradayMovers";
import type { DashState, GlobalAssetRow, NewsWireItem, PortfolioExposure, SwingPositionRow } from "../types";

interface SwingWorkspaceProps {
  port: PortfolioExposure | null | undefined;
  dash: DashState | null | undefined;
}

type WireFilter = "ALL" | "CALL" | "PUT" | "NEUTRAL";

const rs0 = (v: number | null | undefined) => `₹${Math.round(Number(v || 0)).toLocaleString("en-IN")}`;

/** Stop ─ entry ─ target on one ruler, with the reward:risk ratio. */
function PositionRow({ name, qty, entry, stop, target, kind }: SwingPositionRow & { kind: string }) {
  const lo = Math.min(stop, target);
  const hi = Math.max(stop, target);
  const span = Math.max(1e-9, hi - lo);
  const entryPct = Math.max(0, Math.min(100, ((entry - lo) / span) * 100));
  const risk = Math.abs(entry - stop);
  const reward = Math.abs(target - entry);
  const rr = risk > 0 ? reward / risk : 0;
  const long = target >= entry;
  const locked = long ? stop >= entry : stop <= entry; // stop already trailed past entry: no risk left
  return (
    <div className="dk-pos">
      <div className="dk-pos-id">
        <strong>{name}</strong>
        <span className="mut dk-small">{kind} · qty {qty}</span>
      </div>
      <div className="dk-ruler tabular">
        <div className="dk-ruler-track">
          <span className="dk-ruler-risk" style={{ width: `${entryPct}%` }} />
          <span className="dk-ruler-reward" style={{ left: `${entryPct}%`, width: `${100 - entryPct}%` }} />
          <span className="dk-ruler-entry" style={{ left: `${entryPct}%` }} />
        </div>
        <div className="dk-ruler-lbls">
          <span className="down">{stop}</span>
          <span>entry {entry}</span>
          <span className="up">{target}</span>
        </div>
      </div>
      <div className="dk-pos-rr tabular">
        <span className="mut dk-small">{locked ? "Stop" : "R:R"}</span>
        <strong className={locked ? "up" : ""}>{locked ? "Locked" : rr ? rr.toFixed(1) : "—"}</strong>
      </div>
    </div>
  );
}

export function SwingWorkspace({ port, dash }: SwingWorkspaceProps) {
  const S = dash?.struct;
  const [wireFilter, setWireFilter] = useState<WireFilter>("ALL");

  const books = Object.entries(port?.books || {});
  const maxBookRisk = Math.max(1, ...books.map(([, v]) => Number(v.open_risk_rs || 0)));
  const netBeta = Number(port?.net_beta_pct || 0);

  const positions = (dash?.bot?.positions || []) as SwingPositionRow[];
  const optPositions = (dash?.bot?.options || []) as SwingPositionRow[];
  const allNews = (S?.news?.items || []) as NewsWireItem[];
  const filteredNews = allNews.filter((item) => {
    if (wireFilter === "ALL") return true;
    if (wireFilter === "CALL") return item.side === "CALL";
    if (wireFilter === "PUT") return item.side === "PUT";
    return item.side !== "CALL" && item.side !== "PUT";
  });
  const globals = (S?.global || []) as GlobalAssetRow[];
  const openCount = positions.length + optPositions.length;

  return (
    <div className="nx-shell">
      <PageHeader
        title="Swing portfolio"
        status={`${openCount} open · ${dash?.bot_owner || "Idle"}`}
        tone={Math.abs(netBeta) > 45 ? "warn" : "ok"}
        stats={[
          {
            label: "Net beta",
            value: `${fmtSgn(netBeta, 0)}%`,
            cls: Math.abs(netBeta) > 45 ? "warn" : "",
            tip: "Net directional Nifty 50 exposure across open stocks & options (+ = net long, − = net short, capped at ±60% of capital).",
          },
          { label: "Open risk", value: rs0(port?.open_risk_rs) },
          { label: "Reserved", value: `${port?.reservations_count || 0} · ${rs0(port?.reserved_risk_rs)}` },
        ]}
      />

      <IntradayMoversCard />

      <div className="dk-grid">
        <div className="dk-span-7 dk-col">
        <section className="nx-card">
          <div className="nx-card-hdr">
            <div className="nx-card-title">Open positions</div>
            <span className="mut dk-small">stop · entry · target</span>
          </div>
          <div className="nx-card-body">
            {openCount === 0 ? (
              <div className="dk-empty">No open swing positions. Capital is free for new entries.</div>
            ) : (
              <div className="dk-pos-list">
                {positions.map((p) => (
                  <PositionRow key={p.symbol} {...p} name={p.symbol} kind="Stock" />
                ))}
                {optPositions.map((o) => (
                  <PositionRow key={o.name} {...o} kind="Option" />
                ))}
              </div>
            )}
          </div>
        </section>

        {globals.length > 0 && (
          <section className="nx-card">
            <div className="nx-card-hdr">
              <div className="nx-card-title">Global markets</div>
              <span className="mut dk-small">30-min and 24-hour change</span>
            </div>
            <div className="dk-assets tabular">
              {globals.map((g) => {
                const m30 = Number(g.m30 ?? 0);
                const w = Math.min(100, Math.abs(m30) * 100); // a 1% move fills half the bar
                return (
                  <div key={g.name} className="dk-asset">
                    <span className="dk-asset-name">{g.name}</span>
                    <span className="mut dk-asset-last">{g.last}</span>
                    <span className="dk-asset-bar" aria-hidden="true">
                      <span className={m30 >= 0 ? "pos" : "neg"} style={{ width: `${w / 2}%` }} />
                    </span>
                    <span className={`r ${pnlCls(g.m30)}`}>{fmtSgn(g.m30, 1)}%</span>
                    <span className={`r ${pnlCls(g.m24 || 0)}`}>{g.m24 === null ? "—" : `${fmtSgn(g.m24, 1)}%`}</span>
                  </div>
                );
              })}
            </div>
          </section>
        )}
        </div>

        <div className="dk-span-5 dk-col">
        <section className="nx-card">
          <div className="nx-card-hdr">
            <div className="nx-card-title">Risk by book</div>
            <span className="mut dk-small">shared capital</span>
          </div>
          <table className="dk-table tabular">
            <thead>
              <tr>
                <th>Book</th>
                <th className="r">Open</th>
                <th>Risk</th>
                <th className="r">Today</th>
              </tr>
            </thead>
            <tbody>
              {books.map(([k, v]) => {
                const net = (v.realised_today_rs || 0) + (v.unrealised_rs || 0);
                const riskPct = Math.round(((v.open_risk_rs || 0) / maxBookRisk) * 100);
                return (
                  <tr key={k}>
                    <td>
                      <div className="strong">{k.replace(/_/g, " ")}</div>
                      <div className={`dk-small ${v.execution ? "up" : "mut"}`}>
                        {v.execution ? "Execution" : "Research"}
                        {v.stale_open_pos ? " · stale P&L zeroed" : ""}
                      </div>
                    </td>
                    <td className="r">{v.open_count || 0}</td>
                    <td className="dk-risk-cell">
                      <span>{rs0(v.open_risk_rs)}</span>
                      <div className="nx-bar-track">
                        <div className="nx-bar-fill" style={{ width: `${(v.open_risk_rs || 0) > 0 ? Math.max(4, riskPct) : 0}%` }} />
                      </div>
                    </td>
                    <td className={`r strong ${pnlCls(net)}`}>{fmtRs(net)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </section>

        {allNews.length > 0 && (
          <section className="nx-card">
            <div className="nx-card-hdr" style={{ flexWrap: "wrap" }}>
              <div className="nx-card-title">News · last 6 hours</div>
              {S?.news?.information_only !== false && (
                <span className="chip warn dk-small">Information only · Excluded from decisions</span>
              )}
            </div>
            <div className="nx-card-body dk-stack">
              <div className="nx-filter-bar" role="tablist" aria-label="Filter news sentiment">
                {(["ALL", "CALL", "PUT", "NEUTRAL"] as WireFilter[]).map((f) => (
                  <button key={f} type="button" className={`nx-filter-pill ${wireFilter === f ? "on" : ""}`} onClick={() => setWireFilter(f)}>
                    {f === "ALL" ? `All ${allNews.length}` : f === "NEUTRAL" ? "Neutral" : f}
                  </button>
                ))}
              </div>
              <ul className="dk-news list-scroll">
                {filteredNews.map((item, idx: number) => {
                  const badge = item.side === "CALL" ? "CALL" : item.side === "PUT" ? "PUT" : "Neutral";
                  const cls = item.side === "CALL" ? "up" : item.side === "PUT" ? "down" : "mut";
                  return (
                    <li key={idx}>
                      <span className={`dk-news-side ${cls}`}>{badge}</span>
                      <span className="dk-news-title">{item.title}</span>
                      {item.classification_source === "llm" && <span className="chip ok dk-small">LLM</span>}
                    </li>
                  );
                })}
              </ul>
            </div>
          </section>
        )}
        </div>
      </div>
    </div>
  );
}
