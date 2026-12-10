import type { ReactNode } from "react";
import { InfoTip } from "./InfoTip";

export interface HeadStat {
  label: string;
  value: ReactNode;
  cls?: string;
  tip?: string;
}

interface PageHeaderProps {
  title: string;
  status?: string;
  tone?: "ok" | "warn" | "bad" | "idle";
  stats?: HeadStat[];
  right?: ReactNode;
}

/** Compact page header used by the Options, Swing, Quant and Analytics desks:
 *  title + one status line on the left, the page's key numbers as a hairline-separated strip on the right. */
export function PageHeader({ title, status, tone = "ok", stats = [], right }: PageHeaderProps) {
  return (
    <header className="dk-head">
      <div className="dk-head-id">
        <h2 className="dk-title">{title}</h2>
        {status && (
          <div className="dk-status">
            <span className={`dk-dot ${tone}`} aria-hidden="true" />
            {status}
          </div>
        )}
      </div>
      {stats.length > 0 && (
        <dl className="dk-head-stats tabular">
          {stats.map((s) => (
            <div key={s.label} className="dk-head-stat">
              <dt>
                {s.label}
                {s.tip && <InfoTip text={s.tip} />}
              </dt>
              <dd className={s.cls || ""}>{s.value}</dd>
            </div>
          ))}
        </dl>
      )}
      {right && <div className="dk-head-right">{right}</div>}
    </header>
  );
}

/** Hairline-divided row of figures inside a card (replaces boxes-inside-boxes KPI tiles). */
export function StatStrip({ items }: { items: Array<{ label: ReactNode; value: ReactNode; foot?: ReactNode; cls?: string }> }) {
  return (
    <div className="dk-strip tabular">
      {items.map((it, i) => (
        <div key={i} className="dk-strip-cell">
          <div className="dk-strip-lbl">{it.label}</div>
          <div className={`dk-strip-val ${it.cls || ""}`}>{it.value}</div>
          {it.foot && <div className="dk-strip-foot">{it.foot}</div>}
        </div>
      ))}
    </div>
  );
}
