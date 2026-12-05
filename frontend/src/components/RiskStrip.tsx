import { fmtRs, pnlCls } from "../gates";
import type { PortfolioExposure } from "../types";
import { InfoTip } from "./InfoTip";

interface RiskStripProps {
  port: PortfolioExposure | null | undefined;
  sharedEq: number;
  cap: number;
}

export function RiskStrip({ port, sharedEq, cap }: RiskStripProps) {
  const lims = port?.limits;
  const baseCap = cap || 100000;
  const vsInitialRs = port?.change_vs_capital_rs ?? (sharedEq - baseCap);
  const vsDayOpenRs =
    port?.change_vs_day_open_rs ??
    ((port?.realised_today_rs || 0) + (port?.unrealised_rs || 0) || port?.net_today_rs || 0);
  const vsLossCapRs = port?.net_today_rs || 0;

  const dayLossUsedPct = lims?.daily_loss_cap_rs
    ? Math.min(100, Math.max(0, (Math.max(0, -vsLossCapRs) / lims.daily_loss_cap_rs) * 100))
    : 0;
  const openRiskPct = lims?.max_open_risk_rs
    ? Math.min(100, Math.max(0, ((port?.open_risk_rs || 0) / lims.max_open_risk_rs) * 100))
    : 0;
  const optOutlayPct = lims?.max_option_prem_rs
    ? Math.min(100, Math.max(0, ((port?.option_prem_rs || 0) / lims.max_option_prem_rs) * 100))
    : 0;

  return (
    <div className="risk-strip tabular" id="sharedRiskBar">
      <div className={`risk-card ${vsInitialRs >= 0 ? "accent-up" : "accent-down"}`}>
        <div className="risk-card-top">
          <span>
            Portfolio Equity{" "}
            <InfoTip text="Unified equity across active execution & 5-lot Paper Lab pool." />
          </span>
          <span className="kpi-tag">1 Shared Pool</span>
        </div>
        <div className={`risk-card-val ${pnlCls(vsInitialRs)}`}>
          ₹{Math.round(sharedEq).toLocaleString("en-IN")}
        </div>
        <div className="kpi-sub-row mut">
          <span>vs Capital: {fmtRs(vsInitialRs)}</span>
          <span>vs Day Open: {fmtRs(vsDayOpenRs)}</span>
        </div>
      </div>

      <div className={`risk-card ${vsLossCapRs < 0 ? "accent-down" : "accent-up"}`}>
        <div className="risk-card-top">
          <span>
            Day Net / Loss Cap{" "}
            <InfoTip text="Automatic daily circuit breaker: blocks new entries if today's net P&L reaches the 2% daily loss cap." />
          </span>
          <span className="kpi-tag">{Math.round(dayLossUsedPct)}% used</span>
        </div>
        <div className={`risk-card-val ${pnlCls(vsLossCapRs)}`}>
          {fmtRs(vsLossCapRs)}{" "}
          <span className="mut" style={{ fontSize: 12.5, fontWeight: 600 }}>
            / {lims ? `−₹${Math.round(lims.daily_loss_cap_rs).toLocaleString("en-IN")}` : "—"}
          </span>
        </div>
        <div className="meter-track">
          <div
            className="meter-fill"
            style={{ width: `${Math.max(3, dayLossUsedPct)}%`, background: dayLossUsedPct > 75 ? "var(--down)" : "var(--up)" }}
          />
        </div>
      </div>

      <div className="risk-card accent-cyan">
        <div className="risk-card-top">
          <span>
            Open Risk Budget{" "}
            <InfoTip text="Worst-case loss if every currently open stop-loss across scalper, options, and swing books hit at once." />
          </span>
          <span className="kpi-tag">{Math.round(openRiskPct)}% reserved</span>
        </div>
        <div className="risk-card-val">
          ₹{Math.round(port?.open_risk_rs || 0).toLocaleString("en-IN")}{" "}
          <span className="mut" style={{ fontSize: 12.5, fontWeight: 600 }}>
            / {lims ? `₹${Math.round(lims.max_open_risk_rs).toLocaleString("en-IN")}` : "—"}
          </span>
        </div>
        <div className="meter-track">
          <div className="meter-fill" style={{ width: `${Math.max(3, openRiskPct)}%`, background: "var(--accent)" }} />
        </div>
      </div>

      <div className="risk-card accent-warn">
        <div className="risk-card-top">
          <span>
            Option Outlay{" "}
            <InfoTip text="Total rupee premium tied up in open Nifty options (capped at 35% of capital)." />
          </span>
          <span className="kpi-tag">{Math.round(optOutlayPct)}% of cap</span>
        </div>
        <div className="risk-card-val">
          ₹{Math.round(port?.option_prem_rs || 0).toLocaleString("en-IN")}{" "}
          <span className="mut" style={{ fontSize: 12.5, fontWeight: 600 }}>
            / {lims ? `₹${Math.round(lims.max_option_prem_rs).toLocaleString("en-IN")}` : "—"}
          </span>
        </div>
        <div className="meter-track">
          <div className="meter-fill" style={{ width: `${Math.max(3, optOutlayPct)}%`, background: "var(--warn)" }} />
        </div>
      </div>
    </div>
  );
}
