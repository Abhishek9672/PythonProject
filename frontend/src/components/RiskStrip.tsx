import { fmtRs, pnlCls } from "../gates";
import type { PortfolioExposure } from "../types";

interface RiskStripProps {
  port: PortfolioExposure | null | undefined;
  sharedEq: number;
  cap: number;
}

export function RiskStrip({ port, sharedEq, cap }: RiskStripProps) {
  const lims = port?.limits;
  const dayLossUsedPct = lims?.daily_loss_cap_rs
    ? Math.min(100, Math.max(0, (Math.max(0, -(port?.net_today_rs || 0)) / lims.daily_loss_cap_rs) * 100))
    : 0;
  const openRiskPct = lims?.max_open_risk_rs
    ? Math.min(100, Math.max(0, ((port?.open_risk_rs || 0) / lims.max_open_risk_rs) * 100))
    : 0;
  const optOutlayPct = lims?.max_option_prem_rs
    ? Math.min(100, Math.max(0, ((port?.option_prem_rs || 0) / lims.max_option_prem_rs) * 100))
    : 0;

  return (
    <div className="risk-strip tabular" id="sharedRiskBar">
      <div className="risk-card">
        <div className="risk-card-top">
          <span>Portfolio Equity</span>
          <span>1 Shared Pool</span>
        </div>
        <div className={`risk-card-val ${pnlCls(sharedEq - cap)}`}>
          ₹{Math.round(sharedEq).toLocaleString("en-IN")}
        </div>
        <div className="meter-track">
          <div className="meter-fill" style={{ width: "100%", background: "var(--accent)" }} />
        </div>
      </div>

      <div className="risk-card">
        <div className="risk-card-top">
          <span>Day Net / Loss Cap</span>
          <span>{Math.round(dayLossUsedPct)}% used</span>
        </div>
        <div className={`risk-card-val ${pnlCls(port?.net_today_rs)}`}>
          {fmtRs(port?.net_today_rs || 0)}{" "}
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

      <div className="risk-card">
        <div className="risk-card-top">
          <span>Open Risk Budget</span>
          <span>{Math.round(openRiskPct)}% reserved</span>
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

      <div className="risk-card">
        <div className="risk-card-top">
          <span>Option Outlay</span>
          <span>{Math.round(optOutlayPct)}% of cap</span>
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
