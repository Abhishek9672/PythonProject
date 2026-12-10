import { InfoTip } from "../components/InfoTip";
import { PageHeader, StatStrip } from "../components/PageHeader";
import { fmtSgn, isNoEdgeProbability, type GateCheckResult } from "../gates";
import type { OptionChainLadderRow, ScalpState } from "../types";

interface OptionsWorkspaceProps {
  D: ScalpState | null | undefined;
  S: Record<string, any> | null | undefined;
  gates: GateCheckResult;
  pos30Act: (payload: Record<string, unknown>) => Promise<void>;
}

function ProbRing({ pct, color }: { pct: number; color: string }) {
  const r = 24;
  const c = 2 * Math.PI * r;
  const clamped = Math.max(0, Math.min(100, pct));
  const offset = c * (1 - clamped / 100);
  return (
    <svg width="62" height="62" viewBox="0 0 62 62" aria-hidden="true" style={{ flexShrink: 0 }}>
      <circle cx="31" cy="31" r={r} fill="none" stroke="var(--border-hi)" strokeWidth="5" />
      <circle
        cx="31"
        cy="31"
        r={r}
        fill="none"
        stroke={color}
        strokeWidth="5"
        strokeLinecap="round"
        strokeDasharray={c}
        strokeDashoffset={offset}
        transform="rotate(-90 31 31)"
        style={{ transition: "stroke-dashoffset 500ms cubic-bezier(.22,1,.36,1)" }}
      />
      <text x="31" y="35" textAnchor="middle" fontSize="13" fontWeight="800" fill="var(--ink)">
        {Math.round(clamped)}%
      </text>
    </svg>
  );
}

const kfmt = (v: number) => `${Math.round(v / 1000).toLocaleString("en-IN")}k`;
const dk = (v: number) => (v ? `${v >= 0 ? "+" : "−"}${Math.abs(Math.round(v / 1000))}k` : "0k");

export function OptionsWorkspace({ D, S, gates, pos30Act }: OptionsWorkspaceProps) {
  const bestSide = (D?.live || D?.signal)?.best || "CALL";
  const ch = D?.chain;
  const greeks = ch?.greeks?.[bestSide] || ch?.greeks?.CALL;
  const isSnapshot = Boolean(!D?.open || ch?.cached);
  const callOiChg = Number(ch?.near_call_oi_chg || 0);
  const putOiChg = Number(ch?.near_put_oi_chg || 0);
  const oiBias =
    putOiChg > callOiChg * 1.15
      ? "Put writers building support (Bullish OI)"
      : callOiChg > putOiChg * 1.15
        ? "Call writers building resistance (Bearish OI)"
        : "Balanced near-ATM OI build-up";

  const ladder = (ch?.ladder || []) as OptionChainLadderRow[];
  const maxOi = Math.max(1, ...ladder.flatMap((r) => [Number(r.ce_oi || 0), Number(r.pe_oi || 0)]));

  const absCallChg = Math.max(0, callOiChg);
  const absPutChg = Math.max(0, putOiChg);
  const chgSum = absCallChg + absPutChg;
  const putSharePct = chgSum > 0 ? Math.round((absPutChg / chgSum) * 100) : 50;

  const adv = Number(D?.flow?.adv ?? 0);
  const dec = Number(D?.flow?.dec ?? 0);
  const breadthTotal = adv + dec;
  const advPct = breadthTotal > 0 ? Math.round((adv / breadthTotal) * 100) : 50;

  const optProb = S?.option ? Math.round(Number(S.option.prob || 0) * 100) : 0;
  const optNoEdge = S?.option ? isNoEdgeProbability(optProb, 3) : true;
  const optRingColor = optNoEdge ? "var(--warn)" : S?.option?.lean === "PUT" ? "var(--down)" : "var(--up)";

  const maxPain = ch?.max_pain ?? ch?.atm;
  const status = isSnapshot
    ? `Last Session Option-Chain Snapshot${ch?.date ? ` · ${ch.date} ${ch.time || "15:29"}` : ""}`
    : "Live NSE chain";

  return (
    <div className="nx-shell">
      <PageHeader
        title="Options & flow"
        status={`${status}${ch?.expiry ? ` · expiry ${ch.expiry}` : ""}`}
        tone={isSnapshot ? "warn" : "ok"}
        stats={[
          { label: "ATM", value: ch?.atm ?? "—" },
          { label: "PCR", value: ch?.pcr ?? "—" },
          { label: "ATM IV", value: ch?.atm_iv != null ? `${ch.atm_iv}%` : "—" },
          {
            label: "Max pain",
            value: maxPain ?? "—",
            tip: "Max Pain is the strike where option buyers lose the most at expiry.",
          },
          { label: "Straddle", value: ch?.straddle ? `₹${Number(ch.straddle).toFixed(0)}` : "—", tip: "ATM CE + PE combined premium." },
          {
            label: "Call / put wall",
            value: (
              <>
                <span className="down">{ch?.call_wall ?? "—"}</span>
                <span className="dk-sep">/</span>
                <span className="up">{ch?.put_wall ?? "—"}</span>
              </>
            ),
          },
        ]}
      />

      <div className="dk-grid">
        {/* Option chain ladder: the page's centrepiece */}
        <section className="nx-card dk-span-8">
          <div className="nx-card-hdr">
            <div className="nx-card-title">Option chain</div>
            <div className="dk-legend">
              <span><i className="dk-key ce" /> Call OI</span>
              <span><i className="dk-key pe" /> Put OI</span>
              <span className="mut">Δ = 5-min OI change</span>
            </div>
          </div>

          {ch && (
            <div className="dk-oi-read">
              <div className="dk-oi-read-top">
                <span>{ch.oi_pulse || oiBias}</span>
                <span className="mut tabular">
                  ΔOI put {putSharePct}% · call {100 - putSharePct}%
                </span>
              </div>
              <div className="nx-split-track" aria-hidden="true">
                <div className="nx-split-left" style={{ width: `${putSharePct}%` }} />
                <div className="nx-split-right" style={{ width: `${100 - putSharePct}%` }} />
              </div>
              <div className="dk-oi-read-foot tabular">
                <span>
                  Near call ΔOI <strong className={callOiChg > 0 ? "down" : "up"}>{dk(callOiChg)}</strong>
                </span>
                <span>
                  Near put ΔOI <strong className={putOiChg > 0 ? "up" : "down"}>{dk(putOiChg)}</strong>
                </span>
              </div>
            </div>
          )}

          {ladder.length ? (
            <div className="table-scroll tall">
              <table className="dk-ladder tabular">
                <thead>
                  <tr>
                    <th className="r">Call OI</th>
                    <th className="r">Δ</th>
                    <th className="r">Call ₹</th>
                    <th className="c">Strike</th>
                    <th className="r">Put ₹</th>
                    <th className="r">Δ</th>
                    <th>Put OI</th>
                  </tr>
                </thead>
                <tbody>
                  {ladder.map((r) => {
                    const c5 = Number(r.ce_oi_5m ?? r.ce_doi ?? 0);
                    const p5 = Number(r.pe_oi_5m ?? r.pe_doi ?? 0);
                    const cePct = Math.min(100, Math.round((Number(r.ce_oi || 0) / maxOi) * 100));
                    const pePct = Math.min(100, Math.round((Number(r.pe_oi || 0) / maxOi) * 100));
                    const isAtm = r.strike === ch?.atm;
                    const tags = [
                      r.strike === ch?.call_wall ? { t: "Call wall", c: "down" } : null,
                      r.strike === ch?.put_wall ? { t: "Put wall", c: "up" } : null,
                      r.strike === maxPain && !isAtm ? { t: "Max pain", c: "warn" } : null,
                    ].filter(Boolean) as Array<{ t: string; c: string }>;
                    return (
                      <tr key={r.strike} className={isAtm ? "is-atm" : ""}>
                        <td className="dk-oi ce">
                          <span className="dk-oi-bar" style={{ width: `${cePct * 0.72}%` }} />
                          <span className="dk-oi-txt">{kfmt(Number(r.ce_oi || 0))}</span>
                        </td>
                        <td className={`r ${c5 > 0 ? "down" : c5 < 0 ? "up" : "mut"}`}>{dk(c5)}</td>
                        <td className="r strong">{r.ce_ltp ? r.ce_ltp.toFixed(1) : "—"}</td>
                        <td className="c">
                          <span className={`dk-strike ${isAtm ? "atm" : ""}`}>{r.strike}</span>
                          {tags.map((tg) => (
                            <span key={tg.t} className={`dk-tag ${tg.c}`}>{tg.t}</span>
                          ))}
                        </td>
                        <td className="r strong">{r.pe_ltp ? r.pe_ltp.toFixed(1) : "—"}</td>
                        <td className={`r ${p5 > 0 ? "up" : p5 < 0 ? "down" : "mut"}`}>{dk(p5)}</td>
                        <td className="dk-oi pe">
                          <span className="dk-oi-bar" style={{ width: `${pePct * 0.72}%` }} />
                          <span className="dk-oi-txt">{kfmt(Number(r.pe_oi || 0))}</span>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          ) : (
            <div className="nx-card-body mut">No option-chain data yet. It fills in automatically when the next session opens.</div>
          )}
        </section>

        <div className="dk-span-4 dk-col">
          <section className="nx-card">
            <div className="nx-card-hdr">
              <div className="nx-card-title">30-minute view</div>
              <span className={`chip ${gates.sessionOk ? "ok" : ""}`}>{gates.sessionOk ? "Session open" : "Last session"}</span>
            </div>
            <div className="nx-card-body dk-stack">
              {S?.option ? (
                <>
                  <div className="nx-advisor-hero">
                    <ProbRing pct={optProb} color={optRingColor} />
                    <div style={{ flex: 1, minWidth: 0 }}>
                      <div className="dk-row-between">
                        <strong className="dk-lead">
                          {optNoEdge ? `No edge (${optProb}%)` : `${S.option.lean} (${optProb}%)`}
                        </strong>
                        <span className={`chip ${S.option.verdict === "NO TRADE" ? "warn" : "ok"}`}>{S.option.verdict}</span>
                      </div>
                      <div className="mut dk-small">{S.option.strength}</div>
                    </div>
                  </div>
                  {S.position ? (
                    <div className="pos-box tabular">
                      <div className="dk-row-between">
                        <strong>30m {S.position.side} × {S.position.lots || 1}L: {S.position.action}</strong>
                        <span className="chip ok">{S.position.time_left_min}m left</span>
                      </div>
                      <button className="btn warn-btn" style={{ width: "100%", marginTop: 10 }} onClick={() => void pos30Act({ action: "close" })}>
                        Close 30m paper position
                      </button>
                    </div>
                  ) : (
                    <div className="dk-two">
                      <button className="btn call-btn" disabled={!gates.sessionOk || !gates.feedOk} onClick={() => void pos30Act({ action: "open", side: "CALL" })}>
                        ▲ Track CALL
                      </button>
                      <button className="btn put-btn" disabled={!gates.sessionOk || !gates.feedOk} onClick={() => void pos30Act({ action: "open", side: "PUT" })}>
                        ▼ Track PUT
                      </button>
                    </div>
                  )}
                </>
              ) : (
                <div className="mut">Loading 30-minute view…</div>
              )}
            </div>
          </section>

          {greeks && (
            <section className="nx-card">
              <div className="nx-card-hdr">
                <div className="nx-card-title">ATM {bestSide} greeks</div>
                <InfoTip text="Greeks of the at-the-money option on the side the model currently prefers." />
              </div>
              <StatStrip
                items={[
                  { label: "Delta (Δ)", value: String(greeks.signed_delta ?? "—") },
                  { label: "Gamma (Γ)", value: String(greeks.gamma ?? "—") },
                  { label: "Theta / hr", value: String(greeks.theta_hr ?? "—"), cls: "down" },
                  { label: "Vega (ν)", value: String(greeks.vega ?? "—") },
                ]}
              />
            </section>
          )}

          <section className="nx-card">
            <div className="nx-card-hdr">
              <div>
                <div className="nx-card-title">{D?.flow?.cached ? "Last Session Cash & Futures Flow" : "50-Stock Cash & Futures Flow"}</div>
                <div className="nx-card-sub">
                  {D?.flow?.lean?.label || (D?.open ? "Standby" : "Market closed — resumes 09:15 IST")}
                  {D?.flow?.cached && D?.flow?.saved_date ? ` (${D.flow.saved_date} ${D.flow.saved_time || "close"})` : ""}
                </div>
              </div>
              <span className="chip tabular">
                OBI {D?.flow?.obi != null ? fmtSgn(Number(D.flow.obi), 2) : "—"}{" "}
                <InfoTip text="Order-Book Imbalance (OBI): waiting buy vs sell quantity in Nifty futures (+0.15+ = buyers stacked, −0.15− = sellers stacked)." />
              </span>
            </div>
            <div className="nx-card-body tabular dk-stack">
              <div className="nx-split-wrap">
                <div className="nx-split-labels">
                  <span className="up">{D?.flow?.adv ?? "—"} up</span>
                  <span className="mut">Nifty 50 breadth</span>
                  <span className="down">{D?.flow?.dec ?? "—"} down</span>
                </div>
                <div className="nx-split-track" aria-hidden="true">
                  <div className="nx-split-left" style={{ width: `${advPct}%` }} />
                  <div className="nx-split-right" style={{ width: `${100 - advPct}%` }} />
                </div>
              </div>
              {D?.flow?.sectors && (
                <div className="dk-sectors">
                  {[
                    { name: "Financials", sec: D.flow.sectors.financials },
                    { name: "IT", sec: D.flow.sectors.it },
                    { name: "Top 10", sec: D.flow.sectors.top10 },
                  ].map(({ name, sec }) => {
                    const tot = Number(sec?.total || 0);
                    const a = Number(sec?.adv || 0);
                    const pct = tot > 0 ? Math.round((a / tot) * 100) : 0;
                    const lean = sec?.lean || "NEUTRAL";
                    const cls = lean.includes("BULL") ? "up" : lean.includes("BEAR") ? "down" : "mut";
                    return (
                      <div key={name} className="dk-sector">
                        <span className="dk-sector-name">{name}</span>
                        <div className="nx-bar-track">
                          <div className="nx-bar-fill" style={{ width: `${pct}%`, background: cls === "up" ? "var(--up)" : cls === "down" ? "var(--down)" : "var(--accent)" }} />
                        </div>
                        <span className="mono dk-small">{a}/{tot}</span>
                        <span className={`dk-small ${cls}`}>{lean}</span>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}
