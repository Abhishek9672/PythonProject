import { useEffect, useState } from "react";
import { postJson } from "../api";
import { fmtRs, pnlCls } from "../gates";
import type { DayLockSettings, DayLockState, EdgeVerdict, MonthLockState, ScalpState } from "../types";
import "../today.css";

interface TodayProps {
  D: ScalpState | null | undefined;
  token: string;
  isLiveMoney: boolean;
  onSaved: (note: string) => void;
  openTrade: () => void;
}

const rs = (n: number | null | undefined) => (n == null ? "—" : `₹${Math.round(n).toLocaleString("en-IN")}`);

const EDGE_LABEL: Record<EdgeVerdict["level"], string> = {
  paper: "Paper only",
  probation: "Real money, trial size",
  proven: "Real money, your lots",
};

type Mode = NonNullable<DayLockSettings["real_money_mode"]>;

const MODES: { key: Mode; label: string; note: string }[] = [
  { key: "learning", label: "Learning",
    note: "Every playbook trades real money from today at the trial size. One that clearly loses after 20 trades goes back to paper and returns when its record recovers." },
  { key: "strict", label: "Proven only",
    note: "Paper until a playbook's own record pays after costs." },
  { key: "every", label: "Every signal",
    note: "Trial size on every signal that passes the safety checks, whatever its record." },
];

/** This month's real money and which playbooks have earned real money from their own paper record. */
function MonthPanel({ month, edge, s }: { month?: MonthLockState | null; edge?: EdgeVerdict[]; s: DayLockSettings }) {
  const live = (edge || []).filter((e) => e.level !== "paper");
  return (
    <div className="td-panel" data-testid="month-panel">
      <h3>This month</h3>
      {month ? (
        <ul className="td-list">
          <li><span>Real money this month</span><strong className={`tabular ${pnlCls(month.net_rs)}`}>{fmtRs(month.net_rs)}</strong></li>
          <li><span>Best this month</span><strong className="tabular">{rs(month.peak_rs)}</strong></li>
          <li><span>Locked for the month</span><strong className="tabular">{month.floor_rs == null ? "Not yet" : rs(month.floor_rs)}</strong></li>
          <li><span>Status</span><strong>{month.halted ? "Stopped for the month" : month.locked ? "Month profit locked" : "Trading"}</strong></li>
        </ul>
      ) : (
        <p className="td-muted">Shows once the bot reads real money from Angel.</p>
      )}
      {month?.reason && <p className="td-reason">{month.reason}</p>}
      <p className="td-muted">
        Month loss limit {rs(s.month_loss_cap_rs ?? 0)}, month goal {rs(s.month_target_rs ?? 0)}.
      </p>
      <h3>Real money by playbook</h3>
      {live.length === 0 && (s.real_money_mode ?? "learning") === "strict" && (
        <p className="td-muted" data-testid="edge-none">
          No playbook has a profitable paper record yet, so every trade stays on paper. Each one needs at least 20
          paper trades that pay after costs before it can use real money.
        </p>
      )}
      <ul className="td-list" data-testid="edge-list">
        {(edge || []).map((e) => (
          <li key={e.playbook} title={e.reason || ""}>
            <span>{e.playbook.replace(/_/g, " ")}</span>
            <strong className={e.level === "paper" ? "" : "up"}>
              {EDGE_LABEL[e.level]}
              <em className="td-muted"> ({e.n} trades{e.avg_rs == null ? "" : `, ${fmtRs(e.avg_rs)}/lot`})</em>
            </strong>
          </li>
        ))}
      </ul>
    </div>
  );
}

/** Home desk: today's money first. How far to the goal, what is locked, what can still be risked, and why. */
export function TodayWorkspace({ D, token, isLiveMoney, onSaved, openTrade }: TodayProps) {
  const lock: DayLockState | undefined = D?.day_lock;
  const s = lock?.settings;
  const [formState, setForm] = useState<DayLockSettings | null>(null);
  // Before the first effect has run (and in a static render) the form shows the saved settings.
  const form = formState ?? (s ? { ...s } : null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");

  useEffect(() => {
    if (s && formState === null) setForm({ ...s });
  }, [s, formState]);

  const net = lock?.net_rs ?? 0;
  const target = s?.target_rs || 0;
  const scaleMax = Math.max(target * 1.5, lock?.peak_rs || 0, net, 1);
  const scaleMin = Math.min(-(s?.daily_loss_cap_rs || 0), net, 0);
  const span = scaleMax - scaleMin || 1;
  const at = (v: number) => `${((v - scaleMin) / span) * 100}%`;

  const save = async () => {
    if (!form) return;
    setBusy(true);
    setErr("");
    try {
      const { status, data } = await postJson<{ ok?: boolean; error?: string }>("/api/day_lock/settings", { ...form }, token);
      if (status === 200 && data.ok) onSaved("Day lock settings saved");
      else setErr(data.error || "Could not save the settings");
    } finally {
      setBusy(false);
    }
  };

  const afterLock = s?.trade_after_lock !== false;
  const setAfterLock = async (on: boolean) => {
    setBusy(true);
    setErr("");
    try {
      const { status, data } = await postJson<{ ok?: boolean; error?: string }>(
        "/api/day_lock/settings", { trade_after_lock: on }, token);
      if (status === 200 && data.ok) {
        if (formState) setForm({ ...formState, trade_after_lock: on });
        onSaved(on ? "More trades allowed after the profit lock" : "No new trades once profit is locked");
      } else setErr(data.error || "Could not change the setting");
    } finally {
      setBusy(false);
    }
  };

  const mode: Mode = s?.real_money_mode ?? "learning";
  const setMode = async (m: Mode) => {
    setBusy(true);
    setErr("");
    try {
      const { status, data } = await postJson<{ ok?: boolean; error?: string }>(
        "/api/day_lock/settings", { real_money_mode: m }, token);
      if (status === 200 && data.ok) {
        if (formState) setForm({ ...formState, real_money_mode: m });
        onSaved(`Real money: ${MODES.find((x) => x.key === m)?.label}`);
      } else setErr(data.error || "Could not change the setting");
    } finally {
      setBusy(false);
    }
  };

  const trialLots = s?.lots_until_proven ?? 1;
  const setTrialLots = async (n: number) => {
    setBusy(true);
    setErr("");
    try {
      const { status, data } = await postJson<{ ok?: boolean; error?: string }>(
        "/api/day_lock/settings", { lots_until_proven: n }, token);
      if (status === 200 && data.ok) {
        if (formState) setForm({ ...formState, lots_until_proven: n });
        onSaved(`Trial size: ${n} lot${n > 1 ? "s" : ""}`);
      } else setErr(data.error || "Could not change the setting");
    } finally {
      setBusy(false);
    }
  };

  const resume = async () => {
    setBusy(true);
    try {
      const { status } = await postJson("/api/day_lock/resume", {}, token);
      onSaved(status === 200 ? "Trading resumed. The locked amount still applies." : "Could not resume");
    } finally {
      setBusy(false);
    }
  };

  const P = D?.position;
  const prac = D?.practice?.position;
  const todayRows = (D?.today?.trades as unknown[] | undefined)?.length;

  if (!lock || !s || !form) {
    return (
      <section className="td">
        <div className="td-hero"><p className="td-muted">Waiting for today's figures from the server…</p></div>
      </section>
    );
  }

  const headline = lock.halted
    ? "Stopped for today"
    : lock.locked
      ? `${rs(lock.floor_rs)} is locked in${afterLock ? "" : ", no new trades today"}`
      : net >= 0
        ? `${rs(Math.max(0, target - net))} to today's goal`
        : `${rs(s.daily_loss_cap_rs + net)} before today's loss limit`;

  return (
    <section className="td" data-testid="today-desk">
      <div className={`td-hero ${lock.halted ? "stopped" : lock.locked ? "locked" : ""}`}>
        <div className="td-hero-top">
          <div>
            <div className="td-k">{isLiveMoney ? "Real money today, after estimated charges" : "Paper today (signal trades)"}</div>
            <div className={`td-net tabular ${pnlCls(net)}`}>{lock.net_rs == null ? "—" : fmtRs(net)}</div>
            <div className="td-headline">{headline}</div>
          </div>
          <div className="td-badges">
            <span className={`td-badge ${lock.halted ? "bad" : lock.locked ? "ok" : "idle"}`}>
              {lock.halted ? "No new trades" : lock.locked ? "Profit locked" : "Trading"}
            </span>
            <span className={`td-badge ${afterLock ? "idle" : "warn"}`} data-testid="after-lock-badge">
              {afterLock ? "More trades after lock: on" : "More trades after lock: off"}
            </span>
            {!lock.pnl_ok && lock.source === "broker" && <span className="td-badge bad">Angel P&L not updating</span>}
            {lock.risk_mult < 1 && !lock.halted && <span className="td-badge warn">Half risk after a give-back</span>}
            {lock.paused_until && <span className="td-badge warn">Paused to {lock.paused_until.slice(11, 16)}</span>}
          </div>
        </div>

        <div className="td-scale" aria-label="Today's P&L against the loss limit, the goal and the locked floor">
          <div className="td-scale-zero" style={{ left: at(0) }} />
          {s.daily_loss_cap_rs > 0 && <div className="td-mark loss" style={{ left: at(-s.daily_loss_cap_rs) }}><span>limit −{rs(s.daily_loss_cap_rs)}</span></div>}
          {target > 0 && <div className="td-mark goal" style={{ left: at(target) }}><span>goal {rs(target)}</span></div>}
          {lock.floor_rs != null && <div className="td-mark floor" style={{ left: at(lock.floor_rs) }}><span>kept {rs(lock.floor_rs)}</span></div>}
          <div className={`td-dot ${pnlCls(net)}`} style={{ left: at(net) }} title={`Now ${fmtRs(net)}`} />
          {lock.peak_rs > 0 && <div className="td-peak" style={{ left: at(lock.peak_rs) }} title={`Best today ${rs(lock.peak_rs)}`} />}
        </div>

        <div className="td-cards tabular">
          <div className="td-card"><span>Best today</span><strong>{rs(lock.peak_rs)}</strong></div>
          <div className="td-card"><span>Locked</span><strong>{lock.floor_rs == null ? "Not yet" : rs(lock.floor_rs)}</strong></div>
          <div className="td-card"><span>Can still risk</span><strong>{lock.risk_budget_rs == null ? "No limit" : rs(lock.risk_budget_rs)}</strong></div>
          <div className="td-card"><span>Charges (est.)</span><strong>{lock.charges_rs == null ? "—" : rs(lock.charges_rs)}</strong></div>
        </div>

        {lock.reason && <p className="td-reason">{lock.reason}</p>}
        {lock.halted && (
          <div className="td-actions">
            <button type="button" className="btn" disabled={busy} onClick={() => void resume()}>Resume trading today</button>
            <span className="td-muted">The locked amount stays. Falling back to it stops trading again.</span>
          </div>
        )}
      </div>

      <div className="td-grid">
        <div className="td-panel">
          <h3>Right now</h3>
          <ul className="td-list">
            <li><span>Signal position</span><strong>{P ? `${P.side} ${fmtRs(P.rs)}` : "None"}</strong></li>
            <li><span>Playbook position</span><strong>{prac ? `${prac.side} ${fmtRs(prac.rs)}` : "None"}</strong></li>
            <li><span>Trades closed today</span><strong>{todayRows ?? "—"}</strong></li>
            <li><span>P&L source</span><strong>{lock.source === "broker" ? "Angel account (all machines)" : "Paper book"}</strong></li>
          </ul>
          <button type="button" className="btn btn-sm" onClick={openTrade}>Open the chart and ticket</button>
        </div>

        <div className="td-panel">
          <h3>Real money</h3>
          <div className="td-modes" role="radiogroup" aria-label="Real money mode" data-testid="money-mode">
            {MODES.map((m) => (
              <button key={m.key} type="button" role="radio" aria-checked={mode === m.key} disabled={busy}
                className={`td-mode ${mode === m.key ? "on" : ""}`} onClick={() => void setMode(m.key)}>
                {m.label}
              </button>
            ))}
          </div>
          <p className="td-muted">{MODES.find((x) => x.key === mode)?.note}</p>
          <label className="td-field">
            <span>Trial size: lots per trade until a playbook is proven</span>
            <select value={trialLots} disabled={busy} data-testid="trial-lots"
              onChange={(e) => void setTrialLots(Number(e.target.value))}>
              {[1, 2, 3, 4].map((n) => <option key={n} value={n}>{n} lot{n > 1 ? "s" : ""}</option>)}
            </select>
          </label>
          <p className="td-muted" data-testid="trial-risk">
            {`Each lot risks about ₹1,100 at the 30-point stop, so ${trialLots} lot${trialLots > 1 ? "s risk" : " risks"} about ` +
              `${rs(1100 * trialLots)} per losing trade. Raise the daily loss cap to at least ${rs(1500 * trialLots)} or the ` +
              "day lock will cut the size. The lots chosen in the Angel switch must be at least this many."}
          </p>
          <p className="td-muted">
            1-year test at 1 lot: Learning about −₹12,000, Proven only ₹0 (no trade qualified), Every signal about
            −₹47,600. At 3–4 lots with caps raised to match: from about break-even to −₹60,000 a year, 3–14 days above
            +₹5,000, worst month about −₹9,000 to −₹12,000. No setting can promise a profit.
          </p>
          <h3>Day lock settings</h3>
          <label className="td-check td-switch">
            <input type="checkbox" role="switch" aria-checked={afterLock} checked={afterLock} disabled={busy}
              data-testid="after-lock-switch" onChange={(e) => void setAfterLock(e.target.checked)} />
            <span>
              <strong>Keep trading after profit is locked</strong>
              <em className="td-muted">
                {afterLock
                  ? "On: after the goal, new trades may risk only the profit above the kept amount."
                  : "Off: once the goal is reached, no new trades start today. Open trades stay protected."}
              </em>
            </span>
          </label>
          <label className="td-field">
            <span>Lock in this much once made (₹)</span>
            <input type="number" min={0} step={100} value={form.target_rs}
              onChange={(e) => setForm({ ...form, target_rs: Number(e.target.value) })} />
          </label>
          <label className="td-field">
            <span>Keep this share of profit above it (%)</span>
            <input type="number" min={0} max={100} step={5} value={Math.round(form.keep_frac_above * 100)}
              onChange={(e) => setForm({ ...form, keep_frac_above: Number(e.target.value) / 100 })} />
          </label>
          <label className="td-field">
            <span>Stop the day at this loss (₹)</span>
            <input type="number" min={0} step={100} value={form.daily_loss_cap_rs}
              onChange={(e) => setForm({ ...form, daily_loss_cap_rs: Number(e.target.value) })} />
          </label>
          <label className="td-field">
            <span>Stop real money for the month at this loss (₹)</span>
            <input type="number" min={0} step={500} value={form.month_loss_cap_rs ?? 0}
              onChange={(e) => setForm({ ...form, month_loss_cap_rs: Number(e.target.value) })} />
          </label>
          <label className="td-field">
            <span>Lock the month once it makes (₹)</span>
            <input type="number" min={0} step={500} value={form.month_target_rs ?? 0}
              onChange={(e) => setForm({ ...form, month_target_rs: Number(e.target.value) })} />
          </label>
          <label className="td-check">
            <input type="checkbox" checked={form.enabled} onChange={(e) => setForm({ ...form, enabled: e.target.checked })} />
            <span>Day lock on</span>
          </label>
          <div className="td-actions">
            <button type="button" className="btn" disabled={busy} onClick={() => void save()}>Save</button>
            {err && <span className="down">{err}</span>}
          </div>
          <p className="td-muted">
            Example: with ₹3,000 and 50%, reaching ₹4,000 keeps ₹3,500. If today falls back to the kept amount, every
            live position is closed and no new trades start. This protects most of a good day, but a fast move or a
            gap can close it a little below the kept amount, and no setting can promise a profit.
          </p>
        </div>

        <MonthPanel month={lock.month} edge={lock.edge} s={s} />

        <div className="td-panel">
          <h3>Today's log</h3>
          {lock.events.length === 0 ? (
            <p className="td-muted">Nothing yet.</p>
          ) : (
            <ul className="td-log">{lock.events.slice().reverse().map((e, i) => <li key={i}>{e}</li>)}</ul>
          )}
        </div>
      </div>
    </section>
  );
}
