import { useEffect, useState } from "react";
import { createPortal } from "react-dom";
import { postJson } from "../api";
import type { AngelExecutionStatus } from "../types";

interface AngelModeSwitchProps {
  execStatus: AngelExecutionStatus | undefined;
  isLiveBackend: boolean;
  paperLots: number;
  token: string;
  onUpdated: (note?: string) => void;
}

export function AngelModeSwitch({
  execStatus,
  isLiveBackend,
  paperLots,
  token,
  onUpdated,
}: AngelModeSwitchProps) {
  const activeMode: "paper" | "angel_live" =
    execStatus?.mode === "angel_live" || (!execStatus?.mode && isLiveBackend) ? "angel_live" : "paper";

  const [modalOpen, setModalOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null);

  const [apiKey, setApiKey] = useState("");
  const [clientCode, setClientCode] = useState("");
  const [pin, setPin] = useState("");
  const [totpSecret, setTotpSecret] = useState("");
  const [staticIp, setStaticIp] = useState(execStatus?.static_ip || "");
  const [liveLots, setLiveLots] = useState<number>(execStatus?.live_lots || 5);
  const [mirrorPractice, setMirrorPractice] = useState<boolean>(execStatus?.mirror_practice ?? true);
  const [confirmReal, setConfirmReal] = useState<boolean>(false);
  // The forward-test evidence gate is skipped only when this is ticked, for today only.
  const [skipEvidence, setSkipEvidence] = useState<boolean>(false);
  const evidence = execStatus?.live_evidence;
  const learner = execStatus?.playbook_learning;
  const [showCreds, setShowCreds] = useState<boolean>(!execStatus?.configured);
  const [seenAutoErr, setSeenAutoErr] = useState<string>("");

  useEffect(() => {
    if (execStatus?.live_lots) setLiveLots(execStatus.live_lots);
    if (execStatus?.mirror_practice !== undefined) setMirrorPractice(execStatus.mirror_practice);
    if (execStatus?.static_ip && !staticIp) setStaticIp(execStatus.static_ip);
    if (!execStatus?.configured) setShowCreds(true);
  }, [execStatus?.configured, execStatus?.live_lots, execStatus?.mirror_practice, execStatus?.static_ip, staticIp]);

  useEffect(() => {
    const err = execStatus?.last_error || "";
    if (err && activeMode !== "angel_live" && err !== seenAutoErr) {
      setSeenAutoErr(err);
      setMsg({ ok: false, text: err });
      setModalOpen(true);
    }
  }, [execStatus?.last_error, activeMode, seenAutoErr]);

  const switchSimpleMode = async (target: "paper") => {
    if (!token || busy || execStatus?.mode === target) return;
    setBusy(true);
    setMsg(null);
    try {
      const { status, data } = await postJson<{ ok?: boolean; note?: string; error?: string }>(
        "/api/angel/mode",
        { mode: target, live_lots: liveLots, mirror_practice: mirrorPractice },
        token,
      );
      if (status === 200) {
        onUpdated(data.note || `Switched to ${target.toUpperCase()}`);
      } else {
        onUpdated(data.error || "Mode switch blocked");
      }
    } finally {
      setBusy(false);
    }
  };

  const handleTestLogin = async () => {
    if (!token || busy) return;
    setBusy(true);
    setMsg(null);
    try {
      const { status, data } = await postJson<{
        ok?: boolean;
        message?: string;
        error?: string;
        available_cash_rs?: number | null;
      }>(
        "/api/angel/test",
        {
          api_key: apiKey || undefined,
          client_code: clientCode || undefined,
          pin: pin || undefined,
          totp_secret: totpSecret || undefined,
          static_ip: staticIp || undefined,
        },
        token,
      );
      if (status === 200 && data.ok) {
        const cashTxt =
          data.available_cash_rs != null
            ? ` · Available Cash ₹${Math.round(data.available_cash_rs).toLocaleString("en-IN")}`
            : "";
        setMsg({ ok: true, text: `${data.message || "SmartAPI TOTP login verified"}${cashTxt}` });
        setApiKey("");
        setPin("");
        setTotpSecret("");
        setShowCreds(false);
        onUpdated("Angel One SmartAPI session verified");
      } else {
        setMsg({ ok: false, text: data.error || "Angel One login failed" });
      }
    } finally {
      setBusy(false);
    }
  };

  const handleActivateAngelLive = async () => {
    if (!token || busy) return;
    if (!confirmReal) {
      setMsg({ ok: false, text: "Check the real-order confirmation box below before activating Angel One Live." });
      return;
    }
    setBusy(true);
    setMsg(null);
    try {
      if (apiKey || clientCode || pin || totpSecret) {
        const saveRes = await postJson<{ ok?: boolean; error?: string }>(
          "/api/angel/test",
          {
            api_key: apiKey || undefined,
            client_code: clientCode || undefined,
            pin: pin || undefined,
            totp_secret: totpSecret || undefined,
            static_ip: staticIp || undefined,
          },
          token,
        );
        if (saveRes.status !== 200) {
          setMsg({ ok: false, text: saveRes.data.error || "Angel One SmartAPI login failed" });
          return;
        }
      }
      const { status, data } = await postJson<{ ok?: boolean; note?: string; error?: string }>(
        "/api/angel/mode",
        {
          mode: "angel_live",
          live_lots: liveLots,
          mirror_practice: mirrorPractice,
          confirm_live: true,
          allow_pilot_override: skipEvidence,
        },
        token,
      );
      if (status === 200 && data.ok) {
        setModalOpen(false);
        onUpdated(data.note || "Angel One Live mode activated");
      } else {
        setMsg({ ok: false, text: data.error || "Could not activate Angel One Live" });
      }
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <div className="exec-mode-seg" data-testid="execution-mode-badge" role="group" aria-label="Execution Mode Switch">
        <button
          type="button"
          className={`exec-seg-btn paper ${activeMode === "paper" ? "on" : ""}`}
          disabled={busy}
          onClick={() => void switchSimpleMode("paper")}
          title={`Paper Mode: Unified ${paperLots}-lot Paper Money + Hit & Try Playbooks (no real money)`}
        >
          🧪 Paper ({paperLots}L)
        </button>
        <button
          type="button"
          className={`exec-seg-btn live ${activeMode === "angel_live" ? "on" : ""}`}
          disabled={busy}
          onClick={() => {
            setMsg(null);
            setModalOpen(true);
          }}
          title="Real NFO INTRADAY orders on Angel One via SmartAPI"
        >
          ⚡ Angel One {activeMode === "angel_live" ? `LIVE (${execStatus?.live_lots || 1}L)` : "Real"}
        </button>
        <button
          type="button"
          className="exec-seg-gear"
          onClick={() => {
            setMsg(null);
            setModalOpen(true);
          }}
          title="Configure & Test Angel One SmartAPI (API Key, Client ID, PIN, TOTP)"
        >
          ⚙
        </button>
      </div>

      {modalOpen &&
        typeof document !== "undefined" &&
        createPortal(
          <div className="angel-modal-backdrop" onClick={() => !busy && setModalOpen(false)}>
          <div className="angel-modal tabular" onClick={(e) => e.stopPropagation()}>
            <div className="angel-modal-hdr">
              <div>
                <div className="sec-title" style={{ fontSize: 15 }}>
                  ⚡ Angel One SmartAPI · Paper + Real NFO Execution
                </div>
                <div className="sec-sub">
                  SmartConnect + pyotp TOTP Session → NFO INTRADAY Orders + Exchange STOPLOSS_LIMIT (SL-L)
                </div>
              </div>
              <button type="button" className="btn" onClick={() => setModalOpen(false)} disabled={busy}>
                ✕
              </button>
            </div>

            <div className="angel-modal-body">
              <div className={`angel-status-banner ${execStatus?.angel_verified ? "ok" : "warn"}`}>
                <div>
                  <strong>
                    {execStatus?.angel_verified
                      ? `✓ Connected (${execStatus.client_code_masked || "SmartAPI"})`
                      : execStatus?.configured
                        ? `Keys saved (${execStatus.client_code_masked || "unverified"}) · Click Test Login`
                        : "Angel One SmartAPI keys not configured yet"}
                  </strong>
                  {execStatus?.available_cash_rs != null && (
                    <span style={{ marginLeft: 8 }}>
                      · Margin ₹{Math.round(execStatus.available_cash_rs).toLocaleString("en-IN")}
                    </span>
                  )}
                </div>
                <button
                  type="button"
                  className="btn"
                  style={{ padding: "4px 10px", fontSize: 11.5 }}
                  onClick={() => setShowCreds((v) => !v)}
                >
                  {showCreds ? "Hide Keys" : "Edit Keys"}
                </button>
              </div>

              {showCreds && (
                <div className="angel-creds-grid">
                  <label>
                    <span>SmartAPI Key (<code>ANGEL_API_KEY</code>)</span>
                    <input
                      type="password"
                      placeholder={execStatus?.configured ? "•••••••• (saved in .env)" : "From smartapi.angelbroking.com"}
                      value={apiKey}
                      onChange={(e) => setApiKey(e.target.value)}
                    />
                  </label>
                  <label>
                    <span>Client ID (<code>ANGEL_CLIENT_CODE</code>)</span>
                    <input
                      type="text"
                      placeholder={execStatus?.client_code_masked || "e.g. A123456"}
                      value={clientCode}
                      onChange={(e) => setClientCode(e.target.value)}
                    />
                  </label>
                  <label>
                    <span>4-Digit Login PIN (<code>ANGEL_PIN</code>)</span>
                    <input
                      type="password"
                      placeholder={execStatus?.configured ? "•••• (saved)" : "4-digit trading PIN"}
                      value={pin}
                      onChange={(e) => setPin(e.target.value)}
                    />
                  </label>
                  <label>
                    <span>TOTP Secret (<code>ANGEL_TOTP_SECRET</code>)</span>
                    <input
                      type="password"
                      placeholder={execStatus?.configured ? "•••••••• (saved)" : "Base32 TOTP secret (not 6-digit code)"}
                      value={totpSecret}
                      onChange={(e) => setTotpSecret(e.target.value)}
                    />
                  </label>
                  <label style={{ gridColumn: "1 / -1" }}>
                    <span>Registered Static IP (<code>ANGEL_STATIC_IP</code> · enter <code>any</code> for any location)</span>
                    <input
                      type="text"
                      placeholder="Static IP(s) comma-separated, or 'any' to open from anywhere"
                      value={staticIp}
                      onChange={(e) => setStaticIp(e.target.value)}
                    />
                  </label>
                  <div style={{ gridColumn: "1 / -1", display: "flex", justifyContent: "flex-end" }}>
                    <button type="button" className="btn" disabled={busy} onClick={() => void handleTestLogin()}>
                      {busy ? "Testing SmartConnect…" : "🔌 Save & Test SmartAPI Login (TOTP)"}
                    </button>
                  </div>
                </div>
              )}

              <div className="angel-live-opts">
                <div className="angel-lot-row">
                  <div>
                    <div style={{ fontWeight: 750, fontSize: 12.5 }}>Real Angel One Lot Cap per Trade</div>
                    <div className="mut" style={{ fontSize: 11.5 }}>
                      Upper cap only ({liveLots} × 65 = {liveLots * 65} qty) - actual size comes from your Angel cash and risk limits
                    </div>
                  </div>
                  <div className="seg">
                    {[1, 2, 3, 5].map((n) => (
                      <button key={n} type="button" className={liveLots === n ? "on" : ""} onClick={() => setLiveLots(n)}>
                        {n}L
                      </button>
                    ))}
                  </div>
                </div>

                <label className="angel-chk">
                  <input
                    type="checkbox"
                    checked={mirrorPractice}
                    onChange={(e) => setMirrorPractice(e.target.checked)}
                  />
                  <span>
                    <strong>Paper + Real Auto-Trades ({liveLots}L Profit Learner):</strong> Route Thu/Fri 8-Playbook setups (
                    <code>momentum_impulse</code>, confirmed breakouts) as real <code>INTRADAY</code> orders with resting{" "}
                    <code>STOPLOSS_LIMIT</code> + 1-position mutex + +8.5p profit shield while Paper Lab keeps learning
                  </span>
                </label>

                {learner && Object.keys(learner.playbooks || {}).length > 0 && (
                  <div
                    className="mut"
                    style={{
                      fontSize: 11.2,
                      padding: "7px 10px",
                      borderRadius: 8,
                      border: "1px solid var(--border)",
                    }}
                  >
                    <strong>1-Lot Expectancy Learner ({learner.trades_analyzed} tr):</strong>{" "}
                    {Object.entries(learner.playbooks).map(([k, st], idx) => (
                      <span key={k}>
                        {idx > 0 ? " · " : ""}
                        <code>{k}</code>{" "}
                        <strong>
                          {st.state.toUpperCase()} ({st.avg_rs_1lot >= 0 ? "+" : ""}₹{st.avg_rs_1lot}/lot, {st.win_pct}% win)
                        </strong>
                      </span>
                    ))}
                    {learner.midday?.guarded ? " · 12:00–13:45 RANGE chop guarded" : ""}
                  </div>
                )}

                {evidence && (
                  <div
                    data-testid="live-evidence"
                    className="mut"
                    style={{
                      fontSize: 11.5,
                      padding: "8px 10px",
                      borderRadius: 8,
                      border: `1px solid ${evidence.ok ? "var(--border)" : "var(--warn)"}`,
                    }}
                  >
                    <strong>{evidence.ok ? "Forward edge check passed" : "Pilot Advisory (s1-v11 forward test)"}</strong>
                    {evidence.why ? `: ${evidence.why}` : ""}
                  </div>
                )}

                <label className="angel-chk warn-chk">
                  <input
                    type="checkbox"
                    checked={confirmReal}
                    onChange={(e) => setConfirmReal(e.target.checked)}
                  />
                  <span>
                    I confirm routing <strong>REAL MONEY</strong> NIFTY option orders (<code>exchange=&quot;NFO&quot;</code>,{" "}
                    <code>producttype=&quot;INTRADAY&quot;</code>) to my Angel One account.
                  </span>
                </label>
                {evidence && !evidence.ok && (
                  <label className="angel-chk warn-chk" data-testid="skip-evidence">
                    <input
                      type="checkbox"
                      checked={skipEvidence}
                      onChange={(e) => setSkipEvidence(e.target.checked)}
                    />
                    <span>
                      Trade live today even though the strategy has <strong>not proven an edge</strong> yet. This lasts
                      for today only; the day profit lock and loss cap still apply.
                    </span>
                  </label>
                )}
              </div>

              {msg && (
                <div className={`why-note ${msg.ok ? "up" : "down"}`} style={{ fontWeight: 650 }}>
                  {msg.text}
                </div>
              )}

              <div className="angel-modal-actions">
                {activeMode === "angel_live" ? (
                  <button
                    type="button"
                    className="btn warn-btn"
                    disabled={busy}
                    onClick={() => {
                      setModalOpen(false);
                      void switchSimpleMode("paper");
                    }}
                  >
                    Switch Back to Simulated Paper Only
                  </button>
                ) : (
                  <button type="button" className="btn" disabled={busy} onClick={() => setModalOpen(false)}>
                    Keep Paper Mode
                  </button>
                )}
                <button
                  type="button"
                  className="btn put-btn"
                  disabled={busy}
                  onClick={() => void handleActivateAngelLive()}
                >
                  {busy ? "Connecting SmartAPI…" : `⚡ Activate Angel One Live (${liveLots}L Max)`}
                </button>
              </div>
            </div>
          </div>
        </div>,
        document.body,
      )}
    </>
  );
}
