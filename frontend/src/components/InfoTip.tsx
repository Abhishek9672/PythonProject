import { useEffect, useRef } from "react";
import type { ScalpPosition } from "../types";

export function InfoTip({ text }: { text: string }) {
  return (
    <span className="info-tip" title={text} aria-label={text} tabIndex={0}>
      ?
    </span>
  );
}

function playAlertTone(kind: "entry" | "exit" | "trail" | "reversal") {
  if (typeof window === "undefined") return;
  const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
  if (!AudioCtx) return;
  try {
    const ctx = new AudioCtx();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.connect(gain);
    gain.connect(ctx.destination);
    const freqs: Record<typeof kind, [number, number]> = {
      entry: [587.33, 880],
      trail: [659.25, 987.77],
      exit: [523.25, 392],
      reversal: [440, 311.13],
    };
    const [f1, f2] = freqs[kind];
    osc.frequency.setValueAtTime(f1, ctx.currentTime);
    osc.frequency.setValueAtTime(f2, ctx.currentTime + 0.11);
    gain.gain.setValueAtTime(0.08, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.28);
    osc.start();
    osc.stop(ctx.currentTime + 0.29);
    window.setTimeout(() => void ctx.close().catch(() => {}), 450);
  } catch {
    // Ignore autoplay restrictions
  }
}

function sendBrowserAlert(title: string, body: string) {
  if (typeof window === "undefined" || !("Notification" in window)) return;
  if (window.Notification.permission === "granted") {
    try {
      new window.Notification(title, { body });
    } catch {
      // Ignore notification errors in headless environments
    }
  }
}

export function useTradeAlerts(
  P: ScalpPosition | null,
  enabled: boolean,
  onAlertToast: (msg: string) => void,
) {
  const prevRef = useRef<{
    openKey: string | null;
    trailed: boolean;
    revWarned: boolean;
    side?: string;
  }>({ openKey: null, trailed: false, revWarned: false });

  useEffect(() => {
    const prev = prevRef.current;
    const curKey = P ? `${P.side}:${P.entry_time}` : null;
    const curTrailed = Boolean(P && (P.trailed || P.scaled_trailed || P.rupee_trailed));
    const curRevCount = P?.reversal?.flipped_count ?? 0;

    if (!prev.openKey && curKey && P) {
      if (enabled) {
        const msg = `Opened ${P.side} × ${P.lots}L @ ${P.entry}`;
        playAlertTone("entry");
        sendBrowserAlert("NIFTY 50 · Scalp Opened", msg);
        onAlertToast(`🔔 ${msg}`);
      }
      prevRef.current = { openKey: curKey, trailed: curTrailed, revWarned: curRevCount >= 2, side: P.side };
      return;
    }

    if (prev.openKey && !curKey) {
      if (enabled) {
        const msg = `${prev.side || "Scalp"} position closed`;
        playAlertTone("exit");
        sendBrowserAlert("NIFTY 50 · Scalp Closed", msg);
      }
      prevRef.current = { openKey: null, trailed: false, revWarned: false };
      return;
    }

    if (P && curKey === prev.openKey) {
      if (!prev.trailed && curTrailed && enabled) {
        const msg = `Trail armed on ${P.side} (stop ${P.stop})`;
        playAlertTone("trail");
        sendBrowserAlert("NIFTY 50 · Profit Trail Armed", msg);
        onAlertToast(`🔒 ${msg}`);
      }
      if (!prev.revWarned && curRevCount >= 2 && enabled) {
        const msg = `Reversal warning: ${curRevCount} of 3 signals flipped on ${P.side}`;
        playAlertTone("reversal");
        sendBrowserAlert("NIFTY 50 · Reversal Risk", msg);
        onAlertToast(`⚠ ${msg}`);
      }
      prevRef.current = {
        openKey: curKey,
        trailed: curTrailed,
        revWarned: prev.revWarned || curRevCount >= 2,
        side: P.side,
      };
    }
  }, [P, enabled, onAlertToast]);
}
