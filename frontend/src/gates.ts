import type { PortfolioExposure, ScalpPosition, ScalpReading, ScalpState } from "./types";

export function fmtRs(n: number | null | undefined): string {
  if (n === null || n === undefined || Number.isNaN(Number(n))) return "—";
  const v = Math.round(Number(n));
  const abs = Math.abs(v).toLocaleString("en-IN");
  return (v > 0 ? "+₹" : v < 0 ? "−₹" : "₹") + abs;
}

export function fmtSgn(n: number | null | undefined, dec = 1): string {
  if (n === null || n === undefined || Number.isNaN(Number(n))) return "—";
  const v = Number(n);
  return (v > 0 ? "+" : "") + v.toFixed(dec);
}

export function pnlCls(n: number | null | undefined): string {
  if (!n) return "mut";
  return n > 0 ? "up" : n < 0 ? "down" : "mut";
}

export function isNoEdgeProbability(probPct: number, bandPct = 2): boolean {
  return Math.abs(probPct - 50) <= bandPct;
}

export interface GateCheckResult {
  list: Array<{ label: string; ok: boolean }>;
  canArm: boolean;
  sessionOk: boolean;
  feedOk: boolean;
  quoteOk: boolean;
  riskOk: boolean;
  cd: number;
}

export function evaluateTicketGates(
  D: ScalpState | null | undefined,
  R: ScalpReading | null | undefined,
  P: ScalpPosition | null | undefined,
  port: PortfolioExposure | null | undefined,
): GateCheckResult {
  const sessionOk = Boolean(D?.open);
  const feedOk = sessionOk && !(D?.feed_gate && !D.feed_gate.ok);
  const quoteOk = sessionOk && Boolean(R && (!R.quote || R.quote.ok));
  const cap = port?.capital || 100000;
  const riskOk =
    port?.ledger_ok !== false &&
    (port?.net_today_rs === undefined || port.net_today_rs > -cap * 0.02);
  const cd = D?.manual_cooldown_s || 0;
  const cdOk = cd <= 0;
  const list: Array<{ label: string; ok: boolean }> = [
    { label: "Session 09:20–15:10", ok: sessionOk },
    { label: "Feeds Fresh", ok: feedOk },
    { label: "Quote & Spread", ok: quoteOk },
    { label: "Shared Risk", ok: riskOk },
    { label: cd > 0 ? `Cooldown ${cd}s` : "No Cooldown", ok: cdOk },
  ];
  const modelOk = Boolean(D?.model?.ok);
  const canArm = !P && modelOk && list.every((g) => g.ok);
  return { list, canArm, sessionOk, feedOk, quoteOk, riskOk, cd };
}
