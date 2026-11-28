import type { ScalpState, ServerTicketGateItem } from "./types";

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

export function shouldIgnoreGlobalShortcut(ev: {
  metaKey?: boolean;
  ctrlKey?: boolean;
  altKey?: boolean;
  target?: unknown;
}): boolean {
  if (ev.metaKey || ev.ctrlKey || ev.altKey) return true;
  const t = ev.target as { tagName?: string; isContentEditable?: boolean } | null | undefined;
  if (!t) return false;
  if (t.isContentEditable) return true;
  const tag = (t.tagName || "").toUpperCase();
  return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
}

export function isInteractiveShortcutTarget(ev: { target?: unknown }): boolean {
  const t = ev.target as { tagName?: string } | null | undefined;
  const tag = (t?.tagName || "").toUpperCase();
  return tag === "BUTTON" || tag === "A" || tag === "SUMMARY";
}

export interface GateCheckResult {
  list: ServerTicketGateItem[];
  canArm: boolean;
  canArmCall: boolean;
  canArmPut: boolean;
  sessionOk: boolean;
  feedOk: boolean;
  cd: number;
  blockReason: string;
  callReason: string;
  putReason: string;
}

/**
 * Pure presentation projection of the backend-authoritative `D.ticket_gates` payload.
 * Never recomputes risk thresholds or hardcodes capital/percentages in the browser;
 * defaults fail-closed while the initial server snapshot is loading.
 */
export function evaluateTicketGates(D: ScalpState | null | undefined): GateCheckResult {
  const tg = D?.ticket_gates;
  if (!tg) {
    return {
      list: [],
      canArm: false,
      canArmCall: false,
      canArmPut: false,
      sessionOk: false,
      feedOk: false,
      cd: D?.manual_cooldown_s || 0,
      blockReason: "Waiting for server gate snapshot…",
      callReason: "Waiting for server gate snapshot…",
      putReason: "Waiting for server gate snapshot…",
    };
  }
  return {
    list: tg.gates || [],
    canArm: Boolean(tg.can_arm),
    canArmCall: Boolean(tg.can_arm_call),
    canArmPut: Boolean(tg.can_arm_put),
    sessionOk: Boolean(tg.session_ok),
    feedOk: Boolean(tg.feed_ok),
    cd: Number(tg.cooldown_s || 0),
    blockReason: tg.block_reason || "",
    callReason: tg.call_reason || "",
    putReason: tg.put_reason || "",
  };
}
