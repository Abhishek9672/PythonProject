import { describe, expect, it } from "vitest";
import {
  evaluateTicketGates,
  fmtRs,
  fmtSgn,
  isInteractiveShortcutTarget,
  isNoEdgeProbability,
  shouldIgnoreGlobalShortcut,
} from "./gates";
import type { ScalpState, ServerTicketGates } from "./types";

function serverGates(overrides: Partial<ServerTicketGates> = {}): ServerTicketGates {
  return {
    gates: [
      { id: "session", label: "Session 09:20–15:10", ok: true, blocks_manual: true, reason: "09:20–15:10 IST active" },
      { id: "feeds", label: "Feeds Fresh", ok: true, blocks_manual: true, reason: "Spot, chain & flow fresh" },
      { id: "quote", label: "Quote & Spread", ok: true, blocks_manual: true, reason: "Spread 1.0p ok" },
      { id: "risk_budget", label: "Shared Risk Budget", ok: true, blocks_manual: true, reason: "Within daily & open risk caps" },
      { id: "kill_rules", label: "Kill Rules & Locks", ok: true, blocks_manual: true, reason: "No kill rule triggered" },
      { id: "cooldown", label: "No Cooldown", ok: true, blocks_manual: true, reason: "No cooldown & flat book" },
      { id: "edge_quality", label: "Profit Side & Edge", ok: true, blocks_manual: true, reason: "Profit side CALL: live EV +1.40p vs +0.50p" },
      { id: "drift", label: "Drift Monitor", ok: true, blocks_manual: true, reason: "Within bounds" },
    ],
    can_arm: true,
    can_arm_call: true,
    can_arm_put: true,
    call_reason: "",
    put_reason: "",
    block_reason: "",
    session_ok: true,
    feed_ok: true,
    cooldown_s: 0,
    ...overrides,
  };
}

function baseState(tg?: ServerTicketGates): ScalpState {
  return {
    status: "ready",
    open: true,
    trail: true,
    manual_cooldown_s: 0,
    config_id: "s1-v3",
    history_days: 1200,
    signal: null,
    live: null,
    position: null,
    ticket_gates: tg,
  };
}

describe("Server-Authoritative Ticket Gate Projection & Edge Honesty", () => {
  it("defaults fail-closed before server ticket_gates snapshot arrives", () => {
    const res = evaluateTicketGates(baseState(undefined));
    expect(res.canArm).toBe(false);
    expect(res.canArmCall).toBe(false);
    expect(res.canArmPut).toBe(false);
    expect(res.list).toHaveLength(0);
    expect(res.blockReason).toContain("Waiting");
  });

  it("projects all 8 server-evaluated gates and per-side arming flags without client math", () => {
    const res = evaluateTicketGates(baseState(serverGates()));
    expect(res.canArm).toBe(true);
    expect(res.canArmCall).toBe(true);
    expect(res.canArmPut).toBe(true);
    expect(res.list).toHaveLength(8);
    expect(res.list.map((g) => g.id)).toEqual([
      "session",
      "feeds",
      "quote",
      "risk_budget",
      "kill_rules",
      "cooldown",
      "edge_quality",
      "drift",
    ]);
  });

  it("reflects per-side directional or spread blocks directly from server reasons", () => {
    const res = evaluateTicketGates(
      baseState(
        serverGates({
          can_arm: true,
          can_arm_call: false,
          can_arm_put: true,
          call_reason: "directional concentration: already holding 2 CALL position(s) across books",
          put_reason: "",
        }),
      ),
    );
    expect(res.canArm).toBe(true);
    expect(res.canArmCall).toBe(false);
    expect(res.canArmPut).toBe(true);
    expect(res.callReason).toContain("directional concentration");
  });

  it("labels ~50/50 probabilities as No edge and formats Indian rupee P&L cleanly", () => {
    expect(isNoEdgeProbability(50)).toBe(true);
    expect(isNoEdgeProbability(52)).toBe(true);
    expect(isNoEdgeProbability(60)).toBe(false);
    expect(fmtRs(1250)).toBe("+₹1,250");
    expect(fmtRs(-450)).toBe("−₹450");
    expect(fmtSgn(1.37, 1)).toBe("+1.4");
  });

  it("ignores global shortcuts when Cmd/Ctrl/Alt modifiers or form controls are active", () => {
    expect(shouldIgnoreGlobalShortcut({ metaKey: true })).toBe(true);
    expect(shouldIgnoreGlobalShortcut({ ctrlKey: true })).toBe(true);
    expect(shouldIgnoreGlobalShortcut({ altKey: true })).toBe(true);
    expect(shouldIgnoreGlobalShortcut({ target: { tagName: "INPUT" } })).toBe(true);
    expect(shouldIgnoreGlobalShortcut({ target: { tagName: "SELECT" } })).toBe(true);
    expect(shouldIgnoreGlobalShortcut({ target: { isContentEditable: true } })).toBe(true);
    expect(shouldIgnoreGlobalShortcut({ target: { tagName: "DIV" } })).toBe(false);
    expect(isInteractiveShortcutTarget({ target: { tagName: "BUTTON" } })).toBe(true);
    expect(isInteractiveShortcutTarget({ target: { tagName: "A" } })).toBe(true);
    expect(isInteractiveShortcutTarget({ target: { tagName: "DIV" } })).toBe(false);
  });
});
