import { describe, expect, it } from "vitest";
import { evaluateTicketGates, fmtRs, fmtSgn, isNoEdgeProbability } from "./gates";
import type { PortfolioExposure, ScalpPosition, ScalpReading, ScalpState } from "./types";

function baseReading(): ScalpReading {
  return {
    bar: "10:25",
    price: 25000,
    atr_pts: 12,
    regime: "UP",
    signal: "BUY CALL",
    best: "CALL",
    ev_best: 1.4,
    ev_rs_lot: 91,
    cost_pts: 2.0,
    cost_src: "live option chain",
    delta: 0.5,
    conviction: 68,
    next1: { p_up: 0.61, move_pts: 8 },
    sides: {
      CALL: { p_win: 0.58, ev: 1.4, exp_nifty_pts: 6.8 },
      PUT: { p_win: 0.42, ev: -2.1, exp_nifty_pts: -0.2 },
    },
    setup: { hold: 10, target_pts: 36, stop_pts: 20 },
    quote: { ok: true, bid: 180, ask: 181, spread_pts: 1.0 },
  };
}

function baseState(): ScalpState {
  return {
    status: "ready",
    open: true,
    trail: true,
    manual_cooldown_s: 0,
    config_id: "s1-v3",
    history_days: 1200,
    signal: baseReading(),
    live: baseReading(),
    position: null,
    feed_gate: { ok: true },
    model: { ok: true, gate: { ok: false, why: "shadow" } },
  };
}

function basePortfolio(): PortfolioExposure {
  return {
    capital: 100000,
    lot_size: 65,
    ledger_ok: true,
    net_today_rs: -400,
    open_risk_rs: 0,
    option_prem_rs: 0,
    call_exposure_count: 0,
    put_exposure_count: 0,
    books: {},
  };
}

describe("Ticket Gate Checklist & Edge Honesty", () => {
  it("enables manual arming only when all 5 pre-trade gates and model readiness pass", () => {
    const D = baseState();
    const R = baseReading();
    const port = basePortfolio();
    const res = evaluateTicketGates(D, R, null, port);
    expect(res.canArm).toBe(true);
    expect(res.list.every((g) => g.ok)).toBe(true);
  });

  it("locks arming outside session hours, on stale feeds, wide spreads, cooldown, or open position", () => {
    const R = baseReading();
    const port = basePortfolio();

    // Closed session
    expect(evaluateTicketGates({ ...baseState(), open: false }, R, null, port).canArm).toBe(false);

    // Stale feed
    expect(
      evaluateTicketGates({ ...baseState(), feed_gate: { ok: false, reasons: ["NSE stale"] } }, R, null, port).canArm,
    ).toBe(false);

    // Rejected option spread
    expect(
      evaluateTicketGates(baseState(), { ...R, quote: { ok: false, reason: "wide spread" } }, null, port).canArm,
    ).toBe(false);

    // Cooldown active
    const cdRes = evaluateTicketGates({ ...baseState(), manual_cooldown_s: 42 }, R, null, port);
    expect(cdRes.canArm).toBe(false);
    expect(cdRes.list[4].label).toContain("42s");

    // Position already open
    const openPos = { side: "CALL", kind: "manual", entry: 25000 } as ScalpPosition;
    expect(evaluateTicketGates(baseState(), R, openPos, port).canArm).toBe(false);
  });

  it("locks arming fail-closed when cross-book ledger is unreadable or 2% daily loss cap is hit", () => {
    const D = baseState();
    const R = baseReading();
    expect(evaluateTicketGates(D, R, null, { ...basePortfolio(), ledger_ok: false }).canArm).toBe(false);
    expect(evaluateTicketGates(D, R, null, { ...basePortfolio(), net_today_rs: -2000 }).canArm).toBe(false);
  });

  it("labels ~50/50 probabilities as No edge and formats Indian rupee P&L cleanly", () => {
    expect(isNoEdgeProbability(50)).toBe(true);
    expect(isNoEdgeProbability(52)).toBe(true);
    expect(isNoEdgeProbability(60)).toBe(false);
    expect(fmtRs(1250)).toBe("+₹1,250");
    expect(fmtRs(-450)).toBe("−₹450");
    expect(fmtSgn(1.37, 1)).toBe("+1.4");
  });
});
