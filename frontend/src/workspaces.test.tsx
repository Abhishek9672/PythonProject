import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { AngelModeSwitch } from "./components/AngelModeSwitch";
import { ContextFilterCard } from "./components/ContextFilterCard";
import { RiskStrip } from "./components/RiskStrip";
import { ScalpTicket } from "./components/ScalpTicket";
import { evaluateTicketGates } from "./gates";
import type { DashState, HealthData, LakehouseData, PortfolioExposure, ScalpPosition, ScalpState } from "./types";
import { OptionsWorkspace } from "./workspaces/OptionsWorkspace";
import { QuantWorkspace } from "./workspaces/QuantWorkspace";
import { SwingWorkspace } from "./workspaces/SwingWorkspace";
import { TradeWorkspace } from "./workspaces/TradeWorkspace";

const samplePortfolio: PortfolioExposure = {
  capital: 100000,
  lot_size: 65,
  portfolio_equity_rs: 101850,
  all_time_realised_rs: 1850,
  realised_today_rs: -1600,
  unrealised_rs: -100,
  net_today_rs: -1700,
  open_risk_rs: 1500,
  reserved_risk_rs: 500,
  reservations_count: 1,
  option_prem_rs: 12000,
  used_rs: 32000,
  net_beta_rs: 14000,
  net_beta_pct: 14,
  call_exposure_count: 1,
  put_exposure_count: 0,
  ledger_ok: true,
  ledger_errors: [],
  books: {
    scalp: {
      execution: true,
      open_count: 1,
      open_risk_rs: 1500,
      used_rs: 12000,
      realised_today_rs: -1600,
      unrealised_rs: -100,
    },
    practice: {
      execution: false,
      open_count: 0,
      open_risk_rs: 0,
      used_rs: 0,
      realised_today_rs: 420,
      unrealised_rs: 0,
    },
  },
  limits: {
    daily_loss_pct: 2,
    daily_loss_cap_rs: 2000,
    max_open_risk_pct: 5,
    max_open_risk_rs: 5000,
    max_option_prem_pct: 35,
    max_option_prem_rs: 35000,
  },
};

describe("Nordic Command Rail Workspace & Risk Strip Components", () => {
  it("renders RiskStrip unified equity (vs initial & vs today) and flags >75% daily loss cap usage", () => {
    const html = renderToStaticMarkup(
      <RiskStrip port={samplePortfolio} sharedEq={101850} cap={100000} />,
    );
    expect(html).toContain("Portfolio Equity");
    expect(html).toContain("₹1,01,850");
    expect(html).toContain("vs Capital: +₹1,850");
    expect(html).toContain("vs Day Open: −₹1,700");
    expect(html).toContain("85% used");
    expect(html).toContain("background:var(--down)");
    expect(html).toContain("30% reserved");
    expect(html).toContain("34% of cap");
  });

  it("renders OptionsWorkspace after-hours snapshot, Max Pain, OI walls, Greeks, and 30m No-edge honesty", () => {
    const scalp: ScalpState = {
      status: "ready",
      open: false,
      trail: true,
      manual_cooldown_s: 0,
      config_id: "s1-test",
      history_days: 900,
      signal: null,
      live: {
        bar: "15:29",
        price: 25110,
        atr_pts: 10.5,
        signal: "WAIT",
        best: "CALL",
        ev_best: 1.5,
        ev_rs_lot: 98,
        cost_pts: 1.2,
        cost_src: "NSE",
        regime: "UP",
        delta: 0.52,
        conviction: 62,
        next1: { p_up: 0.61, move_pts: 8.5 },
        sides: {
          CALL: { p_win: 0.58, ev: 1.5, exp_nifty_pts: 5.2 },
          PUT: { p_win: 0.34, ev: -2.1, exp_nifty_pts: -1.8 },
        },
        setup: { hold: 15, target_pts: 24, stop_pts: 14 },
        why: ["Above VWAP"],
      },
      position: null,
      chain: {
        atm: 25100,
        max_pain: 25100,
        straddle: 260,
        call_wall: 25300,
        put_wall: 24900,
        near_call_oi_chg: 120000,
        near_put_oi_chg: 280000,
        pcr: 1.24,
        atm_iv: 13.2,
        date: "2026-11-27",
        time: "15:29:00",
        cached: true,
        greeks: {
          CALL: { signed_delta: "+0.52", gamma: "0.0018", theta_hr: "-4.2", vega: "9.1" },
        },
        ladder: [
          { strike: 25050, ce_oi: 120000, ce_ltp: 168.4, pe_ltp: 98.2, pe_oi: 185000 },
          { strike: 25100, ce_oi: 210000, ce_ltp: 139.5, pe_ltp: 121.0, pe_oi: 205000 },
        ],
      },
    };
    const gates = evaluateTicketGates(scalp);
    const html = renderToStaticMarkup(
      <OptionsWorkspace
        D={scalp}
        S={{ option: { prob: 0.51, lean: "CALL", verdict: "NO TRADE", strength: "Coin-flip regime" } }}
        gates={gates}
        pos30Act={async () => {}}
      />,
    );
    expect(html).toContain("Last Session Option-Chain Snapshot");
    expect(html).toContain("Put writers building support");
    expect(html).toContain("25100");
    expect(html).toContain("1.24");
    expect(html).toContain("13.2%");
    expect(html).toContain("Delta (Δ)");
    expect(html).toContain("+0.52");
    expect(html).toContain("139.5");
    expect(html).toContain("No edge (51%)");
  });

  it("renders SwingWorkspace cross-book risk scopes, global matrix, and Neutral wire badge", () => {
    const dash: DashState = {
      version: 3,
      status: "ok",
      token: "csrf-1",
      bot_owner: "isolated subprocess (pid 4321)",
      bot: {
        positions: [{ symbol: "HDFCBANK", qty: 12, entry: 1740, stop: 1653, target: 1914 }],
        options: [],
      },
      struct: {
        global: [{ name: "S&P 500 Fut", m30: 0.3, m24: 0.8, last: "6012" }],
        news: { items: [{ side: "-", title: "Sebi weighs separate trading platform for IPO shares" }] },
      },
    };
    // The intraday movers card reads its own query, so the desk needs a QueryClient (no request is made when rendering to a string).
    const html = renderToStaticMarkup(
      <QueryClientProvider client={new QueryClient()}>
        <SwingWorkspace port={samplePortfolio} dash={dash} />
      </QueryClientProvider>,
    );
    expect(html).toContain("Execution");
    expect(html).toContain("Research");
    expect(html).toContain("HDFCBANK");
    expect(html).toContain("S&amp;P 500 Fut");
    expect(html).toContain("Neutral");
    expect(html).toContain("isolated subprocess (pid 4321)");
    expect(html).toContain("Intraday movers");
  });

  it("renders QuantWorkspace DSR tooltips, Sniper practice default, clear Watchdog state, and Paper-vs-Holdout", () => {
    const scalp: ScalpState = {
      status: "ready",
      open: true,
      trail: true,
      manual_cooldown_s: 0,
      config_id: "s1-test",
      history_days: 1200,
      signal: null,
      live: null,
      position: null,
      practice: { on: true, research_only: true, mode: "sniper" },
      model: {
        ok: true,
        gate: { ok: true, why: "Holdout positive after realistic spread & slippage" },
        report: {
          bias_audit: { n_trials: 96, dsr_prob: 0.972, pbo_pct: 8.3, holdout_ci95_pts: [0.42, 1.88] },
          holdout: { profit_factor: 1.46, win_pct: 58.0 },
        },
      },
      context_audit: {
        trades: 18,
        approved_trades: 12,
        blocked_trades: 6,
        all_net_rs: 2150,
        approved_net_rs: 4300,
        blocked_net_rs: -2150,
        net_lift_rs: 2150,
        auto_demote: false,
      },
    };
    const health: HealthData = {
      status: "ok",
      degraded: false,
      market_open: true,
      degraded_reasons: [],
      config_id: "s1-test",
      mode: "paper",
      uptime_s: 3600,
      connections: { sse_clients: 1, client_resets: 0 },
      workers: { order_bot_pid: 4321, watchdog_halted: false },
      feed_errors: {},
      latency_ms: {
        inference: { p50_ms: 4.1, p95_ms: 8.9 },
        tick_to_server: { p50_ms: 12.0, p95_ms: 28.0 },
        sse_delivery: { p50_ms: 3.2, p95_ms: 7.4 },
      },
      drift: { ok: true, shadow_active: false },
      portfolio: samplePortfolio,
    };
    const lake: LakehouseData = {
      ok: true,
      engine: "duckdb",
      parquet_dir: "data/lakehouse",
      regime_attribution: [],
      tables: [{ name: "scalp_trades", parquet_file: "scalp_trades.parquet", rows: 142, size_kb: 18.4 }],
      book_rollup: [{ book: "scalp", trades: 142, win_pct: 56.3, total_rs: 18450 }],
    };
    const html = renderToStaticMarkup(
      <QuantWorkspace
        D={scalp}
        M={scalp.model}
        H={health}
        lake={lake}
        reconcile={{
          paper_vs_backtest: { paper: { trades: 0, win_pct: null }, shadow_practice: { trades: 26, win_pct: 42.3 }, backtest_holdout: { win_pct: 58.0 } },
          blocked_trades: { total: 0, all_time_total: 14, all_time_by_reason: { cost_eroded_edge: 9 } },
        }}
        edgeProven={true}
        resumeWatchdog={async () => {}}
        scalpAct={async () => {}}
      />,
    );
    expect(html).toContain("Edge proven");
    expect(html).toContain("0.972");
    expect(html).toContain("Context Filter A/B Lift");
    expect(html).toContain("Approved Trades (12)");
    expect(html).toContain("+₹2,150");
    expect(html).toContain("Monitoring PID 4321");
    expect(html).toContain("Shadow 42.3% on 26 tr");
    expect(html).toContain("14 all-time · cost_eroded_edge");
    expect(html).toContain("scalp_trades.parquet");
  });

  it("renders DecisionBar, LivePositionPanel (3-light reversal meter & Book 50%), collapsed closed-market gates, and DailySummaryCard", () => {
    const posUnarmed: ScalpPosition = {
      kind: "signal",
      side: "CALL",
      entry_time: "2026-11-26 10:05:00",
      entry: 25100,
      target: 25140,
      stop: 25080,
      exit_by: "2026-11-26 10:20:00",
      lots: 2,
      premium: 145,
      live_bid: 149.0,
      used: 18850,
      risk_rs: 1400,
      atr_pts: 12,
      delta: 0.5,
      peak_net_rs: 520,
      scaled_trailed: false,
      rupee_trailed: false,
      reversal: {
        flipped_count: 1,
        needed: 2,
        signals: [
          { id: "depth", label: "Order-book depth", flipped: true, detail: "OBI -0.22" },
          { id: "flow", label: "1m Buying share", flipped: false, detail: "58% buy" },
          { id: "vwap", label: "Session VWAP", flipped: false, detail: "+14.0p vs VWAP" },
        ],
      },
      nifty_pts: 8,
      option_pts: 4.0,
      rs: 520,
    };
    const scalpClosed: ScalpState = {
      status: "ready",
      open: false,
      trail: true,
      manual_cooldown_s: 0,
      config_id: "s1-test",
      history_days: 1200,
      last_tick_label: "Fri 15:29",
      signal: null,
      live: null,
      position: posUnarmed,
      today: {
        summary_card: {
          session_date: "2026-11-27",
          is_today: false,
          scope: "Shadow & Practice",
          total_trades: 20,
          calls: 12,
          puts: 8,
          win_pct: 45.0,
          net_rs: 1240,
          captured_rs: 3200,
          peak_available_rs: 4400,
          left_behind_rs: 1200,
          capture_pct: 73,
          top_exits: [{ reason: "profit_trail", count: 9 }, { reason: "stop", count: 5 }],
        },
        recent_all: [
          { kind: "practice", side: "PUT", date: "2026-11-27", entry_time: "14:10", exit_time: "14:18", reason: "profit_trail", lots: 1, option_pts: 6.2, rs: 403 },
        ],
      },
      context: {
        decision: "BUY_CE",
        confidence: 81,
        regime: "TRENDING_UP",
        confirming_signals: ["Above VWAP +26p"],
        contradicting_signals: [],
        reversal_risk: "LOW",
        news_impact: "supportive",
        source: "claude_code",
        mode: "shadow",
      },
      tape: [{ t: "15:29:12", p: 25120, d: 4.5, src: "nse" }],
    };
    const gates = evaluateTicketGates(scalpClosed);
    const wsHtml = renderToStaticMarkup(
      <TradeWorkspace
        D={scalpClosed}
        S={{ horizons: [] }}
        R={null}
        C={null}
        P={posUnarmed}
        M={{ ok: true }}
        bars={[]}
        chartTf="1m"
        setChartTf={() => {}}
        theme="dark"
        livePrice={25120}
        sseConnected={true}
        sharedEq={101850}
        edgeProven={true}
        gates={gates}
        armed={null}
        cancelArm={() => {}}
        nowMs={Date.parse("2026-11-26T10:10:00+05:30")}
        armManual={async () => {}}
        confirmManual={async () => {}}
        scalpAct={async () => {}}
      />,
    );
    expect(wsHtml).toContain("What changes it:");
    expect(wsHtml).toContain("No trigger available");
    expect(wsHtml).not.toContain("sellers &gt; 65%");
    expect(wsHtml).toContain("1 of 3 flipped");
    expect(wsHtml).toContain("Book 50%");
    expect(wsHtml).toContain("Tighten Trail");
    expect(wsHtml).toContain("Market closed – next session 09:15 IST");
    expect(wsHtml).toContain("last tick Fri 15:29 · feed idle");
    expect(wsHtml).not.toContain("SSE Live");
    expect(wsHtml).toContain("Latest Session Summary (2026-11-27)");
    expect(wsHtml).toContain("Recent Closed Scalps (All Books)");
    expect(wsHtml).toContain("Claude CLI");
    expect(wsHtml).not.toContain("Conf 81%");

    // Once scaled 1xATR profit trail arms at +₹2,400 (>3x arm -> 20% giveback), gauge locks >= +₹1,920 floor!
    const posArmed: ScalpPosition = { ...posUnarmed, peak_net_rs: 2400, scaled_trailed: true, rs: 2100 };
    const ticketArmedHtml = renderToStaticMarkup(
      <ScalpTicket
        D={scalpClosed}
        R={null}
        C={null}
        P={posArmed}
        M={{ ok: true }}
        edgeProven={true}
        gates={gates}
        armed={null}
        cancelArm={() => {}}
        nowMs={1000}
        armManual={async () => {}}
        confirmManual={async () => {}}
        scalpAct={async () => {}}
      />,
    );
    expect(ticketArmedHtml).toContain("Locked ≥ +₹1,920");

    const enforceCard = renderToStaticMarkup(
      <ContextFilterCard context={{ ...scalpClosed.context!, mode: "enforce" }} />,
    );
    expect(enforceCard).toContain("Enforcing");
  });

  it("renders backend DecisionBar summary, 6-Stage Trade Pipeline checklist, and 200-Trade Spec Freeze bar", () => {
    const scalpWithPipeline: ScalpState = {
      status: "ready",
      open: true,
      trail: true,
      manual_cooldown_s: 0,
      config_id: "s1-v5-abcd1234",
      history_days: 1209,
      signal: null,
      live: null,
      position: null,
      decision: {
        state: "WAIT",
        reason: "Market down — Max Put-OI Wall 25,500 sits 9.0p ahead (< 1R = 18.0p).",
        trigger: "Needs Nifty to break below Max Put-OI Wall (25,500) with live EV ≥ +2.00 pts.",
      },
      pipeline: {
        ok: false,
        blocked_stage: "room_to_profit",
        stages: [
          { num: 1, id: "day_context", label: "Day Context", ok: true, summary: "PUT bias (-1.5) · US fut -0.6%" },
          { num: 2, id: "side_selection", label: "Side Selection", ok: true, summary: "PUT EV +2.35p (need +2.00p)" },
          { num: 3, id: "confirmation", label: "Confirmation", ok: true, summary: "Quality 78/100 · Spread 0.6p" },
          { num: 4, id: "room_to_profit", label: "Room to Profit", ok: false, summary: "Max Put-OI Wall 25,500 sits 9.0p ahead" },
          { num: 5, id: "risk_and_size", label: "Risk & Size", ok: true, summary: "Size mult 1.0x · Within risk cap" },
          { num: 6, id: "in_trade_mgmt", label: "In-Trade Mgmt", ok: true, summary: "1×ATR trail armed" },
        ],
      },
      day_context: {
        score: 0,
        bias: "NEUTRAL",
        validated: false,
        information_only: true,
        vix: 13.8,
        vix_regime: "NORMAL",
        size_mult: 1.0,
        fii_5d_cr: -1240,
        dii_5d_cr: 1580,
        notes: ["Information only"],
        summary: "Information only (unvalidated) · GIFT Nifty +0.20%",
      },
      spec_freeze: {
        frozen: true,
        spec_matches: true,
        spec_id: "spec-v5-15m",
        tf: "15m",
        version: "s1-v5",
        config_id: "s1-v5-abcd1234",
        frozen_since: "2026-11-29 15:00:00",
        frozen_date: "2026-11-29",
        days_elapsed: 4,
        target_trades: 200,
        forward_trades: 28,
        forward_exec_trades: 0,
        forward_calls: 15,
        forward_puts: 13,
        forward_net_rs: 1840,
        progress_pct: 14.0,
        ready_for_review: false,
      },
    };
    const gates = evaluateTicketGates(scalpWithPipeline);
    const tradeHtml = renderToStaticMarkup(
      <TradeWorkspace
        D={scalpWithPipeline}
        S={{ horizons: [] }}
        R={null}
        C={null}
        P={null}
        M={{ ok: true, tf: "15m", spec_id: "spec-v5-15m" }}
        bars={[]}
        chartTf="15m"
        setChartTf={() => {}}
        theme="dark"
        livePrice={25509}
        sseConnected={true}
        sharedEq={100000}
        edgeProven={false}
        gates={gates}
        armed={null}
        cancelArm={() => {}}
        nowMs={1000}
        armManual={async () => {}}
        confirmManual={async () => {}}
        scalpAct={async () => {}}
      />,
    );
    expect(tradeHtml).toContain("Max Put-OI Wall 25,500 sits 9.0p ahead");
    expect(tradeHtml).toContain("6-Stage Trade Pipeline");
    expect(tradeHtml).toContain("5 / 6 passed");
    expect(tradeHtml).toContain("15m bars · Spec #spec-v5-15m (Frozen)");
    expect(tradeHtml).toContain("Information only · Unvalidated");
    expect(tradeHtml).toContain("Spec s1-v5 frozen since 2026-11-29");
    expect(tradeHtml).toContain("28 / 200 trades");
  });

  it("renders honest 'CALL disabled – no proven edge' banner/button state and anecdotal EV threshold curve note", () => {
    const scalpCallOff: ScalpState = {
      status: "ready",
      open: true,
      trail: true,
      manual_cooldown_s: 0,
      config_id: "s1-v8-test",
      history_days: 970,
      signal: null,
      live: {
        tf: "5m",
        bar: "10:15",
        price: 25120,
        atr_pts: 9.5,
        signal: "WAIT",
        best: "CALL",
        ev_best: 0.4,
        ev_rs_lot: 26,
        cost_pts: 1.5,
        cost_src: "NSE",
        delta: 0.5,
        conviction: 54,
        next1: { p_up: 0.54, move_pts: 5.0 },
        thr: 1e9,
        regime: "UP",
        tradable_sides: { CALL: false, PUT: true },
        sides: {
          CALL: { tradable: false, p_win: 0.54, ev: 0.4, exp_nifty_pts: 2.8 },
          PUT: { tradable: true, p_win: 0.48, ev: -0.6, exp_nifty_pts: -0.4 },
        },
        setup: { hold: 6, target_pts: 24, stop_pts: 12 },
        why: ["CALL disabled – no proven edge"],
      },
      position: null,
      ticket_gates: {
        gates: [],
        can_arm: true,
        can_arm_call: false,
        can_arm_put: true,
        call_reason: "CALL disabled – no proven edge",
        put_reason: "",
        block_reason: "",
        session_ok: true,
        feed_ok: true,
        cooldown_s: 0,
      },
      model: {
        ok: true,
        tf: "5m",
        tradable_sides: { CALL: false, PUT: true },
        gate: { ok: false, why: "Forward trades required" },
        report: {
          ev_threshold_curve: [
            { thr: 0.0, trades: 18, calls: 0, puts: 18, win_pct: 55.6, avg_pts: 4.8, profit_factor: 2.01, anecdotal: true },
            { thr: 0.5, trades: 15, calls: 0, puts: 15, win_pct: 60.0, avg_pts: 5.04, profit_factor: 1.97, anecdotal: true },
          ],
        },
      },
    };
    const gates = evaluateTicketGates(scalpCallOff);
    expect(gates.canArmCall).toBe(false);
    expect(gates.callReason).toContain("CALL disabled – no proven edge");

    const tradeHtml = renderToStaticMarkup(
      <TradeWorkspace
        D={scalpCallOff}
        S={{ horizons: [] }}
        R={scalpCallOff.live}
        C={null}
        P={null}
        M={scalpCallOff.model}
        bars={[]}
        chartTf="5m"
        setChartTf={() => {}}
        theme="dark"
        livePrice={25120}
        sseConnected={true}
        sharedEq={100000}
        edgeProven={false}
        gates={gates}
        armed={null}
        cancelArm={() => {}}
        nowMs={1000}
        armManual={async () => {}}
        confirmManual={async () => {}}
        scalpAct={async () => {}}
      />,
    );
    expect(tradeHtml).toContain("CALL disabled – no proven edge");

    const quantHtml = renderToStaticMarkup(
      <QuantWorkspace
        D={scalpCallOff}
        M={scalpCallOff.model}
        H={null}
        lake={null}
        reconcile={null}
        edgeProven={false}
        resumeWatchdog={async () => {}}
        scalpAct={async () => {}}
      />,
    );
    expect(quantHtml).toContain("CALL disabled – no proven edge");
    expect(quantHtml).toContain("Anecdotal on 18 trades");
    expect(quantHtml).toContain("treat EV curve as anecdotal");
    expect(quantHtml).toContain("2.01");
  });

  it("renders AngelModeSwitch 2-way Paper and Angel One Real header control", () => {
    const paperHtml = renderToStaticMarkup(
      <AngelModeSwitch
        execStatus={{
          mode: "paper",
          live_lots: 1,
          mirror_practice: true,
          configured: false,
          angel_verified: false,
        }}
        isLiveBackend={false}
        paperLots={5}
        token="csrf-test"
        onUpdated={() => {}}
      />,
    );
    expect(paperHtml).not.toContain("Shadow");
    expect(paperHtml).toContain("Paper (5L)");
    expect(paperHtml).toContain("Angel One Real");

    const liveHtml = renderToStaticMarkup(
      <AngelModeSwitch
        execStatus={{
          mode: "angel_live",
          live_lots: 2,
          mirror_practice: true,
          configured: true,
          angel_verified: true,
          client_code_masked: "AA***12",
          available_cash_rs: 185000,
        }}
        isLiveBackend={true}
        paperLots={5}
        token="csrf-test"
        onUpdated={() => {}}
      />,
    );
    expect(liveHtml).toContain("Angel One LIVE (2L)");
  });
});
