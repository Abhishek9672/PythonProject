import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { DayLockBar } from "./components/DayLockBar";
import type { DayLockState, PerformanceAnalytics, ScalpState } from "./types";
import { IntradayMoversCard } from "./workspaces/IntradayMovers";
import { TargetWorkspace } from "./workspaces/TargetWorkspace";
import { TodayWorkspace } from "./workspaces/TodayWorkspace";

const settings = { enabled: true, target_rs: 3000, keep_frac_above: 0.5, daily_loss_cap_rs: 1500 };

const lock = (over: Partial<DayLockState> = {}): DayLockState => ({
  settings,
  net_rs: 1200,
  source: "broker",
  pnl_ok: true,
  peak_rs: 1500,
  floor_rs: null,
  locked: false,
  halted: false,
  reason: "",
  risk_budget_rs: 2700,
  risk_mult: 1,
  paused_until: "",
  events: [],
  ...over,
});

const scalp = (day_lock: DayLockState) => ({ day_lock }) as unknown as ScalpState;

const today = (day_lock: DayLockState) =>
  renderToStaticMarkup(
    <TodayWorkspace D={scalp(day_lock)} token="t" isLiveMoney onSaved={() => undefined} openTrade={() => undefined} />,
  );

describe("Today desk and day lock bar", () => {
  it("shows the distance to the goal and the risk left while trading", () => {
    const html = today(lock());
    expect(html).toContain("today-desk");
    expect(html).toContain("to today&#x27;s goal");
    expect(html).toContain("Can still risk");
    expect(html).toContain("Real money today");
    expect(html).not.toContain("Resume trading today");
  });

  it("shows the locked amount once the target is reached", () => {
    const html = today(lock({ net_rs: 4400, peak_rs: 4400, floor_rs: 3700, locked: true, risk_budget_rs: 700 }));
    expect(html).toContain("is locked in");
    expect(html).toContain("Profit locked");
    expect(html).toContain("3,700");
  });

  it("shows the keep-trading-after-lock switch in both positions", () => {
    const on = today(lock());
    expect(on).toContain("Keep trading after profit is locked");
    expect(on).toContain("More trades after lock: on");
    const off = today(lock({ settings: { ...settings, trade_after_lock: false }, net_rs: 3200, peak_rs: 3200,
      floor_rs: 3100, locked: true, risk_budget_rs: 0 }));
    expect(off).toContain("More trades after lock: off");
    expect(off).toContain("no new trades today");
  });

  it("shows the real-money mode switch with learning as the default", () => {
    const html = today(lock());
    expect(html).toContain("money-mode");
    expect(html).toContain("Every playbook trades real money from today");
    expect(html).toContain("trial-lots");
    expect(html).toContain("₹1,100 per losing trade");
    const three = today(lock({ settings: { ...settings, lots_until_proven: 3 } }));
    expect(three).toContain("₹3,300 per losing trade");
    expect(three).toContain("at least ₹4,500");
    expect(html).toContain("No setting can promise a profit");
    const strict = today(lock({ settings: { ...settings, real_money_mode: "strict" } }));
    expect(strict).toContain("Paper until a playbook");
  });

  it("shows the month panel and keeps every playbook on paper without a record", () => {
    const edge = [
      { playbook: "vwap_bounce", level: "paper" as const, n: 4, avg_rs: null, low_rs: null },
      { playbook: "orb_breakout", level: "paper" as const, n: 22, avg_rs: -180, low_rs: -260 },
    ];
    const html = today(lock({ edge, month: null, settings: { ...settings, real_money_mode: "strict" } }));
    expect(html).toContain("month-panel");
    expect(html).toContain("Shows once the bot reads real money");
    expect(html).toContain("No playbook has a profitable paper record yet");
    expect(html).toContain("vwap bounce");
    expect(html).toContain("Paper only");
  });

  it("shows month money, the month lock and playbooks cleared for real money", () => {
    const month = { month: "2026-12", net_rs: 7200, peak_rs: 8000, floor_rs: 7000, locked: true, halted: false,
      reason: "", risk_budget_rs: 200, days_counted: 9, events: [] };
    const edge = [{ playbook: "vwap_bounce", level: "probation" as const, n: 25, avg_rs: 240, low_rs: 90 }];
    const html = today(lock({ month, edge }));
    expect(html).toContain("Month profit locked");
    expect(html).toContain("7,000");
    expect(html).toContain("Real money, trial size");
    expect(html).not.toContain("No playbook has a profitable paper record yet");
  });

  it("offers a resume button when the day is stopped", () => {
    const html = today(lock({ net_rs: 3690, floor_rs: 3700, locked: true, halted: true, risk_budget_rs: 0, reason: "profit lock" }));
    expect(html).toContain("Stopped for today");
    expect(html).toContain("Resume trading today");
  });

  it("warns when Angel P&L is not updating and waits when there is no data", () => {
    expect(today(lock({ pnl_ok: false }))).toContain("Angel P&amp;L not updating");
    const empty = renderToStaticMarkup(
      <TodayWorkspace D={undefined} token="" isLiveMoney={false} onSaved={() => undefined} openTrade={() => undefined} />,
    );
    expect(empty).toContain("Waiting for today");
  });

  it("renders the one-line bar on every desk and hides it without data", () => {
    const html = renderToStaticMarkup(<DayLockBar lock={lock({ locked: true, floor_rs: 3000 })} />);
    expect(html).toContain("day-lock-bar");
    expect(html).toContain("kept");
    expect(renderToStaticMarkup(<DayLockBar lock={undefined} />)).toBe("");
  });
});

describe("Target AIM desk", () => {
  it("shows the plan, 500 market days to the goal and an empty log before any trade", () => {
    const html = renderToStaticMarkup(<TargetWorkspace data={undefined} capital={100000} defaultMode="real" />);
    expect(html).toContain("Target AIM");
    expect(html).toContain("15,00,000");
    expect(html).toContain("500");
    expect(html).toContain("no trading days recorded yet");
  });

  it("counts the days that hit the target", () => {
    const d = new Date();
    const p = (n: number) => String(n).padStart(2, "0");
    const iso = `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}`;
    const day = { date: iso, net_rs: 3500, gross_profit: 4000, gross_loss: -500, trades: 4, wins: 3, win_rate: 75 };
    const data = { today: iso, modes: { real: { daily_pnl: [day], today: { net_rs: 3500, trades: 4 } }, paper: { daily_pnl: [] } } } as unknown as PerformanceAnalytics;
    const html = renderToStaticMarkup(<TargetWorkspace data={data} capital={100000} defaultMode="real" />);
    expect(html).toContain("1 / 1");
    expect(html).toContain("Target hit");
  });
});

describe("Intraday movers card", () => {
  it("renders its frame while the first reading loads", () => {
    const html = renderToStaticMarkup(
      <QueryClientProvider client={new QueryClient()}>
        <IntradayMoversCard />
      </QueryClientProvider>,
    );
    expect(html).toContain("Intraday movers");
    expect(html).toContain("Buy setups");
    expect(html).toContain("not connected to the bot");
  });
});
