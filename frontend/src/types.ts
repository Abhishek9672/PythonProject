export type WorkspaceTab = "today" | "trade" | "options" | "swing" | "quant" | "analytics" | "target";

export interface BarPoint {
  time: number;
  label: string;
  session_date?: string | null;
  open: number;
  high: number;
  low: number;
  close: number;
  vwap?: number | null;
  ema20?: number | null;
  regime?: string | null;
  day_open?: number | null;
  prev_close?: number | null;
}

export interface BookExposure {
  execution: boolean;
  research_only?: boolean;
  open_count?: number;
  open_risk_rs?: number;
  used_rs?: number;
  option_prem_rs?: number;
  realised_today_rs?: number;
  unrealised_rs?: number;
  trades_today?: number;
  stale_open_pos?: boolean;
}

export interface PortfolioLimits {
  daily_loss_pct: number;
  daily_loss_cap_rs: number;
  max_open_risk_pct: number;
  max_open_risk_rs: number;
  max_option_prem_pct: number;
  max_option_prem_rs: number;
}

export interface PortfolioExposure {
  capital: number;
  lot_size: number;
  limits?: PortfolioLimits;
  ledger_ok?: boolean;
  ledger_errors?: string[];
  stale_open_scalp?: boolean;
  reservations_count?: number;
  reserved_risk_rs?: number;
  reserved_value_rs?: number;
  all_time_realised_rs?: number;
  portfolio_equity_rs?: number;
  change_vs_capital_rs?: number;
  change_vs_day_open_rs?: number;
  realised_today_rs?: number;
  unrealised_rs?: number;
  net_today_rs: number;
  paper_lab_all_time_rs?: number;
  paper_lab_today_rs?: number;
  paper_lab_unrealised_rs?: number;
  paper_lab_open_risk_rs?: number;
  paper_lab_option_prem_rs?: number;
  open_risk_rs: number;
  used_rs?: number;
  option_prem_rs: number;
  net_beta_rs?: number;
  net_beta_pct?: number;
  sector_counts?: Record<string, number>;
  sector_used_rs?: Record<string, number>;
  call_exposure_count: number;
  put_exposure_count: number;
  books: Record<string, BookExposure>;
}

export interface ScalpReading {
  bar: string;
  tf?: "1m" | "5m" | "15m" | string;
  tf_min?: number;
  time?: string;
  session_date?: string;
  price: number;
  vwap?: number;
  orh?: number | null;
  orl?: number | null;
  thr?: number;
  atr_pts: number;
  regime: string;
  signal: string;
  best: "CALL" | "PUT";
  ev_best: number;
  ev_live?: number;
  ev_rs_lot: number;
  cost_pts: number;
  live_cost_pts?: number;
  cost_src: string;
  delta: number;
  conviction: number;
  latency_ms?: number;
  tradable_sides?: { CALL?: boolean; PUT?: boolean };
  why?: string[];
  next1: { p_up: number; move_pts: number };
  sides: {
    CALL: { p_win: number; ev: number; exp_nifty_pts: number; blocked_wrong_way?: boolean; tradable?: boolean };
    PUT: { p_win: number; ev: number; exp_nifty_pts: number; blocked_wrong_way?: boolean; tradable?: boolean };
  };
  setup: {
    hold: number;
    hold_min?: number;
    target_pts: number;
    stop_pts: number;
    target_opt?: number;
    stop_opt?: number;
    rr?: number;
  };
  quality?: {
    ok: boolean;
    score: number;
    min_score: number;
  };
  quote?: {
    ok: boolean;
    reason?: string;
    strike?: number;
    leg?: string;
    bid?: number;
    ask?: number;
    spread_pts?: number;
    live_cost_pts?: number;
  } | null;
  drivers?: Array<{ name: string; impact: number }>;
}

export interface ReversalSignalItem {
  id: string;
  label: string;
  flipped: boolean;
  detail: string;
}

export interface ReversalMeter {
  flipped_count: number;
  needed: number;
  signals: ReversalSignalItem[];
}

export interface ScalpPosition {
  kind: string;
  side: "CALL" | "PUT";
  entry_time: string;
  entry: number;
  target: number;
  stop: number;
  init_stop?: number;
  exit_by: string;
  lots: number;
  premium: number;
  live_bid?: number;
  used: number;
  risk_rs: number;
  trailed?: boolean;
  scaled_trailed?: boolean;
  target_runner?: boolean;
  time_extended?: boolean;
  rupee_trailed?: boolean;
  profit_floor_opt?: number;
  trail_arm_rs?: number;
  giveback_pct?: number;
  locked_rs?: number;
  giveback_from_peak_rs?: number;
  target_dist_pts?: number;
  stop_dist_pts?: number;
  remaining_sec?: number;
  reversal?: ReversalMeter;
  atr_pts?: number;
  delta?: number;
  peak_net_rs?: number;
  fill_ratio?: number;
  mfe_pts?: number;
  mae_pts?: number;
  nifty_pts: number;
  option_pts: number;
  rs: number;
}

export interface ArmedOrder {
  confirm_token: string;
  side: "CALL" | "PUT";
  ttl_s: number;
  spot: number;
  strike: number;
  leg: string;
  ask: number;
  spread_pts?: number | null;
  lots: number;
  risk_rs: number;
  used_rs: number;
  expiresAtMs: number;
}

export interface ServerTicketGateItem {
  id: string;
  label: string;
  ok: boolean;
  blocks_manual: boolean;
  reason: string;
}

export interface ServerTicketGates {
  gates: ServerTicketGateItem[];
  can_arm: boolean;
  can_arm_call: boolean;
  can_arm_put: boolean;
  call_reason: string;
  put_reason: string;
  block_reason: string;
  session_ok: boolean;
  feed_ok: boolean;
  cooldown_s: number;
}

export interface ContextVerdict {
  decision: "BUY_CE" | "BUY_PE" | "NO_TRADE";
  confidence: number;
  regime: string;
  confirming_signals: string[];
  contradicting_signals: string[];
  reversal_risk: "LOW" | "MEDIUM" | "HIGH";
  news_impact: "none" | "supportive" | "adverse";
  invalidation?: string;
  valid_for_seconds?: number;
  source?: string;
  mode?: string;
  expired?: boolean;
}

export interface OptionChainLadderRow {
  strike: number;
  ce_oi?: number;
  ce_doi?: number;
  ce_oi_1m?: number;
  ce_oi_5m?: number;
  ce_ltp?: number;
  pe_ltp?: number;
  pe_oi?: number;
  pe_doi?: number;
  pe_oi_1m?: number;
  pe_oi_5m?: number;
}

export interface ScalpClosedTradeRow {
  kind?: string;
  side: "CALL" | "PUT";
  date?: string;
  entry_time: string;
  exit_time: string;
  entry?: number | null;
  exit?: number | null;
  strike?: number | null;
  premium?: number | null;
  sell_premium?: number | null;
  reason: string;
  trigger?: string;
  lots: number;
  option_pts: number;
  rs: number;
  balance?: number;
}

export interface StrategyLeaderboardRow {
  strategy: string;
  trades: number;
  wins: number;
  win_pct: number;
  avg_opt_pts: number;
  profit_factor: number;
  net_rs: number;
}

export interface DailySummaryCardData {
  session_date: string;
  is_today: boolean;
  scope: string;
  total_trades: number;
  calls: number;
  puts: number;
  win_pct: number;
  net_rs: number;
  captured_rs: number;
  peak_available_rs: number;
  left_behind_rs: number;
  capture_pct: number;
  top_exits: Array<{ reason: string; count: number }>;
}

export interface HorizonForecast {
  key: string;
  window?: string;
  p_down?: number;
  late?: boolean;
  exp_pts?: number;
  lo?: number;
  hi?: number;
}

export interface GlobalAssetRow {
  name: string;
  m30: number | null;
  m24: number | null;
  last: string | number;
}

export interface NewsWireItem {
  side: string;
  title: string;
  age_min?: number;
  classification_source?: string;
  india_relevant?: boolean;
  information_only?: boolean;
}

export interface SwingPositionRow {
  symbol?: string;
  name?: string;
  qty: number;
  entry: number;
  stop: number;
  target: number;
}
export interface ContextAuditSummary {
  trades: number;
  approved_trades: number;
  blocked_trades: number;
  all_net_rs: number;
  approved_net_rs: number;
  blocked_net_rs: number;
  net_lift_rs: number;
  auto_demote: boolean;
}

export interface BackendDecisionSummary {
  state: "BUY CALL" | "BUY PUT" | "WAIT";
  reason: string;
  trigger: string;
}

export interface PipelineStageItem {
  num: number;
  id: string;
  label: string;
  ok: boolean;
  summary: string;
  reasons?: string[];
}

export interface SixStagePipeline {
  ok: boolean;
  blocked_stage?: string | null;
  stages: PipelineStageItem[];
}

export interface DayContextData {
  score: number;
  bias: "CALL" | "PUT" | "NEUTRAL";
  raw_bias?: "CALL" | "PUT" | "NEUTRAL";
  validated?: boolean;
  information_only?: boolean;
  validation_reason?: string;
  gift_gap_pct?: number | null;
  fii_source?: string;
  vix: number;
  vix_regime: string;
  size_mult: number;
  fii_5d_cr: number;
  dii_5d_cr: number;
  notes: string[];
  summary: string;
}

export interface ForwardBreakdownBucket {
  trades: number;
  win_pct?: number;
  avg_pts?: number;
  total_rs?: number;
}

export interface SpecFreezeStatus {
  frozen: boolean;
  spec_matches: boolean;
  spec_id: string;
  tf?: string;
  git_commit?: string;
  commit_matches?: boolean;
  unfreeze_count?: number;
  version: string;
  config_id: string;
  frozen_since: string;
  frozen_date: string;
  days_elapsed: number;
  review_window_days?: number;
  review_min_trades?: number;
  review_target_trades?: number;
  expected_trades_in_review_window?: number;
  target_trades: number;
  forward_trades: number;
  forward_exec_trades: number;
  forward_calls: number;
  forward_puts: number;
  forward_net_rs: number;
  forward_capture_pct?: number | null;
  progress_pct: number;
  ready_for_review: boolean;
  stability_audit?: {
    stable: boolean;
    runs_checked: number;
    sel_trades?: number;
    sel_calls?: number;
    sel_puts?: number;
  } | null;
  forward_gate?: {
    ok: boolean;
    trades: number;
    min_trades: number;
    dsr_prob: number;
    min_dsr_prob: number;
    ci95_pts: [number, number];
    why: string;
  };
  forward_breakdown?: {
    by_side?: Record<string, ForwardBreakdownBucket>;
    by_regime?: Record<string, ForwardBreakdownBucket>;
    by_exit_reason?: Record<string, ForwardBreakdownBucket>;
  };
}

export interface AngelExecutionStatus {
  mode: "shadow" | "paper" | "angel_live";
  live_lots: number;
  mirror_practice: boolean;
  configured: boolean;
  missing?: string[];
  angel_verified: boolean;
  client_code_masked?: string;
  static_ip?: string;
  available_cash_rs?: number | null;
  last_error?: string;
  live_evidence?: {
    ok: boolean;
    why?: string;
    trades?: number | null;
    min_trades?: number | null;
    disabled?: boolean;
  };
  order_stream?: {
    connected: boolean;
    healthy: boolean;
    connects: number;
    cached_orders: number;
    last_msg_age_s?: number | null;
    last_error?: string;
  } | null;
  playbook_learning?: {
    trades_analyzed: number;
    playbooks: Record<
      string,
      {
        trades: number;
        win_pct: number;
        avg_rs_1lot: number;
        net_rs_1lot: number;
        consec_losses: number;
        state: "hot" | "guarded" | "neutral";
      }
    >;
    midday: {
      trades: number;
      win_pct?: number;
      avg_rs_1lot?: number;
      guarded: boolean;
    };
  };
}

/** Day profit lock + real-money daily loss cap (server: niftybot/day_lock_engine.py). */
export interface DayLockSettings {
  enabled: boolean;
  target_rs: number;
  keep_frac_above: number;
  daily_loss_cap_rs: number;
  /** false: once profit is locked, no new trades start today (open trades stay protected). */
  trade_after_lock?: boolean;
  /** Real money stops for the rest of the month at this month-to-date loss (0 = off). */
  month_loss_cap_rs?: number;
  /** Once the month makes this much, it is locked like the day target (0 = off). */
  month_target_rs?: number;
  month_keep_frac?: number;
  /** Real money per playbook: learning (1 lot, drop clear losers), strict (proven only), every (1 lot always). */
  real_money_mode?: "learning" | "strict" | "every";
  /** Real-money lots per trade until a playbook is proven (1-4). */
  lots_until_proven?: number;
}

/** Month lock (server: day_lock.py month_update). Real money only; null until the first live reading. */
export interface MonthLockState {
  month: string;
  net_rs: number;
  peak_rs: number;
  floor_rs: number | null;
  locked: boolean;
  halted: boolean;
  reason: string;
  risk_budget_rs: number | null;
  days_counted: number;
  events: string[];
}

/** Per-playbook real-money permission from its own forward paper record (server: niftybot/edge_gate.py). */
export interface EdgeVerdict {
  playbook: string;
  level: "paper" | "probation" | "proven";
  mode?: string;
  n: number;
  avg_rs: number | null;
  low_rs: number | null;
  reason?: string;
}

export interface DayLockState {
  settings: DayLockSettings;
  net_rs: number | null;
  gross_rs?: number | null;
  charges_rs?: number | null;
  source?: "broker" | "paper" | string | null;
  pnl_ok: boolean;
  peak_rs: number;
  floor_rs: number | null;
  locked: boolean;
  halted: boolean;
  reason: string;
  risk_budget_rs: number | null;
  risk_mult: number;
  paused_until: string;
  events: string[];
  updated?: string;
  month?: MonthLockState | null;
  edge?: EdgeVerdict[];
}

export interface ScalpState {
  status: string;
  open: boolean;
  trail: boolean;
  manual_cooldown_s: number;
  config_id: string;
  history_days: number;
  sent_ms?: number;
  last_tick_label?: string | null;
  bars_1m_date?: string | null;
  bars_1m?: { t?: string; o?: number; c?: number; day_open?: number | null }[] | null;
  signal: ScalpReading | null;
  live: ScalpReading | null;
  position: ScalpPosition | null;
  execution_mode?: AngelExecutionStatus;
  day_lock?: DayLockState;
  decision?: BackendDecisionSummary;
  pipeline?: SixStagePipeline;
  day_context?: DayContextData;
  spec_freeze?: SpecFreezeStatus;
  portfolio?: PortfolioExposure;
  ticket_gates?: ServerTicketGates;
  context?: ContextVerdict;
  context_audit?: ContextAuditSummary;
  feed_gate?: {
    ok: boolean;
    degraded?: boolean;
    market_open?: boolean;
    reasons?: string[];
    feeds?: Record<string, { ok: boolean; age_s?: number | null; source?: string }>;
  };
  drift?: {
    ok: boolean;
    shadow_active: boolean;
    reasons?: string[];
    metrics?: Record<string, number | string | null>;
  };
  model?: {
    ok: boolean;
    version?: string;
    tf?: string;
    tf_min?: number;
    spec_id?: string;
    reason?: string;
    days?: number;
    trained?: string;
    inputs?: number;
    thr?: number;
    config_id?: string;
    setup?: { tx: number; ts: number; hold: number; hold_min?: number };
    tradable_sides?: { CALL?: boolean; PUT?: boolean };
    no_tradable_setup?: boolean;
    gate?: { ok: boolean; why: string };
    validation?: { purge_bars?: number; embargo_days?: number; folds?: number; holdout_exhausted?: boolean };
    report?: Record<string, any>;
  };
  today?: Record<string, any>;
  skipped?: { time?: string; side?: string; kind?: string; why?: string; risk_1lot?: number } | null;
  chain?: Record<string, any> | null;
  flow?: Record<string, any> | null;
  tape?: Array<{ t: string; p: number; d: number; src: string }>;
  practice?: {
    on: boolean;
    research_only: boolean;
    paper_lots?: number;
    mode: string;
    tested?: string;
    check?: {
      ok: boolean;
      side?: string;
      strategy?: string | null;
      checks?: Array<{ name: string; ok: boolean; info?: boolean; detail: string }>;
    };
    position?: ScalpPosition | null;
  };
}

export interface DashState {
  version: number;
  token: string;
  status: string;
  error?: string | null;
  bot_owner?: string;
  live?: string | null;
  struct?: Record<string, any> | null;
  bot?: Record<string, any> | null;
  history?: { status: string; days: number } | null;
  overnight?: Record<string, any> | null;
}

export interface HealthData {
  status: string;
  degraded: boolean;
  market_open: boolean;
  degraded_reasons: string[];
  config_id: string;
  mode: string;
  stack?: string;
  uptime_s: number;
  connections: { sse_clients: number; client_resets: number };
  workers: Record<string, any>;
  feed_errors: Record<string, any>;
  latency_ms: Record<string, { n?: number; p50_ms?: number | null; p95_ms?: number | null; p99_ms?: number | null }>;
  drift: Record<string, any>;
  portfolio: PortfolioExposure;
  scheduler?: { running: boolean; engine: string; job_count: number; jobs: Array<{ id: string; next_run: string | null }> };
}

export interface LakehouseData {
  ok: boolean;
  engine: string;
  parquet_dir: string;
  tables: Array<{ name: string; parquet_file: string; rows: number; size_kb: number; updated_at?: string }>;
  regime_attribution: Array<{ regime: string; trades: number; win_pct: number; net_rs: number; avg_opt_pts: number }>;
  book_rollup: Array<{ book: string; trades: number; total_rs: number; win_pct: number }>;
}

export interface AnalyticsBucket {
  trades: number;
  wins: number;
  losses: number;
  win_rate: number;
  net_rs: number;
  gross_profit: number;
  gross_loss: number;
  profit_factor: number;
  expectancy_rs: number;
  payoff_ratio: number;
  best_trade_rs: number;
  worst_trade_rs: number;
  avg_win: number;
  avg_loss: number;
  avg_opt_pts: number;
  avg_capture_pct: number;
  avg_peak_rs: number;
  avg_giveback_rs: number;
  max_drawdown: number;
  total_lots: number;
  call_trades: number;
  put_trades: number;
  call_net_rs: number;
  put_net_rs: number;
}

export interface AnalyticsEquityPoint {
  idx: number;
  ts: string;
  side: string;
  strategy: string;
  regime: string;
  lots: number;
  option_pts: number;
  peak_rs: number;
  capture_pct: number;
  reason: string;
  rs: number;
  cum_rs: number;
  drawdown_rs: number;
}

export interface AnalyticsDailyPoint {
  date: string;
  net_rs: number;
  gross_profit: number;
  gross_loss: number;
  trades: number;
  wins: number;
  win_rate: number;
}

export interface AnalyticsTradeRow {
  entry_time: string;
  exit_time: string;
  kind: string;
  is_live: boolean;
  side: string;
  strategy: string;
  regime: string;
  lots: number;
  option_pts: number;
  peak_rs: number;
  capture_pct: number;
  reason: string;
  rs: number;
}

export interface AnalyticsModeView {
  summary: AnalyticsBucket;
  today: AnalyticsBucket;
  equity_curve: AnalyticsEquityPoint[];
  daily_pnl: AnalyticsDailyPoint[];
  by_regime: Array<AnalyticsBucket & { regime: string }>;
  by_exit_reason: Array<AnalyticsBucket & { reason: string }>;
  by_strategy: Array<AnalyticsBucket & { strategy: string }>;
  recent_trades: AnalyticsTradeRow[];
}

export interface PerformanceAnalytics {
  days: number;
  today: string;
  modes: {
    real: AnalyticsModeView;
    paper: AnalyticsModeView;
  };
  summary: {
    real: AnalyticsBucket;
    paper: AnalyticsBucket;
    practice: AnalyticsBucket;
    shadow: AnalyticsBucket;
    all: AnalyticsBucket;
  };
  today_summary: {
    real: AnalyticsBucket;
    paper: AnalyticsBucket;
    practice: AnalyticsBucket;
    shadow: AnalyticsBucket;
  };
  equity_curve: AnalyticsEquityPoint[];
  daily_pnl: AnalyticsDailyPoint[];
  by_regime: Array<AnalyticsBucket & { regime: string }>;
  by_exit_reason: Array<AnalyticsBucket & { reason: string }>;
  by_strategy: Array<AnalyticsBucket & { strategy: string }>;
  protection_telemetry: {
    live_entries: number;
    sl_placed: number;
    sl_ratcheted: number;
    sl_filled: number;
    target_placed: number;
    target_filled: number;
    target_rejected: number;
    live_exits: number;
    volatile_trades: number;
  };
  recent_trades: AnalyticsTradeRow[];
}

export interface IntradayMover {
  symbol: string;
  side: "BUY" | "SELL" | "NONE";
  score: number;
  setup: boolean;
  price: number;
  day_pct: number;
  vs_vwap_pct: number | null;
  rvol: number | null;
  range_pos: number;
  mom30_pct: number;
  stop: number;
  target: number;
  risk_pts: number;
  qty: number;
  reward_rs: number;
  risk_rs: number;
  reasons: string[];
  session: string;
  last_bar: string;
}

export interface IntradayMovers {
  ok: boolean;
  error?: string;
  session?: string | null;
  as_of?: string | null;
  universe?: number;
  covered?: number;
  min_score?: number;
  risk_rs?: number;
  reward_x?: number;
  buy: IntradayMover[];
  sell: IntradayMover[];
  all: IntradayMover[];
}
