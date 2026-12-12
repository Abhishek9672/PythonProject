# Adaptive real-money gate (12-Dec-2026)

Goal asked for: profit every month and every year. No code can promise that. What this does instead is make real
money follow evidence, so that months with no edge cost little or nothing.

## Layers, in order, for every playbook trade
1. Paper first: every playbook trade runs on paper, with the same simple exit real money uses
   (30-pt stop, trail from +15 pts keeping 60%, 30 minutes, 15:10).
2. Momentum gate: real money only when NIFTY moved 35+ pts the trade's way in the last 30 minutes.
3. Edge gate (`niftybot/edge_gate.py`): each playbook's last 40 paper trades since 14-Dec, per lot, after Rs 71 of
   charges and 1 option point of slippage. Fewer than 20 trades, or average minus 1 standard error not above zero:
   paper only. Positive with that confidence: 1 lot. 40+ trades and average minus 1.5 standard errors above zero:
   the lots chosen in the dashboard. A playbook that stops paying goes back to paper by itself.
4. Day lock: Rs 5,000 target (keep 50% above), Rs 1,500 daily loss cap, 2-loss pause.
5. Month lock: real money stops for the month at -Rs 3,000; once the month makes Rs 6,000 it keeps 6,000 plus half
   of anything above it, and falling back to that floor stops real money for the month.

## Walk-forward test on the 1-year trades (8-Dec-2025 to 11-Dec-2026)
Each playbook's permission was decided only from trades that had already closed. 1 lot, simple exit.

| Gate setting | Real trades | Year | Green / red months |
|---|---|---|---|
| No edge gate (current code before this change) | 393 | about -Rs 47,600 (other session's run) | 3 / 10 |
| Edge gate, record scored without a slippage allowance | 10 | +Rs 287 | 2 / 1 |
| Edge gate as built (1 pt slippage allowance) | 0 | Rs 0 | none traded |

Looser versions (20-trade window, no confidence margin) traded 40-220 times and lost Rs 6,000-27,000.
No playbook kept a positive record long enough to earn real money, which matches the finding that the entries have no
direction edge. On this year the gate's value was keeping the Rs 47,600 in the account.

## What to expect
- From 14-Dec, real money stays off until a playbook builds 20+ paper trades that pay after costs. That can take weeks,
  and may not happen at all with the current playbooks.
- The Today desk shows the month's real P&L, the month lock, and each playbook's status.

## Real-money modes (Today desk, saved as `real_money_mode`)
| Mode | What it does | 1-year walk-forward, 1 lot, with day and month locks |
|---|---|---|
| Learning (default) | Every playbook trades 1 lot from day one; drops to paper once it clearly loses after 20 trades (average + 1 standard error below zero); returns when the record recovers | about -Rs 12,000 to -13,000; real trades on 63-92 of 250 days; 3-4 green months of 13 |
| Proven only | Paper until the record is positive with confidence | Rs 0 (no playbook qualified) |
| Every signal | 1 lot on every signal that passes the safety checks | about -Rs 47,600 (the run of commit c15644a) |
