# What the 1-year backtest says, and what changed (12-Dec-2026)

Input: `lock_backtest_1y/holdout_trades.csv` (2,130 trades, 8-Dec-2025 to 11-Dec-2026, playbooks that go to Angel,
model trained only on earlier data) joined with 1-minute NIFTY candles.

## Findings
- **Entries have no direction edge.** Measured from the entry price, NIFTY moved on average +0.2, +0.1, -0.2, -0.8
  and -3.0 points in the trade's direction after 5, 10, 15, 30 and 60 minutes. A trade needs about +4 NIFTY points
  just to pay a 2-point option round trip (0.5 delta). No horizon comes close.
- **Every playbook, side and hour loses.** Best playbook `vwap_bounce` -0.3 option pts per trade, the rest -1.7 to -2.6.
- **Counter-momentum entries are the worst, in both halves of the year.** Trades where NIFTY had moved against the
  trade over the previous 30 minutes: -1.1 / -0.9 pts (first / second half). Trades below the day's average price
  for a CALL (above it for a PUT): -2.5 / -2.4.
- **With-momentum entries are better, in both halves.** NIFTY already moved 35+ points the trade's way in the last
  30 minutes: +4.0 / +2.6 NIFTY points after 15 minutes (384 trades, about 1.5 a day). Still about break-even after costs
  with the bot's exits (-1.8 / -1.2 option pts), because:
- **The exits lose more than they should.** 844 of 2,130 trades ended on the dead-money scratch at -7.2 option pts
  on average. A simple exit (25-pt stop, trail from +15 pts giving back 40%, 30-minute limit) on the with-momentum
  trades was slightly positive in both halves (+0.4 / +0.1 option pts at 2-pt cost, +1.1 / +0.8 at 1.3-pt cost).
  That rule was picked after looking at the data, so it is a lead to test forward, not proof.

## Changes made
1. Real-money momentum gate (`live_min_mom30_pts`, default 35): a playbook trade is copied to Angel only when NIFTY
   moved at least 35 points in its direction over the last 30 minutes. Others stay on paper. On the test year this cuts
   real-money trades from 2,130 to 384 and the loss (3 lots, no day lock) from about -9.2 to -1.2 lakh.
2. pandas 3 candle-cache bug fixed (`history5m.hist5_load` wrote microseconds, read nanoseconds -> 1970 dates).

## Not changed
- The exits (`dead_money_scratch` and the trail live in the frozen `scalp_v4.py` simulator and in
  `context_filter.manage_scalp_tick`). The simple exit above should run in paper first.
- Nothing here shows a strategy that makes money after costs. The gate limits losses; it does not create an edge.
