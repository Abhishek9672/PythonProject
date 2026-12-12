# 1-year test: today's code, day profit lock at Rs 5,000 vs no lock

Run 12-Dec-2026 on code `e47841b`. Research only: no orders placed.

## What was tested
- **Market data:** real NSE Nifty / Bank Nifty / India VIX 1-minute candles, 3-Jan-2022 to 11-Dec-2026, from Upstox's public history API (the same source `history-1m` uses). Test year: **8-Dec-2025 to 11-Dec-2026, 250 trading days**.
- **Model:** the current `s1-v11` 5-minute model, trained with the test year sealed off (`holdout_days=250`). Every test-year trade is on days the model never saw.
- **Entries:** what actually reaches Angel today. That is the discovery practice stream in learning mode: `evaluate_discovery_strategies` plus the `s1_practice_check` rules (score of 0.75 or more, 2-minute spacing, 5-minute cooldown after a same-side stop, one position at a time, entries 9:20–15:00). Decisions are made on closed 5-minute bars.
- **Exits:** `simulate_single_trade_with_rescore` on 1-minute bars, with each playbook's own stop and target (stop, breakeven, 50% booking, trail, 3-minute dead-money scratch, time exit).
- **Costs:** 2.0 option points round trip (spread plus slippage), delta 0.5, lot 65. Brokerage, STT, fees and GST come from `day_lock.estimate_charges` (about Rs 136 per trade at 3 lots).
- **Day lock:** `niftybot/day_lock.py` unchanged, with `target_rs=5000` and the other settings at their defaults:
  - keep 50% above the target;
  - daily loss cap Rs 1,500;
  - give-back and losing-streak guards on;
  - every entry sized to fit the day's risk budget (`lots_within_budget`).

  The floor is updated with each trade's best open profit. A breach is filled at the floor minus 1 point.

## Result (3 lots, the live probe size)
| | Without lock | Lock Rs 5,000 (keep trading after lock) | Lock Rs 5,000, stop after lock |
|---|---|---|---|
| Year net (Rs) | **-12,07,922** | **-1,43,409** | -1,43,409 |
| Average per trading day | -4,832 | -574 | -574 |
| Trades | 2,130 | 597 (1,533 refused by the lock) | 597 |
| Green / red days | 63 / 187 | 36 / 212 | 36 / 212 |
| Days that reached +5,000 | 15 | 4 (5 days locked) | same |
| Best / worst day | +14,870 / -25,589 | +6,330 / -1,695 | same |
| Max drawdown | -12,07,922 | -1,44,883 | same |
| Green months | 0 of 13 | 0 of 13 | 0 of 13 |

At 5 lots: -19,45,053 without the lock and -1,47,638 with it. The lock caps the day's risk, so size barely matters once it is on.

**Cost check, 1.4 points round trip (best case live):** -9,34,052 without the lock and -1,25,477 with it, at 3 lots. The conclusion does not change.

## What it means
1. **The entry logic loses money before the lock does anything.** 32% of trades win, the average trade loses 2.2 option points, and every playbook is negative. At 3 lots that is about Rs -9.2 lakh from trading, plus about Rs 2.9 lakh of charges.
2. **The lock cuts the loss by 88%, mostly by shrinking size and stopping early, not by banking profit.** With a Rs 1,500 cap the risk budget usually allows only 1 lot (464 of 597 trades). After one or two losers the budget is gone and the day stops. That is why most days end between Rs -500 and -1,700.
3. **"Stop after lock" changed nothing.** Once the floor is set, the room above it is smaller than one lot's stop risk, so no new trades pass either way.
4. **The signal model approves no trades on this data.** The `s1` gate finds no tradable setup on selection (cost 4.08, the default estimate) or too few holdout trades (cost 2.0). In live, only the learning-mode practice trades reach Angel.

## Limits (why live will differ)
- Money-flow, OI lean, 30-minute view and option-chain gates cannot be rebuilt for past days and are left neutral. The live learner filter (`live_apply_learner`) is not applied.
- Live re-checks every few seconds on a rolling bar. This test decides on closed 5-minute bars, so it takes about 8.5 trades a day against 14–17 on 11-Dec.
- P&L is index points times delta 0.5 minus cost. Real option prices (theta, IV changes, spread spikes) are not modelled.
- Spot check, 11-Dec: the replay picked the same playbooks at similar times (09:35/09:40 CALL breakouts, 10:05/10:15 PUTs, 11:10 PUT `pdh_pdl_break`) and was small positive, as the real day was. One day proves little.

## Re-run
```
python nifty50_bot.py history-1m --years 5 --source upstox
python3 scripts/lock_backtest_1y_trades.py 2.0     # trades -> lock_backtest_1y/holdout_trades.csv
python3 scripts/lock_backtest_1y_lock.py           # lock vs no lock -> lock_backtest_1y/lock_results.json
```

## Found on the way
`history5m.hist5_load` writes the `.fastcache` timestamps in the index's own unit. Under pandas 3 that unit is microseconds, but the reader treats them as nanoseconds, so on the second load every candle is dated 1970. Training then reports "only 2 days of history". The test script deletes the cache to avoid this. The fix is `out.index.tz_convert("UTC").as_unit("ns").asi8` when saving.
