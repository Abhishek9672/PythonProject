"""Command line (python nifty50_bot.py <command>)."""
from __future__ import annotations

import argparse
import json
import signal
import sys
from datetime import date, datetime
from datetime import time as dtime

import numpy as np
import pandas as pd

from .backtest import (
    backtest_report,
    backtest_universe,
    compare_report,
    compare_strategies,
    historical_blocks,
    historical_scores,
    portfolio_backtest,
    score_check,
    walk_forward,
    walk_forward_report,
)
from .config import (
    BASE_DIR,
    CFG,
    DECISIONS_FILE,
    IST,
    KILL_FILE,
    RISK_LOCK_FILE,
    ROOT_DIR,
    YF,
    get_nifty50_list,
    today_ist,
    use_live_files,
)
from .context_filter import s1_text
from .dashboard import m5_watch
from .data import DataFeed
from .docgen import generate_system_docs
from .engine import Bot
from .engine_ops import acquire_lock
from .execdb import STOP_REQUESTED, ExecDB
from .flow import flow_test
from .history5m import HIST1_DIR, HIST5_DIR, backfill_5m
from .indicators import add_indicators, bs_price
from .intraday_view import m5_report
from .logs import log
from .options import plan_option
from .overnight import overnight_analysis, overnight_text
from .portfolio_risk import s1_reconcile, s1_reconcile_text
from .scalp import s1_get_model, s1_reading
from .scalp_engine import ScalpEngine
from .signals import (
    closed_trades,
    equity_drawdown_pct,
    market_view,
    monthly_pnl,
    pretrade_checks,
    risk_limit_checks,
    scan_stocks,
    weekly_pnl,
)
from .sizing import nifty_lot_size, position_size
from .state import State
from .volume import VOL_BASKET, VOL_DIR, vol_backfill, vol_test, vol_test_1m, vol_text


def main():
    ap = argparse.ArgumentParser(description="Nifty 50 bot: 10% target / 5% stop loss")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("scan", help="check market + stocks now, no orders")
    b = sub.add_parser("backtest", help="test rules on history")
    b.add_argument("--period", default="5y", help="yfinance period, e.g. 3y, 5y, 10y")
    b.add_argument("--walk-forward", action="store_true",
                   help="also run a walk-forward test (24-month train, 6-month test windows)")
    b.add_argument("--compare", action="store_true",
                   help="walk-forward ALL rule variants (breakout/pullback x fixed/ATR/trailing) side by side")
    sub.add_parser("score-check", help="do live market scores predict the next day?")
    m5 = sub.add_parser("nifty-5m", help="chance Nifty closes lower on the next 5-min candle / 30 min")
    m5.add_argument("--watch", action="store_true", help="update after every 5-min candle until 3:30 PM")
    m5.add_argument("--detail", action="store_true", help="long explanation instead of the short summary")
    sub.add_parser("overnight", help="carry a CALL or PUT overnight? (analysis only, best near 3 PM)")
    hb = sub.add_parser("history-5m", help="download years of Nifty/Bank Nifty/VIX 5-min candles")
    hb.add_argument("--years", type=float, default=2.0)
    hb.add_argument("--source", choices=["auto", "upstox", "angel"], default="auto",
                    help="auto = Upstox (no login) then Angel One")
    h1 = sub.add_parser("history-1m", help="download years of Nifty/Bank Nifty/VIX 1-min candles (scalping)")
    h1.add_argument("--years", type=float, default=5.0)
    h1.add_argument("--source", choices=["auto", "upstox", "angel"], default="auto")
    hv = sub.add_parser("history-volume", help="download candles WITH volume for the 15 heaviest Nifty stocks")
    hv.add_argument("--years", type=float, default=5.0)
    hv.add_argument("--minutes", type=int, choices=[1, 5], default=5, help="1 = 1-minute candles (about 10-15 minutes)")
    vt = sub.add_parser("volume-test", help="does price-volume action improve the predictions? (unseen days)")
    vt.add_argument("--cost", type=float, default=None, help="option cost per trade in points (default: measured)")
    vt.add_argument("--no-1m", action="store_true", help="skip the 1-minute scalp part (faster)")
    vt.add_argument("--minutes", type=int, choices=[1, 5], default=5,
                    help="1 = minute-by-minute money flow (needs history-volume --minutes 1)")
    sub.add_parser("flow-test", help="does the recorded live money flow predict the next 1 / 30 minutes?")
    sc = sub.add_parser("scalp", help="5-minute (default) / 15-minute / 1-minute scalp model: honest test report and reading")
    sc.add_argument("--retrain", action="store_true", help="train again (refused while spec is frozen unless --unfreeze)")
    sc.add_argument("--tf", choices=["1m", "5m", "15m"], default="5m", help="decision-bar timeframe (default: 5m)")
    sc.add_argument("--compare-tf", action="store_true", help="benchmark 1m vs 5m vs 15m decision bars against option costs")
    sc.add_argument("--lock-tf", action="store_true", help="lock the production timeframe benchmark choice once")
    sc.add_argument("--check-stability", action="store_true", help="run 3 retrains on the same data and verify identical side/trade stability")
    sc.add_argument("--sync-fii", action="store_true", help="fetch latest real NSE FII/DII cash row into data/fii_dii_history.csv")
    sc.add_argument("--freeze", action="store_true", help="freeze active scalp specification for 200-trade forward test")
    sc.add_argument("--unfreeze", type=str, default=None, metavar="REASON",
                    help="explicitly unfreeze scalp spec and reset forward-test trade counter")
    db = sub.add_parser("dashboard", help="FastAPI + React 4-Workspace Terminal: http://127.0.0.1:8050")
    db.add_argument("--host", default="127.0.0.1")
    db.add_argument("--port", type=int, default=8050)
    db.add_argument("--no-browser", action="store_true", help="don't open the browser automatically")
    db.add_argument("--no-worker", action="store_true", help="don't auto-spawn paper bot subprocess")
    db.add_argument("--live", action="store_true", help="connect live NFO option broker adapter (requires confirm-live + Mac readiness)")
    db.add_argument("--broker", choices=["angel", "zerodha"], default="angel")
    wk = sub.add_parser("worker", help="standalone order & risk engine worker service (for systemd / Docker)")
    wk.add_argument("--live", action="store_true", help="place REAL orders")
    wk.add_argument("--broker", choices=["angel", "zerodha"], default="angel")
    wk.add_argument("--auto", action="store_true", help="exit on holidays and after market close")
    sub.add_parser("lakehouse", help="sync CSV ledgers & candles to Parquet and print DuckDB rollup")
    r = sub.add_parser("run", help="trade during market hours")
    r.add_argument("--live", action="store_true", help="place REAL orders")
    r.add_argument("--broker", choices=["angel", "zerodha"], default="angel",
                   help="broker for --live (default: angel)")
    r.add_argument("--auto", action="store_true",
                   help="for the scheduler: exit on holidays and after market close")
    ot = sub.add_parser("options-test", help="what-if: how CE/PE premiums react to Nifty moves")
    ot.add_argument("--days", type=int, default=1, help="days later to simulate (default 1)")
    ob = sub.add_parser("option-buy", help="manually open a PAPER Nifty option to test tracking")
    ob.add_argument("kind", choices=["CE", "PE"])
    stp = sub.add_parser("status", help="show open positions and P&L")
    stp.add_argument("--live", action="store_true", help="show the LIVE account files")
    sub.add_parser("stop", help="kill switch: block all new trades (exits keep working)")
    sub.add_parser("resume", help="turn the kill switch off")
    rp = sub.add_parser("report", help="performance report from closed trades")
    rp.add_argument("--live", action="store_true", help="report on LIVE trades")
    sub.add_parser("selfcheck", help="run the pre-market checks now (paper)")
    va = sub.add_parser("verify-audit", help="check the hash chain of the execution audit log")
    va.add_argument("--live", action="store_true")
    co = sub.add_parser("cancel-orders", help="LIVE emergency: cancel the bot's open BUY orders")
    co.add_argument("--broker", choices=["angel", "zerodha"], default="angel")
    sub.add_parser("confirm-live", help="approve LIVE worker for today only (creates expiring data/LIVE_CONFIRMED_YYYY-MM-DD)")
    sub.add_parser("mac-check", help="run pre-market Mac laptop readiness check (charger, caffeinate, net, clock, broker, >=10GB disk)")
    sub.add_parser("drill", help="practise paper failure drills (Wi-Fi drop, 60s heartbeat alert, mid-trade restart reconcile, phone /kill)")
    rc_p = sub.add_parser("reconcile", help="daily reconciliation: EV vs realized P&L, move accuracy, costs, blocked trades")
    rc_p.add_argument("--date", default=None, help="YYYY-MM-DD (default: today IST)")
    sub.add_parser("docs", help="generate docs/SYSTEM_SPEC.md from live code, saved model, and test count")
    args = ap.parse_args()
    if args.cmd is None:                     # plain "python nifty50_bot.py" opens the dashboard
        args = ap.parse_args(["dashboard"])
    if getattr(args, "live", False) or args.cmd == "cancel-orders":
        use_live_files()

    def _term(signum, frame):
        """Never interrupt an order mid-flight: ask the loop to stop at its next safe point.
        A second Ctrl+C forces an immediate stop."""
        if STOP_REQUESTED.is_set() and signum == signal.SIGINT:
            raise KeyboardInterrupt
        STOP_REQUESTED.set()
        log.info("Stop requested - finishing the current step, then shutting down safely")
    signal.signal(signal.SIGTERM, _term)
    signal.signal(signal.SIGINT, _term)

    if args.cmd == "scan":
        feed = DataFeed()
        data = feed.bulk_stocks(get_nifty50_list(), "2y")
        view = market_view(feed, data)
        print("\nMARKET VIEW  (points: + bullish / - bearish)")
        print("\n".join("  " + x for x in view["lines"]))
        for h in view["hard_blocks"]:
            print(f"  HARD BLOCK: {h}")
        print(f"  => score {view['score']:+d}  =>  {view['regime5']}  (confidence {view['confidence']}%, "
              f"data: {view['coverage']})")
        print("  => by category: " + ", ".join(f"{k} {v:+d}" for k, v in view["categories"].items()))
        print(f"  => stock buying: {'ALLOWED' if view['allow_stocks'] else 'NOT allowed today'}\n")

        print("PRE-TRADE SAFETY CHECKS (all must pass for any new trade)")
        checks = pretrade_checks(view, State())
        for name, ok, detail in checks:
            print(f"  {'PASS' if ok else 'FAIL'}  {name:<28} {detail}")
        blocked = [c[0] for c in checks if not c[1]]
        print(f"  => {'BLOCKED: ' + ', '.join(blocked) if blocked else 'all checks passed'}\n")
        print("NIFTY OPTION IDEA (paper)" + (" - would NOT be placed while blocked" if blocked else ""))
        plan = plan_option(feed, view, CFG.risk.capital)
        if isinstance(plan, str):
            print(f"  none: {plan}")
        else:
            print(f"  BUY NIFTY {plan['expiry']:%d-%b-%Y} {plan['strike']:.0f} {plan['kind']}  "
                  f"premium {plan['premium']:.2f} ({plan['source']})  {plan['lots']} lot = {plan['qty']} qty  "
                  f"cost Rs {plan['premium'] * plan['qty']:,.0f}  SL {plan['stop_loss']}  TGT {plan['target']}")
            print(f"  liquidity: {plan['liquidity']}")

        sigs = scan_stocks(feed, data)
        print("\nSTOCKS PASSING ALL FILTERS" + ("" if view["allow_stocks"] and not blocked
                                               else " (would NOT be bought now)"))
        if not sigs:
            print("  none today")
        for s in sigs:
            qty = position_size(s["close"], CFG.risk.capital)
            print(f"  {s['symbol']:<12} close {s['close']:>9.2f}  RSI {s['rsi']:>5}  "
                  f"ADX {s['adx']:>5}  vol {s['vol_x']}x  vs Nifty {s['rs']:+}%  qty {qty}  "
                  f"SL {s['close'] * 0.95:.2f}  TGT {s['close'] * 1.10:.2f}")

    elif args.cmd == "backtest":
        feed = DataFeed()
        current = get_nifty50_list()
        universe = backtest_universe(current)
        data = feed.bulk_stocks(universe, args.period)
        nifty = feed.history(YF["nifty"], args.period)
        def _close(k):
            try:
                return feed.history(YF[k], args.period)["Close"]
            except Exception:
                return None
        vix = _close("vix")
        ind = {s: add_indicators(df, nifty["Close"]) for s, df in data.items() if len(df) > 260}
        us = {k: v for k in ("sp500", "nasdaq") if (v := _close(k)) is not None}
        macro = {k: v for k in ("crude", "usdinr") if (v := _close(k)) is not None}
        score = historical_scores(nifty, vix, us, macro, ind)
        blocks = historical_blocks(nifty)
        gate = score.where(~blocks.reindex(score.index, fill_value=False), -99)
        print(f"Universe: {len(data)} stocks (current Nifty 50 + NSE constituent changes 2019-2026).")
        t1, e1 = portfolio_backtest(data, nifty["Close"], vix, None, current=set(current))
        t2, e2 = portfolio_backtest(data, nifty["Close"], vix, gate, current=set(current))
        print(backtest_report(t1, e1, "Stock rules only (portfolio limits, costs, VIX/ATR sizing)"))
        print(backtest_report(t2, e2, "With market gate: score (trend, VIX, US, macro, breadth) + "
                                      "sideways / gap-reversal / weak-day blocks"))
        print("  Not replayed (no free history): FII/DII, put-call ratio, results dates, 15-min data "
              "(daily proxies used instead).")
        if args.compare:
            print("Comparing 5 rule variants with walk-forward - this takes a few minutes...")
            cmp_df = compare_strategies(data, nifty["Close"], vix, gate, current=set(current))
            first = nifty["Close"].index[CFG.stock.ema_slow + 60] + pd.DateOffset(months=24)
            nc = nifty["Close"][nifty["Close"].index >= first]
            yrs = max((nc.index[-1] - nc.index[0]).days / 365.25, 1e-9)
            print(compare_report(cmp_df, ((nc.iloc[-1] / nc.iloc[0]) ** (1 / yrs) - 1) * 100))
            cmp_df.to_csv(BASE_DIR / "strategy_comparison.csv", index=False)
        if args.walk_forward:
            folds, wt, we = walk_forward(data, nifty["Close"], vix, gate, current=set(current))
            print(walk_forward_report(folds, wt, we))
            folds.to_csv(BASE_DIR / "walk_forward_folds.csv", index=False)
        bh = (nifty["Close"].iloc[-1] / nifty["Close"].iloc[CFG.stock.ema_slow + 60] - 1) * 100
        print(f"\nBenchmark: Nifty 50 buy-and-hold over the same period {bh:+.1f}%")
        out = BASE_DIR / "backtest_trades.csv"
        t1.assign(gate="no").pipe(lambda x: pd.concat([x, t2.assign(gate="yes")])).to_csv(out, index=False)
        pd.DataFrame({"no_gate": e1, "with_gate": e2}).to_csv(BASE_DIR / "backtest_equity.csv")
        print(f"Trades: {out.name} | daily equity: backtest_equity.csv")

    elif args.cmd == "overnight":
        feed = DataFeed()
        try:
            hol = feed.nse_holidays()
        except Exception:
            hol = None
        print(overnight_text(overnight_analysis(feed, holidays=hol)))

    elif args.cmd == "history-5m":
        print(f"Downloading {args.years:g} years of 5-min candles ({args.source})... a few minutes")
        try:
            src, got = backfill_5m(args.years, args.source)
        except Exception as e:
            sys.exit(f"Download failed - {e}")
        print(f"Source: {src}")
        for sym, n in got.items():
            print(f"  {sym:<11} {n} trading days of 5-min candles saved in {HIST5_DIR.name}/")
        print("Next dashboard / nifty-5m start trains on this history (first run of the day takes ~30-60 s).")

    elif args.cmd == "history-1m":
        print(f"Downloading {args.years:g} years of 1-min candles ({args.source})... about 5-10 minutes")
        try:
            src, got = backfill_5m(args.years, args.source, minutes=1)
        except Exception as e:
            sys.exit(f"Download failed - {e}")
        print(f"Source: {src}")
        for sym, n in got.items():
            print(f"  {sym:<11} {n} trading days of 1-min candles saved in {HIST1_DIR.name}/")
        print("Next: python nifty50_bot.py scalp   (trains and tests the 1-minute model, 2-5 minutes)")

    elif args.cmd == "history-volume":
        print(f"Downloading {args.years:g} years of {args.minutes}-min candles with volume for {len(VOL_BASKET)} stocks "
              f"(Upstox, about {'10-15' if args.minutes == 1 else '5-10'} minutes; months already saved are skipped)...")
        try:
            got = vol_backfill(args.years, minutes=args.minutes, progress=lambda m: print("  " + m, flush=True))
        except PermissionError as e:
            sys.exit(f"Download failed - {e}")
        print(f"Saved in {VOL_DIR.relative_to(ROOT_DIR)}/. Next: python nifty50_bot.py volume-test"
              + (" --minutes 1" if args.minutes == 1 else ""))

    elif args.cmd == "volume-test":
        print("Testing price-volume inputs on unseen days (5-min, 30-min and 1-minute scalp; 3-6 minutes)...")
        if args.minutes == 1:
            R = vol_test_1m(progress=lambda m: print("  " + m, flush=True), cost=args.cost)
        else:
            R = vol_test(progress=lambda m: print("  " + m, flush=True), cost=args.cost, include_1m=not args.no_1m)
        try:
            (BASE_DIR / f"volume_test_{args.minutes}m.json").write_text(json.dumps(R, default=str, indent=1))
        except Exception as e:
            log.warning("Could not write volume_test_%dm.json: %s", args.minutes, e)
        print(vol_text(R))

    elif args.cmd == "flow-test":
        R = flow_test()
        print(vol_text(R).replace("PRICE-VOLUME TEST", "MONEY-FLOW TEST").replace("heavyweight stocks", "stocks")
              if R.get("ok") else "MONEY-FLOW TEST: " + R["reason"])

    elif args.cmd == "scalp":
        from .scalp import S1_DEFAULT_TF, s1_cost_pts, s1_history, s1_train
        from .scalp_parity import verify_retrain_stability
        from .scalp_pipeline import (
            S1_STABILITY_AUDIT_FILE,
            SpecFrozenError,
            ensure_fii_dii_history,
            fetch_and_append_nse_fii_dii,
            freeze_scalp_spec,
            s1_benchmark_text,
            s1_benchmark_timeframes,
            s1_resample_ohlcv,
            unfreeze_scalp_spec,
        )
        from .scalp_v4 import load_historical_related_factors

        ensure_fii_dii_history()
        if getattr(args, "sync_fii", False):
            fii_res = fetch_and_append_nse_fii_dii(feed=DataFeed())
            print(f"FII/DII sync: {json.dumps(fii_res)}")
        if getattr(args, "unfreeze", None):
            uf = unfreeze_scalp_spec(reason=str(args.unfreeze))
            print(
                f"SPEC UNFROZEN (reset #{uf['unfreeze_count']}): forward-test counter reset at {uf['unfrozen_at']} "
                f"({uf['unfreeze_reason']})."
            )
        if getattr(args, "check_stability", False):
            tf_min_st = int(args.tf.rstrip("m"))
            d_n = s1_resample_ohlcv(s1_history(YF["nifty"]), tf_min_st) if tf_min_st > 1 else s1_history(YF["nifty"])
            d_b = s1_resample_ohlcv(s1_history(YF["banknifty"]), tf_min_st) if tf_min_st > 1 else s1_history(YF["banknifty"])
            d_v = s1_resample_ohlcv(s1_history(YF["vix"]), tf_min_st) if tf_min_st > 1 else s1_history(YF["vix"])
            if d_n is None or not len(d_n):
                sys.exit("No 1-minute Nifty history found — run: python nifty50_bot.py history-1m")
            rel_st = load_historical_related_factors(d_n.index, d_n)
            st_rules = {
                "tf_min": tf_min_st,
                "first_min": max(5, tf_min_st) if tf_min_st > 1 else 5,
                "last_min": 345 if tf_min_st >= 15 else 355,
            }
            stab = verify_retrain_stability(
                d_n, d_b, d_v, cost=s1_cost_pts(), rules=st_rules, related=rel_st, runs=3,
                save_path=S1_STABILITY_AUDIT_FILE,
            )
            print(json.dumps(stab, indent=2, default=str))
            print(f"Saved 3-run stability audit to {S1_STABILITY_AUDIT_FILE}")
            if not stab.get("stable"):
                sys.exit("STABILITY CHECK FAILED: retrain outputs differed across runs")
            return
        if getattr(args, "compare_tf", False):
            d_n = s1_history(YF["nifty"])
            d_b = s1_history(YF["banknifty"])
            d_v = s1_history(YF["vix"])
            if d_n is None or not len(d_n):
                sys.exit("No 1-minute Nifty history found — run: python nifty50_bot.py history-1m")
            rep = s1_benchmark_timeframes(
                d_n, d_b, d_v, cost=s1_cost_pts(),
                progress=lambda m: print("  " + m),
                lock_choice=bool(getattr(args, "lock_tf", False)),
                force_rerun=bool(getattr(args, "lock_tf", False)),
            )
            print(s1_benchmark_text(rep))
        elif getattr(args, "tf", S1_DEFAULT_TF) != S1_DEFAULT_TF:
            tf_min = int(args.tf.rstrip("m"))
            print(f"Training & auditing {args.tf} research scalp model on 5-year history...")
            d_n = s1_resample_ohlcv(s1_history(YF["nifty"]), tf_min) if tf_min > 1 else s1_history(YF["nifty"])
            d_b = s1_resample_ohlcv(s1_history(YF["banknifty"]), tf_min) if tf_min > 1 else s1_history(YF["banknifty"])
            d_v = s1_resample_ohlcv(s1_history(YF["vix"]), tf_min) if tf_min > 1 else s1_history(YF["vix"])
            if d_n is None or not len(d_n):
                sys.exit("No 1-minute Nifty history found — run: python nifty50_bot.py history-1m")
            M_tf = s1_train(d_n, d_b, d_v, cost=s1_cost_pts(), rules={"tf_min": tf_min}, progress=lambda m: print("  " + m))
            print(s1_text(M_tf).replace("SCALP 1-MIN", f"SCALP {args.tf.upper()}"))
        else:
            print(f"Loading / training the {S1_DEFAULT_TF} scalp model...")
            try:
                M = s1_get_model(args.retrain, progress=lambda m: print("  " + m), tf=S1_DEFAULT_TF)
            except SpecFrozenError as exc:
                sys.exit(f"BLOCKED BY SPEC FREEZE: {exc}")
            R = None
            if M.get("ok"):
                eng = ScalpEngine(DataFeed())
                eng.M = M
                eng.load_tails()
                now = datetime.now(IST)
                fr = eng.frames(now, forming=False)
                if fr["nifty"] is not None and len(fr["nifty"]):
                    tf_m = int(M.get("tf_min", 15))
                    d_r = s1_resample_ohlcv(fr["nifty"], tf_m) if tf_m > 1 else fr["nifty"]
                    b_r = s1_resample_ohlcv(fr["bank"], tf_m) if tf_m > 1 else fr["bank"]
                    v_r = s1_resample_ohlcv(fr["vix"], tf_m) if tf_m > 1 else fr["vix"]
                    if d_r is not None and len(d_r):
                        R = s1_reading(M, d_r.tail(900), b_r, v_r, now)
            print(s1_text(M, R))
            if getattr(args, "freeze", False) and M.get("ok"):
                try:
                    fz = freeze_scalp_spec(
                        M,
                        target_trades=100,
                        review_min_trades=50,
                        review_target_trades=100,
                        require_clean_git=True,
                    )
                except ValueError as exc_fz:
                    sys.exit(f"FREEZE REFUSED: {exc_fz}")
                print(
                    f"\nSPEC FROZEN: {fz['version']} ({fz['tf']} · {fz['spec_id']} · commit {fz['git_commit']}) "
                    f"at {fz['frozen_since']} -> target {fz['review_min_trades']}-{fz['review_target_trades']} forward trades "
                    f"| strict go-live gate >= {fz['go_live_min_trades']} trades, DSR >= {fz['go_live_min_dsr']}."
                )

    elif args.cmd == "dashboard":
        if getattr(args, "live", False):
            from .worker_service import verify_live_worker_authorization
            try:
                verify_live_worker_authorization(live=True, auto=False)
            except PermissionError as exc_live_d:
                sys.exit(str(exc_live_d))
            ans_d = input("LIVE dashboard connects real NFO option orders. Type YES to continue: ")
            if ans_d.strip() != "YES":
                sys.exit("Aborted.")
        from .api_server import run_fastapi_server
        run_fastapi_server(
            host=getattr(args, "host", "127.0.0.1"),
            port=args.port,
            open_browser=not args.no_browser,
            spawn_worker=not getattr(args, "no_worker", False),
            live=bool(getattr(args, "live", False)),
            broker=getattr(args, "broker", "angel"),
        )

    elif args.cmd == "worker":
        from .worker_service import run_worker_service
        run_worker_service(live=args.live, broker=args.broker, auto=args.auto)

    elif args.cmd == "lakehouse":
        from .lakehouse import LAKEHOUSE
        LAKEHOUSE.sync_all(force=True)
        print(json.dumps(LAKEHOUSE.summary(), indent=2, default=str))

    elif args.cmd == "nifty-5m":
        feed = DataFeed()
        if args.watch:
            m5_watch(feed, detail=args.detail)
        else:
            text, row = m5_report(feed, detail=args.detail)
            print(text)

    elif args.cmd == "score-check":
        feed = DataFeed()
        print(score_check(DECISIONS_FILE, feed.history(YF["nifty"], "2y")["Close"]))

    elif args.cmd == "verify-audit":
        with ExecDB() as db_audit:
            ok, msg = db_audit.verify_chain()
        print(("OK: " if ok else "TAMPERING OR CORRUPTION DETECTED: ") + msg)
        sys.exit(0 if ok else 2)

    elif args.cmd == "selfcheck":
        bot = Bot()
        probs = bot.startup_checks()
        print("All pre-market checks passed." if not probs else "Problems:\n  " + "\n  ".join(probs))
        lot = nifty_lot_size()
        print(f"NIFTY option lot size in use: {lot}")
        for n, ok, d in risk_limit_checks(bot.state, 0):
            print(f"  {'PASS' if ok else 'FAIL'}  {n:<22} {d}")

    elif args.cmd == "cancel-orders":
        bot = Bot(live=True, broker=args.broker)
        known = bot.db.known_broker_ids()
        oo = bot.broker.open_orders()
        mine = [o for o in oo if str(o.get("orderid") or o.get("order_id")) in known
                and (o.get("transactiontype") or o.get("transaction_type")) == "BUY"]
        for o in mine:
            boid = str(o.get("orderid") or o.get("order_id"))
            bot.broker._cancel(boid)
            row = bot.db.by_broker_id(boid)
            if row:
                bot.db.update(row["id"], status="CANCELLED", note="emergency cancel by user")
            print(f"Cancelled {boid}")
        print(f"{len(mine)} bot BUY order(s) cancelled; {len(oo) - len(mine)} other open order(s) left "
              "untouched. Exits and GTTs were NOT changed.")

    elif args.cmd == "stop":
        KILL_FILE.write_text(f"{datetime.now(IST).isoformat(timespec='seconds')} by user")
        print("Kill switch ON - no new trades. Open positions keep their stop loss/target.")
        print("A running bot will also cancel any entry order still working (live).")
        print("Turn off with:  python nifty50_bot.py resume")

    elif args.cmd == "resume":
        if not KILL_FILE.exists() and not RISK_LOCK_FILE.exists():
            sys.exit("Nothing to resume - no kill switch or risk lock is active.")
        if RISK_LOCK_FILE.exists():
            print("RISK LOCK:", json.loads(RISK_LOCK_FILE.read_text())["reason"])
        if KILL_FILE.exists():
            print("KILL SWITCH:", KILL_FILE.read_text().strip())
        if input("Type RESUME to allow new trades again: ").strip() != "RESUME":
            sys.exit("Not resumed.")
        with ExecDB() as db_res:
            db_res.event("-", "RESUMED_BY_USER", f"kill={KILL_FILE.exists()} lock={RISK_LOCK_FILE.exists()}")
        KILL_FILE.unlink(missing_ok=True)
        RISK_LOCK_FILE.unlink(missing_ok=True)
        print("Resumed - new trades allowed again (all other limits still apply).")

    elif args.cmd == "report":
        df = closed_trades()
        if df.empty:
            sys.exit("No closed trades yet.")
        df["pnl"] = pd.to_numeric(df["pnl"], errors="coerce").fillna(0)
        df["type"] = np.where(df["symbol"].astype(str).str.startswith("NIFTY "), "option", "stock")
        w, losses = df[df.pnl > 0], df[df.pnl <= 0]
        eq = df["pnl"].cumsum()
        dd = float((eq - eq.cummax()).min())
        streak = mx = 0
        for v in df["pnl"]:
            streak = streak + 1 if v < 0 else 0
            mx = max(mx, streak)
        pf = w.pnl.sum() / abs(losses.pnl.sum()) if len(losses) and losses.pnl.sum() != 0 else float("inf")
        print(f"\nClosed trades     : {len(df)}  (stocks {sum(df.type == 'stock')}, options {sum(df.type == 'option')})")
        costs = pd.to_numeric(df.get("costs", pd.Series(dtype=float)), errors="coerce").fillna(0)
        print(f"Net P&L           : Rs {df.pnl.sum():+,.0f}  (after est. charges Rs {costs.sum():,.0f})")
        for col, lab in (("entry_slippage", "entry"), ("exit_slippage", "exit")):
            v = pd.to_numeric(df.get(col, pd.Series(dtype=float)), errors="coerce").dropna()
            if len(v):
                print(f"Avg {lab} slippage : {v.mean():+.3f}%")
        print(f"Win rate          : {len(w) / len(df) * 100:.1f}%")
        print(f"Avg win / loss    : Rs {w.pnl.mean() if len(w) else 0:+,.0f} / Rs {losses.pnl.mean() if len(losses) else 0:+,.0f}")
        print(f"Profit factor     : {pf:.2f}   (above 1.0 = profitable)")
        print(f"Expectancy        : Rs {df.pnl.mean():+,.0f} per trade")
        print(f"Max drawdown      : Rs {dd:,.0f}")
        print(f"Worst loss streak : {mx}")
        print("\nBy type:")
        print(df.groupby("type")["pnl"].agg(trades="count", total="sum", avg="mean").round(0).to_string())
        print("\nBy exit reason:")
        print(df.groupby("reason")["pnl"].agg(trades="count", total="sum").round(0).to_string())
        if DECISIONS_FILE.exists():
            d = pd.read_csv(DECISIONS_FILE)
            print(f"\nDecisions logged  : {len(d)} scans - see decisions.csv")

    elif args.cmd == "status":
        st, rc = State(), CFG.risk
        with ExecDB() as db:
            mode = "LIVE" if getattr(args, "live", False) else "PAPER"
            print(f"\n=== {mode} STATUS  {datetime.now(IST):%a %d-%b %H:%M IST} ===")
            if KILL_FILE.exists():
                print("  KILL SWITCH ON:", KILL_FILE.read_text().strip())
            if RISK_LOCK_FILE.exists():
                print("  RISK LOCK:", json.loads(RISK_LOCK_FILE.read_text())["reason"])
            t, d = db.last_snapshot("decision")
            if d:
                print(f"\nMarket (last scan {t[11:16]}): {d.get('regime5')} score {d.get('score'):+d}, "
                      f"confidence {d.get('confidence')}%, confirmed {d.get('confirmed') or '-'}")
                print(f"  categories: {d.get('categories')}")
                print(f"  outcome: {d.get('outcome')}")
            print("\nPositions:")
            for p in st.positions.values():
                prot = "paper" if mode == "PAPER" else ("protected at broker" if p.protected else "NOT PROTECTED")
                pend = f" | SELL PENDING {p.exit_order}" if p.exit_order else ""
                print(f"  {p.symbol:<12} x{p.qty} @ {p.entry} | SL {p.stop_loss} | TGT {p.target} | "
                      f"since {p.entry_date} | {prot}{pend}")
            for o in st.options.values():
                print(f"  {o.name:<26} x{o.qty} @ {o.entry} | SL {o.stop_loss} | TGT {o.target} | [{o.source}]")
            if not st.positions and not st.options:
                print("  none")
            tp, pnl = db.last_snapshot("pnl")
            unreal = (pnl or {}).get("unrealised_net", 0.0)
            print(f"\nP&L (net of charges): today {st.realised_today:+,.0f} realised, {unreal:+,.0f} open "
                  f"(as of {tp[11:16] if tp else '-'}); total {st.realised_total:+,.0f}")
            open_risk = sum(max(0.0, p.entry - p.stop_loss) * p.qty for p in st.positions.values()) + \
                sum(max(0.0, o.entry - o.stop_loss) * o.qty for o in st.options.values())
            used = sum(p.entry * p.qty for p in st.positions.values()) + sum(o.entry * o.qty for o in st.options.values())
            print("\nRisk used:")
            print(f"  daily    {st.realised_today + min(0, unreal):+9,.0f} of -{rc.capital * rc.daily_loss_limit_pct / 100:,.0f}")
            print(f"  weekly   {weekly_pnl():+9,.0f} of -{rc.capital * CFG.safety.weekly_loss_limit_pct / 100:,.0f}")
            print(f"  monthly  {monthly_pnl():+9,.0f} of -{rc.capital * rc.monthly_loss_limit_pct / 100:,.0f}")
            print(f"  drawdown {equity_drawdown_pct(unreal):8.1f}% of {rc.max_drawdown_pct}%")
            print(f"  open risk Rs {open_risk:,.0f} of {rc.capital * rc.max_open_risk_pct / 100:,.0f} | "
                  f"capital in use Rs {used:,.0f} of {rc.capital:,.0f}")
            un = db.unresolved()
            print(f"\nOrders with unresolved status: {len(un)}")
            for o in un:
                print(f"  {o['status']:<16} {o['side']} {o['symbol']} x{o['qty']} filled {o['filled_qty']} "
                      f"(broker id {o['broker_order_id'] or '-'})")
            tr, rec = db.last_snapshot("reconcile")
            if rec:
                print(f"\nBroker reconciliation ({tr[11:16]}): {'OK' if rec.get('ok') else 'MISMATCH'} "
                      + " ".join(f"{k}={v}" for k, v in rec.items() if k != "ok" and v))
            tf, fr = db.last_snapshot("freshness")
            if fr:
                print(f"\nData sources (as of {tf[11:16]}):")
                for src, v in sorted(fr.items()):
                    print(f"  {'OK  ' if v['ok'] else 'FAIL'} {src:<28} data {v.get('data_time') or '-'}"
                          + (f"  ({v['error']})" if v.get("error") else ""))
            rows = db.con.execute("SELECT ts, symbol, detail FROM risk_checks WHERE ok=0 "
                                  "ORDER BY rowid DESC LIMIT 3").fetchall()
            if rows:
                print("\nLast refused trades:")
                for ts_, sym, det in rows:
                    print(f"  {ts_[5:16]} {sym}: {det[:110]}")

    elif args.cmd == "run":
        if args.live and args.auto:
            sys.exit("Auto-start is for paper trading only. Start live mode by hand.")
        if args.live:
            from .worker_service import verify_live_worker_authorization
            try:
                verify_live_worker_authorization(live=True, auto=args.auto)
            except PermissionError as exc_live:
                sys.exit(str(exc_live))
            ans = input("LIVE mode places real orders with real money. Type YES to continue: ")
            if ans.strip() != "YES":
                sys.exit("Aborted.")
        acquire_lock(live=args.live)
        bot = Bot(live=args.live, broker=args.broker)
        bot.run(auto=args.auto)

    elif args.cmd == "options-test":
        feed = DataFeed()
        oc = CFG.options
        vix = feed.spot(YF["vix"])
        spot = feed.spot(YF["nifty"])
        print(f"\nNifty {spot:,.0f} | India VIX {vix:.1f} | capital Rs {CFG.risk.capital:,.0f}")
        print(f"Exits: target +{oc.target_pct:.0f}% / stop loss -{oc.stop_loss_pct:.0f}% on premium\n")
        for kind, regime in (("CE", "BULLISH"), ("PE", "BEARISH")):
            plan = plan_option(feed, {"regime": regime, "score": 0, "hard_blocks": [], "vix": vix},
                               CFG.risk.capital)
            if isinstance(plan, str):
                print(f"{kind}: {plan}\n")
                continue
            K, exp, px, q = plan["strike"], plan["expiry"], plan["premium"], plan["qty"]
            print(f"{kind}  NIFTY {exp:%d-%b-%Y} {K:.0f} {kind} @ {px:.2f} ({plan['source']}), "
                  f"{plan['lots']} lot = {q} qty, cost Rs {px * q:,.0f}")
            print(f"    SL {plan['stop_loss']}  TGT {plan['target']}")
            print(f"    If Nifty moves ... in {args.days} day(s) (VIX unchanged, estimated):")
            t_now = (datetime.combine(exp, dtime(15, 30), IST) - datetime.now(IST)).total_seconds() / 86400
            T = max(t_now - args.days, 0) / 365
            base = bs_price(spot, K, t_now / 365, oc.risk_free, vix / 100, kind)
            for mv in (-2, -1, -0.5, 0, 0.5, 1, 2):
                new = bs_price(spot * (1 + mv / 100), K, T, oc.risk_free, vix / 100, kind)
                chg = (new / base - 1) * 100
                if chg >= oc.target_pct:
                    pnl, tag = base * q * oc.target_pct / 100, "-> TARGET, bot books profit"
                elif chg <= -oc.stop_loss_pct:
                    pnl, tag = -base * q * oc.stop_loss_pct / 100, "-> STOP LOSS, bot exits"
                else:
                    pnl, tag = (new - base) * q, "(still open)"
                print(f"      Nifty {mv:+.1f}% ({spot * (1 + mv / 100):,.0f}): premium {chg:+6.1f}%  "
                      f"P&L Rs {pnl:+8,.0f}  {tag}")
            print()
        print("Note: 'flat' still loses money each day - that is time decay (theta).")

    elif args.cmd == "option-buy":
        bot = Bot()
        if bot.state.options:
            sys.exit("A paper option is already open - check with: python nifty50_bot.py status")
        vix = bot.feed.spot(YF["vix"])
        regime = "BULLISH" if args.kind == "CE" else "BEARISH"
        bot.option_entry({"regime": regime, "score": 0, "hard_blocks": [], "vix": vix},
                         {"regime": regime})
        if bot.state.options:
            print("Opened. It will be tracked when you run:  python nifty50_bot.py run")

    elif args.cmd == "reconcile":
        d_arg = date.fromisoformat(args.date) if args.date else None
        print(s1_reconcile_text(s1_reconcile(d_arg)))

    elif args.cmd == "docs":
        path, _ = generate_system_docs()
        print(f"Generated specification: {path}")

    elif args.cmd == "mac-check":
        from .mac_guard import check_mac_live_readiness, format_mac_readiness_text

        rep_m = check_mac_live_readiness(BASE_DIR)
        print(format_mac_readiness_text(rep_m))
        if not rep_m.get("ok"):
            sys.exit(1)

    elif args.cmd == "drill":
        from .mac_guard import run_paper_failure_drills

        dr = run_paper_failure_drills()
        print("PAPER FAILURE DRILLS (Point 29):")
        for k_d, v_d in dr["drills"].items():
            print(f"  [{'PASS' if v_d['ok'] else 'FAIL'}] {k_d:<32} {v_d['detail']}")
        if not dr["ok"]:
            sys.exit(1)

    elif args.cmd == "confirm-live":
        from .worker_service import write_live_confirm_token
        d_now = today_ist()
        ans = input(
            f"LIVE mode places real orders with real money. Type YES to approve live trading for {d_now.isoformat()} only: "
        )
        if ans.strip() != "YES":
            sys.exit("Aborted.")
        tok_path = write_live_confirm_token(BASE_DIR, today=d_now)
        print(f"Created 1-day live confirmation token: {tok_path} (expires automatically tomorrow)")
