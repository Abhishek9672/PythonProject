import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { fetchIntradayMovers } from "../api";
import { fmtSgn, pnlCls } from "../gates";
import type { IntradayMover } from "../types";

type View = "BUY" | "SELL" | "ALL";

const rs = (v: number) => `₹${Math.round(v).toLocaleString("en-IN")}`;

function Row({ m }: { m: IntradayMover }) {
  const up = m.side === "BUY";
  return (
    <tr>
      <td><strong>{m.symbol}</strong></td>
      <td>{m.side === "NONE" ? "—" : <span className={up ? "up" : "down"}>{up ? "Buy" : "Sell short"}</span>}</td>
      <td className="r">{m.price.toFixed(2)}</td>
      <td className={`r ${pnlCls(m.day_pct)}`}>{fmtSgn(m.day_pct, 2)}%</td>
      <td className={`r ${m.vs_vwap_pct === null ? "" : pnlCls(m.vs_vwap_pct)}`}>{m.vs_vwap_pct === null ? "—" : `${fmtSgn(m.vs_vwap_pct, 2)}%`}</td>
      <td className="r">{m.rvol === null ? "—" : `${m.rvol.toFixed(1)}x`}</td>
      <td className="r">{m.score}/6</td>
      <td className="r">{m.setup ? m.stop.toFixed(2) : "—"}</td>
      <td className="r">{m.setup ? m.target.toFixed(2) : "—"}</td>
      <td className="r">{m.setup && m.qty > 0 ? `${m.qty} → ${rs(m.reward_rs)}` : "—"}</td>
      <td className="mut dk-small">{m.reasons.join(", ") || "no clear lean"}</td>
    </tr>
  );
}

/** Intraday stock screener: stocks that are trending today with volume, with stop and target levels.
 *  View only. The swing bot does not trade these. */
export function IntradayMoversCard() {
  const [view, setView] = useState<View>("BUY");
  const q = useQuery({ queryKey: ["intraday-movers"], queryFn: fetchIntradayMovers, refetchInterval: 60000 });
  const d = q.data;
  const rows = !d ? [] : view === "BUY" ? d.buy : view === "SELL" ? d.sell : d.all.slice(0, 25);

  return (
    <section className="nx-card">
      <div className="nx-card-hdr">
        <div>
          <div className="nx-card-title">Intraday movers</div>
          <div className="mut dk-small">
            {d?.ok
              ? `Nifty 50 stocks · session ${d.session} · last 5-minute candle ${d.as_of} IST · ${d.covered}/${d.universe} stocks read`
              : q.isLoading ? "Reading 5-minute candles for 50 stocks…" : "No stock data right now"}
          </div>
        </div>
        <div className="tg-seg" role="group" aria-label="Show">
          <button type="button" className={`btn btn-sm ${view === "BUY" ? "on" : ""}`} aria-pressed={view === "BUY"} onClick={() => setView("BUY")}>Buy setups {d ? d.buy.length : ""}</button>
          <button type="button" className={`btn btn-sm ${view === "SELL" ? "on" : ""}`} aria-pressed={view === "SELL"} onClick={() => setView("SELL")}>Sell setups {d ? d.sell.length : ""}</button>
          <button type="button" className={`btn btn-sm ${view === "ALL" ? "on" : ""}`} aria-pressed={view === "ALL"} onClick={() => setView("ALL")}>All stocks</button>
        </div>
      </div>
      <div className="nx-card-body">
        {q.isError || (d && !d.ok) ? (
          <div className="dk-empty">Stock data is not available ({d?.error || "request failed"}). It retries every minute.</div>
        ) : rows.length === 0 ? (
          <div className="dk-empty">{q.isLoading ? "Loading…" : `No ${view === "ALL" ? "" : view === "BUY" ? "buy " : "sell "}setups right now. A stock needs ${d?.min_score ?? 4} of 6 points on one side.`}</div>
        ) : (
          <div style={{ overflowX: "auto" }}>
            <table className="dk-table tabular">
              <thead>
                <tr>
                  <th>Stock</th><th>Side</th><th className="r">Price</th><th className="r">Day</th><th className="r">vs VWAP</th>
                  <th className="r">Volume</th><th className="r">Score</th><th className="r">Stop</th><th className="r">Target</th>
                  <th className="r">Qty → profit at target</th><th>Why</th>
                </tr>
              </thead>
              <tbody>{rows.map((m) => <Row key={m.symbol} m={m} />)}</tbody>
            </table>
          </div>
        )}
        <div className="dk-foot mut">
          Score counts: moved 0.4% or more, on the right side of VWAP and the 20-candle average, in the top or bottom 30% of the day's range,
          30-minute momentum, volume 1.2x normal. Quantity risks {rs(d?.risk_rs ?? 1000)} to the stop; the target is {d?.reward_x ?? 1.5}x the stop distance.
          Short selling is for intraday only and must be squared off before 3:15 pm. This is a screen, not a signal: it is not connected to the bot and does not place orders.
        </div>
      </div>
    </section>
  );
}
