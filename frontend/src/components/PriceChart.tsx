import { useEffect, useRef, useState } from "react";
import { CHART_PALETTE } from "../theme";
import {
  ColorType,
  CrosshairMode,
  LineStyle,
  createChart,
  type IChartApi,
  type IPriceLine,
  type ISeriesApi,
  type SeriesMarker,
  type Time,
  type UTCTimestamp,
} from "lightweight-charts";
import type { BarPoint, ScalpClosedTradeRow, ScalpPosition } from "../types";

interface PriceChartProps {
  bars: BarPoint[];
  tf: "1m" | "5m" | "15m";
  theme: "dark" | "light";
  livePrice: number | null;
  openPosition: ScalpPosition | null;
  recentTrades?: ScalpClosedTradeRow[];
}

interface ChartLayers {
  vwap: boolean;
  ema: boolean;
  levels: boolean;
  regime: boolean;
  trades: boolean;
}
const DEFAULT_LAYERS: ChartLayers = { vwap: true, ema: true, levels: true, regime: true, trades: true };
function loadLayers(): ChartLayers {
  try {
    const raw = typeof window !== "undefined" ? window.localStorage.getItem("nifty50_chart_layers") : null;
    return raw ? { ...DEFAULT_LAYERS, ...JSON.parse(raw) } : DEFAULT_LAYERS;
  } catch {
    return DEFAULT_LAYERS;
  }
}
const CHART_H = 430;
const parseKRs = (t: string): number => {
  const m = /([+−-])(\d+(?:\.\d+)?)(k?)/.exec(t);
  if (!m) return 0;
  const v = Number(m[2]) * (m[3] ? 1000 : 1);
  return m[1] === "+" ? v : -v;
};
const kRs = (v: number) => `${v >= 0 ? "+" : "−"}${Math.abs(v) >= 1000 ? `${(Math.abs(v) / 1000).toFixed(1)}k` : Math.round(Math.abs(v))}`;

export function PriceChart({
  bars,
  tf,
  theme,
  livePrice,
  openPosition,
  recentTrades = [],
}: PriceChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const candleRef = useRef<ISeriesApi<"Candlestick"> | null>(null);
  const regimeBgRef = useRef<ISeriesApi<"Histogram"> | null>(null);
  const vwapRef = useRef<ISeriesApi<"Line"> | null>(null);
  const emaRef = useRef<ISeriesApi<"Line"> | null>(null);
  const linesRef = useRef<IPriceLine[]>([]);
  const refLinesRef = useRef<IPriceLine[]>([]);
  const fittedKeyRef = useRef<string>("");
  const barsByTimeRef = useRef<Map<number, BarPoint>>(new Map());
  const [hoverBar, setHoverBar] = useState<BarPoint | null>(null);
  const [layers, setLayers] = useState<ChartLayers>(loadLayers);
  const toggleLayer = (k: keyof ChartLayers) =>
    setLayers((cur) => {
      const next = { ...cur, [k]: !cur[k] };
      try {
        window.localStorage.setItem("nifty50_chart_layers", JSON.stringify(next));
      } catch {
        /* storage unavailable: keep in memory */
      }
      return next;
    });

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const pal = CHART_PALETTE[theme];
    const chart = createChart(el, {
      width: el.clientWidth,
      height: CHART_H,
      layout: {
        background: { type: ColorType.Solid, color: pal.bg },
        textColor: pal.text,
        fontFamily: 'system-ui, -apple-system, "SF Pro Text", "Segoe UI", Roboto, sans-serif',
        fontSize: 12,
      },
      grid: {
        vertLines: { visible: false, color: pal.grid },
        horzLines: { color: pal.grid },
      },
      crosshair: {
        mode: CrosshairMode.Normal,
        vertLine: {
          color: pal.crosshair,
          width: 1,
          style: LineStyle.Dashed,
          labelBackgroundColor: pal.labelBg,
        },
        horzLine: {
          color: pal.crosshair,
          width: 1,
          style: LineStyle.Dashed,
          labelBackgroundColor: pal.labelBg,
        },
      },
      leftPriceScale: { visible: false, minimumWidth: 0 },
      rightPriceScale: {
        borderColor: pal.border,
        minimumWidth: 92,
        scaleMargins: { top: 0.06, bottom: 0.08 },
      },
      timeScale: {
        borderColor: pal.border,
        timeVisible: true,
        secondsVisible: false,
        rightOffset: 3,
        barSpacing: 12,
        minBarSpacing: 4,
        fixLeftEdge: false,
        fixRightEdge: true,
        lockVisibleTimeRangeOnResize: false,
      },
      watermark: { visible: false },
    });

    // Subtle full-height regime background shading (Green = UP, Red = DOWN, transparent = RANGE)
    const regimeBg = chart.addHistogramSeries({
      priceScaleId: "regime_bg",
      priceLineVisible: false,
      lastValueVisible: false,
      base: 0,
    });
    chart.priceScale("regime_bg").applyOptions({
      scaleMargins: { top: 0, bottom: 0 },
      visible: false,
    });

    const candles = chart.addCandlestickSeries({
      upColor: pal.up,
      downColor: pal.down,
      borderUpColor: pal.up,
      borderDownColor: pal.down,
      wickUpColor: pal.upWick,
      wickDownColor: pal.downWick,
      priceLineVisible: true,
      lastValueVisible: true,
    });

    const vwapLine = chart.addLineSeries({
      color: pal.vwap,
      lineWidth: 2,
      crosshairMarkerRadius: 4,
      priceLineVisible: true,
      lastValueVisible: true,
      title: "VWAP",
    });
    vwapLine.applyOptions({ lineWidth: 2 });

    const emaLine = chart.addLineSeries({
      color: pal.ema,
      lineWidth: 2,
      lineStyle: LineStyle.Solid,
      crosshairMarkerRadius: 3,
      priceLineVisible: false,
      lastValueVisible: false,
    });

    chartRef.current = chart;
    candleRef.current = candles;
    regimeBgRef.current = regimeBg;
    vwapRef.current = vwapLine;
    emaRef.current = emaLine;
    fittedKeyRef.current = "";

    chart.subscribeCrosshairMove((param) => {
      if (!param.time) {
        setHoverBar(null);
        return;
      }
      const b = barsByTimeRef.current.get(Number(param.time));
      setHoverBar(b || null);
    });

    const ro = new ResizeObserver((entries) => {
      const w = entries[0]?.contentRect.width;
      if (w && w > 0) {
        chart.applyOptions({ width: Math.floor(w) });
        const nBars = barsByTimeRef.current.size;
        if (nBars > 0 && nBars < 36) {
          chart.timeScale().setVisibleLogicalRange({ from: -1, to: Math.max(36, nBars + 3) });
        } else {
          chart.timeScale().fitContent();
        }
      }
    });
    ro.observe(el);

    return () => {
      ro.disconnect();
      chart.remove();
      chartRef.current = null;
      candleRef.current = null;
      regimeBgRef.current = null;
      vwapRef.current = null;
      emaRef.current = null;
      linesRef.current = [];
      refLinesRef.current = [];
    };
  }, [theme]);

  useEffect(() => {
    const chart = chartRef.current;
    const candles = candleRef.current;
    const regimeBg = regimeBgRef.current;
    const vwap = vwapRef.current;
    const ema = emaRef.current;
    if (!chart || !candles || !regimeBg || !vwap || !ema) return;

    const dedup = new Map<number, BarPoint>();
    for (const b of bars) {
      dedup.set(b.time, b);
    }
    barsByTimeRef.current = dedup;
    const sorted = Array.from(dedup.values()).sort((a, b) => a.time - b.time);
    const isDark = theme === "dark";
    const pal = CHART_PALETTE[theme];

    candles.setData(
      sorted.map((b) => ({
        time: b.time as UTCTimestamp,
        open: b.open,
        high: b.high,
        low: b.low,
        close: b.close,
      })),
    );
    regimeBg.setData(
      sorted.map((b) => ({
        time: b.time as UTCTimestamp,
        value: 1,
        color:
          b.regime === "UP"
            ? isDark
              ? pal.upShade
              : pal.upShade
            : b.regime === "DOWN"
              ? isDark
                ? pal.downShade
                : pal.downShade
              : "rgba(0, 0, 0, 0)",
      })),
    );
    vwap.setData(
      sorted
        .filter((b) => b.vwap !== null && b.vwap !== undefined)
        .map((b) => ({ time: b.time as UTCTimestamp, value: Number(b.vwap) })),
    );
    ema.setData(
      sorted
        .filter((b) => b.ema20 !== null && b.ema20 !== undefined)
        .map((b) => ({ time: b.time as UTCTimestamp, value: Number(b.ema20) })),
    );

    if (sorted.length > 0 && livePrice && livePrice > 0) {
      const last = sorted[sorted.length - 1];
      candles.update({
        time: last.time as UTCTimestamp,
        open: last.open,
        high: Math.max(last.high, livePrice),
        low: Math.min(last.low, livePrice),
        close: livePrice,
      });
    }

    // Point 27: Label EVERY dashed level line (Prev Close & Day Open) with right-axis labels so none are mystery lines
    for (const rl of refLinesRef.current) {
      candles.removePriceLine(rl);
    }
    refLinesRef.current = [];
    if (sorted.length > 0 && layers.levels) {
      const lastBar = sorted[sorted.length - 1];
      const prevPx = lastBar.prev_close;
      const openPx = sorted[0].day_open ?? sorted[0].open;
      if (prevPx && prevPx > 0) {
        refLinesRef.current.push(
          candles.createPriceLine({
            price: prevPx,
            color: pal.level,
            lineWidth: 1,
            lineStyle: LineStyle.Dashed,
            axisLabelVisible: true,
            title: "Prev close",
          }),
        );
      }
      if (openPx && openPx > 0 && (!prevPx || Math.abs(openPx - prevPx) >= 12)) {
        refLinesRef.current.push(
          candles.createPriceLine({
            price: openPx,
            color: `${pal.ema}7a`,
            lineWidth: 1,
            lineStyle: LineStyle.Dashed,
            axisLabelVisible: true,
            title: "Open",
          }),
        );
      }
    }

    // Entry & exit markers from session trades + active open position
    const labelToTime = new Map<string, UTCTimestamp>();
    const sessionBars: Array<[string, UTCTimestamp]> = [];
    const lastDay = sorted[sorted.length - 1]?.session_date || null;
    for (const b of sorted) {
      labelToTime.set(b.label.slice(0, 5), b.time as UTCTimestamp);
      if (!lastDay || b.session_date === lastDay) sessionBars.push([b.label.slice(0, 5), b.time as UTCTimestamp]);
    }
    // Entry/exit times are minute-exact (e.g. 12:42) - put the marker on the bar that contains that minute.
    const barAt = (hm: string): UTCTimestamp | undefined => {
      if (!hm) return undefined;
      const exact = labelToTime.get(hm);
      if (exact) return exact;
      let hit: UTCTimestamp | undefined;
      for (const [lbl, t] of sessionBars) {
        if (lbl <= hm) hit = t;
        else break;
      }
      return hit;
    };
    const sessionDate = sorted[sorted.length - 1]?.session_date || null;
    const markers: SeriesMarker<Time>[] = [];

    for (const tr of recentTrades) {
      if (sessionDate && tr.date && tr.date !== sessionDate) continue;
      const inT = barAt((tr.entry_time || "").slice(0, 5));
      if (inT) {
        markers.push({
          time: inT,
          position: tr.side === "CALL" ? "belowBar" : "aboveBar",
          color: tr.side === "CALL" ? CHART_PALETTE[theme].up : CHART_PALETTE[theme].down,
          shape: tr.side === "CALL" ? "arrowUp" : "arrowDown",
          text: "",
        });
      }
      const outT = barAt((tr.exit_time || "").slice(0, 5));
      if (outT) {
        markers.push({
          time: outT,
          position: tr.side === "CALL" ? "aboveBar" : "belowBar",
          color: tr.rs >= 0 ? CHART_PALETTE[theme].upWick : CHART_PALETTE[theme].downWick,
          shape: "circle",
          text: kRs(Number(tr.rs || 0)),
        });
      }
    }
    if (openPosition) {
      const openHm = openPosition.entry_time.slice(11, 16);
      const openT = barAt(openHm);
      if (openT) {
        markers.push({
          time: openT,
          position: openPosition.side === "CALL" ? "belowBar" : "aboveBar",
          color: CHART_PALETTE[theme].ema,
          shape: openPosition.side === "CALL" ? "arrowUp" : "arrowDown",
          text: `OPEN ${openPosition.side === "CALL" ? "C" : "P"}`,
        });
      }
    }
    // Several trades in one bar would print labels on top of each other: merge them into one marker per bar
    // and side (entries: "C×2"; exits: summed P&L).
    const merged = new Map<string, { m: SeriesMarker<Time>; n: number; rs: number; exit: boolean }>();
    for (const m of markers) {
      const exit = m.shape === "circle";
      const key = `${m.time}|${m.position}|${m.shape}`;
      const rs = exit ? parseKRs(String(m.text || "")) : 0;
      const cur = merged.get(key);
      if (cur) {
        cur.n += 1;
        cur.rs += rs;
      } else {
        merged.set(key, { m: { ...m }, n: 1, rs, exit });
      }
    }
    const finalMarkers = Array.from(merged.values()).map(({ m, n, rs, exit }) => {
      if (n === 1) return m;
      if (exit) return { ...m, text: `${kRs(rs)} (${n})`, color: rs >= 0 ? CHART_PALETTE[theme].upWick : CHART_PALETTE[theme].downWick };
      return { ...m, text: `${m.text}×${n}` };
    });
    finalMarkers.sort((a, b) => Number(a.time) - Number(b.time));
    // Crowded exits: keep a P&L label only when the previous labelled exit is >= 5 bars back (or in another colour group),
    // so neighbouring labels never print over each other. The circle itself always stays.
    const barIdx = new Map<number, number>();
    sorted.forEach((b, i) => barIdx.set(Number(b.time), i));
    let lastLbl = -99;
    for (const m of finalMarkers) {
      if (m.shape !== "circle") continue;
      const i = barIdx.get(Number(m.time)) ?? 0;
      if (i - lastLbl < 5) m.text = "";
      else lastLbl = i;
    }
    candles.setMarkers(layers.trades ? finalMarkers : []);
    vwap.applyOptions({ visible: layers.vwap });
    ema.applyOptions({ visible: layers.ema });
    regimeBg.applyOptions({ visible: layers.regime });

    // Keep candles a crisp, readable width even with only 1-15 bars at market open
    const fitKey = `${tf}:${sorted[0]?.time || 0}:${sorted.length}`;
    if (sorted.length > 0 && fittedKeyRef.current !== fitKey) {
      fittedKeyRef.current = fitKey;
      if (sorted.length < 36) {
        chart.timeScale().setVisibleLogicalRange({ from: -1, to: Math.max(36, sorted.length + 3) });
      } else {
        chart.timeScale().fitContent();
      }
    }
  }, [bars, livePrice, openPosition, recentTrades, tf, theme, layers]);

  useEffect(() => {
    const candles = candleRef.current;
    if (!candles) return;
    for (const ln of linesRef.current) {
      candles.removePriceLine(ln);
    }
    linesRef.current = [];
    if (openPosition) {
      linesRef.current.push(
        candles.createPriceLine({
          price: openPosition.entry,
          color: CHART_PALETTE[theme].ema,
          lineWidth: 1,
          lineStyle: LineStyle.Dashed,
          axisLabelVisible: true,
          title: `IN ${openPosition.side}`,
        }),
        candles.createPriceLine({
          price: openPosition.target,
          color: CHART_PALETTE[theme].up,
          lineWidth: 1,
          lineStyle: LineStyle.Solid,
          axisLabelVisible: true,
          title: openPosition.target_runner ? "RUNNER TGT" : "TARGET",
        }),
        candles.createPriceLine({
          price: openPosition.stop,
          color: CHART_PALETTE[theme].down,
          lineWidth: 2,
          lineStyle: LineStyle.Solid,
          axisLabelVisible: true,
          title: openPosition.trailed ? "TRAIL STOP 🔒" : "STOP",
        }),
      );
    }
  }, [openPosition, theme]);

  const lastRegime = bars.length > 0 ? bars[bars.length - 1]?.regime || "RANGE" : null;
  const activeHudBar = hoverBar || (bars.length > 0 ? bars[bars.length - 1] : null);
  const tfTag = tf === "15m" ? "15m Decision" : tf === "5m" ? "5m Session" : "1m Micro";
  const emaSpan = tf === "15m" ? 8 : tf === "5m" ? 12 : 20;

  const lastBar = bars.length > 0 ? bars[bars.length - 1] : null;
  const chg = activeHudBar ? activeHudBar.close - activeHudBar.open : 0;
  const legend: Array<{ k: keyof ChartLayers; label: string; sw: string }> = [
    { k: "vwap", label: "VWAP", sw: "var(--warn)" },
    { k: "ema", label: `EMA ${emaSpan}`, sw: "var(--accent)" },
    { k: "levels", label: "Prev close / open", sw: "var(--faint)" },
    { k: "regime", label: `Regime${lastRegime ? ` · ${lastRegime}` : ""}`, sw: lastRegime === "UP" ? "var(--up)" : lastRegime === "DOWN" ? "var(--down)" : "var(--faint)" },
    { k: "trades", label: "Trades", sw: "var(--ink-2)" },
  ];

  return (
    <div className="chart-wrap cx-wrap">
      <div className="cx-tools">
        <div className="cx-legend" role="group" aria-label="Chart layers">
          {legend.map((l) => (
            <button
              key={l.k}
              type="button"
              className={`cx-chip ${layers[l.k] ? "on" : ""} ${l.k === "levels" ? "dashed" : ""}`}
              aria-pressed={layers[l.k]}
              onClick={() => toggleLayer(l.k)}
              title={`${layers[l.k] ? "Hide" : "Show"} ${l.label}`}
            >
              <i style={{ background: l.sw }} />
              {l.label}
            </button>
          ))}
        </div>
        {activeHudBar && (
          <div className="cx-ohlc tabular" aria-live="off">
            <span className="cx-ohlc-t">{hoverBar ? activeHudBar.label : `${tfTag} · ${lastBar?.label ?? ""}`}</span>
            <span><em>O</em>{activeHudBar.open.toFixed(1)}</span>
            <span><em>H</em>{activeHudBar.high.toFixed(1)}</span>
            <span><em>L</em>{activeHudBar.low.toFixed(1)}</span>
            <span>
              <em>C</em>
              <strong className={chg >= 0 ? "up" : "down"}>{activeHudBar.close.toFixed(1)}</strong>
            </span>
            {activeHudBar.vwap != null && <span><em>VWAP</em>{Number(activeHudBar.vwap).toFixed(1)}</span>}
          </div>
        )}
      </div>
      <div ref={containerRef} className="cx-canvas" style={{ width: "100%", height: CHART_H }} />
      {bars.length === 0 && (
        <div className="chart-empty">
          Waiting for {tf} Nifty candles (09:15–15:30 IST) or Parquet history…
        </div>
      )}
      <div className="cx-foot">
        <span className="mut">▲ C / ▼ P = entry · ● = exit with P&amp;L</span>
        <span className="tv-attr">
          Charting by{" "}
          <a href="https://www.tradingview.com/" target="_blank" rel="noopener noreferrer">
            TradingView Lightweight Charts™
          </a>
        </span>
      </div>
    </div>
  );
}
