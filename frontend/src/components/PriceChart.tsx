import { useEffect, useRef } from "react";
import {
  ColorType,
  CrosshairMode,
  LineStyle,
  createChart,
  type IChartApi,
  type IPriceLine,
  type ISeriesApi,
  type UTCTimestamp,
} from "lightweight-charts";
import type { BarPoint, ScalpPosition } from "../types";

interface PriceChartProps {
  bars: BarPoint[];
  tf: "1m" | "5m";
  theme: "dark" | "light";
  livePrice: number | null;
  openPosition: ScalpPosition | null;
}

export function PriceChart({ bars, tf, theme, livePrice, openPosition }: PriceChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const candleRef = useRef<ISeriesApi<"Candlestick"> | null>(null);
  const vwapRef = useRef<ISeriesApi<"Line"> | null>(null);
  const emaRef = useRef<ISeriesApi<"Line"> | null>(null);
  const linesRef = useRef<IPriceLine[]>([]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const isDark = theme === "dark";
    const chart = createChart(el, {
      width: el.clientWidth,
      height: 320,
      layout: {
        background: { type: ColorType.Solid, color: isDark ? "#111318" : "#ffffff" },
        textColor: isDark ? "#8a94a6" : "#64748b",
        fontFamily: '"JetBrains Mono", "SF Mono", ui-monospace, monospace',
        fontSize: 11,
      },
      grid: {
        vertLines: { color: isDark ? "rgba(255,255,255,0.04)" : "rgba(15,23,42,0.05)" },
        horzLines: { color: isDark ? "rgba(255,255,255,0.04)" : "rgba(15,23,42,0.05)" },
      },
      crosshair: { mode: CrosshairMode.Normal },
      rightPriceScale: {
        borderColor: isDark ? "#232732" : "#e2e8f0",
      },
      timeScale: {
        borderColor: isDark ? "#232732" : "#e2e8f0",
        timeVisible: true,
        secondsVisible: false,
      },
    });

    const candles = chart.addCandlestickSeries({
      upColor: isDark ? "#10b981" : "#059669",
      downColor: isDark ? "#f43f5e" : "#e11d48",
      borderUpColor: isDark ? "#10b981" : "#059669",
      borderDownColor: isDark ? "#f43f5e" : "#e11d48",
      wickUpColor: isDark ? "#34d399" : "#059669",
      wickDownColor: isDark ? "#fb7185" : "#e11d48",
    });

    const vwapLine = chart.addLineSeries({
      color: isDark ? "#f59e0b" : "#d97706",
      lineWidth: 2,
      priceLineVisible: false,
      lastValueVisible: false,
    });

    const emaLine = chart.addLineSeries({
      color: isDark ? "#60a5fa" : "#2563eb",
      lineWidth: 1,
      lineStyle: LineStyle.Solid,
      priceLineVisible: false,
      lastValueVisible: false,
    });

    chartRef.current = chart;
    candleRef.current = candles;
    vwapRef.current = vwapLine;
    emaRef.current = emaLine;

    const ro = new ResizeObserver((entries) => {
      const w = entries[0]?.contentRect.width;
      if (w && w > 0) {
        chart.applyOptions({ width: Math.floor(w) });
      }
    });
    ro.observe(el);

    return () => {
      ro.disconnect();
      chart.remove();
      chartRef.current = null;
      candleRef.current = null;
      vwapRef.current = null;
      emaRef.current = null;
      linesRef.current = [];
    };
  }, [theme]);

  useEffect(() => {
    const candles = candleRef.current;
    const vwap = vwapRef.current;
    const ema = emaRef.current;
    if (!candles || !vwap || !ema) return;

    const dedup = new Map<number, BarPoint>();
    for (const b of bars) {
      dedup.set(b.time, b);
    }
    const sorted = Array.from(dedup.values()).sort((a, b) => a.time - b.time);

    candles.setData(
      sorted.map((b) => ({
        time: b.time as UTCTimestamp,
        open: b.open,
        high: b.high,
        low: b.low,
        close: b.close,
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
  }, [bars, livePrice, tf]);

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
          color: theme === "dark" ? "#60a5fa" : "#2563eb",
          lineWidth: 1,
          lineStyle: LineStyle.Dashed,
          axisLabelVisible: true,
          title: `IN ${openPosition.side}`,
        }),
        candles.createPriceLine({
          price: openPosition.target,
          color: theme === "dark" ? "#10b981" : "#059669",
          lineWidth: 1,
          lineStyle: LineStyle.Solid,
          axisLabelVisible: true,
          title: "TGT",
        }),
        candles.createPriceLine({
          price: openPosition.stop,
          color: theme === "dark" ? "#f43f5e" : "#e11d48",
          lineWidth: 1,
          lineStyle: LineStyle.Solid,
          axisLabelVisible: true,
          title: openPosition.trailed ? "TRAIL SL" : "STOP",
        }),
      );
    }
  }, [openPosition, theme]);

  return (
    <div className="chart-wrap" style={{ position: "relative", width: "100%" }}>
      <div className="chart-overlay-tag">
        <span>{tf === "1m" ? "1m Micro Candles" : "5m Session Candles"}</span>
        {" · "}
        <span style={{ color: "var(--warn)", fontWeight: 700 }}>— VWAP</span>
        {" · "}
        <span style={{ color: "var(--accent)", fontWeight: 700 }}>— EMA 20</span>
      </div>
      <div ref={containerRef} style={{ width: "100%", height: 320 }} />
      {bars.length === 0 && (
        <div className="chart-empty">
          Waiting for {tf} Nifty candles (09:15–15:30 IST) or Parquet history…
        </div>
      )}
      <div className="tv-attr">
        Charting by{" "}
        <a href="https://www.tradingview.com/" target="_blank" rel="noopener noreferrer">
          TradingView Lightweight Charts™
        </a>
      </div>
    </div>
  );
}
