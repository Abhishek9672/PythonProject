import { useEffect, useRef, useState } from "react";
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
import { fmtRs } from "../gates";
import type { BarPoint, ScalpClosedTradeRow, ScalpPosition } from "../types";

interface PriceChartProps {
  bars: BarPoint[];
  tf: "1m" | "5m" | "15m";
  theme: "dark" | "light";
  livePrice: number | null;
  openPosition: ScalpPosition | null;
  recentTrades?: ScalpClosedTradeRow[];
}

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

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const isDark = theme === "dark";
    const chart = createChart(el, {
      width: el.clientWidth,
      height: 368,
      layout: {
        background: { type: ColorType.Solid, color: isDark ? "#1b1e26" : "#e9eef4" },
        textColor: isDark ? "#98a1b3" : "#526075",
        fontFamily: '"JetBrains Mono", "SF Mono", ui-monospace, monospace',
        fontSize: 11,
      },
      grid: {
        vertLines: { color: isDark ? "rgba(255,255,255,0.038)" : "rgba(15,23,42,0.05)" },
        horzLines: { color: isDark ? "rgba(255,255,255,0.038)" : "rgba(15,23,42,0.05)" },
      },
      crosshair: {
        mode: CrosshairMode.Normal,
        vertLine: {
          color: isDark ? "rgba(148, 163, 184, 0.35)" : "rgba(51, 65, 85, 0.3)",
          width: 1,
          style: LineStyle.Dashed,
          labelBackgroundColor: isDark ? "#2d3240" : "#334155",
        },
        horzLine: {
          color: isDark ? "rgba(148, 163, 184, 0.35)" : "rgba(51, 65, 85, 0.3)",
          width: 1,
          style: LineStyle.Dashed,
          labelBackgroundColor: isDark ? "#2d3240" : "#334155",
        },
      },
      rightPriceScale: {
        borderColor: isDark ? "#2d3240" : "#cbd5e1",
        minimumWidth: 84,
        scaleMargins: { top: 0.14, bottom: 0.10 },
      },
      timeScale: {
        borderColor: isDark ? "#2d3240" : "#cbd5e1",
        timeVisible: true,
        secondsVisible: false,
        rightOffset: 3,
        barSpacing: 11,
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
      upColor: isDark ? "#10b981" : "#059669",
      downColor: isDark ? "#f43f5e" : "#e11d48",
      borderUpColor: isDark ? "#10b981" : "#059669",
      borderDownColor: isDark ? "#f43f5e" : "#e11d48",
      wickUpColor: isDark ? "#34d399" : "#059669",
      wickDownColor: isDark ? "#fb7185" : "#e11d48",
      priceLineVisible: true,
      lastValueVisible: true,
    });

    const vwapLine = chart.addLineSeries({
      color: isDark ? "#f59e0b" : "#d97706",
      lineWidth: 2,
      crosshairMarkerRadius: 4,
      priceLineVisible: true,
      lastValueVisible: true,
      title: "VWAP",
    });

    const emaLine = chart.addLineSeries({
      color: isDark ? "#60a5fa" : "#2563eb",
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
              ? "rgba(16, 185, 129, 0.045)"
              : "rgba(5, 150, 105, 0.045)"
            : b.regime === "DOWN"
              ? isDark
                ? "rgba(244, 63, 94, 0.045)"
                : "rgba(225, 29, 72, 0.045)"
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
    if (sorted.length > 0) {
      const lastBar = sorted[sorted.length - 1];
      const prevPx = lastBar.prev_close;
      const openPx = sorted[0].day_open ?? sorted[0].open;
      if (prevPx && prevPx > 0) {
        refLinesRef.current.push(
          candles.createPriceLine({
            price: prevPx,
            color: isDark ? "rgba(148, 163, 184, 0.55)" : "rgba(100, 116, 139, 0.55)",
            lineWidth: 1,
            lineStyle: LineStyle.Dashed,
            axisLabelVisible: true,
            title: "Prev Close",
          }),
        );
      }
      if (openPx && openPx > 0 && (!prevPx || Math.abs(openPx - prevPx) >= 12)) {
        refLinesRef.current.push(
          candles.createPriceLine({
            price: openPx,
            color: isDark ? "rgba(96, 165, 250, 0.48)" : "rgba(37, 99, 235, 0.48)",
            lineWidth: 1,
            lineStyle: LineStyle.Dashed,
            axisLabelVisible: true,
            title: "Day Open",
          }),
        );
      }
    }

    // Entry & exit markers from session trades + active open position
    const labelToTime = new Map<string, UTCTimestamp>();
    for (const b of sorted) {
      labelToTime.set(b.label.slice(0, 5), b.time as UTCTimestamp);
    }
    const sessionDate = sorted[sorted.length - 1]?.session_date || null;
    const markers: SeriesMarker<Time>[] = [];

    for (const tr of recentTrades) {
      if (sessionDate && tr.date && tr.date !== sessionDate) continue;
      const inT = labelToTime.get((tr.entry_time || "").slice(0, 5));
      if (inT) {
        markers.push({
          time: inT,
          position: tr.side === "CALL" ? "belowBar" : "aboveBar",
          color: tr.side === "CALL" ? "#10b981" : "#f43f5e",
          shape: tr.side === "CALL" ? "arrowUp" : "arrowDown",
          text: `IN ${tr.side}`,
        });
      }
      const outT = labelToTime.get((tr.exit_time || "").slice(0, 5));
      if (outT) {
        markers.push({
          time: outT,
          position: tr.side === "CALL" ? "aboveBar" : "belowBar",
          color: tr.rs >= 0 ? "#34d399" : "#fb7185",
          shape: "circle",
          text: `${tr.reason} ${fmtRs(tr.rs)}`,
        });
      }
    }
    if (openPosition) {
      const openHm = openPosition.entry_time.slice(11, 16);
      const openT = labelToTime.get(openHm);
      if (openT) {
        markers.push({
          time: openT,
          position: openPosition.side === "CALL" ? "belowBar" : "aboveBar",
          color: "#60a5fa",
          shape: openPosition.side === "CALL" ? "arrowUp" : "arrowDown",
          text: `OPEN ${openPosition.side}`,
        });
      }
    }
    markers.sort((a, b) => Number(a.time) - Number(b.time));
    candles.setMarkers(markers);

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
  }, [bars, livePrice, openPosition, recentTrades, tf, theme]);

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
          title: openPosition.target_runner ? "RUNNER TGT" : "TARGET",
        }),
        candles.createPriceLine({
          price: openPosition.stop,
          color: theme === "dark" ? "#f43f5e" : "#e11d48",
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

  return (
    <div className="chart-wrap" style={{ position: "relative", width: "100%" }}>
      <div className="chart-overlay-tag" style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: 6 }}>
        <span>{tfTag}</span>
        {" · "}
        <span style={{ color: "var(--warn)", fontWeight: 700 }}>— VWAP</span>
        {" · "}
        <span style={{ color: "var(--accent)", fontWeight: 700 }}>— EMA {emaSpan}</span>
        {" · "}
        <span className="mut">- - Prev Close / Open</span>
        {lastRegime && (
          <>
            {" · "}
            <span className={lastRegime === "UP" ? "up" : lastRegime === "DOWN" ? "down" : "mut"} style={{ fontWeight: 700 }}>
              Bg: {lastRegime}
            </span>
          </>
        )}
        {activeHudBar && (
          <span className="mono" style={{ marginLeft: 4, fontSize: 10.5, opacity: 0.9 }}>
            O {activeHudBar.open.toFixed(1)} · H {activeHudBar.high.toFixed(1)} · L {activeHudBar.low.toFixed(1)} · C{" "}
            <strong className={activeHudBar.close >= activeHudBar.open ? "up" : "down"}>
              {activeHudBar.close.toFixed(1)}
            </strong>
          </span>
        )}
      </div>
      <div ref={containerRef} style={{ width: "100%", height: 368 }} />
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
