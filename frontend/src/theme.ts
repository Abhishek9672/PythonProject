/** Chart palettes that mirror the CSS design tokens in styles.css (the chart library needs literal colours). */
export type ThemeName = "dark" | "light";

export interface ChartPalette {
  bg: string;
  text: string;
  grid: string;
  crosshair: string;
  labelBg: string;
  border: string;
  up: string;
  upWick: string;
  down: string;
  downWick: string;
  vwap: string;
  ema: string;
  level: string;
  upShade: string;
  downShade: string;
  accent: string;
}

export const CHART_PALETTE: Record<ThemeName, ChartPalette> = {
  dark: {
    bg: "#132329",
    text: "#87a1aa",
    grid: "rgba(199, 228, 236, 0.045)",
    crosshair: "rgba(199, 228, 236, 0.32)",
    labelBg: "#213a44",
    border: "#213a44",
    up: "#2fc48a",
    upWick: "#4fdba3",
    down: "#f2606a",
    downWick: "#ff858c",
    vwap: "#f2a93b",
    ema: "#7fb2ff",
    level: "rgba(135, 161, 170, 0.55)",
    upShade: "rgba(47, 196, 138, 0.05)",
    downShade: "rgba(242, 96, 106, 0.05)",
    accent: "#4cc3d3",
  },
  light: {
    bg: "#ffffff",
    text: "#58727b",
    grid: "rgba(13, 40, 48, 0.05)",
    crosshair: "rgba(13, 40, 48, 0.3)",
    labelBg: "#2c4952",
    border: "#e2eaec",
    up: "#0b8a59",
    upWick: "#0b8a59",
    down: "#cf3445",
    downWick: "#cf3445",
    vwap: "#b96e0b",
    ema: "#2f6fd6",
    level: "rgba(88, 114, 123, 0.55)",
    upShade: "rgba(11, 138, 89, 0.045)",
    downShade: "rgba(207, 52, 69, 0.045)",
    accent: "#0a8496",
  },
};
