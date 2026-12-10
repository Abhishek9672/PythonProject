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
    bg: "#0b0b0d",
    text: "#8e8e97",
    grid: "rgba(255, 255, 255, 0.04)",
    crosshair: "rgba(255, 255, 255, 0.3)",
    labelBg: "#1c1c21",
    border: "#1c1c21",
    up: "#22c55e",
    upWick: "#4ade80",
    down: "#f04f5a",
    downWick: "#ff7b84",
    vwap: "#5b9dff",
    ema: "#ffb020",
    level: "rgba(142, 142, 151, 0.55)",
    upShade: "rgba(34, 197, 94, 0.025)",
    downShade: "rgba(240, 79, 90, 0.025)",
    accent: "#ffb020",
  },
  light: {
    bg: "#ffffff",
    text: "#6b7280",
    grid: "rgba(17, 19, 24, 0.05)",
    crosshair: "rgba(17, 19, 24, 0.3)",
    labelBg: "#374151",
    border: "#e5e7eb",
    up: "#15803d",
    upWick: "#15803d",
    down: "#dc2626",
    downWick: "#dc2626",
    vwap: "#b45309",
    ema: "#3b5bdb",
    level: "rgba(107, 114, 128, 0.55)",
    upShade: "rgba(21, 128, 61, 0.04)",
    downShade: "rgba(220, 38, 38, 0.04)",
    accent: "#3b5bdb",
  },
};

/** Selectable dark palettes. CSS vars are set inline on <html>; chart colours are copied into CHART_PALETTE.dark. */
export interface DarkPalette { label: string; vars: Record<string, string>; chart: Partial<ChartPalette>; }
const mk = (bg0: string, bg1: string, bg2: string, bg3: string, sunk: string, ink: string, ink2: string, muted: string, faint: string,
  accent: string, accentInk: string, cat: string[], tint: string): DarkPalette => ({
  label: "",
  vars: {
    "--bg-0": bg0, "--bg-1": bg1, "--bg-2": bg2, "--bg-3": bg3, "--sunken": sunk, "--ink": ink, "--ink-2": ink2,
    "--muted": muted, "--faint": faint, "--accent": accent, "--accent-ink": accentInk,
    "--cat-1": cat[0], "--cat-2": cat[1], "--cat-3": cat[2], "--cat-4": cat[3], "--cat-5": cat[4],
    "--overlay-bg": bg1 + "f7", "--glass-hdr": bg0 + "d9",
    "--border": `rgba(${tint}, 0.09)`, "--border-hi": `rgba(${tint}, 0.18)`,
  },
  chart: { bg: bg1, text: muted, labelBg: bg3, border: bg3, accent, ema: accent, grid: `rgba(${tint}, 0.045)`, crosshair: `rgba(${tint}, 0.32)`, level: `rgba(${tint}, 0.4)` },
});
export const DARK_PALETTES: Record<string, DarkPalette> = {
  github: { ...mk("#0d1117", "#161b22", "#1c2230", "#2a3140", "#090c10", "#e6edf3", "#c0c9d3", "#8b949e", "#5c6570", "#2f81f7", "#ffffff", ["#2f81f7", "#d29922", "#a371f7", "#db61a2", "#39c5cf"], "240,246,252"), label: "GitHub dark" },
  vivid: { ...mk("#0d0a24", "#171240", "#211a58", "#2e2578", "#09071a", "#f4f1ff", "#d3ccf5", "#a79fd6", "#7a72ad", "#b57bff", "#1a0638", ["#b57bff", "#22d3ee", "#ff5fa2", "#fbbf24", "#34d399"], "190,170,255"), label: "Vivid neon" },
  navy: { ...mk("#0b1220", "#111a2e", "#18233c", "#223050", "#080e19", "#e6ebf5", "#bcc6da", "#8593ad", "#5a6786", "#5b8def", "#06122b", ["#5b8def", "#f5a524", "#a78bfa", "#f472b6", "#38bdf8"], "170,190,255"), label: "Midnight navy" },
  black: { ...mk("#000000", "#0b0b0d", "#121215", "#1c1c21", "#050506", "#f2f2f4", "#cfcfd4", "#8e8e97", "#5e5e66", "#ffb020", "#1a1000", ["#ffb020", "#5b9dff", "#b794ff", "#f472b6", "#38bdf8"], "255,255,255"), label: "Pure black" },
  warm: { ...mk("#151311", "#1d1a17", "#26221e", "#332e28", "#0f0d0c", "#efe9e1", "#cdc5ba", "#9a9185", "#6b645a", "#ff8a3d", "#2a1200", ["#ff8a3d", "#5b9dff", "#b794ff", "#f472b6", "#38bdf8"], "255,235,210"), label: "Warm charcoal" },
  violet: { ...mk("#12101c", "#1a1727", "#232035", "#2f2b47", "#0d0b15", "#ece9f7", "#c6c1de", "#8f89ad", "#625c7e", "#9b7bff", "#140a33", ["#9b7bff", "#f5a524", "#38bdf8", "#f472b6", "#5eead4"], "200,190,255"), label: "Slate violet" },
  graphite: { ...mk("#101113", "#17181c", "#1e2025", "#2a2d34", "#0b0c0e", "#f1f2f4", "#c9ccd2", "#949aa5", "#686d78", "#5b9dff", "#06142b", ["#5b9dff", "#f5a524", "#a78bfa", "#f472b6", "#38bdf8"], "255,255,255"), label: "Graphite" },
};
export const DEFAULT_PALETTE = "graphite";
const DARK_BASE = { ...CHART_PALETTE.dark };
export function applyDarkPalette(name: string, theme: ThemeName) {
  const root = document.documentElement;
  const p = DARK_PALETTES[name] || DARK_PALETTES[DEFAULT_PALETTE];
  for (const k of Object.keys(p.vars)) {
    if (theme === "dark") root.style.setProperty(k, p.vars[k]); else root.style.removeProperty(k);
  }
  CHART_PALETTE.dark = { ...DARK_BASE, ...p.chart, vwap: name === "black" ? "#5b9dff" : name === "vivid" ? "#22d3ee" : "#f5a524" } as ChartPalette;
}
