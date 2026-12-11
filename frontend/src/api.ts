import { useEffect, useRef, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import type { BarPoint, DashState, HealthData, IntradayMovers, LakehouseData, PerformanceAnalytics, ScalpState } from "./types";

export async function fetchDashState(): Promise<DashState> {
  const res = await fetch("/api/state", { cache: "no-store" });
  if (!res.ok) throw new Error(`state HTTP ${res.status}`);
  return res.json();
}

export async function fetchScalpState(): Promise<ScalpState | null> {
  const res = await fetch("/api/scalp", { cache: "no-store" });
  if (!res.ok) throw new Error(`scalp HTTP ${res.status}`);
  return res.json();
}

export async function fetchBars(tf: "1m" | "5m" | "15m", limit = 180): Promise<BarPoint[]> {
  const res = await fetch(`/api/bars?tf=${tf}&limit=${limit}`, { cache: "no-store" });
  if (!res.ok) throw new Error(`bars HTTP ${res.status}`);
  return res.json();
}

export async function fetchHealth(): Promise<HealthData> {
  const res = await fetch("/health", { cache: "no-store" });
  return res.json();
}

export async function fetchPerformanceAnalytics(days = 30): Promise<PerformanceAnalytics> {
  const res = await fetch(`/api/analytics/performance?days=${days}`, { cache: "no-store" });
  if (!res.ok) throw new Error(`analytics HTTP ${res.status}`);
  return res.json();
}

export async function fetchIntradayMovers(): Promise<IntradayMovers> {
  const res = await fetch("/api/stocks/intraday", { cache: "no-store" });
  if (!res.ok) throw new Error(`movers HTTP ${res.status}`);
  return res.json();
}

export async function fetchReconcile(): Promise<Record<string, any>> {
  const res = await fetch("/api/reconcile", { cache: "no-store" });
  if (!res.ok) throw new Error(`reconcile HTTP ${res.status}`);
  return res.json();
}

export async function fetchLakehouse(): Promise<LakehouseData> {
  const res = await fetch("/api/lakehouse", { cache: "no-store" });
  if (!res.ok) throw new Error(`lakehouse HTTP ${res.status}`);
  return res.json();
}

export async function postJson<T = Record<string, any>>(
  path: string,
  body: Record<string, unknown>,
  token: string,
): Promise<{ status: number; data: T }> {
  const res = await fetch(path, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-Token": token,
    },
    body: JSON.stringify(body),
  });
  const data = (await res.json().catch(() => ({ error: `HTTP ${res.status}` }))) as T;
  return { status: res.status, data };
}

interface LiveTickInfo {
  price: number | null;
  source: string;
  ts: number;
  chg: number;
  sseConnected: boolean;
}

export function useLiveTerminalStream(token?: string): LiveTickInfo {
  const qc = useQueryClient();
  const tokenRef = useRef<string | undefined>(token);
  tokenRef.current = token;
  const [tick, setTick] = useState<LiveTickInfo>({
    price: null,
    source: "",
    ts: 0,
    chg: 0,
    sseConnected: false,
  });

  useEffect(() => {
    if (typeof window === "undefined" || !window.EventSource) return;
    const pendingSse: number[] = [];
    const es = new EventSource("/api/stream");

    es.onopen = () => setTick((prev) => ({ ...prev, sseConnected: true }));
    es.onerror = () => setTick((prev) => ({ ...prev, sseConnected: false }));

    es.addEventListener("state", (ev) => {
      try {
        const parsed = JSON.parse((ev as MessageEvent).data) as DashState;
        qc.setQueryData(["state"], parsed);
      } catch {
        // ignore malformed frame
      }
    });

    es.addEventListener("scalp", (ev) => {
      try {
        const parsed = JSON.parse((ev as MessageEvent).data) as ScalpState;
        if (parsed?.sent_ms) {
          pendingSse.push(Math.max(0.1, Date.now() - parsed.sent_ms));
        }
        qc.setQueryData(["scalp"], parsed);
      } catch {
        // ignore malformed frame
      }
    });

    es.addEventListener("tick", (ev) => {
      try {
        const t = JSON.parse((ev as MessageEvent).data) as {
          price: number;
          source: string;
          t: number;
          chg_tick?: number;
          sent_ms?: number;
        };
        if (t.sent_ms) {
          pendingSse.push(Math.max(0.1, Date.now() - t.sent_ms));
        }
        setTick({
          price: t.price,
          source: t.source || "live",
          ts: t.t,
          chg: t.chg_tick || 0,
          sseConnected: true,
        });
      } catch {
        // ignore malformed tick
      }
    });

    const flushTimer = window.setInterval(() => {
      const curToken = tokenRef.current || qc.getQueryData<DashState>(["state"])?.token;
      if (!curToken || pendingSse.length === 0) return;
      const batch = pendingSse.splice(0, 24);
      void postJson("/api/telemetry", { sse_delivery: batch }, curToken);
    }, 8000);

    return () => {
      window.clearInterval(flushTimer);
      es.close();
    };
  }, [qc]);

  return tick;
}
