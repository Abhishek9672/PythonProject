import type { ContextVerdict } from "../types";

interface ContextFilterCardProps {
  context: ContextVerdict | null | undefined;
}

export function ContextFilterCard({ context }: ContextFilterCardProps) {
  if (!context || context.source === "uninitialized") return null;

  const modeLabel =
    context.mode === "enforce" || context.mode === "enforce_auto_promoted"
      ? "Enforcing"
      : "Shadow A/B";

  const decCls =
    context.decision === "BUY_CE"
      ? "up"
      : context.decision === "BUY_PE"
        ? "down"
        : "mut";

  const sourceLabel =
    context.source === "anthropic_claude"
      ? "Claude API"
      : context.source === "claude_code"
        ? "Claude CLI"
        : "Context Analyst";

  const confCount = context.confirming_signals?.length ?? 0;

  return (
    <div className="why-note tabular" data-testid="context-filter-card">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 3, gap: 8 }}>
        <strong style={{ color: "var(--ink)" }}>
          {sourceLabel}:{" "}
          <span className={decCls}>{context.decision}</span>
        </strong>
        <span>
          {confCount} checks · Rev {context.reversal_risk} · {modeLabel}
        </span>
      </div>
      <div>
        {(context.confirming_signals?.[0] || context.contradicting_signals?.[0]) ?? "60s pre-trade bias active"}
      </div>
    </div>
  );
}
