import { cn } from "@/lib/utils";

type Verdict = "pass" | "partial" | "fail" | "pending";

const verdictStyles: Record<Verdict, string> = {
  pass: "bg-success/10 text-success",
  partial: "bg-warning/10 text-warning",
  fail: "bg-destructive/10 text-destructive",
  pending: "bg-muted text-muted-foreground",
};

export function VerdictBadge({ verdict, className }: { verdict: Verdict; className?: string }) {
  return (
    <span className={cn("inline-flex items-center px-2.5 py-0.5 rounded-sm text-caption font-medium", verdictStyles[verdict], className)}>
      {verdict.charAt(0).toUpperCase() + verdict.slice(1)}
    </span>
  );
}

const statusConfig: Record<string, { label: string; classes: string; animated?: boolean }> = {
  pending: { label: "Pending", classes: "bg-muted text-muted-foreground" },
  running: { label: "Running", classes: "bg-primary/10 text-primary", animated: true },
  awaiting_evaluation: { label: "Awaiting Eval", classes: "bg-warning/10 text-warning", animated: true },
  evaluated: { label: "Evaluated", classes: "bg-primary/10 text-primary" },
  completed: { label: "Completed", classes: "bg-success/10 text-success" },
  queued_for_review: { label: "Needs Review", classes: "bg-warning/10 text-warning" },
  reviewed: { label: "Reviewed", classes: "bg-success/10 text-success" },
  failed: { label: "Failed", classes: "bg-destructive/10 text-destructive" },
};

export function StatusBadge({ status, className }: { status: string; className?: string }) {
  const config = statusConfig[status] || { label: status.replace(/_/g, " "), classes: "bg-muted text-muted-foreground" };
  return (
    <span className={cn("inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-sm text-caption font-medium", config.classes, className)}>
      {config.animated && <span className="w-1.5 h-1.5 rounded-full bg-current animate-pulse-dot" />}
      {config.label}
    </span>
  );
}

export function ModeBadge({ mode }: { mode: string }) {
  return (
    <span className="inline-flex items-center px-2 py-0.5 rounded-sm text-caption font-medium bg-secondary text-secondary-foreground">
      {mode.replace("_", " ")}
    </span>
  );
}

export function SourceBadge({ source }: { source: string }) {
  const colors: Record<string, string> = {
    text: "bg-primary/10 text-primary",
    openapi: "bg-success/10 text-success",
    yaml: "bg-warning/10 text-warning",
  };
  return (
    <span className={cn("inline-flex items-center px-2 py-0.5 rounded-sm text-caption font-medium", colors[source] || "bg-muted text-muted-foreground")}>
      {source.replace("_", " ")}
    </span>
  );
}

export function PriorityBadge({ priority }: { priority: "high" | "medium" | "low" }) {
  const colors = {
    high: "bg-destructive/10 text-destructive",
    medium: "bg-warning/10 text-warning",
    low: "bg-primary/10 text-primary",
  };
  return (
    <span className={cn("inline-flex items-center px-2 py-0.5 rounded-sm text-caption font-medium uppercase", colors[priority])}>
      {priority}
    </span>
  );
}

export function ConfidenceScore({ score, size = "sm" }: { score: number; size?: "sm" | "lg" }) {
  const color = score >= 0.75 ? "text-success" : score >= 0.5 ? "text-warning" : "text-destructive";
  if (size === "lg") {
    return <span className="text-[48px] font-heading font-bold text-lime">{score.toFixed(2)}</span>;
  }
  return <span className={cn("font-mono font-medium", color)}>{score.toFixed(2)}</span>;
}
