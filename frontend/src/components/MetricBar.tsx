import { cn } from "@/lib/utils";

export function MetricBar({ name, score, onClick }: { name: string; score: number; onClick?: () => void }) {
  const color = score >= 0.75 ? "bg-success" : score >= 0.5 ? "bg-warning" : "bg-destructive";
  return (
    <button onClick={onClick} className={cn("w-full text-left group", onClick && "cursor-pointer hover:bg-card/50 rounded-md p-2 -m-2 transition-colors")}>
      <div className="flex items-center justify-between mb-1.5">
        <span className="text-body text-foreground">{name}</span>
        <span className="font-mono text-body text-muted-foreground">{score.toFixed(2)}</span>
      </div>
      <div className="h-2 rounded-full bg-secondary overflow-hidden">
        <div className={cn("h-full rounded-full transition-all duration-500", color)} style={{ width: `${score * 100}%` }} />
      </div>
    </button>
  );
}
