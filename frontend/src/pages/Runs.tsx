import { usd } from "./Costs";
import { TopBar } from "@/components/TopBar";
import { StatusBadge } from "@/components/badges";
import { EmptyState } from "@/components/EmptyState";
import { useNavigate } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { api } from "@/lib/api";
import { cn, formatRelativeTime } from "@/lib/utils";
import { Button } from "@/components/ui/button";
import { Download } from "lucide-react";
import { useAuth } from "@/context/AuthContext";

async function downloadRecording(runId: string) {
  const res = await fetch(api.getRecordingUrl(runId));
  if (!res.ok) return;
  const blob = await res.blob();
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `run-${runId.slice(0, 8)}.${blob.type.includes("wav") ? "wav" : blob.type.includes("ogg") ? "ogg" : "mp3"}`;
  a.click();
  URL.revokeObjectURL(a.href);
}

export default function Runs() {
  const navigate = useNavigate();
  const { user } = useAuth();

  const { data: runs, isLoading } = useQuery({
    queryKey: ["runs", user?.email],
    queryFn: () => api.getRuns({ createdBy: user?.email }),
    refetchInterval: 5000,
  });

  const items = runs || [];

  return (
    <>
      <TopBar
        title="Simulation Runs"
        subtitle="All test simulations — track status, view transcripts, and access evaluation results"
      />
      <div className="p-6 max-w-[1280px] mx-auto">
        <div className="flex items-center justify-between mb-6">
          <h2 className="text-h3 font-heading text-foreground">
            {isLoading ? "..." : `${items.length} Runs`}
          </h2>
        </div>
        {isLoading ? (
          <div className="text-muted-foreground text-body p-8 text-center">Loading runs...</div>
        ) : items.length === 0 ? (
          <EmptyState
            title="No runs yet"
            description="Start a simulation from the Optimize workbench. Select an agent, generate a test case, then run it."
            actionLabel="Go to Optimize"
            actionTo="/optimize"
          />
        ) : (
          <div className="bg-card border border-border rounded-lg shadow-card overflow-hidden">
            <table className="w-full text-body">
              <thead>
                <tr className="bg-popover text-muted-foreground text-caption">
                  <th className="text-left p-3 font-medium">Run ID</th>
                  <th className="text-left p-3 font-medium">Test Case</th>
                  <th className="text-left p-3 font-medium">Type</th>
                  <th className="text-left p-3 font-medium">Status</th>
                  <th className="text-left p-3 font-medium">Voice</th>
                  <th className="text-left p-3 font-medium">Total cost</th>
                  <th className="text-left p-3 font-medium">Wasted</th>
                  <th className="text-left p-3 font-medium">Started</th>
                  <th className="text-left p-3 font-medium">Actions</th>
                </tr>
              </thead>
              <tbody>
                {items.map((run: any) => (
                  <tr
                    key={run.run_id}
                    onClick={() => navigate(`/runs/${run.run_id}`)}
                    className={cn(
                      "border-t border-border hover:bg-secondary/30 cursor-pointer transition-colors",
                      run.status === "failed" && "border-l-2 border-l-destructive",
                      run.status === "completed" && "border-l-2 border-l-success",
                      (run.status === "running" || run.status === "awaiting_evaluation") &&
                        "border-l-2 border-l-primary",
                    )}
                  >
                    <td className="p-3 font-mono text-caption">{run.run_id?.slice(0, 8)}</td>
                    <td className="p-3 font-mono text-caption">{run.test_case_id?.slice(0, 8)}</td>
                    <td className="p-3 text-caption">{run.agent_config_type || "—"}</td>
                    <td className="p-3">
                      <StatusBadge status={run.status} />
                    </td>
                    <td className="p-3 text-caption">{run.voice_enabled ? "Yes" : "No"}</td>
                    <td className="p-3 font-mono text-caption">
                      {usd(run.cost_summary?.economics?.total_usd)}
                    </td>
                    <td className="p-3 font-mono text-caption">
                      {usd(run.cost_summary?.economics?.waste_usd)}
                    </td>
                    <td className="p-3 text-muted-foreground text-caption" title={run.started_at}>
                      {formatRelativeTime(run.started_at)}
                    </td>
                    <td className="p-3">
                      <div className="flex items-center gap-1">
                        {run.status === "running" ? (
                          <span className="text-caption text-primary animate-pulse">In progress</span>
                        ) : run.has_recording ||
                          (run.voice_enabled && !["pending", "running"].includes(run.status)) ? (
                          <Button
                            variant="ghost"
                            size="sm"
                            className="text-caption gap-1"
                            onClick={(e) => {
                              e.stopPropagation();
                              downloadRecording(run.run_id);
                            }}
                          >
                            <Download className="w-3 h-3" /> Rec
                          </Button>
                        ) : (
                          <span className="text-caption text-muted-foreground">—</span>
                        )}
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </>
  );
}
