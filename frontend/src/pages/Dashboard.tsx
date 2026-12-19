import { TopBar } from "@/components/TopBar";
import { ConfidenceScore, VerdictBadge, StatusBadge } from "@/components/badges";
import { MetricBar } from "@/components/MetricBar";
import { useNavigate } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { api } from "@/lib/api";
import { formatRelativeTime } from "@/lib/utils";
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, PieChart, Pie, Cell,
} from "recharts";
import {
  Activity, CheckCircle, TrendingUp, AlertTriangle,
  Target, Bot, TrendingDown, Minus, ChevronRight,
} from "lucide-react";
import { useMemo, useState } from "react";
import { cn } from "@/lib/utils";
import { useWorkspaceId } from "@/hooks/use-workspace-id";
import { useAuth } from "@/context/AuthContext";

const PIE_COLORS = ["#22c55e", "#eab308", "#ef4444", "#3b82f6", "#6b7280"];

const METRIC_WEIGHTS: Record<string, number> = {
  flow_adherence: 0.25,
  slot_coverage: 0.20,
  outcome_completion: 0.15,
  intent_recognition: 0.15,
  response_relevance: 0.10,
  hallucination_score: 0.10,
  tone_appropriateness: 0.05,
};

function scoreColor(score: number) {
  if (score >= 0.75) return "text-success";
  if (score >= 0.50) return "text-warning";
  return "text-destructive";
}

function scoreBg(score: number) {
  if (score >= 0.75) return "bg-success/10";
  if (score >= 0.50) return "bg-warning/10";
  return "bg-destructive/10";
}

function TrendIcon({ delta }: { delta: number }) {
  if (Math.abs(delta) < 0.01) return <Minus className="w-3 h-3 text-muted-foreground" />;
  if (delta > 0) return <TrendingUp className="w-3 h-3 text-success" />;
  return <TrendingDown className="w-3 h-3 text-destructive" />;
}

function InsightPill({ type, text }: { type: "warn" | "ok" | "info" }) {
  return (
    <span className={cn(
      "inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-[11px] font-medium leading-5",
      type === "warn" && "bg-warning/10 text-warning",
      type === "ok" && "bg-success/10 text-success",
      type === "info" && "bg-primary/10 text-primary",
    )}>
      {type === "warn" && <AlertTriangle className="w-2.5 h-2.5" />}
      {type === "ok" && <CheckCircle className="w-2.5 h-2.5" />}
      {text}
    </span>
  );
}

export default function Dashboard() {
  const navigate = useNavigate();

  const { user } = useAuth();
  const userEmail = user?.email;

  const { workspaceId, setWorkspaceId } = useWorkspaceId();
  const [selectedAgentId, setSelectedAgentId] = useState("");

  // User-scoped data — filtered by current user's email and optionally by agent
  const { data: runs, isLoading: runsLoading } = useQuery({
    queryKey: ["runs", userEmail, selectedAgentId],
    queryFn: () => api.getRuns({
      createdBy: userEmail,
      agentId: selectedAgentId || undefined,
    }),
    staleTime: 15000,
  });

  const { data: testCases } = useQuery({
    queryKey: ["testCases", userEmail],
    queryFn: () => api.getTestCases({ createdBy: userEmail }),
    staleTime: 30000,
  });

  // Agents for selector
  const { data: agentsData } = useQuery({
    queryKey: ["agents", workspaceId],
    queryFn: () => api.getAgents(workspaceId || undefined),
    retry: false,
    staleTime: 60000,
  });
  const agents = agentsData?.agents || [];

  // Per-agent data
  const { data: benchmark } = useQuery({
    queryKey: ["benchmark", selectedAgentId],
    queryFn: () => api.getBenchmark(selectedAgentId),
    enabled: !!selectedAgentId,
    retry: false,
  });

  const { data: iterations } = useQuery({
    queryKey: ["iterations", selectedAgentId],
    queryFn: () => api.getPromptIterations(selectedAgentId),
    enabled: !!selectedAgentId,
    staleTime: 15000,
  });

  // Run IDs from iterations (agent-specific runs)
  const iterationRunIds = useMemo(
    () => (iterations || []).filter((i: any) => i.run_id).map((i: any) => i.run_id),
    [iterations]
  );

  const { data: agentEvaluations } = useQuery({
    queryKey: ["agent-evals", iterationRunIds],
    queryFn: async () => {
      const results = await Promise.allSettled(
        iterationRunIds.map((id: string) => api.getEvaluation(id))
      );
      return results
        .filter((r): r is PromiseFulfilledResult<any> => r.status === "fulfilled")
        .map((r) => r.value);
    },
    enabled: iterationRunIds.length > 0,
    staleTime: 30000,
  });

  // Global eval fetch (completed runs)
  const completedRunIds = useMemo(
    () => (runs || [])
      .filter((r: any) => ["completed", "evaluated", "queued_for_review"].includes(r.status))
      .map((r: any) => r.run_id),
    [runs]
  );

  const { data: globalEvaluations } = useQuery({
    queryKey: ["dashboard-evaluations", completedRunIds],
    queryFn: async () => {
      const results = await Promise.allSettled(
        completedRunIds.map((id: string) => api.getEvaluation(id))
      );
      return results
        .filter((r): r is PromiseFulfilledResult<any> => r.status === "fulfilled")
        .map((r) => r.value);
    },
    enabled: completedRunIds.length > 0,
    staleTime: 30000,
  });

  // ── Global stats ──────────────────────────────────────────────────────────
  const allRuns = runs || [];
  const evals = globalEvaluations || [];
  const totalRuns = allRuns.length;
  const passCount = evals.filter((e: any) => e.verdict === "pass").length;
  const passRate = evals.length > 0 ? Math.round((passCount / evals.length) * 100) : 0;
  const avgConfidence = evals.length > 0
    ? evals.reduce((s: number, e: any) => s + (e.confidence_score || 0), 0) / evals.length
    : null;
  const pendingReviews = allRuns.filter((r: any) => r.status === "queued_for_review").length;
  const failedRuns = allRuns.filter((r: any) => r.status === "failed").length;

  const statusBreakdown = useMemo(() => {
    const counts: Record<string, number> = {};
    for (const r of allRuns) {
      const s = (r as any).status || "unknown";
      counts[s] = (counts[s] || 0) + 1;
    }
    return Object.entries(counts)
      .map(([name, value]) => ({ name: name.replace(/_/g, " "), value }))
      .sort((a, b) => b.value - a.value);
  }, [allRuns]);

  const globalMetricAverages = useMemo(() => {
    if (evals.length === 0) return [];
    const sums: Record<string, { total: number; count: number }> = {};
    for (const e of evals) {
      for (const m of (e as any).metric_results || []) {
        if (!sums[m.name]) sums[m.name] = { total: 0, count: 0 };
        sums[m.name].total += m.score;
        sums[m.name].count += 1;
      }
    }
    return Object.entries(sums)
      .map(([name, { total, count }]) => ({ name, avgScore: total / count }))
      .sort((a, b) => a.avgScore - b.avgScore);
  }, [evals]);

  // ── Per-agent analytics ───────────────────────────────────────────────────
  const agentItersSorted = useMemo(
    () => [...(iterations || [])].sort((a: any, b: any) => a.iteration_number - b.iteration_number),
    [iterations]
  );

  const hasIterations = agentItersSorted.length > 0;

  // Use agent-specific evals when iterations exist, otherwise fall back to global evals
  // NOTE: defined before confidenceTrend so it can be used as fallback source
  const effectiveEvals = useMemo(() => {
    if (hasIterations && agentEvaluations && agentEvaluations.length > 0) return agentEvaluations;
    return evals; // global evals as fallback
  }, [hasIterations, agentEvaluations, evals]);

  // Primary: iterations that have confidence_score saved (set after evaluation completes).
  // Fallback: effectiveEvals sorted by index — covers runs created before the fix was deployed,
  // where iterations exist but confidence_score=None because they were saved pre-evaluation.
  const confidenceTrend = useMemo(() => {
    const fromIterations = agentItersSorted
      .filter((i: any) => i.confidence_score != null)
      .map((i: any) => ({
        iter: `Iter ${i.iteration_number}`,
        confidence: Math.round((i.confidence_score || 0) * 100),
        runId: i.run_id,
      }));
    if (fromIterations.length > 0) return fromIterations;
    // Fallback: use real evaluation results when iteration scores are not yet populated
    return effectiveEvals
      .filter((e: any) => e.confidence_score != null)
      .map((e: any, idx: number) => ({
        iter: `Run ${idx + 1}`,
        confidence: Math.round((e.confidence_score || 0) * 100),
        runId: null,
      }));
  }, [agentItersSorted, effectiveEvals]);

  const agentMetricAverages = useMemo(() => {
    const evalsToUse = effectiveEvals;
    if (evalsToUse.length === 0) return [];
    const sums: Record<string, { total: number; count: number }> = {};
    for (const e of evalsToUse) {
      for (const m of (e as any).metric_results || []) {
        if (!sums[m.name]) sums[m.name] = { total: 0, count: 0 };
        sums[m.name].total += m.score;
        sums[m.name].count += 1;
      }
    }
    return Object.entries(sums)
      .map(([name, { total, count }]) => ({
        name,
        displayName: name.replace(/_/g, " "),
        avgScore: total / count,
        target: benchmark?.target_scores?.[name] ?? null,
        weight: METRIC_WEIGHTS[name] ?? 0,
      }))
      .sort((a, b) => {
        const aBelowTarget = a.target != null && a.avgScore < a.target;
        const bBelowTarget = b.target != null && b.avgScore < b.target;
        if (aBelowTarget !== bBelowTarget) return aBelowTarget ? -1 : 1;
        return a.avgScore - b.avgScore;
      });
  }, [effectiveEvals, benchmark]);

  // Agent KPIs — use effective evals (agent-specific or global fallback)
  const agentEvals = effectiveEvals;
  const agentPassRate = agentEvals.length > 0
    ? Math.round(agentEvals.filter((e: any) => e.verdict === "pass").length / agentEvals.length * 100)
    : null;
  const agentAvgConf = agentEvals.length > 0
    ? agentEvals.reduce((s: number, e: any) => s + (e.confidence_score || 0), 0) / agentEvals.length
    : null;
  const benchmarkTarget = benchmark?.target_scores?.overall_confidence ?? null;
  const benchmarkGap = agentAvgConf != null && benchmarkTarget != null
    ? agentAvgConf - benchmarkTarget
    : null;

  // Insights
  const insights = useMemo(() => {
    const out: Array<{ type: "warn" | "ok" | "info"; text: string }> = [];
    if (agentMetricAverages.length > 0) {
      const worst = agentMetricAverages[0];
      if (worst.avgScore < 0.75) {
        out.push({ type: "warn", text: `Weakest: ${worst.displayName} (${Math.round(worst.avgScore * 100)}%)` });
      }
      const belowTarget = agentMetricAverages.filter(m => m.target != null && m.avgScore < m.target);
      if (belowTarget.length === 0 && agentMetricAverages.length > 0) {
        out.push({ type: "ok", text: "All metrics above benchmark" });
      } else if (belowTarget.length > 0) {
        out.push({ type: "warn", text: `${belowTarget.length} metric${belowTarget.length > 1 ? "s" : ""} below target` });
      }
    }
    if (confidenceTrend.length >= 2) {
      const first = confidenceTrend[0].confidence;
      const last = confidenceTrend[confidenceTrend.length - 1].confidence;
      const delta = last - first;
      if (delta > 3) out.push({ type: "ok", text: `Confidence up +${delta}% over ${confidenceTrend.length} iterations` });
      else if (delta < -3) out.push({ type: "warn", text: `Confidence down ${delta}% over ${confidenceTrend.length} iterations` });
      else out.push({ type: "info", text: `${confidenceTrend.length} iterations tracked` });
    }
    if (benchmarkGap != null) {
      if (benchmarkGap >= 0) {
        out.push({ type: "ok", text: `${(benchmarkGap * 100).toFixed(1)}% above benchmark` });
      } else {
        out.push({ type: "warn", text: `${Math.abs(benchmarkGap * 100).toFixed(1)}% below benchmark target` });
      }
    }
    return out;
  }, [agentMetricAverages, confidenceTrend, benchmarkGap]);

  const selectedAgent = agents.find((a: any) => a.id === selectedAgentId);

  return (
    <>
      <TopBar title="Dashboard" subtitle="Overview of test runs, evaluation scores, and agent performance trends" />
      <div className="p-6 max-w-[1320px] mx-auto space-y-6">

        {/* ── Agent Selector ──────────────────────────────────────────────── */}
        <div className="bg-card border border-border rounded-lg p-4 shadow-card">
          <div className="flex flex-wrap items-end gap-4">
            <div className="flex flex-col gap-1">
              <label className="text-[11px] font-medium text-muted-foreground uppercase tracking-wide">
                Workspace ID
              </label>
              <input
                type="text"
                placeholder="e.g. ws_abc123"
                value={workspaceId}
                onChange={(e) => {
                  setWorkspaceId(e.target.value);
                  setSelectedAgentId("");
                }}
                className="h-9 px-3 rounded-md border border-border bg-background text-body text-foreground placeholder:text-muted-foreground focus:outline-none focus:ring-1 focus:ring-primary w-[340px] font-mono text-caption"
              />
            </div>
            <div className="flex flex-col gap-1">
              <label className="text-[11px] font-medium text-muted-foreground uppercase tracking-wide">
                Agent
              </label>
              <select
                value={selectedAgentId}
                onChange={(e) => setSelectedAgentId(e.target.value)}
                className="h-9 px-3 rounded-md border border-border bg-background text-body text-foreground focus:outline-none focus:ring-1 focus:ring-primary w-[340px]"
                disabled={agents.length === 0}
              >
                <option value="">
                  {agents.length === 0 ? "Enter workspace ID above" : "All agents (global view)"}
                </option>
                {agents.map((a: any) => (
                  <option key={a.id} value={a.id}>{a.name || a.id}</option>
                ))}
              </select>
            </div>
            {selectedAgent && (
              <div className="flex items-center gap-2 pb-0.5">
                <Bot className="w-4 h-4 text-primary" />
                <span className="text-body text-foreground font-medium">{selectedAgent.name}</span>
                {selectedAgent.status && (
                  <span className="text-[10px] px-2 py-0.5 rounded-full bg-success/10 text-success font-medium capitalize">
                    {selectedAgent.status}
                  </span>
                )}
              </div>
            )}
          </div>
        </div>

        {/* ── KPI Cards ───────────────────────────────────────────────────── */}
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
          {selectedAgentId ? (
            <>
              <KpiCard
                label={hasIterations ? "Iterations Tracked" : "Total Runs"}
                value={hasIterations ? iterations!.length.toString() : runsLoading ? "..." : totalRuns.toString()}
                sub={agentEvals.length > 0 ? `${agentEvals.length} evaluated` : "No evaluations yet"}
                icon={Activity}
              />
              <KpiCard
                label="Pass Rate"
                value={agentPassRate != null ? `${agentPassRate}%` : "—"}
                sub={agentEvals.length > 0 ? `${agentEvals.filter((e: any) => e.verdict === "pass").length}/${agentEvals.length} runs` : "No data"}
                icon={CheckCircle}
                color={agentPassRate != null ? (agentPassRate >= 70 ? "text-success" : agentPassRate >= 50 ? "text-warning" : "text-destructive") : "text-muted-foreground"}
              />
              <KpiCard
                label="Avg Confidence"
                value={agentAvgConf != null ? (agentAvgConf * 100).toFixed(1) + "%" : "—"}
                sub={benchmarkTarget != null ? `Target: ${(benchmarkTarget * 100).toFixed(0)}%` : "No benchmark set"}
                icon={TrendingUp}
                accent
              />
              <KpiCard
                label="vs Benchmark"
                value={benchmarkGap != null ? `${benchmarkGap >= 0 ? "+" : ""}${(benchmarkGap * 100).toFixed(1)}%` : "—"}
                sub={benchmarkGap != null ? (benchmarkGap >= 0 ? "Above target" : "Below target") : "Set a benchmark in Optimize"}
                icon={Target}
                color={benchmarkGap == null ? "text-muted-foreground" : benchmarkGap >= 0 ? "text-success" : "text-destructive"}
              />
            </>
          ) : (
            <>
              <KpiCard
                label="Total Runs"
                value={runsLoading ? "..." : totalRuns.toString()}
                sub={`${testCases?.length || 0} test cases`}
                icon={Activity}
              />
              <KpiCard
                label="Pass Rate"
                value={evals.length > 0 ? `${passRate}%` : "—"}
                sub={evals.length > 0 ? `${passCount}/${evals.length} evaluated` : "No evaluations yet"}
                icon={CheckCircle}
                color={passRate >= 70 ? "text-success" : passRate >= 50 ? "text-warning" : "text-destructive"}
              />
              <KpiCard
                label="Avg Confidence"
                value={avgConfidence != null ? (avgConfidence * 100).toFixed(1) + "%" : "—"}
                sub={evals.length > 0 ? `Across ${evals.length} runs` : "No data"}
                icon={TrendingUp}
                accent
              />
              <KpiCard
                label="Needs Attention"
                value={(pendingReviews + failedRuns).toString()}
                sub={`${pendingReviews} reviews · ${failedRuns} failed`}
                icon={AlertTriangle}
                color={(pendingReviews + failedRuns) > 0 ? "text-warning" : "text-success"}
              />
            </>
          )}
        </div>

        {/* ── Per-Agent Analytics ─────────────────────────────────────────── */}
        {selectedAgentId && (
          <>
            {/* Fallback note */}
            {!hasIterations && agentEvals.length > 0 && (
              <div className="bg-primary/5 border border-primary/20 rounded-lg px-4 py-2.5 text-caption text-primary flex items-center gap-2">
                <TrendingUp className="w-3.5 h-3.5 flex-shrink-0" />
                Showing aggregate data across all {agentEvals.length} evaluated runs. Use Optimize workbench to track per-agent iterations.
              </div>
            )}

            {/* Insights row */}
            {insights.length > 0 && (
              <div className="flex flex-wrap gap-2 items-center">
                <span className="text-[11px] text-muted-foreground font-medium uppercase tracking-wide mr-1">Insights</span>
                {insights.map((ins, i) => (
                  <InsightPill key={i} type={ins.type} text={ins.text} />
                ))}
              </div>
            )}

            {/* Confidence trend + Metric scorecard */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">

              {/* Confidence Trend */}
              <div className="bg-card border border-border rounded-lg p-6 shadow-card">
                <h2 className="text-body font-heading font-semibold text-foreground mb-1">Confidence Over Iterations</h2>
                <p className="text-caption text-muted-foreground mb-4">How the agent score evolved across prompt iterations</p>
                {confidenceTrend.length >= 2 ? (
                  <div className="h-[200px]">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={confidenceTrend} margin={{ top: 4, right: 8, left: -20, bottom: 0 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                        <XAxis dataKey="iter" tick={{ fontSize: 10, fill: "#64748B" }} />
                        <YAxis domain={[0, 100]} tick={{ fontSize: 10, fill: "#64748B" }} tickFormatter={(v) => `${v}%`} />
                        <Tooltip
                          contentStyle={{ background: "#1F2937", border: "1px solid #334155", borderRadius: 8, fontSize: 12 }}
                          formatter={(v: any) => [`${v}%`, "Confidence"]}
                        />
                        {benchmarkTarget != null && (
                          <Line
                            type="monotone"
                            dataKey={() => Math.round(benchmarkTarget * 100)}
                            stroke="#6B7280"
                            strokeDasharray="4 4"
                            dot={false}
                            strokeWidth={1}
                            name="Target"
                          />
                        )}
                        <Line
                          type="monotone"
                          dataKey="confidence"
                          stroke="#6366F1"
                          strokeWidth={2}
                          dot={{ r: 4, fill: "#6366F1", strokeWidth: 0 }}
                          activeDot={{ r: 6 }}
                        />
                      </LineChart>
                    </ResponsiveContainer>
                    {benchmarkTarget != null && (
                      <div className="flex items-center gap-4 mt-2 text-[11px] text-muted-foreground">
                        <span className="flex items-center gap-1.5">
                          <span className="inline-block w-4 h-0.5 bg-[#6366F1]" /> Confidence
                        </span>
                        <span className="flex items-center gap-1.5">
                          <span className="inline-block w-4 border-t border-dashed border-muted-foreground" /> Target ({Math.round(benchmarkTarget * 100)}%)
                        </span>
                      </div>
                    )}
                  </div>
                ) : confidenceTrend.length === 1 ? (
                  <div className="flex flex-col items-center justify-center h-[180px] gap-2">
                    <div className="text-[40px] font-heading font-bold text-primary">
                      {confidenceTrend[0].confidence}%
                    </div>
                    <p className="text-caption text-muted-foreground">1 iteration — run more to see trend</p>
                  </div>
                ) : (
                  <div className="flex flex-col items-center justify-center h-[180px] gap-2">
                    <TrendingUp className="w-8 h-8 text-muted-foreground/40" />
                    <p className="text-caption text-muted-foreground italic text-center">
                      No iterations with scores yet.<br />Use Optimize to track prompt performance.
                    </p>
                  </div>
                )}
              </div>

              {/* Metric Scorecard */}
              <div className="bg-card border border-border rounded-lg p-6 shadow-card">
                <h2 className="text-body font-heading font-semibold text-foreground mb-1">Metric Scorecard</h2>
                <p className="text-caption text-muted-foreground mb-4">Average scores across all evaluated runs for this agent</p>
                {agentMetricAverages.length > 0 ? (
                  <div className="space-y-3">
                    {agentMetricAverages.map((m) => (
                      <div key={m.name}>
                        <div className="flex items-center justify-between mb-1">
                          <span className="text-caption text-muted-foreground capitalize">{m.displayName}</span>
                          <div className="flex items-center gap-2">
                            {m.target != null && (
                              <span className="text-[10px] text-muted-foreground/60">
                                target {Math.round(m.target * 100)}%
                              </span>
                            )}
                            <span className={cn("text-caption font-mono font-semibold", scoreColor(m.avgScore))}>
                              {Math.round(m.avgScore * 100)}%
                            </span>
                          </div>
                        </div>
                        <div className="relative h-1.5 rounded-full bg-secondary overflow-visible">
                          <div
                            className={cn("h-full rounded-full transition-all", m.avgScore >= 0.75 ? "bg-success" : m.avgScore >= 0.50 ? "bg-warning" : "bg-destructive")}
                            style={{ width: `${Math.round(m.avgScore * 100)}%` }}
                          />
                          {m.target != null && (
                            <div
                              className="absolute top-1/2 -translate-y-1/2 w-0.5 h-3 bg-muted-foreground/50 rounded"
                              style={{ left: `${Math.round(m.target * 100)}%` }}
                            />
                          )}
                        </div>
                      </div>
                    ))}
                  </div>
                ) : (
                  <p className="text-caption text-muted-foreground italic text-center py-8">
                    No evaluations linked to this agent yet.
                  </p>
                )}
              </div>
            </div>

            {/* Iteration history table */}
            {agentItersSorted.length > 0 && (
              <div className="bg-card border border-border rounded-lg shadow-card overflow-hidden">
                <div className="p-5 pb-3 border-b border-border">
                  <h2 className="text-body font-heading font-semibold text-foreground">Prompt Iteration History</h2>
                  <p className="text-caption text-muted-foreground mt-0.5">Each row is a prompt version tested against this agent</p>
                </div>
                <table className="w-full text-body">
                  <thead>
                    <tr className="bg-popover text-muted-foreground text-caption">
                      <th className="text-left p-3 font-medium">Iteration</th>
                      <th className="text-left p-3 font-medium">Confidence</th>
                      <th className="text-left p-3 font-medium">vs Target</th>
                      <th className="text-left p-3 font-medium">Prompt Preview</th>
                      <th className="text-left p-3 font-medium">Created</th>
                      <th className="p-3" />
                    </tr>
                  </thead>
                  <tbody>
                    {[...agentItersSorted].reverse().map((iter: any) => {
                      const conf = iter.confidence_score;
                      const gap = conf != null && benchmarkTarget != null ? conf - benchmarkTarget : null;
                      return (
                        <tr
                          key={iter.id}
                          onClick={() => iter.run_id && navigate(`/runs/${iter.run_id}`)}
                          className={cn("border-t border-border transition-colors", iter.run_id && "cursor-pointer hover:bg-secondary/30")}
                        >
                          <td className="p-3">
                            <span className="text-caption font-mono bg-secondary px-2 py-0.5 rounded">
                              #{iter.iteration_number}
                            </span>
                          </td>
                          <td className="p-3">
                            {conf != null ? (
                              <span className={cn("text-caption font-semibold font-mono", scoreColor(conf))}>
                                {(conf * 100).toFixed(1)}%
                              </span>
                            ) : (
                              <span className="text-caption text-muted-foreground">—</span>
                            )}
                          </td>
                          <td className="p-3">
                            {gap != null ? (
                              <div className="flex items-center gap-1">
                                <TrendIcon delta={gap} />
                                <span className={cn("text-caption font-mono", gap >= 0 ? "text-success" : "text-destructive")}>
                                  {gap >= 0 ? "+" : ""}{(gap * 100).toFixed(1)}%
                                </span>
                              </div>
                            ) : (
                              <span className="text-caption text-muted-foreground">—</span>
                            )}
                          </td>
                          <td className="p-3 max-w-[280px]">
                            <p className="text-caption text-muted-foreground truncate">
                              {iter.prompt_text?.slice(0, 80) || "—"}
                            </p>
                          </td>
                          <td className="p-3 text-caption text-muted-foreground whitespace-nowrap">
                            {formatRelativeTime(iter.created_at)}
                          </td>
                          <td className="p-3 text-right">
                            {iter.run_id && (
                              <ChevronRight className="w-4 h-4 text-muted-foreground inline" />
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </>
        )}

        {/* ── Global Analytics ─────────────────────────────────────────────── */}
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">

          {/* Status Breakdown */}
          <div className="bg-card border border-border rounded-lg p-6 shadow-card">
            <h2 className="text-body font-heading font-semibold text-foreground mb-4">Run Status Breakdown</h2>
            {statusBreakdown.length > 0 ? (
              <>
                <div className="h-[160px]">
                  <ResponsiveContainer width="100%" height="100%">
                    <PieChart>
                      <Pie
                        data={statusBreakdown}
                        dataKey="value"
                        nameKey="name"
                        cx="50%" cy="50%"
                        innerRadius={40} outerRadius={65}
                        paddingAngle={2}
                      >
                        {statusBreakdown.map((_, i) => (
                          <Cell key={i} fill={PIE_COLORS[i % PIE_COLORS.length]} />
                        ))}
                      </Pie>
                      <Tooltip
                        contentStyle={{ background: "#1F2937", border: "1px solid #334155", borderRadius: 8, fontSize: 12 }}
                      />
                    </PieChart>
                  </ResponsiveContainer>
                </div>
                <div className="space-y-1.5 mt-3">
                  {statusBreakdown.map((s, i) => (
                    <div key={s.name} className="flex items-center justify-between text-caption">
                      <div className="flex items-center gap-2">
                        <div className="w-2 h-2 rounded-full flex-shrink-0" style={{ backgroundColor: PIE_COLORS[i % PIE_COLORS.length] }} />
                        <span className="text-muted-foreground capitalize">{s.name}</span>
                      </div>
                      <div className="flex items-center gap-2">
                        <span className="font-mono text-foreground">{s.value}</span>
                        <span className="text-muted-foreground/50">
                          {totalRuns > 0 ? `${Math.round(s.value / totalRuns * 100)}%` : ""}
                        </span>
                      </div>
                    </div>
                  ))}
                </div>
              </>
            ) : (
              <p className="text-caption text-muted-foreground italic py-8 text-center">No runs yet</p>
            )}
          </div>

          {/* Recent Runs */}
          <div className="lg:col-span-2 bg-card border border-border rounded-lg shadow-card overflow-hidden">
            <div className="p-5 pb-3 flex items-center justify-between border-b border-border">
              <h2 className="text-body font-heading font-semibold text-foreground">Recent Runs</h2>
              <button
                onClick={() => navigate("/runs")}
                className="text-caption text-primary hover:underline flex items-center gap-1"
              >
                View all <ChevronRight className="w-3 h-3" />
              </button>
            </div>
            {allRuns.length > 0 ? (
              <table className="w-full text-body">
                <thead>
                  <tr className="text-muted-foreground text-caption">
                    <th className="text-left p-3 font-medium">Run ID</th>
                    <th className="text-left p-3 font-medium">Type</th>
                    <th className="text-left p-3 font-medium">Status</th>
                    <th className="text-left p-3 font-medium">Started</th>
                  </tr>
                </thead>
                <tbody>
                  {allRuns.slice(0, 7).map((run: any) => (
                    <tr
                      key={run.run_id}
                      onClick={() => navigate(`/runs/${run.run_id}`)}
                      className="border-t border-border hover:bg-secondary/30 cursor-pointer transition-colors"
                    >
                      <td className="p-3 font-mono text-caption">{run.run_id?.slice(0, 8)}</td>
                      <td className="p-3 text-caption text-muted-foreground">{run.agent_config_type || "—"}</td>
                      <td className="p-3"><StatusBadge status={run.status} /></td>
                      <td className="p-3 text-caption text-muted-foreground">{formatRelativeTime(run.started_at)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            ) : (
              <p className="text-caption text-muted-foreground italic p-6 text-center">No runs yet.</p>
            )}
          </div>
        </div>

        {/* Avg Metric Scores (global) */}
        {globalMetricAverages.length > 0 && (
          <div className="bg-card border border-border rounded-lg p-6 shadow-card">
            <h2 className="text-body font-heading font-semibold text-foreground mb-1">Global Metric Averages</h2>
            <p className="text-caption text-muted-foreground mb-5">
              Average scores across all {evals.length} evaluated runs
            </p>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-x-10 gap-y-3">
              {globalMetricAverages.map((m) => (
                <MetricBar
                  key={m.name}
                  name={m.name.replace(/_/g, " ")}
                  score={m.avgScore}
                />
              ))}
            </div>
          </div>
        )}
      </div>
    </>
  );
}

// ── KPI Card ──────────────────────────────────────────────────────────────────
function KpiCard({
  label, value, sub, icon: Icon, color, accent,
}: {
  label: string;
  value: string;
  sub: string;
  icon: any;
  color?: string;
  accent?: boolean;
}) {
  return (
    <div className="bg-card border border-border rounded-lg p-5 shadow-card">
      <div className="flex items-center justify-between mb-2">
        <span className="text-[11px] font-medium text-muted-foreground uppercase tracking-wide">{label}</span>
        <Icon className="w-4 h-4 text-muted-foreground" />
      </div>
      <div className={cn(
        "text-[28px] font-heading font-bold leading-none mb-1",
        accent ? "text-primary" : (color || "text-foreground"),
      )}>
        {value}
      </div>
      <span className="text-caption text-muted-foreground">{sub}</span>
    </div>
  );
}
