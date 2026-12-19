import { TopBar } from "@/components/TopBar";
import { MetricBar } from "@/components/MetricBar";
import { ConfidenceScore, VerdictBadge } from "@/components/badges";
import { useParams, useNavigate } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { api } from "@/lib/api";
import { cn } from "@/lib/utils";
import { ArrowLeft, ChevronDown, ChevronRight, Clock, Hash, Mic } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { ResponsiveContainer, RadarChart, PolarGrid, PolarAngleAxis, Radar, Tooltip } from "recharts";
import { useState } from "react";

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

export default function EvaluationDetail() {
  const { runId } = useParams();
  const navigate = useNavigate();
  const shortId = runId?.slice(0, 8) || "";

  const { data: evaluation, isLoading } = useQuery({
    queryKey: ["evaluation", runId],
    queryFn: () => api.getEvaluation(runId!),
    enabled: !!runId,
    retry: false,
  });

  const { data: run } = useQuery({
    queryKey: ["run", runId],
    queryFn: () => api.getRun(runId!),
    enabled: !!runId,
  });

  if (isLoading) {
    return (
      <>
        <TopBar title={`Run ${shortId} — Evaluation`} breadcrumb="" />
        <div className="p-8 text-muted-foreground text-body text-center">Loading evaluation...</div>
      </>
    );
  }

  if (!evaluation) {
    return (
      <>
        <TopBar title={`Run ${shortId} — Evaluation`} breadcrumb="" />
        <div className="p-8 max-w-[600px] mx-auto text-center space-y-4">
          <p className="text-body text-muted-foreground">No evaluation available for this run yet.</p>
          <Button variant="ghost" onClick={() => navigate(`/runs/${runId}`)} className="gap-2">
            <ArrowLeft className="w-4 h-4" /> Back to Run
          </Button>
        </div>
      </>
    );
  }

  const metrics = evaluation.metric_results || [];
  const radarData = metrics.map((m: any) => ({
    metric: m.name
      .replace(/_/g, " ")
      .replace(/\b\w/g, (c: string) => c.toUpperCase())
      .split(" ")
      .slice(0, 2)
      .join(" "),
    score: Math.round(m.score * 100),
    fullName: m.name.replace(/_/g, " "),
  }));
  const toolCalls = run?.tool_calls || [];
  const turnCount = run?.transcript?.length || 0;

  // Group metrics by evaluator source
  const f8Metrics = metrics.filter((m: any) =>
    ["flow_adherence", "slot_coverage", "outcome_completion"].includes(m.name)
  );
  const f9Metrics = metrics.filter((m: any) =>
    ["intent_recognition", "response_relevance", "hallucination_score", "tone_appropriateness"].includes(m.name)
  );

  return (
    <>
      <TopBar title={`Run ${shortId} — Evaluation`} breadcrumb="" />
      <div className="p-6 max-w-[1280px] mx-auto space-y-5">

        {/* Summary header card */}
        <div className="bg-card border border-border rounded-lg p-5 shadow-card">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-center gap-4">
              <Button
                variant="ghost"
                size="sm"
                onClick={() => navigate(`/runs/${runId}`)}
                className="gap-1.5 text-muted-foreground"
              >
                <ArrowLeft className="w-3.5 h-3.5" /> Run
              </Button>
              <div className="h-6 w-px bg-border" />
              <ConfidenceScore score={evaluation.confidence_score} size="lg" />
              <VerdictBadge verdict={evaluation.verdict} className="text-body px-3 py-1" />
            </div>
            <div className="flex items-center gap-5 text-caption text-muted-foreground">
              <span className="flex items-center gap-1.5">
                <Hash className="w-3 h-3" /> {metrics.length} metrics
              </span>
              <span className="flex items-center gap-1.5">
                <Clock className="w-3 h-3" /> {turnCount} turns
              </span>
              {run?.voice_enabled && (
                <span className="flex items-center gap-1.5 text-primary">
                  <Mic className="w-3 h-3" /> Voice
                </span>
              )}
              {toolCalls.length > 0 && (
                <span>{toolCalls.length} tool calls</span>
              )}
            </div>
          </div>
        </div>

        <Tabs defaultValue="core" className="space-y-5">
          <TabsList className="w-full bg-card border border-border h-10 p-1">
            <TabsTrigger value="core" className="flex-1 text-caption">Core Metrics</TabsTrigger>
            <TabsTrigger value="voice" className="flex-1 text-caption">Voice</TabsTrigger>
            <TabsTrigger value="tools" className="flex-1 text-caption">Tools</TabsTrigger>
          </TabsList>

          {/* ── Core Metrics ──────────────────────────────────────────── */}
          <TabsContent value="core">
            <div className="space-y-5">
              {/* Radar + KPI row */}
              <div className="grid grid-cols-1 lg:grid-cols-5 gap-5">
                <div className="lg:col-span-2 bg-card border border-border rounded-lg p-5 shadow-card">
                  <h2 className="text-body font-heading font-semibold text-foreground mb-2">Radar Overview</h2>
                  <div className="h-[240px]">
                    <ResponsiveContainer width="100%" height="100%">
                      <RadarChart data={radarData} margin={{ top: 8, right: 24, bottom: 8, left: 24 }}>
                        <PolarGrid stroke="#1E293B" />
                        <PolarAngleAxis dataKey="metric" tick={{ fontSize: 10, fill: "#94A3B8" }} />
                        <Radar dataKey="score" stroke="#245AE2" fill="#245AE2" fillOpacity={0.2} />
                        <Tooltip
                          contentStyle={{ background: "#1F2937", border: "1px solid #334155", borderRadius: 8, fontSize: 12 }}
                          formatter={(v: any) => [`${v}%`, "Score"]}
                        />
                      </RadarChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                {/* Quick score cards */}
                <div className="lg:col-span-3 grid grid-cols-2 sm:grid-cols-4 gap-3 content-start">
                  {metrics.slice(0, 4).map((m: any) => (
                    <div key={m.name} className={cn("rounded-lg p-4 border border-border", scoreBg(m.score))}>
                      <p className="text-[10px] font-medium text-muted-foreground uppercase tracking-wide mb-1 truncate">
                        {m.name.replace(/_/g, " ")}
                      </p>
                      <div className={cn("text-[24px] font-heading font-bold", scoreColor(m.score))}>
                        {Math.round(m.score * 100)}%
                      </div>
                    </div>
                  ))}
                  {metrics.slice(4).map((m: any) => (
                    <div key={m.name} className={cn("rounded-lg p-4 border border-border", scoreBg(m.score))}>
                      <p className="text-[10px] font-medium text-muted-foreground uppercase tracking-wide mb-1 truncate">
                        {m.name.replace(/_/g, " ")}
                      </p>
                      <div className={cn("text-[24px] font-heading font-bold", scoreColor(m.score))}>
                        {Math.round(m.score * 100)}%
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* Detailed breakdown by evaluator */}
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
                {/* Conversation Evaluator */}
                <div className="bg-card border border-border rounded-lg p-5 shadow-card space-y-4">
                  <div className="flex items-center gap-2">
                    <h2 className="text-body font-heading font-semibold text-foreground">Conversation Evaluator</h2>
                    <span className="text-[10px] px-2 py-0.5 rounded bg-secondary text-muted-foreground">60% weight</span>
                  </div>
                  {f8Metrics.map((m: any) => (
                    <div key={m.name} className="space-y-1.5">
                      <MetricBar name={m.name.replace(/_/g, " ")} score={m.score} />
                      <p className="text-[11px] text-muted-foreground leading-relaxed pl-1">{m.reasoning}</p>
                      {m.evidence && (
                        <p className="text-[10px] text-muted-foreground/50 pl-1">Evidence: {m.evidence}</p>
                      )}
                    </div>
                  ))}
                </div>

                {/* Semantic Evaluator */}
                <div className="bg-card border border-border rounded-lg p-5 shadow-card space-y-4">
                  <div className="flex items-center gap-2">
                    <h2 className="text-body font-heading font-semibold text-foreground">Semantic Evaluator</h2>
                    <span className="text-[10px] px-2 py-0.5 rounded bg-secondary text-muted-foreground">40% weight</span>
                  </div>
                  {f9Metrics.map((m: any) => (
                    <div key={m.name} className="space-y-1.5">
                      <MetricBar name={m.name.replace(/_/g, " ")} score={m.score} />
                      <p className="text-[11px] text-muted-foreground leading-relaxed pl-1">{m.reasoning}</p>
                      {m.evidence && (
                        <p className="text-[10px] text-muted-foreground/50 pl-1">Evidence: {m.evidence}</p>
                      )}
                    </div>
                  ))}
                </div>
              </div>

            </div>
          </TabsContent>

          {/* ── Voice ─────────────────────────────────────────────────── */}
          <TabsContent value="voice">
            <div className="bg-card border border-border rounded-lg p-6 shadow-card">
              <h2 className="text-body font-heading font-semibold text-foreground mb-1">Voice Quality Metrics</h2>
              <p className="text-caption text-muted-foreground mb-5">Available for voice-enabled simulation runs</p>
              {evaluation.voice_metrics ? (
                <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
                  {Object.entries(evaluation.voice_metrics).map(([name, data]: [string, any]) => {
                    const score = typeof data === "object" ? data?.score : data;
                    return (
                      <div key={name} className={cn("rounded-lg p-4 border border-border", typeof score === "number" ? scoreBg(score) : "")}>
                        <p className="text-caption font-medium text-muted-foreground capitalize mb-2">{name.replace(/_/g, " ")}</p>
                        {typeof score === "number" ? (
                          <div className={cn("text-[28px] font-heading font-bold", scoreColor(score))}>
                            {(score * 100).toFixed(0)}%
                          </div>
                        ) : (
                          <pre className="text-[11px] text-muted-foreground overflow-auto">{JSON.stringify(data, null, 2)}</pre>
                        )}
                      </div>
                    );
                  })}
                </div>
              ) : (
                <p className="text-body text-muted-foreground italic py-4">Voice metrics are only available for runs with voice mode enabled.</p>
              )}
            </div>
          </TabsContent>

          {/* ── Tool Calls ────────────────────────────────────────────── */}
          <TabsContent value="tools">
            <div className="bg-card border border-border rounded-lg shadow-card overflow-hidden">
              <div className="p-5 pb-3 border-b border-border">
                <h2 className="text-body font-heading font-semibold text-foreground">Tool Call Timeline</h2>
                <p className="text-caption text-muted-foreground mt-0.5">
                  {toolCalls.length > 0 ? `${toolCalls.length} tool calls recorded during this run` : ""}
                </p>
              </div>
              {toolCalls.length > 0 ? (
                <table className="w-full text-body">
                  <thead>
                    <tr className="text-muted-foreground text-caption">
                      <th className="text-left p-3 font-medium">Turn</th>
                      <th className="text-left p-3 font-medium">Tool</th>
                      <th className="text-left p-3 font-medium">Status</th>
                      <th className="text-left p-3 font-medium">Duration</th>
                      <th className="text-left p-3 font-medium">Arguments</th>
                    </tr>
                  </thead>
                  <tbody>
                    {toolCalls.map((tc: any, i: number) => (
                      <tr key={i} className="border-t border-border">
                        <td className="p-3 font-mono text-caption">{tc.turn_index}</td>
                        <td className="p-3">
                          <span className="px-2 py-0.5 rounded bg-primary/10 text-primary text-caption font-mono">{tc.tool_name}</span>
                        </td>
                        <td className="p-3">
                          <span className={cn(
                            "text-caption font-medium px-2 py-0.5 rounded",
                            tc.validation_status === "pass" ? "bg-success/10 text-success" : "bg-destructive/10 text-destructive"
                          )}>{tc.validation_status}</span>
                        </td>
                        <td className="p-3 font-mono text-caption text-muted-foreground">{tc.duration_ms ? `${tc.duration_ms}ms` : "—"}</td>
                        <td className="p-3 font-mono text-caption text-muted-foreground max-w-[300px] truncate">{JSON.stringify(tc.arguments)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              ) : (
                <div className="p-6">
                  <p className="text-body text-muted-foreground italic">No tool calls recorded for this run.</p>
                </div>
              )}
            </div>
          </TabsContent>
        </Tabs>
      </div>
    </>
  );
}
