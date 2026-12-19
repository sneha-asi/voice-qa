import { History } from "@/components/Finance";
import { CostPanel, exportReport } from "./Costs";
import { TopBar } from "@/components/TopBar";
import { StatusBadge, VerdictBadge, ConfidenceScore } from "@/components/badges";
import { MetricBar } from "@/components/MetricBar";
import { TranscriptView } from "@/components/TranscriptView";
import { useParams, useNavigate } from "react-router-dom";
import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "@/lib/api";
import { Button } from "@/components/ui/button";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { formatRelativeTime } from "@/lib/utils";
import { cn } from "@/lib/utils";
import {
  Download,
  Mic,
  ChevronDown,
  ChevronRight,
  TrendingUp,
  TrendingDown,
  Minus,
  GitCompare,
} from "lucide-react";
import { useMutation } from "@tanstack/react-query";
import { ResponsiveContainer, RadarChart, PolarGrid, PolarAngleAxis, Radar, Tooltip } from "recharts";

function scoreColor(s: number) {
  if (s >= 0.75) return "text-success";
  if (s >= 0.5) return "text-warning";
  return "text-destructive";
}
function scoreBg(s: number) {
  if (s >= 0.75) return "bg-success/10";
  if (s >= 0.5) return "bg-warning/10";
  return "bg-destructive/10";
}

function DriftStatusIcon({ status }: { status: string }) {
  if (status === "regression") return <TrendingDown className="w-4 h-4 text-destructive" />;
  if (status === "improvement") return <TrendingUp className="w-4 h-4 text-success" />;
  return <Minus className="w-4 h-4 text-muted-foreground" />;
}

function DriftTab({ runId }: { runId: string }) {
  const [drift, setDrift] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);

  const runMutation = useMutation({
    mutationFn: () => api.runRegression({ run_id: runId }),
    onSuccess: (data) => {
      // After triggering regression, fetch the diff
      api
        .getRegressionDiff(runId)
        .then(setDrift)
        .catch((e) => setError(e.message));
    },
    onError: (e: any) => setError(e.message),
  });

  // Try loading existing drift on mount
  const { data: existingDrift, isLoading } = useQuery({
    queryKey: ["drift", runId],
    queryFn: () => api.getRegressionDiff(runId),
    retry: false,
  });

  const driftData = drift || existingDrift;
  const metrics = driftData?.changed_metrics || [];
  const nPlus1 = driftData?.n_plus_1_status;

  return (
    <div className="bg-card border border-border rounded-lg p-6 shadow-card space-y-5">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <GitCompare className="w-5 h-5 text-primary" />
          <h2 className="text-body font-heading font-semibold text-foreground">Drift Analysis</h2>
        </div>
        {!driftData && !isLoading && (
          <Button
            size="sm"
            variant="outline"
            className="gap-2"
            onClick={() => runMutation.mutate()}
            disabled={runMutation.isPending}
          >
            <GitCompare className="w-3.5 h-3.5" />
            {runMutation.isPending ? "Comparing..." : "Compare with Previous Run"}
          </Button>
        )}
      </div>

      {isLoading ? (
        <p className="text-caption text-muted-foreground text-center py-8">Loading drift data...</p>
      ) : error && !driftData ? (
        <div className="text-center py-8 space-y-2">
          <p className="text-caption text-muted-foreground">
            No previous run to compare against, or regression not yet run.
          </p>
          <p className="text-[11px] text-muted-foreground/60">{error}</p>
        </div>
      ) : driftData ? (
        <>
          {/* Summary */}
          {driftData.drift_summary && (
            <p className="text-caption text-muted-foreground bg-secondary/50 rounded-lg px-4 py-2">
              {driftData.drift_summary}
            </p>
          )}

          {/* N+1 Status */}
          {nPlus1 && (
            <div className="flex items-center gap-4 text-caption">
              <span className="text-muted-foreground">Metrics:</span>
              <span className="text-foreground font-medium">{nPlus1.total_cases} total</span>
              {nPlus1.regressed > 0 && (
                <span className="text-destructive font-medium">{nPlus1.regressed} regressed</span>
              )}
              {nPlus1.new_failures > 0 && (
                <span className="text-destructive font-medium">{nPlus1.new_failures} new failures</span>
              )}
              <span className="text-muted-foreground">{nPlus1.passed} stable</span>
            </div>
          )}

          {/* Per-metric deltas */}
          <div className="space-y-2">
            {metrics.map((m: any) => (
              <div
                key={m.metric}
                className={cn(
                  "flex items-center gap-3 px-4 py-3 rounded-lg border",
                  m.status === "regression"
                    ? "bg-destructive/5 border-destructive/20"
                    : m.status === "improvement"
                      ? "bg-success/5 border-success/20"
                      : "bg-secondary/30 border-border",
                )}
              >
                <DriftStatusIcon status={m.status} />
                <span className="text-body text-foreground flex-1 capitalize">
                  {m.metric.replace(/_/g, " ")}
                </span>
                <span className="text-caption font-mono text-muted-foreground w-16 text-right">
                  {(m.baseline * 100).toFixed(0)}%
                </span>
                <span className="text-caption text-muted-foreground">→</span>
                <span
                  className={cn(
                    "text-caption font-mono font-medium w-16 text-right",
                    scoreColor(m.current),
                  )}
                >
                  {(m.current * 100).toFixed(0)}%
                </span>
                <span
                  className={cn(
                    "text-[11px] font-mono font-medium w-16 text-right",
                    m.delta > 0
                      ? "text-success"
                      : m.delta < 0
                        ? "text-destructive"
                        : "text-muted-foreground",
                  )}
                >
                  {m.delta > 0 ? "+" : ""}
                  {(m.delta * 100).toFixed(1)}
                </span>
              </div>
            ))}
          </div>

          {metrics.length === 0 && (
            <p className="text-caption text-muted-foreground text-center py-4">
              No comparable metrics found.
            </p>
          )}
        </>
      ) : (
        <div className="text-center py-8 space-y-3">
          <GitCompare className="w-8 h-8 text-muted-foreground/30 mx-auto" />
          <p className="text-body text-muted-foreground">
            Compare this run against a previous run to detect regressions.
          </p>
          <p className="text-caption text-muted-foreground/60">
            Click "Compare with Previous Run" to auto-select the most recent baseline.
          </p>
        </div>
      )}
    </div>
  );
}

function RecordingPlayer({ runId }: { runId: string }) {
  const [notFound, setNotFound] = useState(false);
  const [downloading, setDownloading] = useState(false);
  const url = api.getRecordingUrl(runId);

  async function downloadRecording() {
    setDownloading(true);
    try {
      const res = await fetch(url);
      if (!res.ok) {
        setNotFound(true);
        return;
      }
      const blob = await res.blob();
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `run-${runId.slice(0, 8)}.${blob.type.includes("wav") ? "wav" : blob.type.includes("ogg") ? "ogg" : "mp3"}`;
      a.click();
      URL.revokeObjectURL(a.href);
    } catch {
      setNotFound(true);
    } finally {
      setDownloading(false);
    }
  }

  if (notFound) {
    return <p className="text-caption text-muted-foreground italic">No recording found for this run.</p>;
  }

  return (
    <div className="space-y-3">
      <audio controls className="w-full rounded-md" src={url} onError={() => setNotFound(true)} />
      <Button
        variant="outline"
        size="sm"
        onClick={downloadRecording}
        disabled={downloading}
        className="gap-1.5 text-caption"
      >
        <Download className="w-3.5 h-3.5" /> {downloading ? "Downloading..." : "Download Recording"}
      </Button>
    </div>
  );
}

export default function RunDetail() {
  const { runId } = useParams();
  const navigate = useNavigate();

  const { data: run, isLoading } = useQuery({
    queryKey: ["run", runId],
    queryFn: () => api.getRun(runId!),
    enabled: !!runId,
    refetchInterval: (query) => {
      const s = query.state.data?.status;
      return s === "running" ||
        s === "pending" ||
        s === "evaluated" ||
        (s === "awaiting_evaluation" && !query.state.data?.completed_at)
        ? 3000
        : false;
    },
  });

  const { data: evaluation } = useQuery({
    queryKey: ["evaluation", runId],
    queryFn: () => api.getEvaluation(runId!),
    enabled:
      !!runId &&
      (run?.status === "completed" ||
        run?.status === "evaluated" ||
        run?.status === "queued_for_review"),
    retry: false,
  });

  if (isLoading) {
    return (
      <>
        <TopBar title="Run Detail" />
        <div className="p-8 text-muted-foreground text-body text-center">Loading run...</div>
      </>
    );
  }

  if (!run) {
    return (
      <>
        <TopBar title="Run Not Found" />
        <div className="p-8 text-muted-foreground text-body text-center">Run not found.</div>
      </>
    );
  }

  const transcript = (run.transcript || []).map((t: any) => ({
    turn: t.turn_index,
    role: t.role as "user" | "agent",
    message: t.message,
    timestamp: t.timestamp,
    latency_ms: t.latency_ms,
  }));

  const toolCallEntries = (run.tool_calls || []).map((tc: any) => ({
    turn: tc.turn_index,
    role: "tool_call" as const,
    message: "",
    timestamp: "",
    latency_ms: tc.duration_ms,
    tool_call: {
      name: tc.tool_name,
      arguments: tc.arguments,
      output: tc.output,
      status: tc.validation_status,
      duration_ms: tc.duration_ms,
    },
  }));

  const allMessages = [...transcript, ...toolCallEntries].sort((a, b) => a.turn - b.turn);
  const metrics = evaluation?.metric_results || [];
  const toolCalls = run.tool_calls || [];
  const durationS =
    run.started_at && run.completed_at
      ? Math.round((new Date(run.completed_at).getTime() - new Date(run.started_at).getTime()) / 1000)
      : 0;

  // Radar data
  const radarData = metrics.map((m: any) => ({
    metric: m.name
      .replace(/_/g, " ")
      .replace(/\b\w/g, (c: string) => c.toUpperCase())
      .split(" ")
      .slice(0, 2)
      .join(" "),
    score: Math.round(m.score * 100),
  }));

  // Group metrics by evaluator
  const f8Metrics = metrics.filter((m: any) =>
    ["flow_adherence", "slot_coverage", "outcome_completion"].includes(m.name),
  );
  const f9Metrics = metrics.filter((m: any) =>
    ["intent_recognition", "response_relevance", "hallucination_score", "tone_appropriateness"].includes(
      m.name,
    ),
  );

  function downloadTranscript() {
    const lines: string[] = [
      "Conversation Transcript",
      "=".repeat(50),
      `Run ID:    ${run.run_id}`,
      `Status:    ${run.status}`,
      `Agent:     ${run.agent_config_type || "—"}`,
      `Voice:     ${run.voice_enabled ? "Yes" : "No"}`,
      run.started_at ? `Started:   ${new Date(run.started_at).toISOString()}` : "",
      durationS > 0 ? `Duration:  ${durationS}s` : "",
      evaluation
        ? `Verdict:   ${evaluation.verdict} (confidence ${(evaluation.confidence_score * 100).toFixed(1)}%)`
        : "",
      "",
      "─".repeat(50),
      "",
    ].filter((l) => l !== undefined);

    for (const t of transcript) {
      const role = t.role.toUpperCase().padEnd(6);
      const latency = t.latency_ms ? ` [${t.latency_ms}ms]` : "";
      lines.push(`[Turn ${t.turn}] ${role}${latency}`);
      lines.push(t.message);
      lines.push("");
    }

    if (run.tool_calls?.length) {
      lines.push("─".repeat(50));
      lines.push("Tool Calls");
      lines.push("─".repeat(50));
      for (const tc of run.tool_calls) {
        lines.push(
          `Turn ${tc.turn_index}: ${tc.tool_name} (${tc.validation_status}${tc.duration_ms ? `, ${tc.duration_ms}ms` : ""})`,
        );
        lines.push(`  Args:   ${JSON.stringify(tc.arguments)}`);
        if (tc.output) lines.push(`  Output: ${JSON.stringify(tc.output)}`);
        lines.push("");
      }
    }

    if (evaluation?.metric_results?.length) {
      lines.push("─".repeat(50));
      lines.push("Evaluation Metrics");
      lines.push("─".repeat(50));
      for (const m of evaluation.metric_results) {
        lines.push(`${m.name.replace(/_/g, " ").padEnd(28)} ${(m.score * 100).toFixed(1)}%`);
        if (m.reasoning) lines.push(`  ${m.reasoning}`);
      }
    }

    const blob = new Blob([lines.join("\n")], { type: "text/plain" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `run-${run.run_id?.slice(0, 8)}.txt`;
    a.click();
    URL.revokeObjectURL(url);
  }

  return (
    <>
      <TopBar title={`Run ${run.run_id?.slice(0, 8)}`} />
      <div className="p-6 max-w-[1280px] mx-auto space-y-5">
        {/* Header card */}
        <div className="bg-card border border-border rounded-lg p-5 shadow-card">
          <div className="flex flex-wrap items-center gap-3 mb-3">
            <span className="font-mono text-caption text-muted-foreground">{run.run_id}</span>
            <StatusBadge status={run.status} />
            {run.agent_config_type && (
              <span className="text-caption px-2 py-0.5 rounded bg-secondary text-muted-foreground">
                {run.agent_config_type}
              </span>
            )}
            {run.voice_enabled && (
              <span className="text-caption px-2 py-0.5 rounded bg-primary/10 text-primary">Voice</span>
            )}
          </div>

          {evaluation && (
            <div className="flex items-center gap-4 mb-3">
              <ConfidenceScore score={evaluation.confidence_score} size="lg" />
              <VerdictBadge verdict={evaluation.verdict} className="text-body px-3 py-1" />
            </div>
          )}

          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex flex-wrap gap-6 text-caption text-muted-foreground">
              {run.started_at && <span>Started {formatRelativeTime(run.started_at)}</span>}
              {durationS > 0 && <span>Duration: {durationS}s</span>}
              <span>Turns: {transcript.length}</span>
              {toolCalls.length > 0 && <span>Tool calls: {toolCalls.length}</span>}
            </div>
            {transcript.length > 0 && (
              <Button
                variant="outline"
                size="sm"
                onClick={downloadTranscript}
                className="gap-1.5 text-caption"
              >
                <Download className="w-3.5 h-3.5" /> Download Transcript
              </Button>
            )}
          </div>
        </div>

        <CostPanel summary={run.cost_summary} />
        {run.cost_summary?.economics && <History id={run.run_id} />}
        <button
          className="text-sm text-primary hover:underline"
          onClick={() => exportReport({ run, evaluation }, "result-" + run.run_id)}
        >
          Export complete result and cost ledger ↓
        </button>
        {(evaluation?.deepeval_results || evaluation?.ragas_results) && (
          <details className="rounded-lg border p-4">
            <summary className="cursor-pointer">Additional diagnostics</summary>
            <pre className="text-xs whitespace-pre-wrap">
              {JSON.stringify(
                { deepeval: evaluation.deepeval_results, ragas: evaluation.ragas_results },
                null,
                2,
              )}
            </pre>
          </details>
        )}
        {run.cost_summary?.agent?.tool_attempts != null && (
          <section className="bg-card border border-border rounded-lg p-5 space-y-2">
            <h2 className="font-semibold">
              Agent usage · {run.cost_summary.agent.outcome?.replaceAll("_", " ")}
            </h2>
            <div className="flex flex-wrap gap-5 text-caption">
              <span>
                {run.cost_summary.agent.tool_attempts} tool attempts ·{" "}
                {run.cost_summary.agent.tool_failures} failures
              </span>
              {run.cost_summary.agent.transport && (
                <>
                  <span>
                    {run.cost_summary.agent.transport} · {run.cost_summary.agent.tool_backend} records
                  </span>
                  <span>
                    {run.cost_summary.agent.interruptions} interruptions ·{" "}
                    {run.cost_summary.agent.silence_prompts} silence prompts
                  </span>
                  {run.cost_summary.agent.first_audio_ms?.length > 0 && (
                    <span>
                      First audio by turn · {run.cost_summary.agent.first_audio_ms.join(" / ")} ms
                    </span>
                  )}
                  {run.cost_summary.agent.qa_caller_audio && (
                    <span>
                      Test caller · {run.cost_summary.agent.qa_caller_audio.characters} synthesis
                      characters excluded from agent spend
                    </span>
                  )}
                  {run.cost_summary.agent.write_without_confirmation && (
                    <span className="text-destructive">
                      A write was verified but confirmation audio did not finish. Check the receipt
                      before any retry.
                    </span>
                  )}
                  {run.cost_summary.agent.transport_error && (
                    <span className="text-destructive">
                      Audio error · {run.cost_summary.agent.transport_error}
                    </span>
                  )}
                </>
              )}
              {run.cost_summary.agent.audio?.agent && (
                <span>
                  {run.cost_summary.agent.audio.agent.seconds.toFixed(2)}s agent audio ·{" "}
                  {run.cost_summary.agent.audio.agent.characters} characters
                </span>
              )}
              <span>
                Agent model spend
                {Number(
                  run.cost_summary.economics?.ledger
                    ?.filter((line: any) =>
                      ["Language model", "Model estimate"].includes(line.component),
                    )
                    .reduce((sum: number, line: any) => sum + line.usd, 0) ??
                    run.cost_summary.agent.agent_model_cost_usd ??
                    0,
                ).toFixed(5)}
              </span>
              <span>QA models {Number(run.cost_summary.qa_model_usd ?? 0).toFixed(5)}</span>
            </div>
            <p className="text-caption text-muted-foreground">
              Agent spend includes model usage and any applicable speech, tool, platform and phone
              charges. Caller and evaluation models count toward separate testing overhead.
            </p>
          </section>
        )}
        {/* Tabbed content */}
        <Tabs defaultValue="transcript">
          <TabsList className="bg-card border border-border h-10 p-1">
            <TabsTrigger value="transcript" className="text-caption">
              Transcript ({allMessages.length})
            </TabsTrigger>
            <TabsTrigger value="evaluation" className="text-caption">
              Evaluation {metrics.length > 0 ? `(${metrics.length})` : ""}
            </TabsTrigger>
            <TabsTrigger value="drift" className="gap-1.5 text-caption">
              <GitCompare className="w-3.5 h-3.5" /> Drift
            </TabsTrigger>
            {(run.voice_enabled || run.has_recording) && (
              <TabsTrigger value="recording" className="gap-1.5 text-caption">
                <Mic className="w-3.5 h-3.5" /> Recording
              </TabsTrigger>
            )}
          </TabsList>

          {/* ── Transcript ──────────────────────────────────────────── */}
          <TabsContent value="transcript" className="mt-4">
            <div className="bg-card border border-border rounded-lg p-6 shadow-card">
              {allMessages.length > 0 ? (
                <TranscriptView messages={allMessages} />
              ) : (
                <p className="text-muted-foreground text-body italic text-center py-8">
                  {run.status === "running" || run.status === "pending"
                    ? "Conversation in progress..."
                    : "No transcript available."}
                </p>
              )}
            </div>
          </TabsContent>

          {/* ── Evaluation (full inline) ────────────────────────────── */}
          <TabsContent value="evaluation" className="mt-4 space-y-5">
            {metrics.length > 0 ? (
              <>
                {/* Radar + Score cards */}
                <div className="grid grid-cols-1 lg:grid-cols-5 gap-5">
                  <div className="lg:col-span-2 bg-card border border-border rounded-lg p-5 shadow-card">
                    <h2 className="text-body font-heading font-semibold text-foreground mb-2">
                      Radar Overview
                    </h2>
                    <div className="h-[220px]">
                      <ResponsiveContainer width="100%" height="100%">
                        <RadarChart data={radarData} margin={{ top: 8, right: 24, bottom: 8, left: 24 }}>
                          <PolarGrid stroke="#1E293B" />
                          <PolarAngleAxis dataKey="metric" tick={{ fontSize: 10, fill: "#94A3B8" }} />
                          <Radar dataKey="score" stroke="#245AE2" fill="#245AE2" fillOpacity={0.2} />
                          <Tooltip
                            contentStyle={{
                              background: "#1F2937",
                              border: "1px solid #334155",
                              borderRadius: 8,
                              fontSize: 12,
                            }}
                            formatter={(v: any) => [`${v}%`, "Score"]}
                          />
                        </RadarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                  <div className="lg:col-span-3 grid grid-cols-2 sm:grid-cols-4 gap-3 content-start">
                    {metrics.map((m: any) => (
                      <div
                        key={m.name}
                        className={cn("rounded-lg p-3 border border-border", scoreBg(m.score))}
                      >
                        <p className="text-[10px] font-medium text-muted-foreground uppercase tracking-wide mb-1 truncate">
                          {m.name.replace(/_/g, " ")}
                        </p>
                        <div className={cn("text-[22px] font-heading font-bold", scoreColor(m.score))}>
                          {Math.round(m.score * 100)}%
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                {/* Evaluation breakdown */}
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
                  <div className="bg-card border border-border rounded-lg p-5 shadow-card space-y-4">
                    <div className="flex items-center gap-2">
                      <h2 className="text-body font-heading font-semibold text-foreground">
                        Flow & Task Completion
                      </h2>
                      <span className="text-[10px] px-2 py-0.5 rounded bg-secondary text-muted-foreground">
                        60% weight
                      </span>
                    </div>
                    {f8Metrics.map((m: any) => (
                      <div key={m.name} className="space-y-1.5">
                        <MetricBar name={m.name.replace(/_/g, " ")} score={m.score} />
                        <p className="text-[11px] text-muted-foreground leading-relaxed pl-1">
                          {m.reasoning}
                        </p>
                      </div>
                    ))}
                  </div>
                  <div className="bg-card border border-border rounded-lg p-5 shadow-card space-y-4">
                    <div className="flex items-center gap-2">
                      <h2 className="text-body font-heading font-semibold text-foreground">
                        Understanding & Tone
                      </h2>
                      <span className="text-[10px] px-2 py-0.5 rounded bg-secondary text-muted-foreground">
                        40% weight
                      </span>
                    </div>
                    {f9Metrics.map((m: any) => (
                      <div key={m.name} className="space-y-1.5">
                        <MetricBar name={m.name.replace(/_/g, " ")} score={m.score} />
                        <p className="text-[11px] text-muted-foreground leading-relaxed pl-1">
                          {m.reasoning}
                        </p>
                      </div>
                    ))}
                  </div>
                </div>

                {/* Tool Calls */}
                {toolCalls.length > 0 && (
                  <div className="bg-card border border-border rounded-lg shadow-card overflow-hidden">
                    <div className="p-5 pb-3 border-b border-border">
                      <h2 className="text-body font-heading font-semibold text-foreground">
                        Tool Calls ({toolCalls.length})
                      </h2>
                    </div>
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
                              <span className="px-2 py-0.5 rounded bg-primary/10 text-primary text-caption font-mono">
                                {tc.tool_name}
                              </span>
                            </td>
                            <td className="p-3">
                              <span
                                className={cn(
                                  "text-caption font-medium px-2 py-0.5 rounded",
                                  tc.validation_status === "pass"
                                    ? "bg-success/10 text-success"
                                    : "bg-destructive/10 text-destructive",
                                )}
                              >
                                {tc.validation_status}
                              </span>
                            </td>
                            <td className="p-3 font-mono text-caption text-muted-foreground">
                              {tc.duration_ms ? `${tc.duration_ms}ms` : "—"}
                            </td>
                            <td className="p-3 font-mono text-caption text-muted-foreground max-w-[280px] truncate">
                              {JSON.stringify(tc.arguments)}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </>
            ) : (
              <div className="bg-card border border-border rounded-lg p-6 shadow-card">
                <p className="text-body text-muted-foreground italic text-center py-4">
                  {run.status === "awaiting_evaluation"
                    ? "Evaluation in progress..."
                    : run.status === "running"
                      ? "Waiting for simulation to complete..."
                      : "Not yet evaluated."}
                </p>
              </div>
            )}
          </TabsContent>

          {/* ── Drift / Regression ────────────────────────────────── */}
          <TabsContent value="drift" className="mt-4">
            <DriftTab runId={runId!} />
          </TabsContent>

          {/* ── Recording ───────────────────────────────────────────── */}
          {(run.voice_enabled || run.has_recording) && (
            <TabsContent value="recording" className="mt-4">
              <div className="bg-card border border-border rounded-lg p-6 shadow-card space-y-4">
                <div className="flex items-center gap-2 mb-2">
                  <Mic className="w-4 h-4 text-primary" />
                  <h2 className="text-body font-heading font-semibold text-foreground">
                    Call Recording
                  </h2>
                </div>
                {run.has_recording ? (
                  <RecordingPlayer runId={runId!} />
                ) : run.status === "pending" || run.status === "running" ? (
                  <p className="text-caption text-muted-foreground italic">
                    Recording will be available once the simulation completes.
                  </p>
                ) : (
                  <RecordingPlayer runId={runId!} />
                )}
              </div>
            </TabsContent>
          )}
        </Tabs>
      </div>
    </>
  );
}
