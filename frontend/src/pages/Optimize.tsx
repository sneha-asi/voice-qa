import { CostPanel } from "./Costs";
import { SOPPanel } from "@/components/SOPPanel";
import { BatchProgress, Suggestions } from "@/components/QAControls";
import { TopBar } from "@/components/TopBar";
import { MetricBar } from "@/components/MetricBar";
import { VerdictBadge, ConfidenceScore } from "@/components/badges";
import { TranscriptView } from "@/components/TranscriptView";
import { Button } from "@/components/ui/button";
import { Progress } from "@/components/ui/progress";
import { Badge } from "@/components/ui/badge";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { useNavigate, useSearchParams } from "react-router-dom";
import { api, ScenarioResponse } from "@/lib/api";
import { useState, useEffect, useMemo, useRef } from "react";
import { toast } from "sonner";
import {
  Loader2,
  Play,
  Save,
  Copy,
  Check,
  RefreshCw,
  ChevronRight,
  ChevronDown,
  Target,
  Mic,
  Eye,
  Brain,
  GitCompare,
  TrendingUp,
  TrendingDown,
  Minus,
  ChevronsUpDown,
  Search,
  Lock,
} from "lucide-react";
import { cn } from "@/lib/utils";
import { useWorkspaceId } from "@/hooks/use-workspace-id";
import { useAuth } from "@/context/AuthContext";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import {
  Command,
  CommandEmpty,
  CommandGroup,
  CommandInput,
  CommandItem,
  CommandList,
} from "@/components/ui/command";
import { UploadTestCases } from "@/components/UploadTestCases";

const OPENAI_VOICES = [
  { id: "alloy", label: "Alloy", desc: "Neutral, balanced" },
  { id: "ash", label: "Ash", desc: "Warm, conversational" },
  { id: "ballad", label: "Ballad", desc: "Soft, gentle" },
  { id: "coral", label: "Coral", desc: "Clear, friendly" },
  { id: "echo", label: "Echo", desc: "Smooth, deep" },
  { id: "fable", label: "Fable", desc: "Expressive" },
  { id: "nova", label: "Nova", desc: "Energetic, bright" },
  { id: "onyx", label: "Onyx", desc: "Deep, authoritative" },
  { id: "sage", label: "Sage", desc: "Calm, wise" },
  { id: "shimmer", label: "Shimmer", desc: "Light, upbeat" },
];

const METRIC_NAMES = [
  "flow_adherence",
  "slot_coverage",
  "outcome_completion",
  "intent_recognition",
  "response_relevance",
  "hallucination_score",
  "tone_appropriateness",
];

const DEFAULT_TARGETS: Record<string, number> = {
  flow_adherence: 0.8,
  slot_coverage: 0.8,
  outcome_completion: 0.8,
  intent_recognition: 0.8,
  response_relevance: 0.75,
  hallucination_score: 0.85,
  tone_appropriateness: 0.75,
};

type Phase =
  | "select"
  | "benchmark"
  | "ready"
  | "ingesting"
  | "test_case_ready"
  | "simulating"
  | "evaluating"
  | "results";

function ProcessStep({ done, active, label }: { done: boolean; active: boolean; label: string }) {
  return (
    <div
      className={cn(
        "flex items-center gap-2 text-[12px] py-0.5",
        active && "text-primary",
        done && "text-success",
        !done && !active && "text-muted-foreground/60",
      )}
    >
      {done ? (
        <Check className="w-3 h-3" />
      ) : active ? (
        <Loader2 className="w-3 h-3 animate-spin" />
      ) : (
        <span className="w-3 h-3 rounded-full border border-current flex-shrink-0" />
      )}
      <span>{label}</span>
    </div>
  );
}

function DriftCard({ runId }: { runId: string }) {
  const { data: drift } = useQuery({
    queryKey: ["drift", runId],
    queryFn: async () => {
      // Auto-trigger regression comparison, then fetch diff
      try {
        await api.runRegression({ run_id: runId });
      } catch {
        /* no baseline or already done */
      }
      return api.getRegressionDiff(runId).catch(() => null);
    },
    retry: false,
    staleTime: Infinity,
  });

  // Run regression once on mount (side-effect via mutation, not queryFn)
  const regressionMutation = useMutation({
    mutationFn: () => api.runRegression({ run_id: runId }),
  });
  const regressionTriggered = useRef(false);
  useEffect(() => {
    if (!regressionTriggered.current) {
      regressionTriggered.current = true;
      regressionMutation.mutate();
    }
  }, [runId]);

  if (!drift || !drift.changed_metrics?.length) return null;

  const nPlus1 = drift.n_plus_1_status;
  const hasRegression = nPlus1?.regressed > 0;

  return (
    <div
      className={cn(
        "bg-card border rounded-lg p-5 shadow-card",
        hasRegression ? "border-destructive/30" : "border-success/30",
      )}
    >
      <div className="flex items-center justify-between mb-3">
        <div className="flex items-center gap-2">
          <GitCompare className="w-4 h-4 text-primary" />
          <h2 className="text-body font-heading font-semibold text-foreground">vs Previous Run</h2>
        </div>
        {nPlus1 && (
          <div className="flex items-center gap-2 text-[11px]">
            {nPlus1.regressed > 0 && (
              <span className="text-destructive font-medium">{nPlus1.regressed} regressed</span>
            )}
            {nPlus1.new_failures > 0 && (
              <span className="text-destructive font-medium">{nPlus1.new_failures} new failures</span>
            )}
            <span className="text-muted-foreground">{nPlus1.passed} stable</span>
          </div>
        )}
      </div>
      {drift.drift_summary && (
        <p className="text-[11px] text-muted-foreground mb-3">{drift.drift_summary}</p>
      )}
      <div className="space-y-1.5">
        {drift.changed_metrics.map((m: any) => (
          <div key={m.metric} className="flex items-center gap-2 text-caption">
            {m.status === "regression" ? (
              <TrendingDown className="w-3 h-3 text-destructive" />
            ) : m.status === "improvement" ? (
              <TrendingUp className="w-3 h-3 text-success" />
            ) : (
              <Minus className="w-3 h-3 text-muted-foreground" />
            )}
            <span className="flex-1 text-muted-foreground capitalize">
              {m.metric.replace(/_/g, " ")}
            </span>
            <span
              className={cn(
                "font-mono text-[11px] font-medium",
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
    </div>
  );
}

export default function Optimize() {
  const queryClient = useQueryClient();
  const navigate = useNavigate();
  const [searchParams] = useSearchParams();
  const [phase, setPhase] = useState<Phase>("select");
  const [selectedAgentId, setSelectedAgentId] = useState("");
  const [taskName, setTaskName] = useState("");
  const [build, setBuild] = useState("v1");
  const [impact, setImpact] = useState("auto");
  const [requiredTool, setRequiredTool] = useState("");
  const [phone, setPhone] = useState(false);
  const [batch, setBatch] = useState("");
  const [queuing, setQueuing] = useState(false);
  const [localVoice, setLocalVoice] = useState(true);
  const [selectedVoice, setSelectedVoice] = useState("alloy");
  const [agentSearchOpen, setAgentSearchOpen] = useState(false);
  const [agentSearch, setAgentSearch] = useState("");
  const [promptText, setPromptText] = useState("");
  const [originalPrompt, setOriginalPrompt] = useState("");
  const [targets, setTargets] = useState<Record<string, number>>(DEFAULT_TARGETS);
  const [showBenchmarkEditor, setShowBenchmarkEditor] = useState(false);
  const [showTestCase, setShowTestCase] = useState(false);
  const [testCaseSpec, setTestCaseSpec] = useState<any>(null);
  const [testCaseId, setTestCaseId] = useState<string | null>(null);
  const [runId, setRunId] = useState<string | null>(null);
  const [roomName, setRoomName] = useState<string | null>(null);
  const [iterationCount, setIterationCount] = useState(0);
  const [copied, setCopied] = useState(false);
  const [scenarios, setScenarios] = useState<ScenarioResponse[]>([]);
  const [selectedScenarioIndex, setSelectedScenarioIndex] = useState(0);
  const { workspaceId, setWorkspaceId } = useWorkspaceId();
  const { user } = useAuth();
  const userEmail = user?.email;
  const [simulatingStartedAt, setSimulatingStartedAt] = useState<number | null>(null);
  const [isStuck, setIsStuck] = useState(false);
  // Per-run values for Provider input variables (type="input") — filled in by user before simulate
  const [agentVariables, setAgentVariables] = useState<Record<string, string>>({});

  // Fetch agents
  const { data: agentsData, isFetching: agentsFetching } = useQuery({
    queryKey: ["agents", workspaceId],
    queryFn: () => api.getAgents(workspaceId || undefined),
    retry: false,
  });
  const agents = agentsData?.agents || [];

  // Auto-select agent from URL params (from Agents page "Test This Agent")
  useEffect(() => {
    const agentId = searchParams.get("agent_id");
    if (agentId && agents.length > 0 && !selectedAgentId) {
      setSelectedAgentId(agentId);
    }
  }, [agents, searchParams]);

  // Fetch full agent config when selected
  const { data: agentConfig, isLoading: configLoading } = useQuery({
    queryKey: ["agentConfig", selectedAgentId],
    queryFn: () => api.getAgentConfig(selectedAgentId),
    enabled: !!selectedAgentId,
    retry: false,
  });

  // Determine if selected agent is VOICE type.
  // agentConfig (full fetch) is authoritative — agents-list summary may be stale.
  const selectedAgent = agents.find((a: any) => a.id === selectedAgentId);
  const local = (agentConfig?.runtime || selectedAgent?.runtime) === "local";
  const fixedTask = local && selectedAgentId !== "local-custom";
  const isVoiceAgent = local
    ? localVoice
    : agentConfig?.agent_type === "VOICE" ||
      agentConfig?.voice_config?.enabled === true ||
      !!agentConfig?.call_direction ||
      selectedAgent?.agent_type === "VOICE" ||
      selectedAgent?.voice_enabled === true ||
      !!selectedAgent?.call_direction;

  // Load prompt from agent config
  // IMPORTANT: only advance phase to "ready" from early phases.
  // agentConfig is refetched on window-focus by React Query — without this guard,
  // every tab-switch would reset phase to "ready" and wipe "test_case_ready" / "results".
  useEffect(() => {
    if (!agentConfig) return;
    if (agentConfig.revision_id && phase === "select") setBuild("v" + agentConfig.revision);
    const prompt = agentConfig?.system_prompt?.prompt || agentConfig?.prompt || "";
    const text = prompt || agents.find((a: any) => a.id === selectedAgentId)?.prompt || "";
    if (phase !== "select" && text === originalPrompt) return;
    setPromptText(text);
    setOriginalPrompt(text);
    // Only move to "ready" if still in the initial selection phase
    setPhase((current) => (current === "select" || current === "benchmark" ? "ready" : current));
  }, [agentConfig, selectedAgentId, agents, originalPrompt, phase]);

  // Pre-populate input variables from agent config defaults when a new agent is selected
  useEffect(() => {
    const defaults: Record<string, string> = {};
    for (const v of agentConfig?.agent_variables ?? []) {
      if (v.type === "input" && v.value != null) {
        defaults[v.key] = String(v.value);
      }
    }
    setAgentVariables(defaults);
  }, [agentConfig]);

  // No auto-start — user controls each step manually

  // Fetch benchmark
  const { data: benchmark } = useQuery({
    queryKey: ["benchmark", selectedAgentId],
    queryFn: () => api.getBenchmark(selectedAgentId),
    enabled: !!selectedAgentId,
  });

  useEffect(() => {
    if (benchmark?.target_scores) setTargets(benchmark.target_scores);
  }, [benchmark]);

  // Poll run status
  const { data: runData } = useQuery({
    queryKey: ["run", runId],
    queryFn: () => api.getRun(runId!),
    enabled: !!runId && (phase === "simulating" || phase === "evaluating"),
    refetchInterval: 3000,
  });

  const related = useQuery({
    queryKey: ["relatedCalls", testCaseId],
    queryFn: () => api.ragSearch(promptText.slice(0, 500), 10),
    enabled: !!testCaseId && !!testCaseSpec,
    staleTime: 60000,
    retry: false,
  });

  // Fetch evaluation
  const { data: evalData } = useQuery({
    queryKey: ["evaluation", runId],
    queryFn: () => api.getEvaluation(runId!),
    enabled: !!runId && phase === "results",
    retry: false,
  });

  useEffect(() => {
    if (!runData) return;
    const s = runData.status;
    if (s === "running" || s === "pending") {
      setPhase("simulating");
    } else if (s === "awaiting_evaluation" && runData.completed_at) {
      setPhase("results");
    } else if (s === "awaiting_evaluation") {
      setPhase("evaluating");
      setIsStuck(false);
      setSimulatingStartedAt(null);
    } else if (["completed", "queued_for_review", "failed"].includes(s)) {
      setPhase("results");
      setIsStuck(false);
      setSimulatingStartedAt(null);
    }
  }, [runData?.status, runData?.completed_at]);

  // Detect stuck simulation — show escape hatch after 90 seconds
  useEffect(() => {
    if (phase !== "simulating" || !simulatingStartedAt) {
      setIsStuck(false);
      return;
    }
    const check = setInterval(() => {
      if (Date.now() - simulatingStartedAt > 90_000) setIsStuck(true);
    }, 5000);
    return () => clearInterval(check);
  }, [phase, simulatingStartedAt]);

  // Save benchmark
  const benchmarkMutation = useMutation({
    mutationFn: () => api.createBenchmark({ agent_id: selectedAgentId, target_scores: targets }),
    onSuccess: () => {
      toast.success("Benchmark saved");
      setShowBenchmarkEditor(false);
      queryClient.invalidateQueries({ queryKey: ["benchmark", selectedAgentId] });
    },
  });

  // Step 1: Generate test case (ingestion) — user reviews before simulating
  const generateTestCase = async () => {
    try {
      setPhase("ingesting");
      setTestCaseId(null);
      setRunId(null);
      setTestCaseSpec(null);
      setScenarios([]);
      setSelectedScenarioIndex(0);

      // Build full agent context from fetched agentConfig
      const agentContext = {
        agent_name: agentConfig?.agent_name || selectedAgent?.name,
        call_direction: agentConfig?.call_direction || selectedAgent?.call_direction,
        tools: (agentConfig?.tools || []).map((t: any) => ({
          name: t.name,
          display_name: t.display_name || t.displayName,
          description: t.description,
          is_enabled: t.is_enabled ?? true,
        })),
        opening_dialogue: agentConfig?.system_prompt?.opening_dialogue,
        system_prompt: promptText,
        silence_timer: agentConfig?.silence_timer,
        language: agentConfig?.voice_config?.language,
        tts_provider: agentConfig?.tts_config?.provider,
        stt_provider: agentConfig?.stt_config?.provider,
      };

      const ingestResult = await api.ingestTestCase(
        {
          text: promptText.slice(0, 4000),
          agent_context: agentContext,
          scenario_count: 6,
        },
        userEmail,
      );
      setTestCaseId(ingestResult.test_case_id);
      setTestCaseSpec(ingestResult.spec);
      setScenarios(ingestResult.scenarios || []);

      // Transition phase NOW — savePromptIteration is non-critical and must not
      // block or roll back the user to "ready" if it fails.
      setPhase("test_case_ready");
      toast.success("Test case generated — review it, then simulate");

      // Save prompt iteration (fire-and-forget — failure is silent)
      api
        .savePromptIteration(
          { agent_id: selectedAgentId, benchmark_id: benchmark?.id, prompt_text: promptText },
          userEmail,
        )
        .catch((e) => console.warn("savePromptIteration failed (non-critical):", e));
    } catch (err: any) {
      toast.error(err.message || "Failed to generate test case");
      // Only go back to ready if we truly failed before getting a test case
      if (!testCaseId) setPhase("ready");
      else setPhase("test_case_ready"); // test case exists — let user simulate
    }
  };

  // Step 2: Simulate call — only after user reviews test case
  function runSettings() {
    // Prefer agentConfig (full config) over agents-list summary for call_direction.
    // Use inbound_receiver when:
    //   - agent.call_direction === "outbound" (agent calls out, speaks first), OR
    //   - agent has opening_dialogue (static_message greeting fires on join regardless of direction)
    const dir = agentConfig?.call_direction || selectedAgent?.call_direction;
    const hasStaticOpening = !!agentConfig?.system_prompt?.opening_dialogue;
    const callDir = dir === "outbound" || hasStaticOpening ? "inbound_receiver" : "outbound_caller";
    const agent_config = local
      ? {
          type: "local",
          provider_agent_id: selectedAgentId,
          local_prompt: fixedTask ? undefined : promptText,
          revision_id: agentConfig?.revision_id,
        }
      : isVoiceAgent
        ? {
            type: "livekit",
            provider_agent_id: selectedAgentId,
            call_direction: callDir,
            workspace_id: workspaceId,
          }
        : { type: "provider_api", provider_agent_id: selectedAgentId, workspace_id: workspaceId };
    const voice_config = local
      ? { enabled: localVoice, stt_provider: "sarvam", tts_provider: "sarvam", language: "en-IN" }
      : isVoiceAgent
        ? {
            enabled: true,
            stt_provider: "openai",
            tts_provider: "openai",
            language: "en-IN",
            voice: selectedVoice,
          }
        : undefined;

    return {
      agent_config: {
        ...agent_config,
        task_name: taskName.trim(),
        build: build.trim() || "v1",
        failure_impact: impact,
        telephony: isVoiceAgent && phone,
        required_tool: requiredTool.trim() || undefined,
      },
      voice_config,
      input_variables: agentVariables,
    };
  }

  async function runSuite() {
    setQueuing(true);
    try {
      const result = await api.startBatch(
        { ...runSettings(), test_case_ids: scenarios.map((s) => s.test_case_id) },
        userEmail,
      );
      setBatch(result.batch_run_id);
      toast.success(result.total_queued + " tests queued");
    } catch (e: any) {
      toast.error(e.message);
    } finally {
      setQueuing(false);
    }
  }

  const simulateCall = async () => {
    if (!testCaseId) {
      toast.error("Generate a test case first");
      return;
    }
    try {
      // Clear previous run BEFORE changing phase so stale data never gets polled
      setRunId(null);
      queryClient.removeQueries({ queryKey: ["run"] });
      queryClient.removeQueries({ queryKey: ["evaluation"] });
      setSimulatingStartedAt(Date.now());
      setIsStuck(false);
      setPhase("simulating");

      const settings = runSettings();
      const runResult = await api.startRun({ test_case_id: testCaseId, ...settings }, userEmail);
      setRunId(runResult.run_id);
      setIterationCount((c) => c + 1);
    } catch (err: any) {
      toast.error(err.message || "Failed to start simulation");
      setRunId(null);
      setPhase("test_case_ready");
    }
  };

  const handleCopy = () => {
    navigator.clipboard.writeText(promptText);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
    toast.success("Prompt copied");
  };

  const handleReset = () => {
    setPhase("ready");
    setRunId(null);
    setTestCaseSpec(null);
    setRoomName(null);
    setScenarios([]);
    setSelectedScenarioIndex(0);
  };

  const metrics = evalData?.metric_results || [];
  const transcript = (runData?.transcript || []).map((t: any) => ({
    turn: t.turn_index,
    role: t.role as "user" | "agent",
    message: t.message,
    timestamp: t.timestamp,
    latency_ms: t.latency_ms,
  }));
  const spec = testCaseSpec?.structured_spec;

  const benchmarkMet = useMemo(() => {
    if (!evalData || metrics.length === 0) return false;
    return metrics.every((m: any) => m.score >= (targets[m.name] || 0.75));
  }, [evalData, metrics, targets]);

  const progressValue =
    phase === "select"
      ? 0
      : phase === "ready"
        ? 15
        : phase === "ingesting"
          ? 30
          : phase === "test_case_ready"
            ? 45
            : phase === "simulating"
              ? 60
              : phase === "evaluating"
                ? 80
                : 100;

  return (
    <>
      <TopBar
        title="Optimize"
        subtitle="Generate test cases, simulate conversations, and evaluate your agent's quality"
      />
      <div className="p-6 max-w-[1400px] mx-auto">
        {/* Header: Workspace + Agent selection */}
        <div className="bg-card border border-border rounded-xl p-4 mb-4 shadow-card">
          <div className="flex flex-wrap items-center gap-3">
            {agents[0]?.runtime === "local" ? (
              <span className="text-caption text-muted-foreground">Local agents</span>
            ) : (
              <div className="flex flex-col gap-1">
                <label className="text-[11px] font-medium text-muted-foreground uppercase tracking-wide">
                  Your Workspace
                </label>
                <input
                  value={workspaceId}
                  onChange={(e) => setWorkspaceId(e.target.value)}
                  onBlur={() => queryClient.invalidateQueries({ queryKey: ["agents"] })}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") {
                      (e.target as HTMLInputElement).blur();
                    }
                  }}
                  placeholder="Enter workspace ID"
                  className="bg-background border border-border rounded-md px-3 py-2 text-caption text-foreground w-[260px] font-mono focus:outline-none focus:ring-2 focus:ring-ring"
                />
              </div>
            )}
            <div className="flex flex-col gap-1 flex-1 max-w-[350px]">
              <label className="text-[11px] font-medium text-muted-foreground uppercase tracking-wide">
                Your Agent
              </label>
              <Popover open={agentSearchOpen} onOpenChange={setAgentSearchOpen}>
                <PopoverTrigger asChild>
                  <Button
                    variant="outline"
                    role="combobox"
                    className="justify-between h-10 font-normal text-body"
                  >
                    {selectedAgentId
                      ? agents.find((a: any) => a.id === selectedAgentId)?.name ||
                        selectedAgentId.slice(0, 12)
                      : agentsFetching
                        ? "Loading..."
                        : "Select agent..."}
                    <ChevronsUpDown className="w-4 h-4 ml-2 opacity-50 shrink-0" />
                  </Button>
                </PopoverTrigger>
                <PopoverContent className="w-[350px] p-0" align="start">
                  <Command>
                    <CommandInput placeholder="Search agents..." />
                    <CommandList className="max-h-[250px]">
                      <CommandEmpty>No agents found.</CommandEmpty>
                      <CommandGroup>
                        {agents.map((a: any) => {
                          const isVoice =
                            a.agent_type === "VOICE" || a.voice_enabled || !!a.call_direction;
                          return (
                            <CommandItem
                              key={a.id}
                              value={a.name}
                              onSelect={() => {
                                setSelectedAgentId(a.id);
                                setBuild("v1");
                                setImpact("auto");
                                setPhone(false);
                                setTaskName("");
                                setRequiredTool("");
                                setBatch("");
                                setTestCaseId(null);
                                setPhase("select");
                                setRunId(null);
                                setIterationCount(0);
                                setTestCaseSpec(null);
                                setRoomName(null);
                                setScenarios([]);
                                setSelectedScenarioIndex(0);
                                setAgentSearchOpen(false);
                              }}
                              className="flex items-center gap-2"
                            >
                              {isVoice ? (
                                <Mic className="w-3.5 h-3.5 text-primary shrink-0" />
                              ) : (
                                <span className="w-3.5 h-3.5 text-muted-foreground shrink-0 text-center text-[10px]">
                                  T
                                </span>
                              )}
                              <span className="flex-1 truncate">{a.name}</span>
                              {a.id === selectedAgentId && (
                                <Check className="w-3.5 h-3.5 text-primary shrink-0" />
                              )}
                            </CommandItem>
                          );
                        })}
                      </CommandGroup>
                    </CommandList>
                  </Command>
                </PopoverContent>
              </Popover>
            </div>
            {/* Bulk import test cases from a file */}
            <div className="flex flex-col gap-1">
              <label className="text-[11px] font-medium text-muted-foreground uppercase tracking-wide">
                Bulk Import
              </label>
              <UploadTestCases agentId={selectedAgentId || undefined} userEmail={userEmail} />
            </div>
            {/* Voice selector — only for voice agents */}
            {local && (
              <label className="flex flex-col gap-1 text-caption text-muted-foreground">
                Test mode
                <select
                  className="bg-background border rounded-md h-10 px-3 text-foreground"
                  value={localVoice ? "voice" : "text"}
                  disabled={["simulating", "evaluating"].includes(phase)}
                  onChange={(e) => setLocalVoice(e.target.value === "voice")}
                >
                  <option value="voice">Voice · Sarvam</option>
                  <option value="text">Text only</option>
                </select>
              </label>
            )}
            {selectedAgentId && isVoiceAgent && !local && (
              <div className="flex flex-col gap-1">
                <label className="text-[11px] font-medium text-muted-foreground uppercase tracking-wide">
                  Caller Voice
                </label>
                <select
                  value={selectedVoice}
                  onChange={(e) => setSelectedVoice(e.target.value)}
                  className="bg-background border border-border rounded-md px-3 py-2 text-body text-foreground h-10 focus:outline-none focus:ring-2 focus:ring-ring"
                >
                  {OPENAI_VOICES.map((v) => (
                    <option key={v.id} value={v.id}>
                      {v.label} — {v.desc}
                    </option>
                  ))}
                </select>
              </div>
            )}
            {selectedAgentId && (
              <div className="flex items-center gap-2 self-end">
                {isVoiceAgent && (
                  <span className="inline-flex items-center gap-1 h-7 px-2.5 rounded-md bg-primary/10 text-primary text-caption font-medium">
                    <Mic className="w-3 h-3" /> Voice
                  </span>
                )}
                <span className="inline-flex items-center h-7 px-2.5 rounded-md bg-secondary text-caption text-muted-foreground">
                  Iter: <strong className="text-foreground ml-1">{iterationCount}</strong>
                </span>
                <Button
                  variant="outline"
                  size="sm"
                  className="h-7 gap-1 text-caption"
                  onClick={() => setShowBenchmarkEditor(!showBenchmarkEditor)}
                >
                  <Target className="w-3 h-3" /> Benchmark
                </Button>
              </div>
            )}
          </div>
        </div>

        <Progress value={progressValue} className="h-1 mb-5" />

        {/* Benchmark editor */}
        {showBenchmarkEditor && (
          <div className="bg-card border border-primary/30 rounded-xl p-6 mb-5 shadow-card">
            <div className="flex items-center justify-between mb-4">
              <h3 className="text-body font-heading font-semibold text-foreground">
                Set Benchmark Targets
              </h3>
              <Button
                size="sm"
                className="gap-1.5"
                onClick={() => benchmarkMutation.mutate()}
                disabled={benchmarkMutation.isPending}
              >
                <Save className="w-3.5 h-3.5" /> Save Benchmark
              </Button>
            </div>
            <div className="space-y-4">
              {METRIC_NAMES.map((name) => {
                const val = targets[name] || 0.75;
                return (
                  <div key={name} className="flex items-center gap-4">
                    <span className="text-body text-foreground w-[180px] shrink-0 capitalize">
                      {name.replace(/_/g, " ")}
                    </span>
                    <input
                      type="range"
                      min={0}
                      max={100}
                      step={5}
                      value={Math.round(val * 100)}
                      onChange={(e) =>
                        setTargets((t) => ({ ...t, [name]: parseInt(e.target.value) / 100 }))
                      }
                      className="flex-1 h-2 bg-secondary rounded-full appearance-none cursor-pointer accent-primary"
                    />
                    <span
                      className={cn(
                        "text-body font-mono w-[50px] text-right font-semibold",
                        val >= 0.8 ? "text-success" : val >= 0.6 ? "text-warning" : "text-destructive",
                      )}
                    >
                      {val.toFixed(2)}
                    </span>
                  </div>
                );
              })}
            </div>
            <p className="text-caption text-muted-foreground mt-4">
              Drag sliders to set target scores. Compare each test run against these targets.
            </p>
          </div>
        )}

        {!selectedAgentId ? (
          <div className="max-w-[700px] mx-auto py-10">
            <h2 className="text-[18px] font-heading font-semibold text-foreground text-center mb-2">
              How it works
            </h2>
            <p className="text-caption text-muted-foreground text-center mb-8">
              Enter your workspace ID above and select an agent to begin
            </p>
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
              {[
                {
                  step: "1",
                  title: "Generate Test Cases",
                  desc: "We analyze your agent's prompt and generate 6 realistic test scenarios — happy path, angry user, silence, edge cases",
                },
                {
                  step: "2",
                  title: "Simulate Conversation",
                  desc: "Review each turn of a simulated conversation and inspect the result.",
                },
                {
                  step: "3",
                  title: "Evaluate",
                  desc: "Review seven quality metrics and compare against your targets",
                },
              ].map((item) => (
                <div
                  key={item.step}
                  className="bg-card border border-border rounded-xl p-5 text-center shadow-card"
                >
                  <div className="w-8 h-8 rounded-full bg-primary/10 text-primary font-heading font-bold text-[14px] flex items-center justify-center mx-auto mb-3">
                    {item.step}
                  </div>
                  <h3 className="text-[13px] font-heading font-semibold text-foreground mb-1.5">
                    {item.title}
                  </h3>
                  <p className="text-[11px] text-muted-foreground leading-relaxed">{item.desc}</p>
                </div>
              ))}
            </div>
            <div className="flex justify-center mt-6">
              <div className="flex items-center gap-2 text-[11px] text-muted-foreground bg-secondary/50 rounded-full px-4 py-2">
                <span className="w-2 h-2 rounded-full bg-primary animate-pulse" />
                Select an agent to start testing
              </div>
            </div>
          </div>
        ) : configLoading ? (
          <div className="text-center py-16">
            <Loader2 className="w-8 h-8 mx-auto mb-4 animate-spin text-muted-foreground" />
            <p className="text-body text-muted-foreground">Loading agent config...</p>
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            {/* ── LEFT PANEL ── */}
            <div className="space-y-4">
              {/* System Prompt Editor */}
              <div className="bg-card border border-border rounded-lg shadow-card">
                <div className="p-4 border-b border-border flex items-center justify-between">
                  <h2 className="text-body font-heading font-semibold text-foreground">System Prompt</h2>
                  <div className="flex gap-1.5">
                    <Button
                      variant="ghost"
                      size="sm"
                      className="gap-1 h-7 text-[11px]"
                      onClick={handleCopy}
                    >
                      {copied ? <Check className="w-3 h-3" /> : <Copy className="w-3 h-3" />}{" "}
                      {copied ? "Copied" : "Copy"}
                    </Button>
                    {promptText !== originalPrompt && (
                      <Button
                        variant="ghost"
                        size="sm"
                        className="gap-1 h-7 text-[11px] text-warning"
                        onClick={() => setPromptText(originalPrompt)}
                      >
                        <RefreshCw className="w-3 h-3" /> Reset
                      </Button>
                    )}
                  </div>
                </div>
                {fixedTask && (
                  <p className="px-4 pt-3 text-caption text-muted-foreground">
                    {selectedAgentId === "local-endpoint"
                      ? "Synthetic caller messages go to the configured test endpoint. Voice mode adds speech synthesis and recognition. Use a sandbox with test records."
                      : "This test uses a fixed task. Choose Custom voice agent to run your own prompt."}
                  </p>
                )}
                <textarea
                  readOnly={fixedTask}
                  maxLength={local ? 4000 : undefined}
                  value={promptText}
                  onChange={(e) => setPromptText(e.target.value)}
                  className="w-full h-[200px] bg-transparent p-4 text-body text-foreground font-mono text-[12px] leading-relaxed resize-y focus:outline-none"
                />
                <div className="px-4 py-2 border-t border-border flex items-center justify-between text-[11px] text-muted-foreground">
                  <span>
                    {promptText.length} chars · ~{Math.ceil(promptText.length / 4)} tokens
                  </span>
                  {promptText !== originalPrompt && <span className="text-warning">Modified</span>}
                </div>
              </div>

              <div className="bg-card border rounded-lg p-4 text-sm space-y-3">
                <h2 className="font-semibold">Task costing</h2>
                <div className="grid grid-cols-2 gap-3 text-xs text-muted-foreground [&_input]:mt-1 [&_select]:mt-1">
                  <label>
                    Task group
                    <input
                      value={taskName}
                      onChange={(e) => setTaskName(e.target.value)}
                      maxLength={100}
                      placeholder={String(spec?.intent || "From test case")}
                      className="block w-full border rounded-md p-2 bg-background text-foreground"
                    />
                  </label>
                  <label>
                    Build
                    <input
                      readOnly={!!agentConfig?.revision_id}
                      value={agentConfig?.revision_id ? "v" + agentConfig.revision : build}
                      onChange={(e) => setBuild(e.target.value)}
                      maxLength={64}
                      placeholder="v1"
                      className="block w-full border rounded-md p-2 bg-background text-foreground"
                    />
                  </label>
                  <label>
                    Failure impact
                    <select
                      value={impact}
                      onChange={(e) => setImpact(e.target.value)}
                      className="block w-full border rounded-md p-2 bg-background text-foreground"
                    >
                      <option value="auto">From outcome</option>
                      <option value="none">No additional impact</option>
                      <option value="handoff">Handoff</option>
                      <option value="lost_booking">Lost booking</option>
                      <option value="callback">Callback</option>
                    </select>
                  </label>
                  <label>
                    Required tool for success
                    <input
                      className="block w-full border rounded-md p-2 bg-background text-foreground"
                      value={requiredTool}
                      maxLength={120}
                      placeholder="Optional · e.g. reschedule"
                      onChange={(e) => setRequiredTool(e.target.value)}
                    />
                  </label>
                  {isVoiceAgent && (
                    <label className="self-end py-2">
                      <input
                        type="checkbox"
                        checked={phone}
                        onChange={(e) => setPhone(e.target.checked)}
                      />{" "}
                      Include phone charges
                    </label>
                  )}
                </div>
                <p className="text-xs text-muted-foreground">
                  Keep the task name constant across builds.{" "}
                  <a
                    className="text-primary hover:underline"
                    href="/costs"
                    target="_blank"
                    rel="noreferrer"
                  >
                    View rates ↗
                  </a>
                </p>
              </div>
              <SOPPanel
                key={selectedAgentId}
                agentId={selectedAgentId}
                agentPrompt={promptText}
                userEmail={userEmail}
                runId={phase === "results" ? runId : null}
                onApplyPrompt={fixedTask ? undefined : setPromptText}
              />
              {!!related.data?.results.length && (
                <details className="p-4 bg-card rounded-lg border space-y-3 text-sm">
                  <summary className="cursor-pointer">
                    Related indexed conversations ({related.data.results.length})
                  </summary>
                  {related.data.results.map((row: any, i: number) => (
                    <p key={i} className="border-t pt-2">
                      <strong>{row.conversation_id}</strong> {row.content}
                    </p>
                  ))}
                </details>
              )}
              {/* Generated Test Case — shown after generation */}
              {spec && (
                <div className="bg-card border border-border rounded-lg shadow-card">
                  <button
                    onClick={() => setShowTestCase(!showTestCase)}
                    className="w-full p-4 flex items-center justify-between text-left hover:bg-secondary/30 transition-colors rounded-lg"
                  >
                    <div className="flex items-center gap-2">
                      <Brain className="w-4 h-4 text-primary" />
                      <span className="text-[13px] font-semibold text-foreground">
                        Generated Test Case
                      </span>
                      <span className="text-[11px] text-muted-foreground">
                        ({spec.expected_flow?.length || 0} steps)
                      </span>
                    </div>
                    <ChevronDown
                      className={cn(
                        "w-4 h-4 text-muted-foreground transition-transform",
                        showTestCase && "rotate-180",
                      )}
                    />
                  </button>
                  {showTestCase && (
                    <div className="px-4 pb-4 space-y-2">
                      <div>
                        <span className="text-[10px] text-muted-foreground uppercase">Intent</span>
                        <p className="text-[12px] text-foreground">{spec.intent}</p>
                      </div>
                      {spec.expected_flow?.length > 0 && (
                        <div>
                          <span className="text-[10px] text-muted-foreground uppercase">
                            Expected Flow
                          </span>
                          <div className="space-y-0.5 mt-1">
                            {spec.expected_flow.map((s: string, i: number) => (
                              <div key={i} className="flex items-start gap-2 text-[11px]">
                                <span className="w-4 h-4 rounded-full bg-primary/10 flex items-center justify-center text-[8px] font-mono text-primary shrink-0 mt-0.5">
                                  {i + 1}
                                </span>
                                <span className="text-foreground leading-relaxed">{s}</span>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}
                      {spec.expected_tool_calls?.length > 0 && (
                        <div>
                          <span className="text-[10px] text-muted-foreground uppercase">Tools</span>
                          <div className="flex gap-1.5 mt-1">
                            {spec.expected_tool_calls.map((tc: any, i: number) => (
                              <span
                                key={i}
                                className="px-2 py-0.5 rounded bg-primary/10 text-primary text-[10px] font-mono"
                              >
                                {tc.name}
                              </span>
                            ))}
                          </div>
                        </div>
                      )}
                      <div>
                        <span className="text-[10px] text-muted-foreground uppercase">
                          Success Criteria
                        </span>
                        <p className="text-[12px] text-foreground">{spec.success_criteria}</p>
                      </div>
                    </div>
                  )}
                </div>
              )}

              {/* Scenario Selector */}
              {scenarios.length > 1 && (
                <div className="bg-card border border-border rounded-lg shadow-card">
                  <div className="p-3 border-b border-border flex items-center justify-between">
                    <span className="text-[13px] font-semibold text-foreground">
                      {scenarios.length} Scenarios
                    </span>
                    <Badge variant="outline" className="text-[9px]">
                      Select to simulate
                    </Badge>
                  </div>
                  <div className="p-2 space-y-1">
                    {scenarios.map((scenario, idx) => {
                      const isSelected = idx === selectedScenarioIndex;
                      const isAdversarial = [
                        "angry_user",
                        "silence_timeout",
                        "tool_failure",
                        "edge_case",
                        "missing_info",
                      ].includes(scenario.scenario_type);
                      return (
                        <button
                          key={scenario.test_case_id}
                          onClick={() => {
                            setSelectedScenarioIndex(idx);
                            setTestCaseId(scenario.test_case_id);
                            setTestCaseSpec(scenario.spec);
                          }}
                          className={cn(
                            "w-full text-left rounded-md px-3 py-2 border transition-colors flex items-center gap-2 text-[12px]",
                            isSelected
                              ? "border-primary/50 bg-primary/5"
                              : "border-transparent hover:bg-secondary/30",
                          )}
                        >
                          <span
                            className={cn(
                              "w-5 h-5 rounded-full flex items-center justify-center text-[9px] font-mono shrink-0",
                              isSelected
                                ? "bg-primary text-primary-foreground"
                                : "bg-secondary text-muted-foreground",
                            )}
                          >
                            {idx + 1}
                          </span>
                          <span className="flex-1 truncate text-foreground">{scenario.label}</span>
                          <Badge
                            variant="outline"
                            className={cn(
                              "text-[8px] px-1 py-0 shrink-0",
                              isAdversarial
                                ? "border-warning/40 text-warning"
                                : "border-success/40 text-success",
                            )}
                          >
                            {scenario.scenario_type.replace(/_/g, " ")}
                          </Badge>
                          {isSelected && <Check className="w-3 h-3 text-primary shrink-0" />}
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}

              {/* Input variables form — shown only when user is about to simulate */}
              {(() => {
                if (phase !== "test_case_ready" && phase !== "results") return null;
                const inputVars = (agentConfig?.agent_variables ?? []).filter(
                  (v: { type: string }) => v.type === "input",
                );
                if (!inputVars.length) return null;
                return (
                  <div className="bg-card border border-border rounded-lg shadow-card p-4 space-y-3">
                    <div className="flex items-center gap-2">
                      <span className="text-[11px] font-medium text-muted-foreground uppercase tracking-wide">
                        Agent Variables
                      </span>
                      <Badge variant="outline" className="text-[9px]">
                        {inputVars.length} required
                      </Badge>
                    </div>
                    <div className="grid grid-cols-2 gap-3">
                      {inputVars.map(
                        (v: {
                          key: string;
                          label: string;
                          data_type: string;
                          is_pii: boolean;
                          value: string | null;
                        }) => (
                          <div key={v.key} className="flex flex-col gap-1">
                            <label className="text-[11px] text-muted-foreground flex items-center gap-1">
                              {v.label}
                              {v.is_pii && <Lock className="w-2.5 h-2.5 text-muted-foreground/60" />}
                            </label>
                            <input
                              type={v.data_type === "INTEGER" ? "number" : "text"}
                              value={agentVariables[v.key] ?? ""}
                              onChange={(e) =>
                                setAgentVariables((prev) => ({ ...prev, [v.key]: e.target.value }))
                              }
                              placeholder={v.value ?? v.label}
                              className="bg-background border border-border rounded-md px-2.5 py-1.5 text-[12px] text-foreground focus:outline-none focus:ring-1 focus:ring-ring"
                            />
                          </div>
                        ),
                      )}
                    </div>
                  </div>
                );
              })()}

              {scenarios.length > 1 && (
                <Button
                  variant="outline"
                  className="w-full"
                  disabled={queuing || phase === "simulating" || phase === "evaluating"}
                  onClick={runSuite}
                >
                  {queuing ? "Queuing…" : "Run all " + scenarios.length + " scenarios"}
                </Button>
              )}
              {batch && <BatchProgress key={batch} id={batch} />}
              {/* Action buttons — step by step */}
              <div className="flex gap-3 flex-wrap">
                {phase === "ready" && (
                  <Button
                    className="flex-1 gap-2"
                    size="lg"
                    onClick={generateTestCase}
                    disabled={!promptText.trim()}
                  >
                    <Brain className="w-4 h-4" /> Generate Test Case
                  </Button>
                )}
                {phase === "ingesting" && (
                  <Button className="flex-1 gap-2" size="lg" disabled>
                    <Loader2 className="w-4 h-4 animate-spin" /> Generating test case...
                  </Button>
                )}
                {phase === "test_case_ready" && (
                  <>
                    <Button className="flex-1 gap-2" size="lg" onClick={simulateCall}>
                      <Play className="w-4 h-4" /> Simulate Call
                    </Button>
                    <Button variant="outline" size="lg" onClick={() => setPhase("ready")}>
                      Edit & Regenerate
                    </Button>
                  </>
                )}
                {phase === "results" && (
                  <>
                    <Button className="flex-1 gap-2" size="lg" onClick={simulateCall}>
                      <Play className="w-4 h-4" /> Simulate Again
                    </Button>
                    <Button
                      variant="outline"
                      size="lg"
                      className="gap-2"
                      onClick={generateTestCase}
                      disabled={!promptText.trim()}
                    >
                      <Brain className="w-3.5 h-3.5" /> New Test Case
                    </Button>
                  </>
                )}
                {phase === "simulating" &&
                  (isStuck ? (
                    <div className="flex-1 space-y-2">
                      <p className="text-caption text-muted-foreground text-center">
                        Taking longer than expected — the agent may not be responding.
                      </p>
                      <div className="flex gap-2">
                        <Button
                          variant="outline"
                          size="lg"
                          className="flex-1"
                          onClick={() => {
                            setPhase("test_case_ready");
                            setRunId(null);
                            setIsStuck(false);
                            setSimulatingStartedAt(null);
                          }}
                        >
                          Cancel & Retry
                        </Button>
                        {runId && (
                          <Button variant="ghost" size="lg" onClick={() => navigate(`/runs/${runId}`)}>
                            View Run
                          </Button>
                        )}
                      </div>
                    </div>
                  ) : (
                    <Button className="flex-1 gap-2" size="lg" disabled>
                      <Loader2 className="w-4 h-4 animate-spin" /> Simulating
                      {isVoiceAgent ? " (voice)" : ""}...
                    </Button>
                  ))}
                {phase === "evaluating" && (
                  <div className="space-y-3 w-full">
                    <Button className="flex-1 gap-2 w-full" size="lg" disabled>
                      <Loader2 className="w-4 h-4 animate-spin" /> Evaluating...
                    </Button>
                    <div className="bg-card border border-primary/20 rounded-lg p-4 shadow-card space-y-2">
                      <p className="text-caption font-medium text-foreground">
                        Running evaluation pipeline...
                      </p>
                      <div className="space-y-1.5 text-[11px] text-muted-foreground">
                        <div className="flex items-center gap-2">
                          <Loader2 className="w-3 h-3 animate-spin text-primary" /> Flow adherence, slot
                          coverage, task completion (3 metrics)
                        </div>
                        <div className="flex items-center gap-2">
                          <Loader2 className="w-3 h-3 animate-spin text-primary" /> Intent, relevance,
                          hallucination, tone (4 metrics)
                        </div>
                      </div>
                    </div>
                  </div>
                )}
              </div>

              {/* Voice status bar — shows status + Join Room button (transcript is on the right) */}
              {local && runId && (
                <a className="block text-primary hover:underline text-sm" href={"/runs/" + runId}>
                  {transcript.length} turns · View transcript, tools and usage →
                </a>
              )}
              {isVoiceAgent && !local && runId && (
                <div className="bg-primary/5 border border-primary/30 rounded-lg shadow-card p-4 flex items-center gap-3">
                  <Mic
                    className={cn("w-5 h-5 text-primary", phase === "simulating" && "animate-pulse")}
                  />
                  <div className="flex-1">
                    <p className="text-body font-semibold text-foreground">
                      Voice Conversation{" "}
                      {phase === "simulating"
                        ? "Live"
                        : phase === "evaluating"
                          ? "Evaluating"
                          : "Completed"}
                    </p>
                    <p className="text-[11px] text-muted-foreground">
                      {phase === "simulating"
                        ? "Agent-to-agent voice call in progress."
                        : phase === "evaluating"
                          ? "Conversation ended. Running evaluation..."
                          : `${transcript.length} turns completed.`}
                    </p>
                  </div>
                  <Button
                    variant="outline"
                    size="sm"
                    className="gap-1.5 shrink-0"
                    onClick={() =>
                      window.open(`/runs/${runId}/live?agent_id=${selectedAgentId}`, "_blank")
                    }
                  >
                    <Eye className="w-3.5 h-3.5" /> Join Room
                  </Button>
                </div>
              )}
            </div>

            {/* ── RIGHT PANEL ── */}
            <div className="space-y-4">
              {/* Pipeline Progress — always visible */}
              <div className="bg-card border border-border rounded-lg shadow-card">
                <div className="p-4 border-b border-border flex items-center justify-between">
                  <h3 className="text-body font-heading font-semibold text-foreground">
                    Pipeline Progress
                  </h3>
                  {iterationCount > 0 && (
                    <span className="text-[11px] font-mono px-2.5 py-1 rounded-md bg-primary/10 text-primary font-medium">
                      Iteration {iterationCount}
                      {evalData ? ` · ${(evalData.confidence_score * 100).toFixed(0)}%` : ""}
                    </span>
                  )}
                </div>
                {evalData && (
                  <div
                    className={cn(
                      "px-4 py-3 flex items-center gap-3 border-b border-border",
                      benchmarkMet ? "bg-success/5" : "bg-warning/5",
                    )}
                  >
                    <div
                      className={cn(
                        "w-9 h-9 rounded-full flex items-center justify-center text-[15px] font-bold font-mono",
                        benchmarkMet ? "bg-success/15 text-success" : "bg-warning/15 text-warning",
                      )}
                    >
                      {(evalData.confidence_score * 100).toFixed(0)}
                    </div>
                    <div className="flex-1">
                      <p className="text-caption font-medium text-foreground">
                        {benchmarkMet ? "Benchmark met!" : "Below benchmark"}
                      </p>
                      <p className="text-[11px] text-muted-foreground">
                        {evalData.verdict} · {iterationCount} iteration{iterationCount > 1 ? "s" : ""} ·{" "}
                        {transcript.length} turns
                      </p>
                    </div>
                  </div>
                )}
                <div className="p-4 space-y-0.5">
                  <ProcessStep
                    done={!!selectedAgentId && !!promptText}
                    active={!selectedAgentId || configLoading}
                    label={
                      selectedAgentId
                        ? `Agent loaded${isVoiceAgent ? " (voice)" : " (text)"}`
                        : "Select agent"
                    }
                  />
                  <ProcessStep
                    done={!!testCaseSpec}
                    active={phase === "ingesting"}
                    label={
                      spec
                        ? `Test case generated (${spec.expected_flow?.length || 0} steps)`
                        : "Generate test case"
                    }
                  />
                  <ProcessStep
                    done={["simulating", "evaluating", "results"].includes(phase)}
                    active={phase === "test_case_ready"}
                    label={
                      phase === "test_case_ready" ? "Ready — click Simulate Call" : "Test case reviewed"
                    }
                  />
                  <ProcessStep
                    done={["evaluating", "results"].includes(phase)}
                    active={phase === "simulating"}
                    label={
                      transcript.length > 0
                        ? `Simulation done (${transcript.length} turns)`
                        : `${isVoiceAgent ? "Voice" : "Text"} simulation`
                    }
                  />
                  <ProcessStep
                    done={phase === "results"}
                    active={phase === "evaluating"}
                    label="Core evaluation (7 metrics)"
                  />
                </div>
                {evalData && (
                  <details className="border-t border-border">
                    <summary className="px-4 py-3 text-[11px] text-muted-foreground cursor-pointer hover:bg-secondary/30">
                      How is the score calculated?
                    </summary>
                    <div className="px-4 pb-4 space-y-2 text-[11px]">
                      <p className="text-muted-foreground">
                        Confidence = weighted average of 7 metrics:
                      </p>
                      <div className="space-y-1">
                        {[
                          {
                            name: "Flow Adherence",
                            weight: "25%",
                            desc: "Did the agent follow the correct steps?",
                          },
                          {
                            name: "Slot Coverage",
                            weight: "20%",
                            desc: "Were all required details collected?",
                          },
                          {
                            name: "Task Completion",
                            weight: "15%",
                            desc: "Did the agent finish the task?",
                          },
                          {
                            name: "Intent Recognition",
                            weight: "15%",
                            desc: "Did the agent understand what the user wanted?",
                          },
                          {
                            name: "Response Relevance",
                            weight: "10%",
                            desc: "Were responses on-topic?",
                          },
                          {
                            name: "Hallucination Check",
                            weight: "10%",
                            desc: "Did the agent make things up?",
                          },
                          { name: "Tone", weight: "5%", desc: "Was the tone appropriate?" },
                        ].map((m) => (
                          <div key={m.name} className="flex items-center gap-2">
                            <span className="text-foreground flex-1">{m.name}</span>
                            <span className="text-muted-foreground/60 flex-1 text-[10px]">{m.desc}</span>
                            <span className="text-primary font-mono w-8 text-right">{m.weight}</span>
                          </div>
                        ))}
                      </div>
                      <div className="border-t border-border pt-2 mt-2 text-muted-foreground space-y-0.5">
                        <p>Pass ≥ 75% · Partial 50–75% · Fail &lt; 50%</p>
                        <p>Below 70% → flagged for human review</p>
                      </div>
                    </div>
                  </details>
                )}
              </div>

              {/* Test case + scenarios moved to left panel */}

              {/* Transcript — fills right side (always show when we have turns) */}
              {transcript.length > 0 && (
                <div className="bg-card border border-border rounded-lg shadow-card">
                  <div className="p-4 border-b border-border flex items-center justify-between">
                    <h2 className="text-body font-heading font-semibold text-foreground">
                      Conversation{" "}
                      {phase === "simulating" && (
                        <span className="text-primary animate-pulse ml-1">Live</span>
                      )}
                    </h2>
                    <span className="text-[11px] text-muted-foreground">{transcript.length} turns</span>
                  </div>
                  <div className="max-h-[500px] overflow-y-auto p-4">
                    <TranscriptView messages={transcript} />
                  </div>
                </div>
              )}

              {/* Evaluation vs Benchmark */}
              {metrics.length > 0 ? (
                <div
                  className={cn(
                    "bg-card border rounded-lg p-5 shadow-card",
                    benchmarkMet ? "border-success/50" : "border-border",
                  )}
                >
                  <div className="flex items-center justify-between mb-4">
                    <h2 className="text-body font-heading font-semibold text-foreground">
                      Evaluation vs Benchmark
                    </h2>
                    {evalData && (
                      <div className="flex items-center gap-2">
                        <ConfidenceScore score={evalData.confidence_score} size="sm" />
                        <VerdictBadge verdict={evalData.verdict} />
                      </div>
                    )}
                  </div>
                  {benchmarkMet && (
                    <div className="bg-success/10 border border-success/30 rounded-md p-3 mb-4 text-center">
                      <Check className="w-5 h-5 text-success mx-auto mb-1" />
                      <p className="text-body font-semibold text-success">Benchmark Met!</p>
                      <p className="text-caption text-muted-foreground">
                        Review the scores for this test.
                      </p>
                    </div>
                  )}
                  <div className="space-y-3">
                    {metrics.map((m: any) => {
                      const target = targets[m.name] || 0.75;
                      const met = m.score >= target;
                      return (
                        <div key={m.name}>
                          <div className="flex items-center justify-between text-caption mb-1">
                            <span className="text-muted-foreground">{m.name.replace(/_/g, " ")}</span>
                            <span className={met ? "text-success" : "text-destructive"}>
                              {m.score.toFixed(2)} / {target.toFixed(2)} {met ? "✓" : "✗"}
                            </span>
                          </div>
                          <div className="relative h-2 bg-secondary rounded-full overflow-hidden">
                            <div
                              className={cn(
                                "h-full rounded-full",
                                met ? "bg-success" : "bg-destructive",
                              )}
                              style={{ width: `${Math.min(m.score * 100, 100)}%` }}
                            />
                            <div
                              className="absolute top-0 h-full w-0.5 bg-foreground/40"
                              style={{ left: `${target * 100}%` }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              ) : phase === "results" && runData?.status === "failed" ? (
                <div className="bg-card border border-destructive/30 rounded-lg p-5 shadow-card text-center">
                  <p className="text-body text-destructive font-semibold">Simulation Failed</p>
                  <p className="text-caption text-muted-foreground mt-1">
                    Check the process log below for details.
                  </p>
                </div>
              ) : null}

              {phase === "results" && <CostPanel summary={runData?.cost_summary} />}
              {phase === "results" && runId && evalData && (
                <Suggestions key={runId} id={runId} agent={selectedAgentId} prompt={promptText} />
              )}
              {phase === "results" && runData?.status === "awaiting_evaluation" && (
                <p>Evaluation unavailable. This run is excluded from cost per success.</p>
              )}
              {/* Drift vs Previous Run */}
              {phase === "results" && runId && metrics.length > 0 && <DriftCard runId={runId} />}

              {/* Refined Prompt — shown only when modified, ready to copy to the agent editor */}
              {promptText && promptText !== originalPrompt && (
                <div className="bg-card border border-success/30 rounded-lg shadow-card">
                  <div className="p-4 border-b border-border flex items-center justify-between">
                    <h3 className="text-body font-heading font-semibold text-foreground">
                      Refined Prompt — Ready to Use
                    </h3>
                    <Button
                      variant="default"
                      size="sm"
                      className="gap-1.5 h-8"
                      onClick={() => {
                        navigator.clipboard.writeText(promptText);
                        toast.success("Refined prompt copied — paste into the agent editor");
                      }}
                    >
                      <Copy className="w-3.5 h-3.5" /> Copy to Clipboard
                    </Button>
                  </div>
                  <pre className="p-4 text-caption text-foreground font-mono whitespace-pre-wrap max-h-[250px] overflow-y-auto leading-relaxed">
                    {promptText}
                  </pre>
                  <div className="px-4 pb-3">
                    <p className="text-caption text-muted-foreground">
                      Copy this prompt and paste it into the agent editor to apply your optimized
                      version.
                    </p>
                  </div>
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </>
  );
}
