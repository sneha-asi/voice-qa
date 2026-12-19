import { TopBar } from "@/components/TopBar";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Slider } from "@/components/ui/slider";
import { Badge } from "@/components/ui/badge";
import { Separator } from "@/components/ui/separator";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { api } from "@/lib/api";
import { useWorkspaceId } from "@/hooks/use-workspace-id";
import { useState, useEffect } from "react";
import { toast } from "sonner";
import { Save, Target, Globe, Plug, CheckCircle, XCircle, Info, Loader2 } from "lucide-react";
import { cn } from "@/lib/utils";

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

function formatMetricName(name: string) {
  return name.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

function scoreColor(score: number) {
  if (score >= 0.8) return "text-success";
  if (score >= 0.6) return "text-warning";
  return "text-destructive";
}

// ── Benchmark Targets Tab ──────────────────────────────

function BenchmarkTargetsSection() {
  const queryClient = useQueryClient();
  const { workspaceId } = useWorkspaceId();

  const { data: agentsData } = useQuery({
    queryKey: ["agents", workspaceId],
    queryFn: () => api.getAgents(workspaceId || undefined),
    retry: false,
  });
  const agents = agentsData?.agents || [];

  const [selectedAgentId, setSelectedAgentId] = useState("");
  const [targets, setTargets] = useState<Record<string, number>>({ ...DEFAULT_TARGETS });

  const { data: benchmark, isLoading: benchmarkLoading } = useQuery({
    queryKey: ["benchmark", selectedAgentId],
    queryFn: () => api.getBenchmark(selectedAgentId),
    enabled: !!selectedAgentId,
    retry: false,
  });

  useEffect(() => {
    if (benchmark?.target_scores) {
      setTargets({ ...DEFAULT_TARGETS, ...benchmark.target_scores });
    } else {
      setTargets({ ...DEFAULT_TARGETS });
    }
  }, [benchmark]);

  const saveMutation = useMutation({
    mutationFn: () => api.createBenchmark({ agent_id: selectedAgentId, target_scores: targets }),
    onSuccess: () => {
      toast.success("Benchmark targets saved");
      queryClient.invalidateQueries({ queryKey: ["benchmark", selectedAgentId] });
    },
    onError: () => toast.error("Failed to save benchmark"),
  });

  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <Target className="w-5 h-5 text-primary" />
          Benchmark Targets
        </CardTitle>
        <CardDescription>Set minimum score thresholds per agent.</CardDescription>
      </CardHeader>
      <CardContent className="space-y-6">
        {/* Agent selector */}
        <div className="space-y-2">
          <Label>Select Agent</Label>
          <select
            value={selectedAgentId}
            onChange={(e) => setSelectedAgentId(e.target.value)}
            className="w-full bg-card border border-border rounded-md px-3 py-2 text-body text-foreground focus:outline-none focus:ring-2 focus:ring-ring"
          >
            <option value="">Choose an agent...</option>
            {agents.map((a: any) => (
              <option key={a.id} value={a.id}>
                {a.name}
              </option>
            ))}
          </select>
          {agents.length === 0 && (
            <p className="text-caption text-muted-foreground">
              No agents found. Set your Workspace ID first.
            </p>
          )}
        </div>

        {selectedAgentId && (
          <>
            {benchmarkLoading ? (
              <div className="flex items-center gap-2 text-muted-foreground text-body py-4">
                <Loader2 className="w-4 h-4 animate-spin" /> Loading benchmark...
              </div>
            ) : (
              <div className="space-y-4">
                {METRIC_NAMES.map((name) => {
                  const val = targets[name] ?? 0.8;
                  return (
                    <div key={name} className="space-y-1.5">
                      <div className="flex items-center justify-between">
                        <span className="text-body text-foreground">{formatMetricName(name)}</span>
                        <span className={cn("text-body font-mono font-medium", scoreColor(val))}>
                          {val.toFixed(2)}
                        </span>
                      </div>
                      <Slider
                        value={[val * 100]}
                        min={0}
                        max={100}
                        step={5}
                        onValueChange={([v]) => setTargets((prev) => ({ ...prev, [name]: v / 100 }))}
                        className="w-full"
                      />
                    </div>
                  );
                })}

                <Button
                  onClick={() => saveMutation.mutate()}
                  disabled={saveMutation.isPending}
                  className="gap-2 mt-2"
                >
                  {saveMutation.isPending ? (
                    <Loader2 className="w-4 h-4 animate-spin" />
                  ) : (
                    <Save className="w-4 h-4" />
                  )}
                  Save Benchmark
                </Button>
              </div>
            )}
          </>
        )}
      </CardContent>
    </Card>
  );
}

// ── Workspace Config Tab ───────────────────────────────

function WorkspaceSection() {
  const { workspaceId, setWorkspaceId } = useWorkspaceId();
  const [inputValue, setInputValue] = useState(workspaceId);

  const handleSave = () => {
    setWorkspaceId(inputValue);
    toast.success("Workspace ID saved");
  };

  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <Globe className="w-5 h-5 text-primary" />
          Workspace Configuration
        </CardTitle>
        <CardDescription>
          This workspace ID is used across all pages (Optimize, Dashboard, Agents) to scope agent
          listings to your workspace.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-4">
        <div className="space-y-2">
          <Label htmlFor="workspace-id">Workspace ID</Label>
          <div className="flex gap-3">
            <Input
              id="workspace-id"
              value={inputValue}
              onChange={(e) => setInputValue(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && handleSave()}
              placeholder="e.g. 930bcbfd-644e-4bc6-8ab3-0a2e6d49c6da"
              className="font-mono flex-1"
            />
            <Button onClick={handleSave} className="gap-2 shrink-0">
              <Save className="w-4 h-4" /> Save
            </Button>
          </div>
        </div>
        {workspaceId ? (
          <p className="text-caption text-muted-foreground">
            Currently saved:{" "}
            <code className="font-mono bg-secondary px-1.5 py-0.5 rounded text-[11px]">
              {workspaceId}
            </code>
          </p>
        ) : (
          <p className="text-caption text-warning">
            No workspace ID set. Agent listings will use the backend default.
          </p>
        )}
      </CardContent>
    </Card>
  );
}

// ── API Connections Tab ────────────────────────────────

interface ServiceStatus {
  name: string;
  status: "connected" | "unreachable" | "info";
  detail: string;
}

function ConnectionsSection() {
  const { data: health, isLoading: healthLoading } = useQuery({
    queryKey: ["health"],
    queryFn: api.getHealth,
    retry: false,
    staleTime: 10000,
  });

  const storage = useQuery({ queryKey: ["ready"], queryFn: api.getReadiness, retry: false });
  const voice = useQuery({ queryKey: ["voiceConfig"], queryFn: api.voiceConfig, retry: false });
  const { data: index } = useQuery({ queryKey: ["indexStatus"], queryFn: api.ragStatus, retry: false });
  const services: ServiceStatus[] = [
    {
      name: "Transcript index",
      status: index?.status === "connected" ? "connected" : "info",
      detail: index?.collection || index?.error || "Optional external search",
    },
    {
      name: "Local task agents",
      status: "info",
      detail: "Use Task costs to run five isolated simulations without credentials",
    },
    { name: "Sarvam speech", status: "info", detail: "Recognition and synthesis for local voice tests" },
    {
      name: "Backend API",
      status: healthLoading ? "info" : health?.status === "ok" ? "connected" : "unreachable",
      detail: healthLoading
        ? "Checking..."
        : health?.status === "ok"
          ? "Healthy and responding"
          : "Cannot reach backend",
    },
    {
      name: "Storage and rates",
      status: storage.isLoading ? "info" : storage.data?.status === "ready" ? "connected" : "unreachable",
      detail: storage.isLoading ? "Checking…" : storage.data?.status === "ready"
        ? "Database tables and rate card available" : "Check migrations and the rate card",
    },
    {
      name: "Live voice · LiveKit and Deepgram",
      status: voice.error ? "unreachable" : "info",
      detail: voice.data ? (voice.data.missing.length
        ? "Missing " + voice.data.missing.join(", ")
        : "Keys present. Run a live test to verify the connection.") : "Configuration unavailable",
    },
    { name: "Model-assisted QA", status: "info", detail: "Configure Anthropic or OpenAI for generation and evaluation" },
  ];

  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <Plug className="w-5 h-5 text-primary" />
          API Connections
        </CardTitle>
        <CardDescription>
          Check local services here. A live call verifies the speech and room connections.
        </CardDescription>
      </CardHeader>
      <CardContent>
        <div className="space-y-1">
          {services.map((svc, i) => (
            <div key={svc.name}>
              <div className="flex items-center gap-3 py-3">
                <div
                  className={cn(
                    "w-2.5 h-2.5 rounded-full flex-shrink-0",
                    svc.status === "connected" && "bg-success",
                    svc.status === "unreachable" && "bg-destructive",
                    svc.status === "info" && "bg-muted-foreground/40",
                  )}
                />
                <div className="flex-1 min-w-0">
                  <p className="text-body font-medium text-foreground">{svc.name}</p>
                  <p className="text-caption text-muted-foreground truncate">{svc.detail}</p>
                </div>
                {svc.status === "connected" && (
                  <Badge variant="outline" className="text-success border-success/30 text-[10px]">
                    <CheckCircle className="w-3 h-3 mr-1" /> Connected
                  </Badge>
                )}
                {svc.status === "unreachable" && (
                  <Badge
                    variant="outline"
                    className="text-destructive border-destructive/30 text-[10px]"
                  >
                    <XCircle className="w-3 h-3 mr-1" /> Unreachable
                  </Badge>
                )}
                {svc.status === "info" && (
                  <Badge variant="outline" className="text-muted-foreground border-border text-[10px]">
                    <Info className="w-3 h-3 mr-1" /> Server-side
                  </Badge>
                )}
              </div>
              {i < services.length - 1 && <Separator />}
            </div>
          ))}
        </div>
      </CardContent>
    </Card>
  );
}

// ── Settings Page ──────────────────────────────────────

export default function Settings() {
  return (
    <>
      <TopBar title="Settings" subtitle="Configure benchmarks, workspace, and service connections" />
      <div className="p-6 max-w-[800px] mx-auto">
        <Tabs defaultValue="benchmark" className="space-y-6">
          <TabsList className="grid w-full grid-cols-3">
            <TabsTrigger value="benchmark" className="gap-2">
              <Target className="w-4 h-4" /> Benchmarks
            </TabsTrigger>
            <TabsTrigger value="workspace" className="gap-2">
              <Globe className="w-4 h-4" /> Workspace
            </TabsTrigger>
            <TabsTrigger value="connections" className="gap-2">
              <Plug className="w-4 h-4" /> Connections
            </TabsTrigger>
          </TabsList>

          <TabsContent value="benchmark">
            <BenchmarkTargetsSection />
          </TabsContent>

          <TabsContent value="workspace">
            <WorkspaceSection />
          </TabsContent>

          <TabsContent value="connections">
            <ConnectionsSection />
          </TabsContent>
        </Tabs>
      </div>
    </>
  );
}
