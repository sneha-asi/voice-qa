import { TopBar } from "@/components/TopBar";
import { Button } from "@/components/ui/button";
import { useNavigate } from "react-router-dom";
import { useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "@/lib/api";
import { cn } from "@/lib/utils";
import { useWorkspaceId } from "@/hooks/use-workspace-id";
import { EmptyState } from "@/components/EmptyState";
import { AlertTriangle, RefreshCw, Play, Mic, MessageSquare, Search } from "lucide-react";

export default function Agents() {
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const { workspaceId, setWorkspaceId } = useWorkspaceId();
  const [inputValue, setInputValue] = useState(workspaceId);

  const { data, isLoading, error } = useQuery({
    queryKey: ["agents", workspaceId],
    queryFn: () => api.getAgents(workspaceId || undefined),
    retry: false,
  });

  const handleFetch = () => {
    const trimmed = inputValue.trim();
    setWorkspaceId(trimmed);
  };

  const agents = data?.agents || [];
  const isVoice = (a: any) => a.agent_type === "VOICE" || a.voice_enabled === true || !!a.call_direction;
  const voiceAgents = agents.filter(isVoice);
  const textAgents = agents.filter((a: any) => !isVoice(a));

  return (
    <>
      <TopBar
        title="Your Agents"
        subtitle="Voice and text agents in your workspace — click any to start testing"
      />
      <div className="p-6 max-w-[1280px] mx-auto">
        <Button className="mb-4" onClick={() => navigate("/studio")}>
          Build a task agent
        </Button>
        {agents[0]?.runtime === "local" ? (
          <p className="text-caption text-muted-foreground mb-5">
            Local agents · Use a built-in task or enter your own prompt.
          </p>
        ) : (
          <div className="bg-card border border-border rounded-xl p-4 mb-6 shadow-card">
            <div className="flex items-center gap-3">
              <div className="flex flex-col gap-1 flex-1 max-w-[400px]">
                <label className="text-[11px] font-medium text-muted-foreground uppercase tracking-wide">
                  Workspace ID
                </label>
                <input
                  value={inputValue}
                  onChange={(e) => setInputValue(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && handleFetch()}
                  placeholder="e.g. 930bcbfd-644e-4bc6-8ab3-0a2e6d49c6da"
                  className="bg-background border border-border rounded-md px-3 py-2 text-body text-foreground font-mono placeholder:text-muted-foreground focus:outline-none focus:ring-2 focus:ring-ring"
                />
              </div>
              <Button onClick={handleFetch} className="gap-2 shrink-0 self-end">
                <Search className="w-4 h-4" /> Fetch Agents
              </Button>
            </div>
          </div>
        )}

        <div className="flex items-center justify-between mb-6">
          <h2 className="text-h3 font-heading text-foreground">
            {isLoading ? "Loading..." : error ? "Agents" : `${agents.length} Agents`}
          </h2>
          {!isLoading && !error && (
            <div className="flex items-center gap-3 text-caption text-muted-foreground">
              <span className="flex items-center gap-1">
                <Mic className="w-3.5 h-3.5 text-primary" /> {voiceAgents.length} Voice
              </span>
              <span className="flex items-center gap-1">
                <MessageSquare className="w-3.5 h-3.5" /> {textAgents.length} Text
              </span>
            </div>
          )}
        </div>

        {isLoading ? (
          <div className="text-muted-foreground text-body p-8 text-center">Loading agents...</div>
        ) : error ? (
          <div className="bg-card border border-destructive/30 rounded-lg p-8 max-w-lg mx-auto text-center space-y-4">
            <div className="w-14 h-14 rounded-full bg-destructive/10 flex items-center justify-center mx-auto">
              <AlertTriangle className="w-7 h-7 text-destructive" />
            </div>
            <h3 className="text-body font-heading font-semibold text-foreground">
              Could not load agents
            </h3>
            <p className="text-caption text-muted-foreground">
              Check that{" "}
              <code className="font-mono bg-secondary px-1.5 py-0.5 rounded text-[11px]">
                PROVIDER_API_BASE_URL
              </code>{" "}
              and{" "}
              <code className="font-mono bg-secondary px-1.5 py-0.5 rounded text-[11px]">
                PROVIDER_WORKSPACE_ID
              </code>{" "}
              are configured on the backend.
            </p>
            <p className="text-[11px] text-muted-foreground/70">
              {error instanceof Error ? error.message : "Unknown error"}
            </p>
            <Button
              variant="outline"
              size="sm"
              className="gap-2"
              onClick={() => queryClient.invalidateQueries({ queryKey: ["agents"] })}
            >
              <RefreshCw className="w-3.5 h-3.5" /> Retry
            </Button>
          </div>
        ) : agents.length === 0 ? (
          <EmptyState title="No agents found" description="No agents in this workspace." />
        ) : (
          <div className="space-y-6">
            {/* Voice Agents */}
            {voiceAgents.length > 0 && (
              <div>
                <h3 className="text-caption font-medium text-muted-foreground uppercase tracking-wider mb-3 flex items-center gap-2">
                  <Mic className="w-3.5 h-3.5 text-primary" /> Voice Agents
                </h3>
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
                  {voiceAgents.map((agent: any) => (
                    <div
                      key={agent.id}
                      className="bg-card border border-primary/30 rounded-lg p-5 shadow-card hover:border-primary/60 transition-all group"
                    >
                      <div className="flex items-center justify-between mb-2">
                        <h3 className="text-body font-heading font-semibold text-foreground truncate">
                          {agent.name}
                        </h3>
                        <span className="text-[11px] font-medium px-2 py-0.5 rounded bg-primary/10 text-primary shrink-0">
                          VOICE
                        </span>
                      </div>
                      <p className="text-[11px] font-mono text-muted-foreground/70 mb-4">{agent.id}</p>
                      <Button
                        size="sm"
                        className="w-full gap-2"
                        onClick={() => navigate(`/optimize?agent_id=${agent.id}`)}
                      >
                        <Play className="w-3.5 h-3.5" /> Test This Agent
                      </Button>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* Text Agents */}
            {textAgents.length > 0 && (
              <div>
                <h3 className="text-caption font-medium text-muted-foreground uppercase tracking-wider mb-3 flex items-center gap-2">
                  <MessageSquare className="w-3.5 h-3.5" /> Text Agents
                </h3>
                <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
                  {textAgents.map((agent: any) => (
                    <div
                      key={agent.id}
                      className="bg-card border border-border rounded-lg p-5 shadow-card hover:border-border-hover transition-all group"
                    >
                      <div className="flex items-center justify-between mb-2">
                        <h3 className="text-body font-heading font-semibold text-foreground truncate">
                          {agent.name}
                        </h3>
                        <span className="text-[11px] font-medium px-2 py-0.5 rounded bg-muted text-muted-foreground shrink-0">
                          TEXT
                        </span>
                      </div>
                      <p className="text-[11px] font-mono text-muted-foreground/70 mb-4">{agent.id}</p>
                      <Button
                        size="sm"
                        variant="outline"
                        className="w-full gap-2"
                        onClick={() => navigate(`/optimize?agent_id=${agent.id}`)}
                      >
                        <Play className="w-3.5 h-3.5" /> Test This Agent
                      </Button>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </>
  );
}
