import { cn } from "@/lib/utils";
import { ChevronDown } from "lucide-react";
import { useState } from "react";

interface TranscriptMessage {
  turn: number;
  role: "agent" | "user" | "tool_call";
  message: string;
  timestamp: string;
  latency_ms: number;
  tool_call?: {
    name: string;
    arguments: any;
    output: any;
    status: string;
    duration_ms: number;
  };
}

export function TranscriptView({ messages }: { messages: TranscriptMessage[] }) {
  return (
    <div className="space-y-4">
      {messages.map((msg, i) => {
        if (msg.role === "tool_call" && msg.tool_call) {
          return <ToolCallCard key={i} tool={msg.tool_call} turn={msg.turn} />;
        }
        const isAgent = msg.role === "agent";
        return (
          <div key={i} className={cn("flex", isAgent ? "justify-end" : "justify-start")}>
            <div className="flex items-start gap-2 max-w-[85%]">
              {!isAgent && <TurnMarker turn={msg.turn} />}
              <div className={cn(
                "rounded-lg p-4 text-body",
                isAgent ? "bg-primary/10 border border-primary/20" : "bg-popover border border-border"
              )}>
                <div className="flex items-center gap-2 mb-1">
                  <span className="text-caption font-medium text-muted-foreground uppercase">{msg.role}</span>
                  {msg.latency_ms > 0 && (
                    <span className="text-caption font-mono text-muted-foreground">{msg.latency_ms}ms</span>
                  )}
                </div>
                <p className="text-foreground whitespace-pre-wrap">{msg.message}</p>
              </div>
              {isAgent && <TurnMarker turn={msg.turn} />}
            </div>
          </div>
        );
      })}
    </div>
  );
}

function TurnMarker({ turn }: { turn: number }) {
  return (
    <div className="flex-shrink-0 w-6 h-6 rounded-full bg-secondary flex items-center justify-center mt-1">
      <span className="text-[10px] font-mono text-muted-foreground">{turn}</span>
    </div>
  );
}

function ToolCallCard({ tool, turn }: { tool: TranscriptMessage["tool_call"]; turn: number }) {
  const [expanded, setExpanded] = useState(false);
  if (!tool) return null;
  const isPassed = tool.status === "pass";
  return (
    <div className="mx-8 border border-border rounded-lg bg-card overflow-hidden">
      <button
        onClick={() => setExpanded(!expanded)}
        className="w-full flex items-center justify-between p-3 hover:bg-secondary/50 transition-colors"
      >
        <div className="flex items-center gap-3">
          <TurnMarker turn={turn} />
          <span className="text-caption font-mono px-2 py-0.5 rounded bg-primary/10 text-primary">{tool.name}</span>
          <span className={cn("text-caption font-medium px-2 py-0.5 rounded", isPassed ? "bg-success/10 text-success" : "bg-destructive/10 text-destructive")}>
            {tool.status}
          </span>
          <span className="text-caption font-mono text-muted-foreground">{tool.duration_ms}ms</span>
        </div>
        <ChevronDown className={cn("w-4 h-4 text-muted-foreground transition-transform", expanded && "rotate-180")} />
      </button>
      {expanded && (
        <div className="p-3 pt-0 space-y-3 border-t border-border">
          <div>
            <span className="text-caption text-muted-foreground block mb-1">Arguments</span>
            <pre className="text-caption font-mono bg-background p-2 rounded overflow-x-auto">{JSON.stringify(tool.arguments, null, 2)}</pre>
          </div>
          <div>
            <span className="text-caption text-muted-foreground block mb-1">Output</span>
            <pre className="text-caption font-mono bg-background p-2 rounded overflow-x-auto">{JSON.stringify(tool.output, null, 2)}</pre>
          </div>
        </div>
      )}
    </div>
  );
}
