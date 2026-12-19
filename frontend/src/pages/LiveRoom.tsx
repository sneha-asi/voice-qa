import { TopBar } from "@/components/TopBar";
import { TranscriptView } from "@/components/TranscriptView";
import { StatusBadge } from "@/components/badges";
import { Button } from "@/components/ui/button";
import { useParams, useNavigate } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { api } from "@/lib/api";
import { useState, useEffect, useRef } from "react";
import { Mic, MicOff, ArrowLeft, Radio, Volume2, User, Bot, CheckCircle } from "lucide-react";
import { cn } from "@/lib/utils";

import {
  LiveKitRoom,
  RoomAudioRenderer,
  useParticipants,
  useRoomContext,
} from "@livekit/components-react";
import "@livekit/components-styles";

function ParticipantCard({ identity, isSpeaking }: { identity: string; isSpeaking: boolean }) {
  const isAgent = identity.includes("agent");
  const label = isAgent ? "Voice agent" : identity.includes("caller") ? "Simulated caller" : identity.includes("observer") ? "You (Observer)" : identity;
  const Icon = isAgent ? Bot : User;

  return (
    <div className={cn(
      "flex items-center gap-4 bg-card border rounded-xl p-5 transition-all",
      isSpeaking ? (isAgent ? "border-primary shadow-lg shadow-primary/10" : "border-success shadow-lg shadow-success/10") : "border-border"
    )}>
      <div className={cn(
        "w-14 h-14 rounded-full flex items-center justify-center transition-all",
        isSpeaking ? (isAgent ? "bg-primary/20 scale-110" : "bg-success/20 scale-110") : "bg-secondary"
      )}>
        {isSpeaking ? (
          <Volume2 className={cn("w-6 h-6 animate-pulse", isAgent ? "text-primary" : "text-success")} />
        ) : (
          <Icon className={cn("w-6 h-6", isAgent ? "text-primary" : "text-success")} />
        )}
      </div>
      <div>
        <p className="text-body font-heading font-semibold text-foreground">{label}</p>
        <p className={cn("text-caption", isSpeaking ? (isAgent ? "text-primary" : "text-success") : "text-muted-foreground")}>
          {isSpeaking ? "Speaking..." : "Listening"}
        </p>
      </div>
    </div>
  );
}

function RoomContent({ runId }: { runId: string }) {
  const navigate = useNavigate();
  const room = useRoomContext();
  const participants = useParticipants();
  const [connected, setConnected] = useState(false);

  useEffect(() => {
    const handleConnected = () => setConnected(true);
    const handleDisconnected = () => setConnected(false);
    room.on("connected", handleConnected);
    room.on("disconnected", handleDisconnected);
    if (room.state === "connected") setConnected(true);
    return () => {
      room.off("connected", handleConnected);
      room.off("disconnected", handleDisconnected);
    };
  }, [room]);

  const { data: runData } = useQuery({
    queryKey: ["run", runId],
    queryFn: () => api.getRun(runId),
    refetchInterval: 2000,
  });

  const transcript = (runData?.transcript || []).map((t: any) => ({
    turn: t.turn_index,
    role: t.role as "user" | "agent",
    message: t.message,
    timestamp: t.timestamp,
    latency_ms: t.latency_ms,
  }));

  const transcriptEndRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    transcriptEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [transcript.length]);

  return (
    <div className="space-y-6">
      <RoomAudioRenderer />

      {/* Connection banner */}
      {(() => {
        const isFinished = runData && !["running", "pending", "awaiting_evaluation"].includes(runData.status);
        const hasTranscript = transcript.length > 0;
        const showConnected = connected || (isFinished && hasTranscript);
        const bannerText = connected
          ? "Connected — Listening to Live Conversation"
          : isFinished
          ? "Conversation Complete"
          : "Connecting to room...";
        const bannerSub = connected
          ? "You are observing as a listener. Both agents' audio is playing."
          : isFinished
          ? `Simulation finished with ${transcript.length} turns. Review the transcript below.`
          : "Establishing connection to the LiveKit room...";
        return (
          <div className={cn(
            "rounded-xl p-5 flex items-center gap-4",
            showConnected ? "bg-success/5 border border-success/30" : "bg-card border border-border"
          )}>
            <Radio className={cn("w-6 h-6", showConnected ? "text-success" : "text-muted-foreground", connected && "animate-pulse")} />
            <div className="flex-1">
              <p className="text-h3 font-heading font-semibold text-foreground">{bannerText}</p>
              <p className="text-body text-muted-foreground">{bannerSub}</p>
            </div>
            <StatusBadge status={runData?.status || "running"} />
          </div>
        );
      })()}

      {/* Participants */}
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
        {participants.filter(p => !p.identity.includes("observer")).map((p) => (
          <ParticipantCard key={p.identity} identity={p.identity} isSpeaking={p.isSpeaking} />
        ))}
        {participants.length === 0 && (
          <div className="col-span-2 text-center py-8">
            <Mic className="w-8 h-8 text-muted-foreground mx-auto mb-3 animate-pulse" />
            <p className="text-body text-muted-foreground">Waiting for agents to join the room...</p>
          </div>
        )}
      </div>

      {/* Live Transcript */}
      <div className="bg-card border border-border rounded-xl shadow-card">
        <div className="p-5 border-b border-border flex items-center justify-between">
          <div className="flex items-center gap-3">
            <h2 className="text-h3 font-heading font-semibold text-foreground">Live Transcript</h2>
            {runData?.status === "running" && (
              <span className="flex items-center gap-1.5 text-caption text-primary">
                <span className="w-2 h-2 rounded-full bg-primary animate-pulse" />
                Live
              </span>
            )}
          </div>
          <span className="text-body text-muted-foreground">{transcript.length} turns</span>
        </div>
        <div className="max-h-[450px] overflow-y-auto p-5">
          {transcript.length > 0 ? (
            <>
              <TranscriptView messages={transcript} />
              <div ref={transcriptEndRef} />
            </>
          ) : (
            <div className="text-center py-12">
              <Mic className="w-10 h-10 text-muted-foreground/30 mx-auto mb-3" />
              <p className="text-body text-muted-foreground">Conversation starting — transcript will appear here...</p>
            </div>
          )}
        </div>
      </div>

      {/* Completion banner */}
      {runData && !["running", "pending", "awaiting_evaluation"].includes(runData.status) && (
        <div className="bg-card border border-success/30 rounded-xl p-6 text-center space-y-3">
          <CheckCircle className="w-8 h-8 text-success mx-auto" />
          <p className="text-h3 font-heading font-semibold text-foreground">
            Conversation Complete — {transcript.length} turns
          </p>
          <p className="text-body text-muted-foreground">
            {runData.status === "completed" || runData.status === "evaluated" ? "Evaluation finished. View results on the Optimize page." :
             runData.status === "queued_for_review" ? "Evaluation done. Review the low-confidence result." :
             runData.status === "failed" ? "Simulation ended with an error." : `Status: ${runData.status}`}
          </p>
          <div className="flex gap-3 justify-center pt-1">
            <Button onClick={() => navigate(`/runs/${runId}`)} className="gap-2">
              View Run Detail
            </Button>
            <Button variant="outline" onClick={() => navigate(`/runs/${runId}/evaluation`)} className="gap-2">
              View Evaluation
            </Button>
          </div>
        </div>
      )}
    </div>
  );
}

export default function LiveRoom() {
  const { runId } = useParams();
  const navigate = useNavigate();
  const agentId = new URLSearchParams(window.location.search).get("agent_id") || "";
  const [observeData, setObserveData] = useState<{ livekit_url: string; token: string; room_name: string } | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!runId) return;
    let attempt = 0;
    const MAX_ATTEMPTS = 10;
    let cancelled = false;

    const tryFetch = () => {
      api.getObserveToken(runId)
        .then((data) => { if (!cancelled) setObserveData(data); })
        .catch((err) => {
          if (cancelled) return;
          attempt++;
          if (attempt < MAX_ATTEMPTS) {
            setTimeout(tryFetch, 3000);
          } else {
            setError(err.message || "Could not join room");
          }
        });
    };

    tryFetch();
    return () => { cancelled = true; };
  }, [runId]);

  return (
    <>
      <TopBar title="Live Conversation" breadcrumb={`Runs / ${runId?.slice(0, 8)} / Live`} />
      <div className="p-6 max-w-[960px] mx-auto">
        <Button variant="ghost" onClick={() => navigate(`/optimize${agentId ? `?agent_id=${agentId}` : ""}`)} className="mb-6 gap-2 text-body text-muted-foreground hover:text-foreground">
          <ArrowLeft className="w-4 h-4" /> Back to Optimize
        </Button>
        <p className="text-caption text-muted-foreground mb-4 -mt-4">The simulation continues running in the background. You can go back and return anytime.</p>

        {error ? (
          <div className="bg-card border border-destructive/30 rounded-xl p-10 text-center space-y-4">
            <MicOff className="w-12 h-12 text-destructive mx-auto" />
            <h3 className="text-h3 font-heading font-semibold text-foreground">Could not join room</h3>
            <p className="text-body text-muted-foreground max-w-md mx-auto">{error}</p>
            <p className="text-caption text-muted-foreground">The conversation may have already ended, or no active room was found.</p>
            <div className="flex gap-3 justify-center pt-2">
              <Button variant="outline" onClick={() => navigate(`/runs/${runId}`)}>View Run Detail</Button>
              <Button variant="outline" onClick={() => navigate(`/optimize${agentId ? `?agent_id=${agentId}` : ""}`)}>Back to Optimize</Button>
            </div>
          </div>
        ) : !observeData ? (
          <div className="text-center py-20">
            <Radio className="w-10 h-10 text-primary animate-pulse mx-auto mb-4" />
            <p className="text-h3 font-heading text-foreground mb-2">Connecting to live room...</p>
            <p className="text-body text-muted-foreground">Establishing audio connection with the LiveKit server.</p>
          </div>
        ) : (
          <LiveKitRoom
            serverUrl={observeData.livekit_url}
            token={observeData.token}
            connect={true}
            audio={false}
            video={false}
          >
            <RoomContent runId={runId!} />
          </LiveKitRoom>
        )}
      </div>
    </>
  );
}
