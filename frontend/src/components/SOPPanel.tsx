/**
 * SOPPanel — Standard Operating Procedure upload + gap analysis (agent policy checks).
 *
 * An SOP is what the agent *should* do; the system prompt is what it *does*.
 * This panel lets a user:
 *   1. Upload an SOP (paste text or upload a .txt / .docx / .pdf file),
 *   2. See it parsed into sections of "the agent must ..." requirements,
 *   3. Click "Analyze Gaps" to compare the current prompt against the SOP, and
 *   4. Read a coverage report — covered / partial / missing per requirement —
 *      with copy-paste-ready recommendations to close the gaps.
 *
 * All backend calls go through the typed client (src/lib/api.ts). The prompt
 * being analyzed is the live text from the System Prompt editor, passed in via
 * the `agentPrompt` prop, so the gap report always reflects unsaved edits.
 */
import { useState } from "react";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import {
  FileText,
  Upload,
  Sparkles,
  ChevronDown,
  Check,
  AlertTriangle,
  X,
  Loader2,
  ClipboardCopy,
  PhoneCall,
  Minus,
  Wand2,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { api, GapReport, GapRequirement, SOPCallReport, CallRequirement } from "@/lib/api";

interface SOPPanelProps {
  agentId: string;
  agentPrompt: string;
  userEmail?: string;
  /** The most recent completed run, if any — enables scoring real call behavior vs. the SOP. */
  runId?: string | null;
  /** Called with a revised prompt when the user applies the SOP — loads it into the editor for review. */
  onApplyPrompt?: (newPrompt: string) => void;
}

function coverageColor(pct: number): { bar: string; text: string } {
  if (pct >= 0.8) return { bar: "bg-success", text: "text-success" };
  if (pct >= 0.5) return { bar: "bg-warning", text: "text-warning" };
  return { bar: "bg-destructive", text: "text-destructive" };
}

const STATUS_META: Record<
  GapRequirement["status"],
  { label: string; chip: string; Icon: typeof Check }
> = {
  covered: { label: "Covered", chip: "border-success/40 text-success bg-success/10", Icon: Check },
  partial: {
    label: "Partial",
    chip: "border-warning/40 text-warning bg-warning/10",
    Icon: AlertTriangle,
  },
  gap: { label: "Missing", chip: "border-destructive/40 text-destructive bg-destructive/10", Icon: X },
};

const CALL_STATUS_META: Record<
  CallRequirement["status"],
  { label: string; chip: string; Icon: typeof Check }
> = {
  followed: { label: "Followed", chip: "border-success/40 text-success bg-success/10", Icon: Check },
  violated: {
    label: "Violated",
    chip: "border-destructive/40 text-destructive bg-destructive/10",
    Icon: X,
  },
  not_applicable: {
    label: "N/A",
    chip: "border-border text-muted-foreground bg-secondary/40",
    Icon: Minus,
  },
};

export function SOPPanel({ agentId, agentPrompt, userEmail, runId, onApplyPrompt }: SOPPanelProps) {
  const queryClient = useQueryClient();
  const [title, setTitle] = useState("");
  const [content, setContent] = useState("");
  const [showUpload, setShowUpload] = useState(false);
  const [report, setReport] = useState<GapReport | null>(null);
  const [openSection, setOpenSection] = useState<number | null>(0);
  const [callReport, setCallReport] = useState<SOPCallReport | null>(null);
  const [openCallSection, setOpenCallSection] = useState<number | null>(0);
  const [applyChanges, setApplyChanges] = useState<string[] | null>(null);

  // The SOP currently stored for this agent (null = none uploaded yet).
  const { data: sop, isLoading: sopLoading } = useQuery({
    queryKey: ["sop", agentId],
    queryFn: () => api.getSop(agentId),
    enabled: !!agentId,
  });

  const uploadMutation = useMutation({
    mutationFn: () => api.uploadSop({ agent_id: agentId, title: title.trim(), content }, userEmail),
    onSuccess: (res) => {
      toast.success(
        `SOP uploaded — parsed into ${res.sections_count} section${res.sections_count === 1 ? "" : "s"}`,
      );
      setTitle("");
      setContent("");
      setShowUpload(false);
      setReport(null);
      queryClient.invalidateQueries({ queryKey: ["sop", agentId] });
    },
    onError: (err: Error) => toast.error(err.message || "Upload failed"),
  });

  const fileMutation = useMutation({
    mutationFn: (file: File) =>
      api.uploadSopFile(file, agentId, title.trim() || file.name.replace(/\.[^.]+$/, ""), userEmail),
    onSuccess: (res) => {
      toast.success(
        `SOP uploaded from file — ${res.sections_count} section${res.sections_count === 1 ? "" : "s"}`,
      );
      setTitle("");
      setShowUpload(false);
      setReport(null);
      queryClient.invalidateQueries({ queryKey: ["sop", agentId] });
    },
    onError: (err: Error) => toast.error(err.message || "File upload failed"),
  });

  const analyzeMutation = useMutation({
    mutationFn: () => api.analyzeSopGaps({ agent_id: agentId, agent_prompt: agentPrompt }),
    onSuccess: (data) => {
      setReport(data);
      setOpenSection(0);
    },
    onError: (err: Error) => toast.error(err.message || "Gap analysis failed"),
  });

  const analyzeCallMutation = useMutation({
    mutationFn: () => api.analyzeSopCall({ agent_id: agentId, run_id: runId! }),
    onSuccess: (data) => {
      setCallReport(data);
      setOpenCallSection(0);
    },
    onError: (err: Error) => toast.error(err.message || "Call analysis failed"),
  });

  const applyMutation = useMutation({
    mutationFn: () => api.applySopToPrompt({ agent_id: agentId, current_prompt: agentPrompt }),
    onSuccess: (data) => {
      onApplyPrompt?.(data.revised_prompt);
      setApplyChanges(data.changes);
      const n = data.changes.length;
      toast.success(
        n
          ? `Prompt updated with ${n} SOP rule${n === 1 ? "" : "s"} — review it above, then Save.`
          : "Prompt already covers the SOP — no changes needed.",
      );
    },
    onError: (err: Error) => toast.error(err.message || "Applying the SOP failed"),
  });

  const generateMutation = useMutation({
    mutationFn: () => api.generateSop({ agent_id: agentId, agent_prompt: agentPrompt }, userEmail),
    onSuccess: (res) => {
      toast.success(
        `Draft SOP generated — ${res.sections_count} section${res.sections_count === 1 ? "" : "s"}. Review it below.`,
      );
      setShowUpload(false);
      setReport(null);
      queryClient.invalidateQueries({ queryKey: ["sop", agentId] });
    },
    onError: (err: Error) => toast.error(err.message || "Could not generate an SOP"),
  });

  const handleApplyRecommendations = () => {
    if (!report) return;
    const recs = report.sections
      .flatMap((s) => s.requirements)
      .filter((r) => r.status !== "covered" && r.recommendation)
      .map((r) => `- ${r.recommendation}`);
    if (!recs.length) {
      toast.info("No recommendations to copy — the prompt already covers the SOP.");
      return;
    }
    navigator.clipboard.writeText(recs.join("\n"));
    toast.success(`Copied ${recs.length} recommendation${recs.length === 1 ? "" : "s"} to clipboard`);
  };

  const cov = report ? coverageColor(report.coverage_percentage) : null;

  return (
    <div className="bg-card border border-border rounded-lg shadow-card">
      {/* Header */}
      <div className="p-4 border-b border-border flex items-center justify-between">
        <div className="flex items-center gap-2">
          <FileText className="w-4 h-4 text-primary" />
          <h2 className="text-body font-heading font-semibold text-foreground">
            SOP &amp; Gap Analysis
          </h2>
          {sop && <span className="text-[11px] text-muted-foreground">· {sop.title}</span>}
        </div>
        <Button
          variant="ghost"
          size="sm"
          className="gap-1 h-7 text-[11px]"
          onClick={() => setShowUpload((v) => !v)}
        >
          <Upload className="w-3 h-3" /> {sop ? "Replace SOP" : "Upload SOP"}
        </Button>
      </div>

      <div className="p-4 space-y-4">
        {/* Empty state — two ways in: bring your own SOP, or generate one. */}
        {!sop && !sopLoading && !showUpload && (
          <div className="text-center py-6">
            <p className="text-caption text-muted-foreground mb-3">
              Check the agent against a Standard Operating Procedure. Upload your own, or generate a
              draft from the prompt.
            </p>
            <div className="flex items-center justify-center gap-2">
              <Button size="sm" className="gap-1.5" onClick={() => setShowUpload(true)}>
                <Upload className="w-3.5 h-3.5" /> Upload SOP
              </Button>
              <Button
                size="sm"
                variant="outline"
                className="gap-1.5"
                disabled={!agentPrompt.trim() || generateMutation.isPending}
                onClick={() => generateMutation.mutate()}
                title="Draft a best-practice SOP from this agent's prompt"
              >
                {generateMutation.isPending ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <Wand2 className="w-3.5 h-3.5" />
                )}
                Generate from prompt
              </Button>
            </div>
            <p className="text-[10px] text-muted-foreground mt-2">
              No SOP? "Generate" drafts one from the prompt — a starting point you can review. An
              uploaded real SOP is more accurate.
            </p>
          </div>
        )}

        {sopLoading && (
          <div className="flex items-center gap-2 text-caption text-muted-foreground py-4">
            <Loader2 className="w-4 h-4 animate-spin" /> Loading SOP...
          </div>
        )}

        {/* Upload form */}
        {showUpload && (
          <div className="border border-primary/30 rounded-md p-3 space-y-3 bg-secondary/20">
            <input
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              placeholder="SOP title (e.g. Late Delivery Handling)"
              className="w-full bg-background border border-border rounded-md px-3 py-2 text-body text-foreground focus:outline-none focus:ring-2 focus:ring-ring"
            />
            <textarea
              value={content}
              onChange={(e) => setContent(e.target.value)}
              placeholder="Paste the SOP text here..."
              className="w-full h-[160px] bg-background border border-border rounded-md p-3 text-[12px] text-foreground font-mono leading-relaxed resize-y focus:outline-none focus:ring-2 focus:ring-ring"
            />
            <div className="flex items-center justify-between gap-2">
              <label className="text-[11px] text-muted-foreground inline-flex items-center gap-1.5 cursor-pointer hover:text-foreground">
                <Upload className="w-3 h-3" />
                or upload a file (.txt, .docx, .pdf)
                <input
                  type="file"
                  accept=".txt,.md,.docx,.pdf"
                  className="hidden"
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    if (file) fileMutation.mutate(file);
                    e.target.value = "";
                  }}
                />
              </label>
              <div className="flex gap-2">
                <Button
                  variant="ghost"
                  size="sm"
                  className="h-7 text-[11px]"
                  onClick={() => setShowUpload(false)}
                >
                  Cancel
                </Button>
                <Button
                  variant="outline"
                  size="sm"
                  className="h-7 gap-1.5 text-[11px]"
                  disabled={
                    !agentPrompt.trim() ||
                    generateMutation.isPending ||
                    uploadMutation.isPending ||
                    fileMutation.isPending
                  }
                  onClick={() => generateMutation.mutate()}
                  title="Draft a best-practice SOP from this agent's prompt instead"
                >
                  {generateMutation.isPending ? (
                    <Loader2 className="w-3 h-3 animate-spin" />
                  ) : (
                    <Wand2 className="w-3 h-3" />
                  )}
                  Generate instead
                </Button>
                <Button
                  size="sm"
                  className="h-7 gap-1.5 text-[11px]"
                  disabled={
                    !title.trim() ||
                    !content.trim() ||
                    uploadMutation.isPending ||
                    fileMutation.isPending ||
                    generateMutation.isPending
                  }
                  onClick={() => uploadMutation.mutate()}
                >
                  {uploadMutation.isPending || fileMutation.isPending ? (
                    <Loader2 className="w-3 h-3 animate-spin" />
                  ) : (
                    <Upload className="w-3 h-3" />
                  )}
                  Upload &amp; Parse
                </Button>
              </div>
            </div>
          </div>
        )}

        {/* Stored SOP sections + Analyze button */}
        {sop && !showUpload && (
          <>
            {sop.sections && sop.sections.length > 0 ? (
              <div className="space-y-1">
                <span className="text-[10px] text-muted-foreground uppercase tracking-wide">
                  {sop.sections.length} section{sop.sections.length === 1 ? "" : "s"} ·{" "}
                  {sop.sections.reduce((n, s) => n + s.requirements.length, 0)} requirements
                </span>
                {sop.sections.map((s) => (
                  <div key={s.id} className="text-[12px] text-foreground flex items-start gap-2">
                    <FileText className="w-3 h-3 text-muted-foreground shrink-0 mt-0.5" />
                    <span className="font-medium">{s.title}</span>
                    <span className="text-muted-foreground">({s.requirements.length})</span>
                  </div>
                ))}
              </div>
            ) : (
              <p className="text-caption text-muted-foreground">
                SOP stored, but no sections were parsed. Try re-uploading with clearer text.
              </p>
            )}

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
              <Button
                className="w-full gap-1.5"
                disabled={!agentPrompt.trim() || analyzeMutation.isPending}
                onClick={() => analyzeMutation.mutate()}
                title="Compare the SOP against the prompt text"
              >
                {analyzeMutation.isPending ? (
                  <Loader2 className="w-4 h-4 animate-spin" />
                ) : (
                  <Sparkles className="w-4 h-4" />
                )}
                Analyze Prompt
              </Button>
              <Button
                variant="outline"
                className="w-full gap-1.5"
                disabled={!runId || analyzeCallMutation.isPending}
                onClick={() => analyzeCallMutation.mutate()}
                title={
                  runId ? "Score the agent's actual behavior on the last call" : "Run a simulation first"
                }
              >
                {analyzeCallMutation.isPending ? (
                  <Loader2 className="w-4 h-4 animate-spin" />
                ) : (
                  <PhoneCall className="w-4 h-4" />
                )}
                Check Last Call
              </Button>
            </div>
            {!agentPrompt.trim() && (
              <p className="text-[11px] text-muted-foreground text-center">
                The system prompt is empty — nothing to compare against yet.
              </p>
            )}
            {!runId && (
              <p className="text-[11px] text-muted-foreground text-center">
                "Check Last Call" scores the agent's real behavior — run a simulation first to enable it.
              </p>
            )}

            {/* Apply SOP to the prompt — bakes the rules in so the agent follows them. */}
            {onApplyPrompt && (
              <div className="pt-1 border-t border-border">
                <Button
                  variant="secondary"
                  className="w-full gap-1.5"
                  disabled={!agentPrompt.trim() || applyMutation.isPending}
                  onClick={() => applyMutation.mutate()}
                  title="Rewrite the system prompt to include the SOP's rules"
                >
                  {applyMutation.isPending ? (
                    <Loader2 className="w-4 h-4 animate-spin" />
                  ) : (
                    <Wand2 className="w-4 h-4" />
                  )}
                  Apply SOP to Prompt
                </Button>
                <p className="text-[11px] text-muted-foreground text-center mt-1.5">
                  Rewrites the prompt above to follow the SOP. Nothing saves until you review and Save.
                </p>
                {applyChanges && applyChanges.length > 0 && (
                  <div className="mt-2 border border-success/30 bg-success/5 rounded-md p-2.5">
                    <span className="text-[11px] font-semibold text-success">Added to the prompt:</span>
                    <ul className="mt-1 space-y-0.5">
                      {applyChanges.map((c, i) => (
                        <li key={i} className="text-[11px] text-foreground flex items-start gap-1.5">
                          <Check className="w-3 h-3 text-success shrink-0 mt-0.5" />
                          <span>{c}</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            )}
          </>
        )}

        {/* Gap report */}
        {report && !showUpload && (
          <div className="space-y-4 pt-1">
            {/* Coverage bar */}
            <div>
              <div className="flex items-center justify-between mb-1.5">
                <span className="text-[12px] font-semibold text-foreground">Prompt Coverage</span>
                <span className={cn("text-[13px] font-mono font-semibold", cov!.text)}>
                  {Math.round(report.coverage_percentage * 100)}%
                </span>
              </div>
              <div className="h-2 bg-secondary rounded-full overflow-hidden">
                <div
                  className={cn("h-full rounded-full transition-all", cov!.bar)}
                  style={{ width: `${Math.round(report.coverage_percentage * 100)}%` }}
                />
              </div>
              <div className="flex items-center gap-3 mt-2 text-[11px]">
                <span className="text-success">{report.covered} covered</span>
                <span className="text-warning">{report.partial} partial</span>
                <span className="text-destructive">{report.gaps} missing</span>
                <span className="text-muted-foreground ml-auto">{report.total_requirements} total</span>
              </div>
            </div>

            {/* Per-section breakdown */}
            <div className="space-y-1.5">
              {report.sections.map((section, i) => {
                const isOpen = openSection === i;
                const sectionGaps = section.requirements.filter((r) => r.status !== "covered").length;
                return (
                  <div key={i} className="border border-border rounded-md">
                    <button
                      onClick={() => setOpenSection(isOpen ? null : i)}
                      className="w-full px-3 py-2 flex items-center justify-between text-left hover:bg-secondary/30 transition-colors rounded-md"
                    >
                      <span className="text-[12px] font-medium text-foreground">
                        {section.section_title}
                      </span>
                      <div className="flex items-center gap-2">
                        {sectionGaps > 0 ? (
                          <span className="text-[10px] text-warning">{sectionGaps} to fix</span>
                        ) : (
                          <span className="text-[10px] text-success">all covered</span>
                        )}
                        <ChevronDown
                          className={cn(
                            "w-3.5 h-3.5 text-muted-foreground transition-transform",
                            isOpen && "rotate-180",
                          )}
                        />
                      </div>
                    </button>
                    {isOpen && (
                      <div className="px-3 pb-3 space-y-2">
                        {section.requirements.map((req, j) => {
                          const meta = STATUS_META[req.status];
                          return (
                            <div key={j} className="border border-border/60 rounded p-2 space-y-1.5">
                              <div className="flex items-start gap-2">
                                <span
                                  className={cn(
                                    "inline-flex items-center gap-1 px-1.5 py-0.5 rounded border text-[9px] font-medium shrink-0",
                                    meta.chip,
                                  )}
                                >
                                  <meta.Icon className="w-2.5 h-2.5" /> {meta.label}
                                </span>
                                <span className="text-[11px] text-foreground leading-relaxed">
                                  {req.requirement}
                                </span>
                              </div>
                              {req.prompt_evidence && (
                                <p className="text-[10px] text-muted-foreground pl-1">
                                  <span className="uppercase">Prompt:</span> {req.prompt_evidence}
                                </p>
                              )}
                              {req.recommendation && req.status !== "covered" && (
                                <p className="text-[10px] text-foreground bg-secondary/40 p-1.5 rounded leading-relaxed">
                                  <span className="uppercase text-primary">Fix:</span>{" "}
                                  {req.recommendation}
                                </p>
                              )}
                            </div>
                          );
                        })}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>

            {(report.gaps > 0 || report.partial > 0) && (
              <Button
                variant="outline"
                size="sm"
                className="w-full gap-1.5 text-[11px]"
                onClick={handleApplyRecommendations}
              >
                <ClipboardCopy className="w-3.5 h-3.5" /> Copy All Recommendations
              </Button>
            )}
          </div>
        )}

        {/* Call adherence report — did the agent ACTUALLY follow the SOP on the last call? */}
        {callReport &&
          !showUpload &&
          (() => {
            const adh = coverageColor(callReport.adherence_percentage);
            return (
              <div className="space-y-4 pt-1 border-t border-border mt-1">
                <div>
                  <div className="flex items-center justify-between mb-1.5">
                    <span className="text-[12px] font-semibold text-foreground flex items-center gap-1.5">
                      <PhoneCall className="w-3.5 h-3.5 text-primary" /> Last Call — SOP Adherence
                    </span>
                    <span className={cn("text-[13px] font-mono font-semibold", adh.text)}>
                      {Math.round(callReport.adherence_percentage * 100)}%
                    </span>
                  </div>
                  <div className="h-2 bg-secondary rounded-full overflow-hidden">
                    <div
                      className={cn("h-full rounded-full transition-all", adh.bar)}
                      style={{ width: `${Math.round(callReport.adherence_percentage * 100)}%` }}
                    />
                  </div>
                  <div className="flex items-center gap-3 mt-2 text-[11px]">
                    <span className="text-success">{callReport.followed} followed</span>
                    <span className="text-destructive">{callReport.violated} violated</span>
                    <span className="text-muted-foreground">{callReport.not_applicable} n/a</span>
                    <span className="text-muted-foreground ml-auto">
                      {callReport.total_applicable} applicable
                    </span>
                  </div>
                  {callReport.total_applicable === 0 && (
                    <p className="text-[11px] text-muted-foreground mt-2">
                      None of the SOP requirements applied to this particular call.
                    </p>
                  )}
                </div>

                <div className="space-y-1.5">
                  {callReport.sections.map((section, i) => {
                    const isOpen = openCallSection === i;
                    const violations = section.requirements.filter(
                      (r) => r.status === "violated",
                    ).length;
                    return (
                      <div key={i} className="border border-border rounded-md">
                        <button
                          onClick={() => setOpenCallSection(isOpen ? null : i)}
                          className="w-full px-3 py-2 flex items-center justify-between text-left hover:bg-secondary/30 transition-colors rounded-md"
                        >
                          <span className="text-[12px] font-medium text-foreground">
                            {section.section_title}
                          </span>
                          <div className="flex items-center gap-2">
                            {violations > 0 ? (
                              <span className="text-[10px] text-destructive">{violations} violated</span>
                            ) : (
                              <span className="text-[10px] text-success">no violations</span>
                            )}
                            <ChevronDown
                              className={cn(
                                "w-3.5 h-3.5 text-muted-foreground transition-transform",
                                isOpen && "rotate-180",
                              )}
                            />
                          </div>
                        </button>
                        {isOpen && (
                          <div className="px-3 pb-3 space-y-2">
                            {section.requirements.map((req, j) => {
                              const meta = CALL_STATUS_META[req.status];
                              return (
                                <div key={j} className="border border-border/60 rounded p-2 space-y-1.5">
                                  <div className="flex items-start gap-2">
                                    <span
                                      className={cn(
                                        "inline-flex items-center gap-1 px-1.5 py-0.5 rounded border text-[9px] font-medium shrink-0",
                                        meta.chip,
                                      )}
                                    >
                                      <meta.Icon className="w-2.5 h-2.5" /> {meta.label}
                                    </span>
                                    <span className="text-[11px] text-foreground leading-relaxed">
                                      {req.requirement}
                                    </span>
                                  </div>
                                  {req.reasoning && (
                                    <p className="text-[10px] text-muted-foreground pl-1 leading-relaxed">
                                      {req.reasoning}
                                      {req.evidence && (
                                        <span className="text-primary"> ({req.evidence})</span>
                                      )}
                                    </p>
                                  )}
                                </div>
                              );
                            })}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              </div>
            );
          })()}
      </div>
    </div>
  );
}
