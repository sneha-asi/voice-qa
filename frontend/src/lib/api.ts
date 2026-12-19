const BASE_URL = import.meta.env.VITE_API_URL || "";

export interface AgentContext {
  agent_name?: string;
  call_direction?: string;
  tools?: { name: string; display_name?: string; description?: string; is_enabled: boolean }[];
  opening_dialogue?: string;
  system_prompt?: string;
  silence_timer?: {
    check_customer_count?: number;
    check_customer_timeout?: number;
    hangup_timeout?: number;
  };
  language?: string;
  tts_provider?: string;
  stt_provider?: string;
}

export interface ScenarioResponse {
  test_case_id: string;
  scenario_type: string;
  label: string;
  spec: any;
}

export interface IngestTestCaseResponse {
  test_case_id: string;
  spec: any;
  scenarios: ScenarioResponse[];
}

export interface UploadRowError {
  row: number;
  field: string | null;
  message: string;
}

export interface UploadTestCasesResponse {
  imported: number;
  failed: number;
  errors: UploadRowError[];
  test_case_ids: string[];
}

// ── SOP (Standard Operating Procedure) — S4.2 ──────────────────────────────
export interface SOPSection {
  id: string;
  title: string;
  content: string;
  requirements: string[];
}

export interface SOPUploadResponse {
  sop_id: string;
  agent_id: string;
  title: string;
  sections_count: number;
}

export interface SOPDocument {
  id: string;
  agent_id: string;
  title: string;
  raw_content: string;
  sections: SOPSection[] | null;
  created_at: string;
  updated_at: string;
}

export interface GapRequirement {
  requirement: string;
  status: "covered" | "partial" | "gap";
  prompt_evidence: string | null;
  recommendation: string | null;
}

export interface GapSection {
  section_title: string;
  requirements: GapRequirement[];
}

export interface GapReport {
  agent_id: string;
  sop_title: string;
  total_requirements: number;
  covered: number;
  partial: number;
  gaps: number;
  coverage_percentage: number;
  sections: GapSection[];
}

export interface CallRequirement {
  requirement: string;
  status: "followed" | "violated" | "not_applicable";
  evidence: string | null;
  reasoning: string | null;
}

export interface CallSection {
  section_title: string;
  requirements: CallRequirement[];
}

export interface SOPCallReport {
  agent_id: string;
  run_id: string;
  sop_title: string;
  total_applicable: number;
  followed: number;
  violated: number;
  not_applicable: number;
  adherence_percentage: number;
  sections: CallSection[];
}

export interface ApplySOPResponse {
  agent_id: string;
  sop_title: string;
  revised_prompt: string;
  changes: string[];
}

async function request<T>(path: string, options?: RequestInit, userEmail?: string): Promise<T> {
  const headers: Record<string, string> = { "Content-Type": "application/json", ...options?.headers };
  if (userEmail) headers["X-User-Email"] = userEmail;
  const res = await fetch(`${BASE_URL}${path}`, {
    headers,
    ...options,
  });
  if (!res.ok) {
    const error = await res.json().catch(() => ({ error: { message: res.statusText } }));
    throw new Error(
      error?.error?.message ||
        (typeof error.detail === "string"
          ? error.detail
          : error.detail?.[0]?.msg || "API error " + res.status),
    );
  }
  return res.json();
}

const postBody = (value: unknown): RequestInit => ({ method: "POST", body: JSON.stringify(value) });
export const api = {
  voiceConfig: () => request<any>("/realtime/status"),
  startVoice: (data: unknown, email?: string) => request<any>("/realtime/start", postBody(data), email),
  voiceSearch: (data: unknown) => request<any>("/realtime/search", postBody(data)),
  voiceLoad: (data: unknown) => request<any>("/realtime/load", postBody(data)),
  voiceCall: (id: string, email?: string) =>
    request<any>("/realtime/calls/" + encodeURIComponent(id), undefined, email),
  endVoice: (id: string, email?: string) =>
    request<any>("/realtime/calls/" + encodeURIComponent(id) + "/end", postBody({}), email),
  studio: () => request<any>("/studio/agents"),
  publish: (value: unknown, email?: string) => request<any>("/studio/agents", postBody(value), email),
  workflowSuite: (value: unknown, email?: string) =>
    request<any>("/studio/suite", postBody(value), email),
  openCall: (value: unknown, email?: string) => request<any>("/studio/calls", postBody(value), email),
  callState: (id: string, email?: string) =>
    request<any>("/studio/calls/" + encodeURIComponent(id), undefined, email),
  sendTurn: (id: string, value: unknown, email?: string) =>
    request<any>("/studio/calls/" + encodeURIComponent(id) + "/turn", postBody(value), email),
  reconcile: (value: unknown, email?: string) =>
    request<any>("/costs/reconcile", postBody(value), email),
  costHistory: (id: string) => request<any[]>("/costs/history/" + encodeURIComponent(id)),
  gate: (value: unknown) => request<any>("/costs/gate", postBody(value)),
  getRates: () => request<Record<string, number>>("/costs/rates"),
  setRates: (data: Record<string, number>) =>
    request<Record<string, number>>("/costs/rates", { method: "POST", body: JSON.stringify(data) }),
  costs: (email?: string) =>
    request<any>("/costs/summary" + (email ? "?created_by=" + encodeURIComponent(email) : "")),
  searchTurns: (query: string, email?: string) =>
    request<any[]>(
      "/review/transcripts?query=" +
        encodeURIComponent(query) +
        (email ? "&created_by=" + encodeURIComponent(email) : ""),
    ),
  startBatch: (data: unknown, email?: string) =>
    request<{ batch_run_id: string; total_queued: number }>(
      "/simulation/batch-run",
      { method: "POST", body: JSON.stringify(data) },
      email,
    ),
  referenceSuite: (data: unknown, email?: string) =>
    request<{ batch_run_id: string }>(
      "/simulation/reference-suite",
      { method: "POST", body: JSON.stringify(data) },
      email,
    ),
  batchStatus: (id: string) => request<any>("/simulation/batch/" + id),
  batchDiff: (id: string) => request<any>("/regression/batch/" + id + "/diff"),
  // Health
  getHealth: () => request<{ status: string }>("/health"),
  getReadiness: () => request<{ status: string }>("/ready"),

  // Agents
  getAgents: (workspaceId?: string) =>
    request<{ agents: any[] }>(
      `/agents/provider${workspaceId ? `?workspace_id=${encodeURIComponent(workspaceId)}` : ""}`,
    ),
  getAgentConfig: (agentId: string) => request<any>(`/agents/provider/${agentId}`),

  // Test Cases
  getTestCases: (params?: { createdBy?: string }) => {
    const qs = params?.createdBy ? `?created_by=${encodeURIComponent(params.createdBy)}` : "";
    return request<any[]>(`/test-cases${qs}`, undefined, params?.createdBy);
  },
  getTestCase: (id: string) => request<any>(`/test-cases/${id}`),
  ingestTestCase: (
    data: {
      text?: string;
      openapi_spec?: any;
      yaml_scenario?: string;
      agent_context?: AgentContext;
      scenario_count?: number;
    },
    userEmail?: string,
  ) =>
    request<IngestTestCaseResponse>(
      "/test-cases/ingest",
      { method: "POST", body: JSON.stringify(data) },
      userEmail,
    ),
  // Bulk import from a CSV / JSON / XLSX file (S4.1.4 -> POST /test-cases/upload).
  // Multipart, so it bypasses the JSON `request` helper — the browser must set
  // its own multipart boundary, which it can only do if we DON'T send Content-Type.
  uploadTestCases: async (
    file: File,
    agentId?: string,
    userEmail?: string,
  ): Promise<UploadTestCasesResponse> => {
    const form = new FormData();
    form.append("file", file);
    if (agentId) form.append("agent_id", agentId);
    const headers: Record<string, string> = {};
    if (userEmail) headers["X-User-Email"] = userEmail;
    const res = await fetch(`${BASE_URL}/test-cases/upload`, { method: "POST", headers, body: form });
    if (!res.ok) {
      const error = await res.json().catch(() => ({ error: { message: res.statusText } }));
      throw new Error(error?.error?.message || `API Error: ${res.status}`);
    }
    return res.json();
  },

  // Simulation Runs
  getRuns: (params?: { createdBy?: string; agentId?: string }) => {
    const qs = new URLSearchParams();
    if (params?.createdBy) qs.set("created_by", params.createdBy);
    if (params?.agentId) qs.set("agent_id", params.agentId);
    const query = qs.toString() ? `?${qs}` : "";
    return request<any[]>(`/simulation/runs${query}`, undefined, params?.createdBy);
  },
  getRun: (runId: string) => request<any>(`/simulation/runs/${runId}`),
  startRun: (
    data: {
      test_case_id: string;
      agent_config: any;
      voice_config?: any;
      input_variables?: Record<string, string>;
    },
    userEmail?: string,
  ) =>
    request<{ run_id: string }>(
      "/simulation/run",
      { method: "POST", body: JSON.stringify(data) },
      userEmail,
    ),

  // Observe live room
  getObserveToken: (runId: string) =>
    request<{ livekit_url: string; token: string; room_name: string }>(
      `/simulation/runs/${runId}/observe`,
    ),

  // Evaluation
  getEvaluation: (runId: string) => request<any>(`/evaluation/${runId}`),
  getReport: (runId: string) => request<any>(`/reports/${runId}`),

  // Benchmarks
  createBenchmark: (data: { agent_id: string; target_scores: Record<string, number> }) =>
    request<any>("/benchmarks", { method: "POST", body: JSON.stringify(data) }),
  getBenchmark: (agentId: string) => request<any>(`/benchmarks/${agentId}`),

  // Prompt Iterations
  savePromptIteration: (
    data: {
      agent_id: string;
      benchmark_id?: string;
      prompt_text: string;
      run_id?: string;
      confidence_score?: number;
    },
    userEmail?: string,
  ) => request<any>("/prompts/iterate", { method: "POST", body: JSON.stringify(data) }, userEmail),
  getPromptIterations: (agentId: string) => request<any[]>(`/prompts/${agentId}`),

  // Suggestions (LLM-powered)
  generateSuggestions: (data: { run_id: string; agent_id: string; current_prompt: string }) =>
    request<{
      benchmark_met: boolean;
      current_confidence: number;
      target_confidence: number;
      prompt_suggestions: any[];
    }>("/suggestions/generate", { method: "POST", body: JSON.stringify(data) }),

  // RAG Pipeline
  ragSearch: (query: string, limit?: number) =>
    request<{ query: string; total: number; results: any[] }>(
      `/rag/search?query=${encodeURIComponent(query)}&limit=${limit || 5}`,
    ),
  ragStatus: () => request<{ status: string; collection?: string; error?: string }>("/rag/status"),

  // Recording
  getRecordingUrl: (runId: string) => `${BASE_URL}/simulation/runs/${runId}/recording`,

  // Regression / Drift (F11)
  runRegression: (data: { run_id: string; baseline_run_id?: string }) =>
    request<{
      regression_run_id: string;
      baseline_run_id: string | null;
      drift_summary: any;
      n_plus_1_status: any;
    }>("/regression/run", { method: "POST", body: JSON.stringify(data) }),
  getRegressionDiff: (runId: string) =>
    request<{ drift_summary: string | null; changed_metrics: any[]; n_plus_1_status: any }>(
      `/regression/runs/${runId}/diff`,
    ),

  // Review Queue (F13)
  getReviewQueue: (status?: string) =>
    request<any[]>(`/review/queue${status ? `?status=${status}` : ""}`),
  submitDecision: (caseId: string, decision: "approved" | "overridden", note?: string, email?: string) =>
    request<{ status: string }>(
      `/review/${caseId}/decision`,
      {
        method: "POST",
        body: JSON.stringify({ decision, note }),
      },
      email,
    ),

  // SOP — Standard Operating Procedure upload + gap analysis (S4.2)
  uploadSop: (data: { agent_id: string; title: string; content: string }, userEmail?: string) =>
    request<SOPUploadResponse>("/sop/upload", { method: "POST", body: JSON.stringify(data) }, userEmail),
  // Multipart upload (.txt / .docx / .pdf) — like uploadTestCases, the browser
  // must set its own multipart boundary, so we DON'T send a Content-Type header.
  uploadSopFile: async (
    file: File,
    agentId: string,
    title: string,
    userEmail?: string,
  ): Promise<SOPUploadResponse> => {
    const form = new FormData();
    form.append("file", file);
    form.append("agent_id", agentId);
    form.append("title", title);
    const headers: Record<string, string> = {};
    if (userEmail) headers["X-User-Email"] = userEmail;
    const res = await fetch(`${BASE_URL}/sop/upload-file`, { method: "POST", headers, body: form });
    if (!res.ok) {
      const error = await res.json().catch(() => ({ error: { message: res.statusText } }));
      throw new Error(error?.error?.message || `API Error: ${res.status}`);
    }
    return res.json();
  },
  // Draft an SOP from the agent's prompt — for when there's no SOP to upload.
  generateSop: (data: { agent_id: string; agent_prompt: string; title?: string }, userEmail?: string) =>
    request<SOPUploadResponse>(
      "/sop/generate",
      { method: "POST", body: JSON.stringify(data) },
      userEmail,
    ),
  getSop: (agentId: string) => request<SOPDocument | null>(`/sop/${agentId}`),
  analyzeSopGaps: (data: { agent_id: string; agent_prompt: string }) =>
    request<GapReport>("/sop/analyze", { method: "POST", body: JSON.stringify(data) }),
  // Score a completed run's actual behavior against the SOP (not just the prompt).
  analyzeSopCall: (data: { agent_id: string; run_id: string }) =>
    request<SOPCallReport>("/sop/analyze-call", { method: "POST", body: JSON.stringify(data) }),
  // Rewrite the agent's prompt to bake in the SOP's rules (review before saving).
  applySopToPrompt: (data: { agent_id: string; current_prompt: string }) =>
    request<ApplySOPResponse>("/sop/apply", { method: "POST", body: JSON.stringify(data) }),
};
