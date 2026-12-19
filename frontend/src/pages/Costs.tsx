import { Gate, Invoices } from "@/components/Finance";
import { useState } from "react";
import { Link } from "react-router-dom";
import { useQuery, useMutation } from "@tanstack/react-query";
import { TopBar } from "@/components/TopBar";
import { useAuth } from "@/context/AuthContext";
import { api } from "@/lib/api";
import { BatchProgress } from "@/components/QAControls";
import { Button } from "@/components/ui/button";
import { toast } from "sonner";

const labels: Record<string, string> = {
  stt_min: "Recognition / min",
  tts_1k_chars: "Synthesis / 1k characters",
  llm_min: "Unmetered model / min",
  phone_min: "Phone / min",
  platform_min: "Platform / min",
  tool_call: "Tool attempt",
  handoff: "Human handoff",
  callback: "Callback",
  lost_booking: "Lost booking",
  other_failure: "Other failure",
};
export const usd = (value?: number | null) =>
  value == null ? "—" : (value < 0 ? "−" : "") + "$" + Math.abs(value).toFixed(4);
const percent = (value: number | null) => (value == null ? "—" : (100 * value).toFixed(1) + "%");
const panel = "rounded-xl border bg-card p-5 space-y-4 shadow-card text-sm";
const muted = "text-xs text-muted-foreground leading-relaxed";
const input = "block w-full mt-1 bg-background border rounded-md px-3 h-10 text-foreground";
const table =
  "w-full text-left text-sm tabular-nums [&_th]:font-medium [&_th]:text-muted-foreground [&_td]:py-3 [&_th]:py-2 [&_td]:pr-4 [&_th]:pr-4 [&_tr]:border-b";
export function exportReport(data: unknown, name: string) {
  const url = URL.createObjectURL(
    new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }),
  );
  const a = document.createElement("a");
  a.href = url;
  a.download = name + ".json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function Stats({ stats }: { stats: any }) {
  const fields: [string, string][] = [
    ["Per QA pass", usd(stats.per_success_usd)],
    ["Graded tasks", stats.passed + " / " + stats.attempts + " passed"],
    ["Total cost", usd(stats.total_usd)],
    ["Wasted spend", usd(stats.waste_usd)],
    ["Failure impact", usd(stats.failure_usd)],
  ];
  return (
    <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-5">
      {fields.map(([name, value], i) => (
        <div
          key={name}
          className={
            i === 0
              ? "rounded-xl bg-primary text-primary-foreground p-4"
              : "rounded-xl border bg-card p-4"
          }
        >
          <div className="text-xs opacity-80">{name}</div>
          <div className="mt-2 font-semibold text-xl tabular-nums">{value}</div>
        </div>
      ))}
    </div>
  );
}
function Rates() {
  const q = useQuery({ queryKey: ["rates"], queryFn: api.getRates });
  const save = useMutation({
    mutationFn: api.setRates,
    onSuccess: () => {
      q.refetch();
      toast.success("Rates saved for future calls");
    },
    onError: (e) => toast.error(e.message),
  });
  return (
    <details className={panel}>
      <summary className="cursor-pointer font-semibold">Edit rates and business impact</summary>
      <p className={muted}>
        USD estimates for future runs across this installation. Defaults are illustrative. Custom local
        agents use their recorded model tokens. Remote agents use a time estimate when model usage is
        unavailable.
      </p>
      {q.isError && <p role="alert">{q.error.message}</p>}
      {q.data && (
        <form
          onSubmit={(ev) => {
            ev.preventDefault();
            const values = new FormData(ev.currentTarget);
            save.mutate(Object.fromEntries(Object.keys(labels).map((k) => [k, Number(values.get(k))])));
          }}
        >
          <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-5 mb-4">
            {Object.entries(labels).map(([key, name]) => (
              <label key={key} className={muted}>
                {name}
                <input
                  className={input}
                  name={key}
                  required
                  type="number"
                  min={0}
                  max={1000000}
                  step="0.00000001"
                  defaultValue={q.data[key]}
                />
              </label>
            ))}
          </div>
          <Button disabled={save.isPending}>Save rates</Button>
        </form>
      )}
    </details>
  );
}
export function CostPanel({ summary }: { summary: any }) {
  const e = summary?.economics;
  if (!e) return null;
  return (
    <section className={panel}>
      <div className="flex justify-between items-start gap-2 flex-wrap">
        <div>
          <h2 className="font-semibold text-base">
            {e.task} · {e.build}
          </h2>
          <p className={muted}>
            {e.mode} · {e.passed == null ? "Ungraded" : e.passed ? "Task passed" : "Task failed"} · USD ·{" "}
            {e.pricing_status || "estimated"}
          </p>
        </div>
        <div className="text-2xl font-semibold tabular-nums">{usd(e.total_usd)}</div>
      </div>
      <div className="grid grid-cols-3 gap-2">
        {[
          ["Agent spend", e.agent_usd],
          ["Of which wasted", e.waste_usd],
          ["Failure impact", e.failure_usd],
        ].map(([k, v]) => (
          <div key={k} className="bg-secondary p-3 rounded-md">
            <p className={muted}>{k}</p>
            <strong className="font-mono">{usd(v)}</strong>
          </div>
        ))}
      </div>
      {e.proof?.scenario && (
        <div className="p-3 rounded-lg border space-y-1">
          <strong className={e.proof.false_confirmation ? "text-destructive" : ""}>
            {e.proof.false_confirmation ? "False confirmation detected" : "Final record check"}
          </strong>
          {e.proof.claim_violations?.map((v: {turn: number; source: string}, i: number) => (
            <p key={i} className="text-xs text-destructive">
              Turn {v.turn + 1} · {v.source === "blocked" ? "Blocked before speech" : "Observed in transcript"}
            </p>
          ))}
          <p>
            {e.proof.initial} → {e.proof.actual}
          </p>
          <p className={muted}>
            Expected {e.proof.expected} · {e.proof.write_count} writes ·{" "}
            {e.proof.consent ? "Consent received" : "No consent"} · {e.proof.scenario}
          </p>
          {e.proof.receipt && (
            <p className={muted + " break-all"}>Receipt · {e.proof.receipt.operation_id}</p>
          )}
        </div>
      )}
      {e.billing && (
        <p className={muted}>
          Billing revision {e.billing.version} · {e.billing.source} · Original estimate{" "}
          {usd(e.billing.original_total_usd)}
        </p>
      )}
      {e.rate_fallback && (
        <p className="text-destructive">
          The saved rate card could not be read. This result uses illustrative defaults.
        </p>
      )}
      {e.failure_kind && <p>Failure policy · {labels[e.failure_kind] || "No added impact"}</p>}
      <details>
        <summary className="cursor-pointer text-primary">Usage, rates and evidence</summary>
        <div className="overflow-auto">
          <table className={table}>
            <thead>
              <tr>
                <th>Component</th>
                <th>Units</th>
                <th>Rate</th>
                <th>USD</th>
                <th>Waste</th>
              </tr>
            </thead>
            <tbody>
              {e.ledger.map((l: any) => (
                <tr key={l.component}>
                  <td>
                    {l.component}
                    <div className={muted}>
                      {l.basis} · {l.meter || "estimated"}
                    </div>
                    {l.charge_source && (
                      <div className={muted}>Invoice · originally {usd(l.original_usd)}</div>
                    )}
                  </td>
                  <td>{+l.quantity.toFixed(5)}</td>
                  <td>
                    {l.key ? (
                      <>
                        {usd(l.rate)}
                        <div className={muted}>{labels[l.key]}</div>
                      </>
                    ) : (
                      "Model"
                    )}
                  </td>
                  <td>{usd(l.usd)}</td>
                  <td>{usd(l.waste_usd)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        {summary.agent?.model && (
          <p className={muted}>
            {summary.agent.model} · {summary.agent.input_tokens} input and {summary.agent.output_tokens}{" "}
            output tokens
          </p>
        )}
        {e.required_tool && <p>Required tool · {e.required_tool}</p>}
        <p className={muted}>
          The simulated caller and evaluation models add {usd(summary.qa_model_usd)} in separate test
          overhead. Failed calls count as fully wasted. On passes, waste estimates include repeated
          speech, pauses of at least two seconds and failed tools.
        </p>
        {e.evidence.map((x: any, i: number) => (
          <p key={i} className="text-warning mt-1">
            {x.turn != null ? "Turn " + (x.turn + 1) + " · " : ""}
            {x.reason} {x.tool} {x.seconds != null ? x.seconds + "s" : ""}
          </p>
        ))}
      </details>
      <Link to="/costs" className="block text-primary hover:underline">
        Compare cost and quality across builds →
      </Link>
    </section>
  );
}
export default function Costs() {
  const email = useAuth().user?.email;
  const [sampleBuild, setSampleBuild] = useState("v1");
  const [recover, setRecover] = useState(false);
  const [agent, setAgent] = useState("local-service");
  const [limit, setLimit] = useState("");
  const [filter, setFilter] = useState("");
  const q = useQuery({
    queryKey: ["costs", email],
    queryFn: () => api.costs(email),
    refetchInterval: 20000,
  });
  const suite = useMutation({
    mutationFn: () =>
      api.referenceSuite({ agent_id: agent, build: sampleBuild.trim(), retry_once: recover }, email),
    onSuccess: () => {
      q.refetch();
      toast.success("Five test results saved");
    },
    onError: (err) => toast.error(err.message),
  });
  const data = q.data;
  const match = (x: any) =>
    [x.task, x.build, x.agent].some((v) => v?.toLowerCase().includes(filter.trim().toLowerCase()));
  return (
    <>
      <TopBar title="Task costs" subtitle="Cost and quality across tested builds" />
      <main className="p-6 space-y-5 max-w-[1500px] mx-auto">
        <div className="flex gap-4 items-center justify-between flex-wrap">
          <div>
            <h1 className="font-semibold text-xl">Cost per QA pass and verified change</h1>
            <Link to="/studio" className="text-sm text-primary hover:underline">
              Build an agent and test recovery →
            </Link>
          </div>
          <div className="flex gap-2">
            <Button variant="outline" onClick={() => q.refetch()}>
              Refresh
            </Button>
            <Button disabled={!data} onClick={() => exportReport(data, "task-costs")}>
              Export all results
            </Button>
          </div>
        </div>
        {q.isError && <p role="alert">{q.error.message}</p>}
        {q.isLoading && <p>Loading results…</p>}
        {data && (
          <>
            <Stats stats={data.summary} />
            {data.summary.change_attempts > 0 && (
              <p className="rounded-lg border p-3 text-sm">
                <strong>{usd(data.summary.per_verified_change_usd)} per verified change</strong>
                {" · "}{data.summary.verified_changes} verified from {data.summary.change_attempts} change tests.
                Includes failed change attempts and business impact. Excludes refusal tests and runs
                without an explicit change goal. Compare individual tasks and versions below.
              </p>
            )}
            <p className={muted}>
              Cost per QA pass divides all graded costs by passes, including correct refusals. Total cost includes business
              impact once. Waste is part of agent spend. {data.summary.ungraded} ungraded and{" "}
              {data.unpriced} unpriced runs excluded. Ungraded spend {usd(data.summary.ungraded_usd)}.{" "}
              {data.summary.reconciled} runs have reconciled charges. Other figures use estimated or
              partially reconciled rates in USD.
            </p>
          </>
        )}
        <details className={panel} open={(!!data && !data.records.length) || suite.isSuccess}>
          <summary className="cursor-pointer font-medium">
            Test a built-in agent without credentials
          </summary>
          <p className={muted}>
            Run five scripted calls against isolated test records with a simulated phone line. Test v1,
            then change the build to v2 and enable one automatic retry to compare outcomes. The timeout
            happens before any write.
          </p>
          <div className="flex flex-wrap gap-4 items-end">
            <label className={muted}>
              Agent
              <select className={input} value={agent} onChange={(e) => setAgent(e.target.value)}>
                <option value="local-service">Service desk</option>
                <option value="local-delivery">Delivery support</option>
              </select>
            </label>
            <label className={muted}>
              Build
              <input
                className={input}
                value={sampleBuild}
                onChange={(e) => setSampleBuild(e.target.value)}
                maxLength={64}
              />
            </label>
            <label className="py-2">
              <input type="checkbox" checked={recover} onChange={(e) => setRecover(e.target.checked)} />{" "}
              Retry a timeout once
            </label>
            <Button disabled={suite.isPending || !sampleBuild.trim()} onClick={() => suite.mutate()}>
              Run 5 tests
            </Button>
          </div>
          {suite.data && <BatchProgress id={suite.data.batch_run_id} key={suite.data.batch_run_id} />}
        </details>
        <Rates />
        {data && (
          <div className="grid gap-4 items-start 2xl:grid-cols-2">
            <Gate records={data.records} />
            <Invoices records={data.records.filter(match)} />
          </div>
        )}
        {data && (
          <>
            <section className={panel}>
              <div className="flex flex-wrap justify-between items-end gap-3">
                <div>
                  <h2 className="font-semibold text-base">Build comparison</h2>
                  <p className={muted}>
                    Changes compare the same agent, mode and task with its previous tested build.
                  </p>
                </div>
                <label className={muted}>
                  Filter tables
                  <input
                    className={input}
                    value={filter}
                    onChange={(e) => setFilter(e.target.value)}
                    placeholder="Agent, task or build"
                  />
                </label>
                <label className={muted}>
                  Target USD per success
                  <input
                    className={input}
                    type="number"
                    min="0"
                    step="any"
                    value={limit}
                    onChange={(e) => setLimit(e.target.value)}
                    placeholder="Optional"
                  />
                </label>
              </div>
              {!data.tasks.length ? (
                <p>
                  Try the built-in suite above or run a test in{" "}
                  <Link className="text-primary" to="/optimize">
                    Optimize
                  </Link>
                  . Use the same task name for each version.
                </p>
              ) : (
                <div className="overflow-auto">
                  <table className={table}>
                    <thead>
                      <tr>
                        {[
                          "Task",
                          "Build",
                          "Passed",
                          "Pass rate",
                          "Change",
                          "Per success",
                          "Change",
                          "Target",
                        ].map((k, i) => (
                          <th key={i}>{k}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {data.tasks.filter(match).map((x: any, i: number) => (
                        <tr key={i}>
                          <td>
                            {x.task}
                            <div className={muted}>
                              {x.agent} · {String(x.mode)}
                            </div>
                          </td>
                          <td>
                            {x.build}
                            <div className={muted}>
                              {x.previous && "vs " + x.previous}
                              {x.rates_changed && " · rates changed"}
                              {x.cases_changed && " · different case mix"}
                            </div>
                          </td>
                          <td>
                            {x.passed}/{x.attempts}
                          </td>
                          <td>{percent(x.pass_rate)}</td>
                          <td className={x.delta_pass_rate < 0 ? "text-destructive" : ""}>
                            {x.delta_pass_rate == null
                              ? "—"
                              : (100 * x.delta_pass_rate).toFixed(1) + " pp"}
                          </td>
                          <td className="font-medium">{usd(x.per_success_usd)}</td>
                          <td className={x.delta_per_success_usd > 0 ? "text-destructive" : ""}>
                            {x.delta_per_success_usd > 0 ? "+" : ""}
                            {usd(x.delta_per_success_usd)}
                          </td>
                          <td>
                            {x.per_success_usd == null ? (
                              "No passes"
                            ) : !limit ? (
                              "—"
                            ) : x.per_success_usd > Number(limit) ? (
                              <span className="text-destructive">
                                Over by {usd(x.per_success_usd - Number(limit))}
                              </span>
                            ) : (
                              "Within"
                            )}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </section>
            <section className={panel}>
              <h2 className="font-semibold text-base">Test case ledger</h2>
              <div className="overflow-auto">
                <table className={table}>
                  <thead>
                    <tr>
                      {[
                        "Task and case",
                        "Build",
                        "Outcome",
                        "Agent spend",
                        "Wasted",
                        "Impact",
                        "Total",
                        "Run",
                      ].map((k) => (
                        <th key={k}>{k}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {data.records.filter(match).map((x: any) => (
                      <tr key={x.run_id}>
                        <td>
                          {x.task}
                          <p className={muted}>
                            {x.test_case_id.slice(0, 8)} · {new Date(x.started_at).toLocaleDateString()}
                          </p>
                        </td>
                        <td>{x.build}</td>
                        <td>{x.passed == null ? "Ungraded" : x.passed ? "Passed" : "Failed"}</td>
                        {[x.agent_usd, x.waste_usd, x.failure_usd, x.total_usd].map((n, i) => (
                          <td key={i}>{usd(n)}</td>
                        ))}
                        <td>
                          <Link className="text-primary hover:underline" to={"/runs/" + x.run_id}>
                            Inspect →
                          </Link>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          </>
        )}
      </main>
    </>
  );
}
