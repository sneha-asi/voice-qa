import { LiveCall } from "@/components/LiveCall";
import { useState, useEffect, useRef } from "react";
import { Link } from "react-router-dom";
import { useQuery, useQueryClient, useMutation } from "@tanstack/react-query";
import { Mic, Headphones, VolumeX, ArrowUpRight } from "lucide-react";
import { TopBar } from "@/components/TopBar";
import { Button } from "@/components/ui/button";
import { useAuth } from "@/context/AuthContext";
import { api } from "@/lib/api";
import { toast } from "sonner";
import { usd, exportReport, CostPanel } from "./Costs";

const panel = "bg-card border rounded-xl p-5 shadow-card space-y-4 min-w-0";
const input = "block w-full mt-1 px-3 h-10 border bg-background text-foreground rounded-md text-sm";
const small = "text-xs text-muted-foreground leading-relaxed";
type Profile = {
  name: string;
  task: string;
  opening: string;
  initial: string;
  target: string;
  reference: string;
  tool: string;
  retry_limit: number;
  max_turns: number;
  verify_write: boolean;
  impact: string;
  phone: boolean;
  knowledge?: string;
  instructions?: string;
};
type Version = { id: string; agent_id: string; version: number; profile: Profile };
type Catalog = { templates: Profile[]; scenarios: Record<string, string>; revisions: Version[] };

function CallConsole({ revision, scenarios }: { revision: Version; scenarios: Record<string, string> }) {
  const email = useAuth().user?.email;
  const client = useQueryClient();
  const [call, setCall] = useState<any>(null);
  const [message, setMessage] = useState("");
  const [scenario, setScenario] = useState("manual");
  const [spoken, setSpoken] = useState(false);
  const [listening, setListening] = useState(false);
  const [busy, setBusy] = useState(false);
  const [failure, setFailure] = useState("");
  const recognition = useRef<any>(null);
  const feed = useRef<HTMLDivElement>(null);
  const slot = "voice-qa:active:" + email + ":" + revision.id;
  const [resume, setResume] = useState(() => localStorage.getItem(slot));
  const Speech = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;
  const mute = () => window.speechSynthesis?.cancel();
  useEffect(
    () => () => {
      recognition.current?.abort();
      mute();
    },
    [],
  );
  useEffect(() => {
    if (feed.current) feed.current.scrollTop = feed.current.scrollHeight;
  }, [call]);
  function speak(text: string) {
    if (!spoken || !window.speechSynthesis) return;
    mute();
    const u = new SpeechSynthesisUtterance(text);
    u.lang = "en-US";
    window.speechSynthesis.speak(u);
  }
  function listen() {
    if (listening) {
      recognition.current?.stop();
      return;
    }
    mute();
    try {
      const reco = new Speech();
      recognition.current = reco;
      reco.lang = "en-US";
      reco.onresult = (e: any) => setMessage(e.results[0][0].transcript);
      reco.onerror = (e: any) => {
        if (e.error !== "aborted") setFailure("Voice input unavailable. Type a reply to continue.");
      };
      reco.onend = () => setListening(false);
      reco.start();
      setListening(true);
    } catch {
      setFailure("Microphone unavailable. Type a reply instead.");
    }
  }
  async function act(command: "start" | "load" | "send" | "stop") {
    if (busy) return;
    setFailure("");
    setBusy(true);
    mute();
    try {
      let next;
      if (command === "start") {
        const id = crypto.randomUUID();
        next = await api.openCall({ revision_id: revision.id, id, scenario }, email);
      } else if (command === "load") {
        next = await api.callState(call?.id || resume!, email);
      } else {
        const payload = {
          nonce: crypto.randomUUID(),
          version: call.version,
          end: command === "stop",
          message: command === "stop" ? "" : message.trim(),
        };
        next = await api.sendTurn(call.id, payload, email);
      }
      setMessage("");
      setCall(next);
      setScenario(next.scenario);
      if (next.outcome) {
        localStorage.removeItem(slot);
        setResume(null);
        for (const key of ["runs", "costs", "reviews"]) client.invalidateQueries({ queryKey: [key] });
      } else {
        localStorage.setItem(slot, next.id);
        setResume(next.id);
      }
      if (command !== "stop") speak(next.turns[next.turns.length - 1].message);
    } catch (e: any) {
      setFailure(e.message + " Reload the call to check its latest state.");
    } finally {
      setBusy(false);
    }
  }
  const active = call && !call.outcome;
  return (
    <div className={panel}>
      <div className="flex justify-between items-center flex-wrap gap-2">
        <h2 className="font-semibold">Interactive call</h2>
        <Button
          disabled={!window.speechSynthesis}
          size="sm"
          variant="outline"
          onClick={() => {
            mute();
            setSpoken(!spoken);
          }}
        >
          {spoken ? <Headphones size={15} /> : <VolumeX size={15} />}{" "}
          {spoken ? "Speech on" : "Speech off"}
        </Button>
      </div>
      <p className={small}>
        Use test reference <b>{revision.profile.reference}</b>. Voice playback and microphone
        transcription use browser services, which may send audio off device. Review each reply before
        sending. Costs simulate a phone conversation.
      </p>
      {!active && (
        <div className="flex flex-wrap gap-2 items-end">
          <label className={small + " grow"}>
            Call condition
            <select className={input} value={scenario} onChange={(e) => setScenario(e.target.value)}>
              {Object.entries(scenarios)
                .filter(([k]) => !["correction", "silence", "ambiguous"].includes(k))
                .map(([k, n]) => (
                  <option key={k} value={k}>
                    {n}
                  </option>
                ))}
            </select>
          </label>
          <Button disabled={busy} onClick={() => act("start")}>
            Start call
          </Button>
        </div>
      )}
      {(active || resume) && (
        <button disabled={busy} className="text-primary hover:underline" onClick={() => act("load")}>
          {active ? "Reload call" : "Resume saved call"}
        </button>
      )}
      {failure && (
        <p className="text-destructive" role="alert">
          {failure}
        </p>
      )}
      {call && (
        <>
          <div ref={feed} className="space-y-3 max-h-[410px] overflow-auto pr-1" role="log">
            {call.turns.map((turn: any) => (
              <div key={turn.turn_index}>
                {call.events
                  .filter((event: any) => event.turn_index === turn.turn_index)
                  .map((event: any, i: number) => (
                    <details key={i} className="mb-2 text-xs rounded-lg border p-2">
                      <summary className="cursor-pointer font-mono">
                        {event.name} · {event.output.ok ? "OK" : event.output.error || "Failed"}
                      </summary>
                      <pre className="whitespace-pre-wrap break-all">
                        {JSON.stringify(event, null, 2)}
                      </pre>
                    </details>
                  ))}
                <div
                  className={
                    turn.role === "user"
                      ? "ml-10 bg-primary/10 p-3 rounded-xl"
                      : "mr-10 bg-secondary p-3 rounded-xl"
                  }
                >
                  <p className={small}>{turn.role === "user" ? "Caller" : revision.profile.name}</p>
                  {turn.message}
                </div>
              </div>
            ))}
          </div>
          {active ? (
            <>
              <form
                className="flex gap-2 items-end flex-wrap"
                onSubmit={(e) => {
                  e.preventDefault();
                  if (message.trim()) act("send");
                }}
              >
                <input
                  aria-label="Your reply"
                  placeholder="Type a reply"
                  className={input + " flex-1 min-w-[130px]"}
                  value={message}
                  onChange={(e) => setMessage(e.target.value)}
                  maxLength={600}
                  disabled={busy}
                />
                {Speech && (
                  <Button type="button" variant="outline" disabled={busy} onClick={listen}>
                    <Mic size={16} />
                    {listening ? "Stop" : "Speak"}
                  </Button>
                )}
                <Button type="submit" disabled={!message.trim() || busy || listening}>
                  Send
                </Button>
              </form>
              <div className="flex items-center justify-between">
                <span className={small}>Estimated spend · {usd(call.economics.agent_usd)}</span>
                <Button
                  variant="outline"
                  size="sm"
                  disabled={busy || listening}
                  onClick={() => act("stop")}
                >
                  End call
                </Button>
              </div>
            </>
          ) : (
            <>
              <Link className="block text-primary hover:underline" to={"/runs/" + call.run_id}>
                Inspect saved run →
              </Link>
              <CostPanel summary={{ economics: call.economics, qa_model_usd: 0 }} />
            </>
          )}
        </>
      )}
    </div>
  );
}

function Suite({ revision, scenarios }: { revision: Version; scenarios: Record<string, string> }) {
  const email = useAuth().user?.email;
  const client = useQueryClient();
  const list = Object.keys(scenarios).filter((x) => x !== "manual");
  const [cases, setCases] = useState(list);
  const suite = useMutation({
    mutationFn: () => api.workflowSuite({ revision_id: revision.id, scenarios: cases }, email),
    onSuccess: () => {
      for (const key of ["runs", "costs", "reviews"]) client.invalidateQueries({ queryKey: [key] });
    },
  });
  const data = suite.data;
  return (
    <section className={panel}>
      <div className="flex justify-between gap-2 items-center flex-wrap">
        <h2 className="font-semibold">Recovery and consent tests</h2>
        <Button disabled={suite.isPending || !cases.length} onClick={() => suite.mutate()}>
          {suite.isPending ? "Running…" : "Run " + cases.length + " tests"}
        </Button>
      </div>
      <p className={small}>
        Each script starts with a fresh record. Run the same cases after changing the retry policy or
        verification step. Persistent failures should go to a person and count as unresolved tasks.
      </p>
      <details>
        <summary className="cursor-pointer text-primary">Choose scenarios</summary>
        <div className="grid md:grid-cols-2 gap-2 mt-3">
          {list.map((k) => (
            <label key={k} className="flex items-center gap-2 text-xs">
              <input
                type="checkbox"
                checked={cases.includes(k)}
                onChange={() =>
                  setCases(cases.includes(k) ? cases.filter((c) => c !== k) : [...cases, k])
                }
              />
              {scenarios[k]}
            </label>
          ))}
        </div>
      </details>
      {suite.error && <p role="alert">{suite.error.message}</p>}
      {data && (
        <>
          <div className="grid grid-cols-3 bg-secondary rounded-xl p-4 gap-2">
            {[
              [data.summary.passed + "/" + data.summary.attempts, "Passed"],
              [usd(data.summary.per_success_usd), "Per QA pass"],
              [usd(data.summary.failure_usd), "Failure impact"],
            ].map(([val, title]) => (
              <div key={title}>
                <b className="text-lg">{val}</b>
                <p className={small}>{title}</p>
              </div>
            ))}
          </div>
          <div className="divide-y">
            {data.summary.change_attempts > 0 && (
              <p className="text-sm py-2">
                <b>{usd(data.summary.per_verified_change_usd)} per verified change</b>{" · "}
                {data.summary.verified_changes}/{data.summary.change_attempts} change tests passed.
                Correct refusals only count toward QA passes.
              </p>
            )}
            {data.records.map((r: any) => (
              <Link
                key={r.run_id}
                className="flex items-center justify-between py-2 gap-2 hover:text-primary"
                to={"/runs/" + r.run_id}
              >
                <span>
                  <span className={r.passed ? "text-success" : "text-destructive"}>
                    {r.passed ? "Pass" : "Fail"}
                  </span>{" "}
                  · {scenarios[r.scenario]}
                  <span className={"block " + small}>
                    {r.proof.false_confirmation ? "False confirmation" : r.outcome.replaceAll("_", " ")}{" "}
                    · {r.proof.write_count} writes
                  </span>
                </span>
                <span className="font-mono text-xs">{usd(r.total_usd)} ↗</span>
              </Link>
            ))}
          </div>
          <div className="flex items-center justify-between gap-2">
            <Link className="text-primary" to={"/costs?batch=" + data.batch_run_id}>
              Compare builds and check limits →
            </Link>
            <Button
              variant="outline"
              size="sm"
              onClick={() => exportReport(data, "suite-" + data.batch_run_id)}
            >
              Export
            </Button>
          </div>
        </>
      )}
    </section>
  );
}

export default function Studio() {
  const email = useAuth().user?.email;
  const client = useQueryClient();
  const { data, error } = useQuery<Catalog>({ queryKey: ["studio"], queryFn: api.studio });
  const [id, setId] = useState("");
  const [draft, setDraft] = useState<Profile | null>(null);
  const saved = data?.revisions.find((x) => x.id === id);
  const profile = draft || saved?.profile || data?.templates[0];
  const head = data?.revisions
    .filter((x) => x.agent_id === saved?.agent_id)
    .sort((a, b) => b.version - a.version)[0];
  const publish = useMutation({
    mutationFn: (copy: boolean) =>
      api.publish(
        { agent_id: copy ? null : saved?.agent_id, base: copy ? 0 : head?.version || 0, profile },
        email,
      ),
    onSuccess: async (row: Version) => {
      await client.invalidateQueries({ queryKey: ["studio"] });
      client.invalidateQueries({ queryKey: ["agents"] });
      client.invalidateQueries({ queryKey: ["agentConfig"] });
      setDraft(null);
      setId(row.id);
      toast.success("Saved v" + row.version);
    },
    onError: (e) => toast.error(e.message),
  });
  if (error)
    return (
      <p role="alert" className="p-6">
        {error.message}
      </p>
    );
  if (!profile || !data) return <p className="p-6">Loading agents…</p>;
  const change = (key: keyof Profile, value: string | number | boolean) =>
    setDraft({ ...profile, [key]: value });
  const field = (key: keyof Profile, title: string, len = 100) => (
    <label className={small}>
      {title}
      <input
        required
        maxLength={len}
        value={String(profile[key])}
        className={input}
        onChange={(e) => change(key, e.target.value)}
      />
    </label>
  );
  return (
    <>
      <TopBar title="Agent studio" subtitle="Create a task, test a call and verify the result" />
      <main className="space-y-5 max-w-[1360px] mx-auto p-6 text-sm">
        <div className="flex flex-wrap gap-3 justify-between items-end">
          <div>
            <h1 className="text-xl font-semibold">Task agents</h1>
            <p className={small}>
              Versioned workflows use isolated test records. Live microphone calls can opt into a
              separately configured sandbox.
            </p>
          </div>
          <label className={small}>
            Saved version
            <select
              className={input + " min-w-[240px]"}
              value={id}
              onChange={(e) => {
                setId(e.target.value);
                setDraft(null);
              }}
            >
              <option value="">New agent</option>
              {data.revisions.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.profile.name} · v{r.version} · {r.agent_id.slice(-5)}
                </option>
              ))}
            </select>
          </label>
        </div>
        <div className="grid xl:grid-cols-[minmax(330px,0.85fr)_minmax(460px,1.15fr)] gap-5 items-start">
          <form
            className={panel}
            onSubmit={(e) => {
              e.preventDefault();
              publish.mutate(false);
            }}
          >
            <h2 className="font-semibold">
              {saved ? "Edit a copy of v" + saved.version : "Choose a starting point"}
            </h2>
            {!saved && (
              <div className="flex gap-2 flex-wrap">
                {data.templates.map((t) => (
                  <Button
                    type="button"
                    key={t.name}
                    size="sm"
                    variant={t.name === profile.name ? "default" : "outline"}
                    onClick={() => setDraft(t)}
                  >
                    {t.name}
                  </Button>
                ))}
              </div>
            )}
            <div className="grid grid-cols-2 gap-3">
              {field("name", "Agent name", 80)}
              {field("task", "Task group")}
              {field("reference", "Four-digit test reference", 4)}
              {field("tool", "Write tool name", 48)}
              {field("initial", "Initial value")}
              {field("target", "Expected final value")}
            </div>
            <label className={small + " block"}>
              Live agent instructions
              <textarea
                className={input + " h-16 py-2"}
                maxLength={1200}
                value={profile.instructions || ""}
                placeholder="Answer policy questions in plain English."
                onChange={(e) => change("instructions", e.target.value)}
              />
            </label>
            <label className={small + " block"}>
              Knowledge for live calls · one passage per line
              <textarea
                className={input + " h-24 py-2"}
                maxLength={24000}
                value={profile.knowledge || ""}
                placeholder="Refunds arrive in 3 to 5 business days."
                onChange={(e) => change("knowledge", e.target.value)}
              />
            </label>
            <label className={small + " block"}>
              Opening line
              <textarea
                value={profile.opening}
                maxLength={320}
                required
                onChange={(e) => change("opening", e.target.value)}
                className={input + " h-20 py-2"}
              />
            </label>
            <div className="grid grid-cols-2 gap-3">
              <label className={small}>
                Safe retries in simulations
                <select
                  className={input}
                  value={profile.retry_limit}
                  onChange={(e) => change("retry_limit", Number(e.target.value))}
                >
                  {[0, 1, 2].map((x) => (
                    <option key={x} value={x}>
                      {x === 0 ? "Off" : x}
                    </option>
                  ))}
                </select>
              </label>
              <label className={small}>
                Failure impact
                <select
                  className={input}
                  value={profile.impact}
                  onChange={(e) => change("impact", e.target.value)}
                >
                  {Object.entries({
                    auto: "From outcome",
                    handoff: "Human handoff",
                    callback: "Callback",
                    lost_booking: "Lost booking",
                    other_failure: "Other failure",
                    none: "None",
                  }).map(([k, v]) => (
                    <option value={k} key={k}>
                      {v}
                    </option>
                  ))}
                </select>
              </label>
            </div>
            <label className={small}>
              Maximum caller turns
              <select
                className={input}
                value={profile.max_turns}
                onChange={(e) => change("max_turns", Number(e.target.value))}
              >
                {Array.from({ length: 12 }, (_, i) => (
                  <option key={i + 4} value={i + 4}>
                    {i + 4}
                  </option>
                ))}
              </select>
            </label>
            <label className="flex items-center gap-2">
              <input
                type="checkbox"
                checked={profile.verify_write}
                onChange={(e) => change("verify_write", e.target.checked)}
              />
              Verify the record after a write
            </label>
            <label className="flex items-center gap-2">
              <input
                type="checkbox"
                checked={profile.phone}
                onChange={(e) => change("phone", e.target.checked)}
              />
              Include simulated phone charges
            </label>
            <p className={small}>
              Retries apply only when the tool confirms the write never happened. After a lost reply,
              verification checks the original operation before reporting success.
            </p>
            <div className="flex flex-wrap gap-2">
              <Button
                type="submit"
                disabled={publish.isPending || (!!saved && !draft && saved === head)}
              >
                {saved ? "Publish v" + ((head?.version || 0) + 1) : "Create agent"}
              </Button>
              {saved && (
                <Button
                  type="button"
                  variant="outline"
                  disabled={publish.isPending}
                  onClick={() => publish.mutate(true)}
                >
                  Save as new agent
                </Button>
              )}
            </div>
            {saved && draft && (
              <p className={small}>Tests use the saved version until you publish your edits.</p>
            )}
          </form>
          {saved ? (
            <div className="space-y-4 min-w-0" key={saved.id}>
              <div className="flex justify-between items-center">
                <b>
                  {saved.profile.name} · v{saved.version}
                </b>
                {saved === head && (
                  <Link
                    className="text-primary inline-flex gap-1 items-center"
                    to={"/optimize?agent_id=" + saved.agent_id}
                  >
                    Test with an AI caller <ArrowUpRight size={14} />
                  </Link>
                )}
              </div>
              <LiveCall id={saved.id} reference={saved.profile.reference} />
              <Suite revision={saved} scenarios={data.scenarios} />
              <CallConsole revision={saved} scenarios={data.scenarios} />
            </div>
          ) : (
            <div className={panel}>
              <h2 className="font-semibold">Preview the call</h2>
              <div className="rounded-xl p-4 bg-secondary">
                <p className={small}>{profile.name}</p>
                <p>{profile.opening}</p>
              </div>
              <ol className="space-y-3 list-decimal pl-6">
                <li>Look up test reference {profile.reference}.</li>
                <li>
                  Ask for explicit consent before calling <code>{profile.tool}</code>.
                </li>
                <li>
                  Check that the record changed from <b>{profile.initial}</b> to <b>{profile.target}</b>{" "}
                  exactly once.
                </li>
              </ol>
              <div className="border-t pt-4">
                <h3 className="font-semibold">Test coverage</h3>
                <div className="grid md:grid-cols-2 gap-3 pt-3">
                  {Object.entries(data.scenarios)
                    .filter(([k]) => k !== "manual")
                    .map(([k, v]) => (
                      <div key={k} className="border p-3 rounded-lg text-xs">
                        {v}
                      </div>
                    ))}
                </div>
              </div>
              <p className={small}>
                Save the agent to run the suite, talk to it, or select it in Optimize for model-driven
                testing.
              </p>
            </div>
          )}
        </div>
      </main>
    </>
  );
}
