import { useEffect, useRef, useState } from "react";
import {
  LiveKitRoom,
  RoomAudioRenderer,
  StartAudio,
  useLocalParticipant,
} from "@livekit/components-react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { api } from "@/lib/api";
import { useAuth } from "@/context/AuthContext";
import { Button } from "@/components/ui/button";

const muted = "text-xs text-muted-foreground leading-relaxed";
const field = "px-3 py-2 border rounded-md bg-background text-sm min-w-0";
function Mute() {
  const { localParticipant, isMicrophoneEnabled } = useLocalParticipant();
  const [error, setError] = useState("");
  return (
    <div className="flex flex-wrap items-center gap-2">
      <RoomAudioRenderer />
      <StartAudio label="Enable audio" />
      <Button
        variant="outline"
        size="sm"
        onClick={async () => {
          try {
            await localParticipant.setMicrophoneEnabled(!isMicrophoneEnabled);
            setError("");
          } catch {
            setError("Enable microphone access to join.");
          }
        }}
      >
        {isMicrophoneEnabled ? "Mute microphone" : "Enable microphone"}
      </Button>
      {error && <span role="alert">{error}</span>}
    </div>
  );
}

export function LiveCall({ id, reference }: { id: string; reference: string }) {
  const email = useAuth().user?.email;
  const cache = useQueryClient();
  const config = useQuery({ queryKey: ["voice-config"], queryFn: api.voiceConfig });
  const ready = config.data?.missing.length === 0;
  const [active, setActive] = useState<any>(null);
  const [last, setLast] = useState<any>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [external, setExternal] = useState(false);
  const [goal, setGoal] = useState("change");
  const [record, setRecord] = useState(false);
  const [query, setQuery] = useState("");
  const [matches, setMatches] = useState<any[] | null>(null);
  const [test, setTest] = useState<any>(null);
  const [count, setCount] = useState(40);
  const [parallel, setParallel] = useState(8);
  const owner = useRef(true);
  const current = useRef("");
  const status = useQuery({
    queryKey: ["voice-session", active?.id],
    enabled: !!active,
    queryFn: () => api.voiceCall(active.id, email),
    refetchInterval: active ? 1000 : false,
    retry: 1,
  });
  const data = status.data || last;
  useEffect(() => {
    owner.current = true;
    return () => {
      owner.current = false;
      if (current.current) api.endVoice(current.current, email).catch(() => {});
    };
  }, [email]);
  useEffect(() => {
    if (!active || !status.data?.finished || status.data.id !== active.id) return;
    current.current = "";
    setLast(status.data);
    setActive(null);
    for (const key of ["costs", "runs", "reviews"]) cache.invalidateQueries({ queryKey: [key] });
  }, [status.data, active, cache]);
  async function run(action: () => Promise<void>) {
    setBusy(true);
    setError("");
    try {
      await action();
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }
  function start(mode: string) {
    return run(async () => {
      setLast(null);
      const session = await api.startVoice(
        { revision_id: id, mode, record, goal, sandbox: mode === "browser" && external },
        email,
      );
      if (!owner.current) {
        await api.endVoice(session.id, email);
        return;
      }
      current.current = session.id;
      setActive(session);
    });
  }
  return (
    <section className="bg-card border shadow-card rounded-xl p-5 space-y-4 min-w-0">
      <div className="flex items-center justify-between gap-4">
        <h2 className="font-semibold">Live voice test</h2>
        <span className="text-xs rounded-full border px-3 py-1">
          {active ? data?.status || "Connecting" : ready ? "Keys present · unverified" : "Setup"}
        </span>
      </div>
      <p className={muted}>
        Use reference <b>{reference}</b>. Speak over a reply to interrupt it. Voice traffic goes to
        LiveKit and Deepgram.{" "}
        {config.data?.advisor
          ? "Policy questions use the configured model."
          : "Policy questions use local search."}{" "}
        Use synthetic data only. Live tests incur provider charges.
      </p>
      {ready && (
        <label className="flex gap-2 items-center text-xs">
          Expected result
          <select value={goal} disabled={!!active || busy}
            className="rounded border bg-background p-2" onChange={(e) => setGoal(e.target.value)}>
            <option value="change">One verified change</option>
            <option value="decline">Caller declines, no change</option>
          </select>
        </label>
      )}
      {!ready && config.data && (
        <p className="rounded-lg bg-secondary p-3 text-xs">
          Set {config.data.missing.join(", ")} in the root .env and restart the full platform. The
          interactive call below works without keys.
        </p>
      )}
      {config.error && <p role="alert">{config.error.message}</p>}
      {ready && (
        <label className="flex items-center gap-2 text-xs">
          <input
            type="checkbox"
            checked={record}
            disabled={!!active || busy}
            onChange={(e) => setRecord(e.target.checked)}
          />
          Save both audio tracks locally for replay. Only record with consent.
        </label>
      )}
      {config.data?.sandbox_revision === id && (
        <label className="flex gap-2 items-center">
          <input
            disabled={!!active || busy}
            type="checkbox"
            checked={external}
            onChange={(e) => setExternal(e.target.checked)}
          />
          Allow a confirmed write to the configured sandbox on this microphone call
        </label>
      )}
      {config.data?.sip_revision === id && (
        <p className={muted}>
          Inbound SIP is configured for this version. Incoming calls use isolated test records.
        </p>
      )}
      {!active ? (
        <div className="flex flex-wrap gap-2">
          <Button disabled={!ready || busy} onClick={() => start("browser")}>
            Call with microphone
          </Button>
          <Button
            variant="outline"
            disabled={!ready || busy || external}
            onClick={() => start("automated")}
          >
            Run automated voice call
          </Button>
        </div>
      ) : (
        <>
          {active.token && (
            <LiveKitRoom
              serverUrl={active.url}
              token={active.token}
              connect={true}
              audio={true}
              video={false}
              onError={(e) => setError(e.message)}
            >
              <Mute />
            </LiveKitRoom>
          )}
          <Button
            variant="outline"
            disabled={busy}
            onClick={() =>
              run(async () => {
                await api.endVoice(active.id, email);
                setActive({ ...active, token: null });
              })
            }
          >
            End call
          </Button>
        </>
      )}
      {(error || status.error) && (
        <p className="text-destructive" role="alert">
          {error || status.error?.message}
        </p>
      )}
      {data?.error && <p role="alert">{data.error}</p>}
      {data?.economics && (
        <>
          <div className="grid grid-cols-3 gap-2 bg-secondary rounded-lg p-3 tabular-nums">
            {[
              [data.economics.duration_seconds.toFixed(1) + "s", "Duration"],
              ["$" + data.economics.total_usd.toFixed(5), "Estimated total"],
              [data.usage.interruptions, "Interruptions"],
            ].map(([a, b]) => (
              <div key={b}>
                <b>{a}</b>
                <p className={muted}>{b}</p>
              </div>
            ))}
          </div>
          <p className={muted}>
            {data.usage.audio.user.seconds.toFixed(1)}s recognition · {data.usage.audio.agent.characters}{" "}
            synthesis characters · {data.usage.input_tokens + data.usage.output_tokens} model tokens ·{" "}
            {data.usage.tool_attempts} tools · {data.usage.tool_backend} records
          </p>
          {data.usage.missing_usage > 0 && (
            <p className={muted}>
              Some model streams ended before reporting usage. The ledger includes a time estimate.
            </p>
          )}
          {data.usage.transport_error && (
            <p className="text-destructive">
              Audio session ended with a transport error. Check the saved result before retrying.
            </p>
          )}
          {data.turns?.length > 0 && (
            <div className="divide-y max-h-64 overflow-auto" role="log">
              {data.turns.map((t: any) => (
                <p className="py-2" key={t.turn_index}>
                  <b>{t.role === "agent" ? "Agent" : "Caller"} · </b>
                  {t.message}
                </p>
              ))}
            </div>
          )}
          {data.finished && (
            <Link className="block text-primary" to={"/runs/" + data.id}>
              Inspect {data.economics.passed ? "completed" : "unresolved"} task and charges →
            </Link>
          )}
        </>
      )}
      <details className="border-t pt-3">
        <summary className="cursor-pointer">Check knowledge and concurrency without keys</summary>
        <p className={muted + " my-3 break-all"}>Revision ID · {id}</p>
        <form
          className="flex gap-2"
          onSubmit={(e) => {
            e.preventDefault();
            run(async () => {
              const r = await api.voiceSearch({ revision_id: id, query });
              setMatches(r.matches);
            });
          }}
        >
          <input
            className={field + " grow"}
            placeholder="Ask about a saved policy"
            aria-label="Search the saved policy"
            required
            maxLength={400}
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setMatches(null);
            }}
          />
          <Button disabled={busy} variant="outline">
            Search
          </Button>
        </form>
        {matches?.length === 0 && (
          <p className={muted}>No matches. Add policy notes and publish a revision.</p>
        )}
        {matches?.map((x) => (
          <p className="my-2 text-sm" key={x.section}>
            § {x.section} · {x.text}
          </p>
        ))}
        <p className={muted + " my-3"}>
          Exercise simultaneous confirmations and declines against isolated records. This measures
          controller latency only. Audio, model calls and network traffic are excluded.
        </p>
        <form
          className="flex gap-3 flex-wrap items-end"
          onSubmit={(e) => {
            e.preventDefault();
            run(async () =>
              setTest(await api.voiceLoad({ revision_id: id, calls: count, concurrency: parallel })),
            );
          }}
        >
          <label className={muted}>
            Calls
            <input
              className={field + " block w-24"}
              type="number"
              min="1"
              max="250"
              required
              value={count}
              onChange={(e) => setCount(Number(e.target.value))}
            />
          </label>
          <label className={muted}>
            Concurrency
            <input
              className={field + " block w-24"}
              type="number"
              min="1"
              max="32"
              required
              value={parallel}
              onChange={(e) => setParallel(Number(e.target.value))}
            />
          </label>
          <Button disabled={busy} variant="outline">
            Run check
          </Button>
        </form>
        {test && (
          <p className="mt-3 text-sm" role="status">
            {test.checks_passed}/{test.calls} checks passed · {test.distinct_operations} distinct
            operations · {test.peak} concurrent · p95 {test.p95_ms} ms
          </p>
        )}
      </details>
    </section>
  );
}
