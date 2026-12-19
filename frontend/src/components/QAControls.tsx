import { useMutation, useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { api } from "@/lib/api";

export function Suggestions({ id, agent, prompt }: { id: string; agent: string; prompt: string }) {
  const q = useMutation({
    mutationFn: () => api.generateSuggestions({ run_id: id, agent_id: agent, current_prompt: prompt }),
  });
  return (
    <section className="border bg-card rounded-lg p-4 space-y-3 text-sm">
      <Button variant="outline" disabled={q.isPending} onClick={() => q.mutate()}>
        {q.isPending ? "Analyzing metrics…" : "Suggest prompt changes"}
      </Button>
      {q.error && <p role="alert">{q.error.message}</p>}
      {q.data?.prompt_suggestions.map((s, i) => (
        <article key={i} className="border-t pt-3">
          <strong>
            {s.priority} · {s.failure_mode}
          </strong>
          <p className="mt-1 whitespace-pre-wrap">{s.suggestion}</p>
          <small>{s.expected_impact}</small>
        </article>
      ))}
      {q.data && !q.data.prompt_suggestions.length && <p>No suggestions returned for this test.</p>}
    </section>
  );
}
export function BatchProgress({ id }: { id: string }) {
  const q = useQuery({
    queryKey: ["batch", id],
    queryFn: () => api.batchStatus(id),
    refetchInterval: (q) => (["completed", "failed"].includes(q.state.data?.status) ? false : 3000),
  });
  const diff = useMutation({ mutationFn: () => api.batchDiff(id) });
  return (
    <section className="p-4 space-y-3 text-sm rounded-lg bg-card border">
      <h3 className="font-semibold">
        Suite {id.slice(0, 8)} · {q.data?.status || "Loading"}
      </h3>
      {q.error && <p>{q.error.message}</p>}
      {q.data && (
        <>
          <p>
            {q.data.completed} completed · {q.data.failed} failed · {q.data.total_runs} total
          </p>
          <div className="flex gap-3 flex-wrap">
            {q.data.run_ids.map((key: string) => (
              <Link className="text-primary" key={key} to={"/runs/" + key}>
                {key.slice(0, 8)} ↗
              </Link>
            ))}
          </div>
          {["completed", "failed"].includes(q.data.status) && (
            <div className="flex items-center gap-3">
              <Button variant="outline" disabled={diff.isPending} onClick={() => diff.mutate()}>
                Compare suites
              </Button>
              <Link className="text-primary" to="/costs">
                Task costs →
              </Link>
            </div>
          )}
        </>
      )}
      {diff.error && <p>{diff.error.message}</p>}
      {diff.data && (
        <>
          <p>
            {diff.data.aggregate.regressed} regressions · {diff.data.aggregate.improved} improvements
          </p>
          {diff.data.per_test_case.map((x: any) => (
            <p key={x.test_case_id}>
              {x.test_case_id.slice(0, 8)} · {x.status} · {(x.confidence_delta * 100).toFixed(1)} pp
            </p>
          ))}
        </>
      )}
    </section>
  );
}
