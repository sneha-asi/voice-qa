import { useState } from "react";
import { Link } from "react-router-dom";
import { useQuery, useMutation } from "@tanstack/react-query";
import { TopBar } from "@/components/TopBar";
import { Button } from "@/components/ui/button";
import { useAuth } from "@/context/AuthContext";
import { api } from "@/lib/api";
import { toast } from "sonner";

export default function Review() {
  const [filter, setFilter] = useState("pending_review");
  const [notes, setNotes] = useState<Record<string, string>>({});
  const [search, setSearch] = useState("");
  const email = useAuth().user?.email;
  const cases = useQuery({ queryKey: ["reviews", filter], queryFn: () => api.getReviewQueue(filter) });
  const decide = useMutation({
    mutationFn: ({ id, action }: { id: string; action: "approved" | "overridden" }) =>
      api.submitDecision(id, action, notes[id], email),
    onSuccess: () => {
      cases.refetch();
      toast.success("Review recorded");
    },
    onError: (err) => toast.error(err.message),
  });
  const find = useMutation({ mutationFn: (q: string) => api.searchTurns(q, email) });
  const indexed = useMutation({ mutationFn: (q: string) => api.ragSearch(q) });
  const field = "rounded-md border px-3 h-10 bg-background";
  return (
    <>
      <TopBar title="Review" subtitle="Find conversations and resolve uncertain evaluations" />
      <div className="p-6 space-y-5 max-w-5xl text-sm">
        <section className="bg-card rounded-xl p-5 border space-y-4">
          <h2 className="font-semibold text-base">Transcript search</h2>
          <form
            className="flex gap-2 flex-wrap"
            onSubmit={(e) => {
              e.preventDefault();
              indexed.reset();
              find.mutate(search);
            }}
          >
            <input
              className={field + " flex-1"}
              required
              maxLength={500}
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Find a phrase in recorded turns"
            />
            <Button disabled={!search.trim() || find.isPending}>Search calls</Button>
            <Button
              disabled={!search.trim() || indexed.isPending}
              type="button"
              variant="outline"
              onClick={() => {
                find.reset();
                indexed.mutate(search);
              }}
            >
              Search external index
            </Button>
          </form>
          {(find.error || indexed.error) && <p role="alert">{(find.error || indexed.error)?.message}</p>}
          {(find.data?.length === 0 || indexed.data?.total === 0) && <p>No matching calls</p>}
          {find.data?.map((x: any, i: number) => (
            <Link key={i} className="block border-t pt-2" to={"/runs/" + x.run_id}>
              <strong className="text-primary">
                {x.role} · Turn {x.turn + 1} →{" "}
              </strong>
              {x.message}
            </Link>
          ))}
          {indexed.data?.results.map((x: any, i: number) => (
            <p key={i}>
              <strong>{x.conversation_id}</strong> {x.content}
            </p>
          ))}
        </section>
        <div className="flex items-center justify-between gap-3">
          <h2 className="text-base font-semibold">Human review queue</h2>
          <select className={field} value={filter} onChange={(e) => setFilter(e.target.value)}>
            <option value="pending_review">Pending</option>
            <option value="approved">Approved</option>
            <option value="overridden">Overridden</option>
          </select>
        </div>
        <p className="text-muted-foreground">
          Decisions preserve the original verdict and costs. An override disputes the result and blocks release checks for that suite. Rerun the corrected cases in a new suite.
        </p>
        {cases.isLoading && <p>Loading reviews…</p>}
        {cases.error && <p role="alert">{cases.error.message}</p>}
        {cases.data?.length === 0 && <p>No cases in this queue.</p>}
        {cases.data?.map((c: any) => (
          <section key={c.id} className="bg-card p-5 space-y-3 border rounded-xl">
            <Link to={"/runs/" + c.session_id} className="text-primary font-medium">
              Inspect run {c.session_id.slice(0, 8)} →
            </Link>
            <p>
              {c.verdict} · {Math.round(100 * c.confidence_score)}% confidence
            </p>
            {filter === "pending_review" ? (
              <div className="flex gap-2 flex-wrap">
                <input
                  placeholder="Reason for decision"
                  className={field + " flex-1"}
                  value={notes[c.id] || ""}
                  onChange={(e) => setNotes({ ...notes, [c.id]: e.target.value })}
                />
                {(["approved", "overridden"] as const).map((action) => (
                  <Button
                    key={action}
                    variant={action === "approved" ? "default" : "outline"}
                    disabled={decide.isPending || (action === "overridden" && !notes[c.id]?.trim())}
                    onClick={() => decide.mutate({ id: c.id, action })}
                  >
                    {action === "approved" ? "Approve" : "Override"}
                  </Button>
                ))}
              </div>
            ) : (
              <p>
                {c.reviewed_by} · {c.override_note}
              </p>
            )}
          </section>
        ))}
      </div>
    </>
  );
}
