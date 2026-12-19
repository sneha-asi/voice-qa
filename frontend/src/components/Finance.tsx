import { useState } from "react";
import { useQuery, useQueryClient, useMutation } from "@tanstack/react-query";
import { Button } from "@/components/ui/button";
import { useAuth } from "@/context/AuthContext";
import { Link } from "react-router-dom";
import { api } from "@/lib/api";
import { parseInvoice, template, type Adjustment } from "@/lib/invoices";
import { toast } from "sonner";

const panel = "bg-card rounded-xl p-5 text-sm space-y-4 border shadow-card min-w-0";
const small = "text-muted-foreground text-xs leading-relaxed";
const input = "mt-1 block w-full rounded-md border px-2 h-10 text-foreground bg-background text-sm";
const money = (x: number | null) => (x == null ? "—" : "$" + x.toFixed(5));

export function History({ id }: { id: string }) {
  const [open, setOpen] = useState(false);
  const q = useQuery({ queryKey: ["billing", id], queryFn: () => api.costHistory(id), enabled: open });
  return (
    <details className="text-sm border p-3 rounded-md" onToggle={(e) => setOpen(e.currentTarget.open)}>
      <summary className="cursor-pointer">Billing history</summary>
      {q.isLoading && <p>Loading charges…</p>}
      {q.error && <p role="alert">{q.error.message}</p>}
      {q.data?.length === 0 && (
        <p className={small}>No invoice entries. Use Task costs to reconcile provider charges.</p>
      )}
      {q.data?.map((r) => (
        <div className="border-t py-2" key={r.version}>
          <b>
            Revision {r.version} · {r.source}
          </b>
          <p className={small}>
            {new Date(r.created_at).toLocaleString()} · {r.created_by}
          </p>
          <p>
            {Object.entries(r.amounts)
              .map(([name, usd]) => name + " " + money(Number(usd)))
              .join("  ·  ") || "Original estimate restored"}
          </p>
        </div>
      ))}
    </details>
  );
}

export function Invoices({ records }: { records: any[] }) {
  const [data, setData] = useState<Adjustment[]>([]);
  const [preview, setPreview] = useState<any[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const client = useQueryClient();
  const email = useAuth().user?.email;
  function download() {
    const url = URL.createObjectURL(new Blob([template(records)], { type: "text/csv;charset=utf-8" }));
    const a = document.createElement("a");
    a.href = url;
    a.download = "run-charges.csv";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  async function upload(file: File) {
    setBusy(true);
    setError("");
    setPreview([]);
    setData([]);
    try {
      if (file.size > 1024 * 1024) throw new Error("Maximum file size is 1 MB");
      const changes = parseInvoice(await file.text());
      const result = await api.reconcile({ preview: true, changes }, email);
      setData(changes);
      setPreview(result.rows);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }
  async function commit() {
    setBusy(true);
    setError("");
    try {
      await api.reconcile({ preview: false, changes: data }, email);
      setPreview([]);
      setData([]);
      toast.success("Charges recorded");
      for (const key of ["runs", "run", "costs", "billing"])
        client.invalidateQueries({ queryKey: [key] });
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }
  return (
    <details className={panel}>
      <summary className="cursor-pointer font-semibold">Reconcile provider charges</summary>
      <p className={small}>
        Download a CSV of the filtered runs. Add an invoice reference in source and enter final USD
        charges per component. Each submitted row replaces that run’s previous overrides. Keep prior
        amounts to retain them. Blank components use the saved estimate. Zero means free. Remove
        unchanged rows before importing. Business impact remains separate.
      </p>
      <div className="flex gap-3 flex-wrap items-center">
        <Button variant="outline" disabled={!records.length || busy} onClick={download}>
          Download CSV
        </Button>
        <label className="border rounded-md px-4 py-2 cursor-pointer hover:bg-secondary focus-within:ring-2">
          Preview CSV
          <input
            className="sr-only"
            type="file"
            accept=".csv"
            disabled={busy}
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) upload(file);
              e.target.value = "";
            }}
          />
        </label>
        {busy && <span>Processing…</span>}
      </div>
      {error && (
        <p className="text-destructive" role="alert">
          {error}
        </p>
      )}
      {preview.length > 0 && (
        <>
          <div className="divide-y max-h-64 overflow-auto">
            {preview.map((row, i) => (
              <div className="py-2" key={row.run_id}>
                <div className="flex justify-between gap-3">
                  <Link className="text-primary" to={"/runs/" + row.run_id}>
                    {row.run_id.slice(0, 8)} · {data[i].source}
                  </Link>
                  <span>
                    {money(row.before)} → {money(row.after)} · {row.pricing}
                  </span>
                </div>
                <p className={small}>
                  {Object.entries(data[i].amounts)
                    .map(([k, v]) => k + " $" + v)
                    .join(" · ")}
                </p>
              </div>
            ))}
          </div>
          <div className="flex gap-3">
            <Button disabled={busy} onClick={commit}>
              Apply {preview.length} rows
            </Button>
            <Button variant="outline" disabled={busy} onClick={() => setPreview([])}>
              Cancel
            </Button>
          </div>
        </>
      )}
    </details>
  );
}

export function Gate({ records }: { records: any[] }) {
  const choices = new Map<string, string>();
  records.forEach((r) => {
    if (r.batch_id && !choices.has(r.batch_id))
      choices.set(
        r.batch_id,
        r.agent.slice(-10) +
          " · " +
          r.build +
          " · " +
          new Date(r.started_at).toLocaleString() +
          " · " +
          r.batch_id.slice(0, 8),
      );
  });
  const requested = new URLSearchParams(location.search).get("batch") || "";
  const [batch, setBatch] = useState(requested);
  const [base, setBase] = useState("");
  const [floor, setFloor] = useState("80");
  const [ceiling, setCeiling] = useState("2");
  const [growth, setGrowth] = useState("0");
  const [strict, setStrict] = useState(false);
  const current = batch || choices.keys().next().value || "";
  const q = useMutation({
    mutationFn: () =>
      api.gate({
        batch_id: current,
        baseline_id: base || null,
        min_pass_rate: Number(floor) / 100,
        max_per_success_usd: Number(ceiling),
        max_increase_pct: Number(growth),
        require_reconciled: strict,
      }),
  });
  const result = q.data;
  return (
    <details className={panel} open={!!requested || !!result}>
      <summary className="cursor-pointer font-semibold">Release checks</summary>
      <p className={small}>
        Every task must meet the thresholds. Missing results, false confirmations and zero successes
        block release. Baseline checks require identical case sets and block regressions on previously
        passing cases. Use the API or the included check_release.py command in CI.
      </p>
      {!choices.size ? (
        <Link to="/studio" className="text-primary">
          Run a suite in Agent studio →
        </Link>
      ) : (
        <form
          className="space-y-4"
          onChange={() => q.reset()}
          onSubmit={(e) => {
            e.preventDefault();
            q.mutate();
          }}
        >
          <div className="grid lg:grid-cols-2 gap-3">
            {["Current suite", "Baseline suite"].map((name, i) => (
              <label key={name} className={small}>
                {name}
                <select
                  className={input}
                  value={i ? base : current}
                  onChange={(e) => (i ? setBase(e.target.value) : setBatch(e.target.value))}
                >
                  {!!i && <option value="">No baseline</option>}
                  {[...choices].map(([k, title]) => (
                    <option key={k} value={k} disabled={!!i && k === current}>
                      {title}
                    </option>
                  ))}
                </select>
              </label>
            ))}
          </div>
          <p className={small + " break-all"}>Suite ID · {current}</p>
          <div className="grid sm:grid-cols-3 gap-3">
            <label className={small}>
              Minimum pass rate (%)
              <input
                type="number"
                min="0"
                max="100"
                step="any"
                required
                className={input}
                value={floor}
                onChange={(e) => setFloor(e.target.value)}
              />
            </label>
            <label className={small}>
              Maximum USD per success
              <input
                type="number"
                min="0"
                step="any"
                required
                className={input}
                value={ceiling}
                onChange={(e) => setCeiling(e.target.value)}
              />
            </label>
            <label className={small}>
              Allowed cost increase (%)
              <input
                type="number"
                min="0"
                step="any"
                disabled={!base}
                required
                className={input}
                value={growth}
                onChange={(e) => setGrowth(e.target.value)}
              />
            </label>
          </div>
          <label className="flex gap-2">
            <input type="checkbox" checked={strict} onChange={(e) => setStrict(e.target.checked)} />
            Require reconciled charges
          </label>
          <Button disabled={q.isPending}>Check release</Button>
        </form>
      )}
      {q.error && <p role="alert">{q.error.message}</p>}
      {result && (
        <div className="border rounded-lg p-4 space-y-2" role="status">
          <h3
            className={result.allowed ? "text-success font-semibold" : "text-destructive font-semibold"}
          >
            {result.allowed ? "Checks passed" : "Release blocked"}
          </h3>
          {result.reasons.map((x: string) => (
            <div key={x}>• {x}</div>
          ))}
          {result.tasks.map((x: any) => (
            <div key={x.task}>
              {x.task} · {x.current.passed}/{x.current.attempts} passed ·{" "}
              {money(x.current.per_success_usd)} per success
            </div>
          ))}
          {result.regressions?.map((id: string) => (
            <Link key={id} className="block text-primary" to={"/runs/" + id}>
              Inspect regression {id.slice(0, 8)} ↗
            </Link>
          ))}
          {result.false_confirmations.map((id: string) => (
            <Link key={id} className="block text-primary" to={"/runs/" + id}>
              Inspect false confirmation {id.slice(0, 8)} ↗
            </Link>
          ))}
        </div>
      )}
    </details>
  );
}
