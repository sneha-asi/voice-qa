export const chargeNames = [
  "Speech to text",
  "Language model",
  "Model estimate",
  "Text to speech",
  "Telephony",
  "Tools",
  "Platform",
];
export type Adjustment = {
  run_id: string;
  version: number;
  amounts: Record<string, string>;
  source: string;
};

const columns = ["run_id", "version", "source", ...chargeNames];
function escapeField(value: unknown) {
  const s = String(value ?? "");
  if (/[\r\n]/.test(s)) throw new Error("One line per item required");
  return '"' + (/^\s*[=+@-]/.test(s) ? "'" : "") + s.replace(/"/g, '""') + '"';
}
export function template(rows: any[]) {
  return [
    columns.join(","),
    ...rows.map((r) =>
      [
        r.run_id,
        r.billing?.version || 0,
        r.billing?.source || "",
        ...chargeNames.map((n) => r.billing?.amounts?.[n] ?? ""),
      ]
        .map(escapeField)
        .join(","),
    ),
  ].join("\r\n");
}
function split(line: string) {
  const fields: string[] = [];
  let token = "",
    inside = false,
    closed = false;
  for (let i = 0; i < line.length; i++) {
    const c = line[i];
    if (c === '"') {
      if (inside && line[i + 1] === '"') {
        token += '"';
        i++;
      } else if (inside) {
        inside = false;
        closed = true;
      } else if (!token && !closed) inside = true;
      else throw new Error("Unexpected quote in CSV");
    } else if (c === "," && !inside) {
      fields.push(token.trim());
      token = "";
      closed = false;
    } else if (closed && c.trim()) throw new Error("Unexpected characters after closing quote");
    else token += c;
  }
  if (inside) throw new Error("Unclosed quote in CSV");
  return fields.concat(token.trim());
}
export function parseInvoice(csv: string) {
  const lines = csv
    .replace(/^\uFEFF/, "")
    .split(/\r?\n/)
    .filter((line) => line.trim());
  if (!lines.length || JSON.stringify(split(lines.shift()!)) !== JSON.stringify(columns))
    throw new Error("Use the exported CSV headers without changing the order");
  const seen = new Set();
  const items: Adjustment[] = [];
  lines.forEach((line, i) => {
    const parts = split(line);
    const [run_id, version, source, ...amounts] = parts;
    if (parts.length !== columns.length) throw new Error("Check the columns on line " + (i + 2));
    if (!source && !amounts.some(Boolean)) return;
    if (!source || !run_id || !/^\d+$/.test(version) || seen.has(run_id))
      throw new Error("Check the run ID, unique row, version and source on line " + (i + 2));
    seen.add(run_id);
    const data: Record<string, string> = {};
    amounts.forEach((amount, j) => {
      if (!amount) return;
      if (!/^\d+(\.\d{1,8})?$/.test(amount) || Number(amount) > 1000000)
        throw new Error("Check the USD amount on line " + (i + 2));
      data[chargeNames[j]] = amount;
    });
    if (!Object.keys(data).length) throw new Error("Provide at least one cost on line " + (i + 2));
    items.push({ run_id, version: Number(version), source, amounts: data });
  });
  if (items.length < 1 || items.length > 500) throw new Error("Supply between 1 and 500 priced runs");
  return items;
}
