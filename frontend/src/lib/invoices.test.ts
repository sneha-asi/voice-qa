import { expect, test } from "vitest";
import { template, parseInvoice } from "./invoices";

const row = {
  run_id: "abc",
  billing: {
    source: 'INV "15", 2026',
    version: 3,
    amounts: { "Language model": 0, Tools: "0.00000001" },
  },
};

test("invoice export preserves source, zero, precision and empty components", () => {
  const csv = template([{ run_id: "unused" }, row]);
  expect(parseInvoice("\uFEFF" + csv)).toEqual([
    {
      run_id: "abc",
      source: row.billing.source,
      version: 3,
      amounts: { "Language model": "0", Tools: "0.00000001" },
    },
  ]);
});
test("duplicate IDs and missing amounts are rejected", () => {
  expect(() => parseInvoice(template([row, row]))).toThrow();
  expect(() => parseInvoice(template([{ run_id: "abc" }]))).toThrow();
  expect(() => parseInvoice(template([{ ...row, billing: { ...row.billing, amounts: {} } }]))).toThrow();
});
test.each(["-2", "0.123456789", "Infinity", "NaN", "1e-3", "1000001", "=SUM(A1:A5)"])(
  "reject amount %s",
  (value) => {
    expect(() => parseInvoice(template([row]).replace("0.00000001", value))).toThrow();
  },
);
test("reject broken headers and quotes", () => {
  const csv = template([row]);
  expect(() => parseInvoice(csv.replace("source", "amount"))).toThrow();
  expect(() => parseInvoice(csv.slice(0, -1))).toThrow();
});
test("escape spreadsheet formulas", () => {
  const csv = template([{ ...row, billing: { ...row.billing, source: "=1+1" } }]);
  expect(parseInvoice(csv)[0].source).toBe("'=1+1");
});
