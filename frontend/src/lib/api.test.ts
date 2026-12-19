import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";
import { api } from "./api";

/**
 * typed client method for the bulk test-case upload endpoint
 * (POST /test-cases/upload, multipart/form-data).
 *
 * These tests pin the wire contract: the request must be multipart (NOT
 * application/json — the browser has to set its own boundary), the file goes
 * under the "file" field, the optional agent_id rides in the form body, and the
 * caller's email is forwarded as X-User-Email so the backend tags created_by.
 */
describe("api.uploadTestCases", () => {
  let fetchMock: ReturnType<typeof vi.fn>;

  beforeEach(() => {
    fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  function okResponse(body: unknown): Response {
    return { ok: true, status: 201, json: async () => body } as unknown as Response;
  }

  it("posts the file as multipart form-data to /test-cases/upload", async () => {
    fetchMock.mockResolvedValue(
      okResponse({ imported: 2, failed: 0, errors: [], test_case_ids: ["a", "b"] })
    );
    const file = new File(["intent,flow\nbook,greet"], "cases.csv", { type: "text/csv" });

    const result = await api.uploadTestCases(file);

    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0];
    expect(String(url)).toMatch(/\/test-cases\/upload$/);
    expect(init.method).toBe("POST");
    expect(init.body).toBeInstanceOf(FormData);
    expect((init.body as FormData).get("file")).toBe(file);
    // Must NOT force a JSON content-type — the browser sets the multipart boundary.
    const headers = (init.headers ?? {}) as Record<string, string>;
    expect(headers["Content-Type"]).toBeUndefined();
    expect(result.imported).toBe(2);
    expect(result.test_case_ids).toEqual(["a", "b"]);
  });

  it("includes agent_id in the form and X-User-Email in the headers when provided", async () => {
    fetchMock.mockResolvedValue(
      okResponse({ imported: 1, failed: 0, errors: [], test_case_ids: ["a"] })
    );
    const file = new File(["{}"], "cases.json", { type: "application/json" });

    await api.uploadTestCases(file, "agent-123", "qa@example.com");

    const [, init] = fetchMock.mock.calls[0];
    expect((init.body as FormData).get("agent_id")).toBe("agent-123");
    const headers = (init.headers ?? {}) as Record<string, string>;
    expect(headers["X-User-Email"]).toBe("qa@example.com");
  });

  it("throws with the server error message on a failed upload", async () => {
    fetchMock.mockResolvedValue({
      ok: false,
      status: 400,
      json: async () => ({
        error: { message: "File exceeds the 5 MB limit", code: "INVALID_INPUT" },
      }),
    } as unknown as Response);
    const file = new File(["x"], "big.csv", { type: "text/csv" });

    await expect(api.uploadTestCases(file)).rejects.toThrow("File exceeds the 5 MB limit");
  });
});
