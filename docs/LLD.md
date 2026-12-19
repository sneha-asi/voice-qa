# Low-level design · Voice QA

[Project](../README.md) / [Business](BRD.md) / [Product](PRD.md) / Engineering / [Operations](OPERATIONS.md)

**System boundary** — one private installation with one API process, one shared database and an optional real-time worker. All server paths below are relative to [backend/src/api](../backend/src/api) unless stated otherwise.

## 1. Runtime topology

```mermaid
flowchart LR
    UI[React workspace] -->|HTTP| API[FastAPI]
    CLI[Release and voice checks] --> API
    API --> Studio[Studio workflows]
    API --> Eval[Simulation and evaluation]
    API --> Price[Pricing and gates]
    API -->|Reserve job| DB[(SQLite and Alembic)]
    API -->|Dispatch| Room[LiveKit room]
    Caller[Browser, test caller or SIP] <--> Room
    Room <--> Worker[Voice worker]
    Worker <--> Speech[Deepgram]
    Worker -->|Optional read tools| Model[Advisor]
    Worker -->|Explicit opt-in| Tool[HTTPS test records]
    Worker --> DB
    Worker --> Price
    Studio --> Price
    Studio --> DB
    Eval --> DB
    Eval --> Price
    Price --> DB
```

Docker builds React with Node 22, then serves the compiled assets and the FastAPI app from a Python 3.12 image. The entrypoint migrates storage before starting Uvicorn. Compose shares `/app/data` between the API and the named worker. A missing room or speech setting causes the worker to exit without affecting scripted tests.

The [standalone console](../start.py) uses Python's loopback HTTP server, [Journal](../backend/src/api/integrations/local/store.py) and a separate SQLite file. It shares simulation and pricing modules with the full service. Opening the HTML file directly uses generated replay fixtures and does not persist results to the API.

## 2. Module ownership

| Concern | Primary implementation | Responsibility |
| --- | --- | --- |
| HTTP and identity | [main.py](../backend/src/api/main.py) | Middleware, local static routes, request IDs, health, optional workspace access |
| Agent revisions | [routes/studio.py](../backend/src/api/routes/studio.py), [workflow.py](../backend/src/api/integrations/local/workflow.py) | Validate, version, replay, persist evidence |
| Fault simulation | [records.py](../backend/src/api/integrations/local/records.py), [engine.py](../backend/src/api/integrations/local/engine.py) | Studio change records and the separate reference conversation suite |
| Connected agents | [endpoint.py](../backend/src/api/integrations/endpoint.py), [provider](../backend/src/api/integrations/provider) | Turn-based endpoint and optional catalog adapter |
| Live jobs | [routes/realtime.py](../backend/src/api/routes/realtime.py), [jobs.py](../backend/src/api/integrations/realtime/jobs.py) | Capacity, reservation, claim, heartbeat, stop, report and failure |
| Media and consent | [worker.py](../backend/src/api/integrations/realtime/worker.py), [speech.py](../backend/src/api/integrations/realtime/speech.py), [desk.py](../backend/src/api/integrations/realtime/desk.py) | Audio streaming, interruption, read tools, controlled mutation and proof |
| General QA | [simulation](../backend/src/api/services/simulation), [evaluation](../backend/src/api/services/evaluation), [review](../backend/src/api/services/review) | Scenarios, model judges, diagnostics and recorded decisions |
| Economics | [costing.py](../backend/src/api/costing.py), [billing.py](../backend/src/api/services/reporting/billing.py) | Usage normalization, pricing, immutable adjustments and release policy |
| Client | [pages](../frontend/src/pages), [LiveCall](../frontend/src/components/LiveCall.tsx), [Finance](../frontend/src/components/Finance.tsx), [API](../frontend/src/lib/api.ts) | Studio, run inspection, workspace reports and controls |

## 3. Storage and state

The [ORM definitions](../backend/src/api/db/models.py) and [migrations](../backend/alembic/versions) define the schema. The following map shows logical ownership. Some associations use JSON or logical identifiers.

```mermaid
erDiagram
    AGENT_REVISIONS ||--o{ STUDIO_CALLS : pins
    STUDIO_CALLS o|--o| TEST_RUN_SESSIONS : finalizes
    TEST_CASE_SPECS ||--o{ TEST_RUN_SESSIONS : exercises
    BATCH_RUNS o|--o{ TEST_RUN_SESSIONS : groups
    TEST_RUN_SESSIONS ||--o{ CONVERSATION_TURNS : orders
    TEST_RUN_SESSIONS ||--o{ TOOL_CALL_EVENTS : observes
    TEST_RUN_SESSIONS ||--o| EVALUATION_RESULTS : grades
    TEST_RUN_SESSIONS ||--o{ REVIEW_CASES : queues
    TEST_RUN_SESSIONS ||--o{ COST_ADJUSTMENTS : reprices
```

| Entity | Identity and data | Write rule |
| --- | --- | --- |
| `agent_revisions` | Revision UUID, logical agent ID, version, validated JSON profile | Append on a matching base version. A unique agent/version pair catches races. |
| `studio_calls` | Caller-supplied UUID, owner, pinned revision, rate snapshot, state, version, nonce map and terminal run ID | Conditional update on version and open state |
| `test_case_specs` | Stable scenario ID and structured intent | Studio derives UUIDv5 from operator, agent and scenario. Keep cases stable across revisions. |
| `batch_runs` | Expected total, status, agent, start and finish | Status reads derive progress from child sessions. Gate also checks the expected count. |
| `test_run_sessions` | Run UUID, case, optional batch, owner, transport, status, timestamps, recording path, JSON cost summary | Live reservations precede dispatch. Finalization replaces the provisional summary. |
| `conversation_turns` and `tool_call_events` | Ordered utterances, timing, tool arguments, outputs and validation | Written from final evidence. Treat payloads as sensitive. |
| `evaluation_results` and `review_cases` | Machine verdict, score, evidence, separate review status, reviewer and note | A review disposition preserves the original machine result. |
| `cost_adjustments` | Run UUID, version, source, amounts, actor and timestamp | Append a complete override map for a matching prior version. |

Benchmark, prompt iteration, prompt suggestion, conversation specification and SOP tables support the general evaluation path. Audio files and the shared rate card live alongside the database in the volume. A database-only backup cannot restore those files.

## 4. Scripted and interactive sequence

```mermaid
sequenceDiagram
    actor QA as Tester
    participant API as Studio API
    participant W as Workflow
    participant P as Pricing
    participant DB as Database
    QA->>API: Publish profile with base version
    API->>DB: Append revision or return 409
    QA->>API: Run selected scenarios on revision
    API->>DB: Create batch with expected count
    loop Each scenario
        API->>W: New isolated record and operation ID
        W->>W: Lookup, confirm, apply and verify
        W->>P: Turns, tool events, proof and saved rates
        P-->>API: Ledger, grade and impact
        API->>DB: Store run, turns, tools, evaluation and review if needed
    end
    API-->>QA: Batch ID, records and totals
    QA->>API: Check policy against optional baseline
    API->>DB: Read original summaries and latest charge revisions
    API-->>QA: Allowed flag, tasks and reasons
```

A manual Studio turn requires a UUID nonce, current call version and exactly one of a message or an end signal. Reusing the nonce with the same payload returns the current view. A different payload, stale version or closed call returns 409. The conditional update and terminal persistence share the request transaction.

A simulator may deliberately trust an acknowledgment to expose a weak policy. Recovery retries only an explicitly retryable, uncommitted failure, up to the profile limit of two retries. A missing acknowledgment has unknown commit state. Verification checks the original operation instead of issuing another write. The real-time path always verifies a submitted mutation.

## 5. Real-time execution

```mermaid
sequenceDiagram
    participant API
    participant DB
    participant Room
    participant Worker
    participant Records
    API->>DB: Reserve pending run with revision, goal and rates
    API->>Room: Dispatch named worker
    Worker->>DB: Claim by run ID, room and pending state
    Worker->>Room: Play opening and collect reference
    Worker->>Records: Lookup assigned reference
    Worker->>Room: Play proposed change fully
    alt Caller declines
        Worker->>Worker: Preserve original record and zero writes
    else Unambiguous consent after playout
        Worker->>Records: Apply with version and operation ID
        Worker->>Records: Read back the same operation
        alt Receipt and changed version match
            Worker->>Room: Confirm the verified change
        else Unresolved outcome
            Worker->>Room: Hand off without claiming completion
        end
    end
    Worker->>DB: Persist evidence, grade and cost
```

- `POST /realtime/paired` creates two automated jobs with goals `change` and `decline`. Both jobs and the batch are committed before dispatch. They share one rate snapshot. A dispatch error marks the pending job failed. It stays in the batch.
- `jobs.claim` conditionally moves a pending room-bound job to running. Repeated claims fail. The API uses a process-local admission lock and a maximum of eight active voice sessions. This is a single-process limit.
- The worker consumes 16 kHz PCM. Recognition merges finalized segments. The speech loop cancels interruptible output on barge-in. Only a fully played change prompt arms consent. A subsequent question, interruption or ambiguous reply requires another prompt.
- Read-only tools search revision notes and recall an already matched record. Only the controller can call the write gateway. An English rule checks selected early success claims before synthesis and checks recorded agent turns independently. `proof.claim_violations` distinguishes `blocked` from `transcript`. A later receipt cannot remove either. This rule cannot guarantee semantic coverage.
- The sandbox receipt must identify the correct reference, operation, tool, target and a changed nonempty version. A successful response without this evidence cannot authorize confirmation. After a cut-off terminal response the worker marks the call interrupted even when a write exists.
- The loop defaults to ten-second idle checks, two nudges and a 240-second duration limit. Status polling and new admission detect expired heartbeats after 55 seconds pending or 95 seconds active. The system has no independent stale-job sweeper.
- During a call, the summary can contain `job`, `live_turns`, `live_events` and provisional economics. After finalization use `/reports/{run_id}` for durable details. A failed job without priced evidence remains unpriced.

## 6. HTTP contracts

The running [OpenAPI schema](http://127.0.0.1:8080/openapi.json) is authoritative for request fields. Unless noted, send JSON. Use the [operator guide](OPERATIONS.md) for environment and credential boundaries.

| Method and path | Key input | Result or invariant |
| --- | --- | --- |
| `GET /health`, `GET /ready` | None | Liveness, then essential database reads and rate validation. No paid probes. |
| `GET /studio/agents`, `POST /studio/agents` | `profile`, optional `agent_id` and `base` | Templates and revisions, or a new version with a UUID |
| `POST /studio/calls` | `id`, `revision_id` and `scenario` | Open or return the same matching call |
| `POST /studio/calls/{id}/turn` | `version`, `nonce`, `message` or `end` | Updated call view and final proof when complete |
| `POST /studio/suite` | `revision_id` and optional unique scenario list | Batch ID, records and summary |
| `POST /simulation/reference-suite` | Catalog agent, build and retry flag | Five isolated reference results |
| `POST /test-cases/upload` | Multipart CSV, JSON or XLSX, up to 200 rows | Row validation, IDs and errors. Require `intent` and `success_criteria`. |
| `POST /simulation/run`, `POST /simulation/batch-run` | Agent and test specification | General simulation jobs |
| `GET /simulation/batch/{id}`, `GET /regression/batch/{id}/diff` | Batch ID | Child status counts and comparison |
| `GET /realtime/status` | None | Missing settings, configured advisor and revision bindings |
| `POST /realtime/start` | `revision_id`, `mode`, `goal`, `sandbox`, `record` | Job ID and browser join credentials when needed |
| `POST /realtime/paired` | `revision_id` | Batch ID and two job IDs, always isolated |
| `GET /realtime/calls/{id}`, `POST /realtime/calls/{id}/end` | Owned run ID | Progress or stop signal |
| `GET /reports/{id}`, `GET /evaluation/{id}` | Run ID | Report and evaluation evidence |
| `GET /review/queue`, `POST /review/{id}/decision` | Filter or decision with optional note | Human disposition |
| `GET /costs/summary`, `GET /costs/rates`, `POST /costs/rates` | Optional filters or complete rate card | Aggregates or future pricing inputs |
| `POST /costs/reconcile`, `GET /costs/history/{id}` | Preview flag and change list, or run ID | Updated estimates or charge history |
| `POST /costs/gate` | Batch, optional baseline, thresholds and flags | Decision with reasons, task totals and affected run IDs |

### Example policy

```json
{
  "batch_id": "00000000-0000-4000-8000-000000000002",
  "baseline_id": "00000000-0000-4000-8000-000000000001",
  "min_pass_rate": 0.6,
  "max_per_success_usd": 4,
  "max_increase_pct": 0,
  "block_false_confirmations": true,
  "require_reconciled": false
}
```

Replace the sample UUIDs with saved batches. The gate loads completed priced grades, overlays the latest adjustments and checks for missing rows or disputed reviews. Paired voice transport failures block the suite. Missing real-time model usage requires full charge coverage. Baseline matching compares the multiset of agent, task, mode and stable case identifiers. Regressing a previously passing case blocks release even if another case improves. The caller remains responsible for comparable business assumptions and test fixtures.

For each task, the gate checks for zero successes, a cost above the ceiling, a pass rate below the floor, a drop from baseline and excessive percentage cost growth. A 200 response may contain `allowed=false`. Use that flag as the decision. An API error cannot authorize release.

## 7. Evaluation and economic model

**State-based grading.** Studio stores outcome completion, confirmation discipline, duplicate-write and truthful-confirmation metrics. A decline goal requires the original value and zero writes. A successful change requires consent and operation evidence. The economics layer can invalidate a pass when a required tool is missing or a failure remains unresolved.

**Model-assisted grading.** [EvaluationService](../backend/src/api/services/evaluation/service.py) combines flow adherence, slot coverage, completion, intent, relevance, hallucination and tone. The happy-path weights are 25%, 20%, 15%, 15%, 10%, 10% and 5%. Other scenario profiles redistribute weights. Confidence at least 0.75 passes, 0.50 to below 0.75 is partial and lower scores fail. The review threshold is 0.70. Voice and tool diagnostics sit outside the seven-metric confidence score. Avoid treating that score as a probability of a verified write.

**Ledger construction.** Count recognition duration, model calls or usage estimates, synthesis characters, phone minutes where applicable, tool attempts and platform minutes. Measured media takes precedence over the transcript estimate of 15 characters per second. Elapsed voice time can supply session duration. Missing model usage can produce a time-based estimate. QA model and caller overhead are tracked separately where available. Monetary values use USD and eight decimal places.

```text
agent_usd              = sum(component.usd)
total_usd              = agent_usd + failure_usd
per_success_usd        = sum(graded.total_usd) / count(graded passes)
per_verified_change_usd = sum(graded change costs) / count(verified change passes)
```

Zero denominators yield JSON null. Failed attempts attribute all agent spend to waste. On passes, repeated speech, pauses and failed tools contribute to estimated waste. Never add waste a second time. Changes without an explicit goal are outside the verified-change aggregate.

**Adjustments.** A preview validates 1–500 distinct completed priced runs. For each, send the last known version, a source string and a full map of replacement component charges. Values must be finite, nonnegative USD up to 1,000,000 with at most eight fractional digits. Unknown components fail validation. An empty map after an earlier adjustment restores the estimate. A concurrent revision causes a 409. Every nonzero quantity or charge needs coverage for reconciled status. Failure impact remains a separate modeled input.

## 8. Failure boundaries and tests

| Failure | Response | Test or operational follow-up |
| --- | --- | --- |
| Stale profile, nonce or adjustment | 409 and no second accepted change | [Studio tests](../backend/src/tests/test_studio.py) |
| Early promise, unexpected refusal or transport loss | Retain evidence and fail or block the relevant check | [Readiness tests](../backend/src/tests/test_readiness.py) |
| Ambiguous write, lost acknowledgment or interrupted prompt | Verify operation, wait for new consent or hand off | [Real-time tests](../backend/src/tests/test_realtime.py) |
| Missing provider settings or capacity | 503 or 429 before dispatch | Inspect configuration and active jobs |
| Dispatch, model or worker failure | Surface a job error or unresolved estimate. Poll for stale jobs. | Inspect the saved run before starting another call |
| Broken storage or rates | 503 from readiness | Inspect migrations, mount access and the full rate card |

[Deployment and sandbox protocol](OPERATIONS.md) · [Release evidence and remaining work](VERIFICATION.md)
