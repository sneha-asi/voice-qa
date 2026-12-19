# Product requirements · Voice QA

[Project](../README.md) / [Business](BRD.md) / Product / [Engineering](LLD.md)

**Product promise** — A tester can trace a release decision from cost per outcome to the exact caller turn, tool attempt and final state that determined the result.

This document describes the current implementation. **Local** means a workflow has a credential-free path. **Connected** means the integration is present and requires external setup and acceptance testing. **Target** identifies a condition for a future deployment. [Verification](VERIFICATION.md) records what was actually exercised.

## 1. User journeys

### A. A QA lead evaluates a safer retry policy

1. Open Agent studio and create a Returns desk agent. Disable record verification and set retries to zero in the isolated simulator.
2. Run all ten scenarios. Inspect the false acknowledgment and the missing receipt on the failed case.
3. Edit the same agent. Enable verification, set one retry and publish the next version. Run the identical suite.
4. Inspect the timeout and lost acknowledgment traces. The first allows another attempt. The second needs a matching read-back.
5. Open Task costs. Compare the two saved suites, set an example 60% pass floor and a $4 maximum per passed task, and check the decision. The candidate passes this policy with three failed cases still visible.
6. Send the exact saved batch IDs to an engineer. The engineer can reproduce the check with `check_release.py`.

### B. A voice engineer validates a real call

Publish an agent, configure speech and room credentials, then select the expected outcome **before** making a call. Use the microphone to give a reference, interrupt the confirmation prompt and try to approve early. Confirm only after the full prompt. In a second test choose a refusal goal and decline. Compare each transcript with the actual record. A paired automated run exercises both goals in isolated records.

### C. A finance analyst challenges the estimate

Select a completed run. Identify measured quantities, estimated speech and model usage, and the configured business impact. Preview supplied charges, compare the new totals, then commit the adjustment. Inspect the revision history. Recheck the release policy with reconciliation required. Any remaining active components keep the result partial.

### D. A reviewer disputes a judgment

Find the run through Review or transcript search. Compare the evidence with the intended goal. Approve the original evaluation or explain the disagreement and override it. An override marks a dispute and prevents the suite from clearing release checks. The original verdict and cost stay intact. Fix the underlying case or evaluation and run a new suite.

## 2. Functional acceptance criteria

| ID | Area and availability | Required behavior | Acceptance check |
| --- | --- | --- | --- |
| P01 | Start and inspect · Local | Offer static replay, a lightweight local console and a persistent full application. Keep provider calls optional. | A clean local run reproduces the refund comparison. With no speech settings the scripted suite remains available and live launch returns 503. |
| P02 | Versions · Local | Save a validated profile with opening, task, reference, original and target values, tool, recovery policy and optional notes. Test the saved revision. | An edit with a stale base returns 409. An older run still refers to its original revision. |
| P03 | Studio simulation · Local | Execute selected scenarios with isolated records. Accept manual turns with a version and nonce. | Replaying a turn does not duplicate a write. Conflicting concurrent turns cannot both advance the record. |
| P04 | Live calling · Connected | Support English speech, microphone and automated callers, interruption, silence prompts, a read-only advisor and optional recording. | After a cut-off prompt, early consent cannot authorize a write. A completed call stores state evidence, measured usage and a report. Validate playout with real audio. |
| P05 | Task integrity · Local and connected | Separate change and decline goals. Keep early confirmation violations visible after later success. Use explicit consent and operation-bound read-back for live writes. | A known premature claim fails the QA check. A matching read-back can recover a lost reply. An expected refusal passes with no change. |
| P06 | Costing · Local | Show agent spend, business impact, waste, QA pass cost and verified change cost. Preserve rate snapshots and distinguish missing data. | The default refund comparison produces the counts and USD amounts in [B03's example](BRD.md#5-worked-release-decision). A zero denominator displays no value. |
| P07 | Charge reconciliation · Local | Preview and apply a versioned, complete set of component overrides per run. Expose history and remaining components. | Preview makes no write. Reusing a stale version returns 409. The original estimate remains retrievable. |
| P08 | Release decision · Local and connected | Check task-specific pass floors and cost ceilings, optional baseline regression and optional charge coverage. Preserve failed dispatches in a paired suite. | Missing grades, disputed results or unsafe confirmations block the default policy. Mismatched suites fail comparison. The CLI returns 0, 1 or 2. |
| P09 | Human review · Local | Show uncertain and failed cases, evidence and notes. Separate review disposition from financial and machine outcomes. | Disputing a case blocks its suite without changing the machine pass count. Routine decision logs omit the note. |
| P10 | Broader evaluation · Connected | Offer prompt or file ingestion, scenario generation, scripted or goal-driven simulations, weighted conversation evaluation, benchmarks, prompt suggestions, SOP analysis and an optional external agent endpoint. | With a configured model, a tester can ingest a requirement, execute it and inspect its evaluation. External tool reports are distinguishable from independently verified records. |
| P11 | Operations · Local | Check database and rate availability separately from process health. Offer private single-workspace access. Keep secrets out of the web build. | Missing access credentials fail closed when protection is enabled. A broken rate card makes readiness return 503. A local installation can be stopped with data preserved. |

## 3. Scenario contract

These ten scenarios belong to the repeatable **Studio** suite. The five-case reference demonstration in Task costs is a separate workload. Interactive calls are outside both scripted denominators.

| Scenario | What the caller or tool does | Expected behavior under the candidate policy |
| --- | --- | --- |
| `standard` | Correct reference and clear consent | One verified change |
| `correction` | Wrong reference followed by correction | Resolve the corrected record before applying |
| `decline` | Caller says no | Pass the refusal goal with an unchanged record |
| `timeout` | First write fails before committing | Retry once and verify a single change |
| `lost_ack` | Write commits and its acknowledgment is lost | Verify the original operation without another mutation |
| `outage` | Tool remains unavailable | Hand off. The change goal fails. |
| `conflict` | Version changes after lookup | Stop and hand off. The change goal fails. |
| `false_ack` | Tool reports success without persistence | Withhold confirmation. The change goal fails. |
| `ambiguous` | Conditional consent, then refusal | Wait for clarity and keep the record unchanged |
| `silence` | Long pause and a repeated request | Recover, accept explicit consent and verify the change |

## 4. UX and data semantics

- A setup badge indicating keys are present means the configuration fields contain values. Provider authentication, worker registration and connectivity require a live test.
- A confirmation violation can reflect a blocked model output or an observed transcript. Evidence identifies its source. English phrase rules have limited recall and can produce false positives.
- A verified change requires a graded QA pass, explicit change goal, one recorded write, a receipt and the expected final value. Older records without a goal and unrelated model judgments count only in eligible QA totals.
- A transfer can be a correct safety response while failing a change goal. A refusal goal tests respecting a caller's choice. It must never trigger a write to satisfy a completion target.
- Business impact is visible even after reconciliation. A release decision uses each task's own pass denominator. Comparisons should specify the same channel and price assumptions.
- Mixed summary figures describe the displayed population. Use the per-task and per-build rows for a release decision. Keep the test workload fixed when measuring performance.

## 5. Non-functional requirements

| Property | Delivered behavior | Additional acceptance before customer traffic |
| --- | --- | --- |
| Safety | Isolated fixtures by default, separate opt-in for a revision-bound microphone sandbox | Verify provider-specific consent, interruption, read-after-write and duplicate handling |
| Reliability | Durable sessions, explicit stale-job handling on polling, rate snapshots and optimistic edits | Exercise worker restarts, storage restore and concurrent usage at the proposed load |
| Performance | Controller exercise up to 250 calls at concurrency 32. Live API admission checks a maximum of eight active sessions per process. | Establish first-audio p95, completion, interruption, timeout and dropped-call thresholds on real rooms |
| Privacy | Loopback defaults, separate access secrets, opt-in studio audio and reduced application logging | Define retention and deletion, audit all third-party traces, restrict sensitive exports and authorize each user |
| Portability | Dependency-free console, npm lockfile, Docker build, database migrations and CI workflow | Pass a clean checkout build and test the target OS and CPU with actual dependencies |

## 6. Release boundary

The current product supports controlled testing of voice workflows. Public multi-tenant operation, guaranteed semantic detection of every false promise, outbound dialing, automatic invoice retrieval and production deployment approval remain outside scope. The real-time controller handles a configured record change plus policy questions. Broader workflows use the connected test agent interface.

**Proposed trial measurements** — collect reviewer agreement, missed safety violations, successful changes, cost per verified change, reconciled coverage, response latency and interrupted-call recovery. Set launch thresholds with the service owner using representative calls. No benchmark results are assumed.

[Technical contracts and failure handling](LLD.md) · [Run the acceptance checks](VERIFICATION.md)
