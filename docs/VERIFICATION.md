# Release verification

[Project](../README.md) · [Requirements](PRD.md) · [Operating instructions](OPERATIONS.md)

## What was exercised

This is a local engineering record for the packaged source. A green result applies to the tested path and environment.

| Check | Result | Scope |
| --- | --- | --- |
| Python standard-library tests | 26 passed | Console, task pricing, release CLI and voice CLI |
| Backend pytest | 779 passed | Available local dependencies, including the mock voice loop, readiness, protected access, paired batches and dispute policy |
| Frontend utility tests | 14 passed | API and invoice modules with the local Vitest environment |
| Standalone browser fixtures | Passed | DOM replay of five-case and paired experiments, including faulty acknowledgments |
| Database and HTTP handlers | Passed in process | Fresh Alembic migration, persisted reports, charge preview and commit, review, regression, gate and simultaneous confirmations |
| Smoke scenario | Passed in process | The acceptance script's workflow ran against FastAPI via ASGI with a fresh SQLite database |
| Frontend source | Bundled with external packages excluded | Syntax and internal imports. A full Vite production build remains a separate check. |

The local backend run excluded `test_caller_agent.py`, `test_livekit_adapter.py`, `test_livekit_edge_tts.py` and `test_voice_plugin_factory.py`, plus five dispatch and caller-queue tests requiring unavailable SDK dependencies. Local dependency versions differed from the container specification. Docker, clean registry installs, loopback HTTP serving, real audio, SIP, external invoices and hosted CI remain unverified. The CI workflow requests the full test suite with its dependencies.

## Reproduce the checks

Run these dependency-free checks from the project root.

```sh
python3 scripts/doctor.py
python3 -B -m unittest discover -p 'test_*.py'
```

In a clean Docker workspace with the default card, run the following. The acceptance script writes synthetic data.

```sh
python3 scripts/doctor.py --full
docker compose up --build -d --wait --wait-timeout 150 qa
python3 scripts/smoke.py
```

Expected output includes the following values. The generated UUIDs vary.

```text
v1  5/10 QA passes  3/8 verified changes  USD 6.76 per change
v2  7/10 QA passes  5/8 verified changes  USD 3.06 per change
Baseline blocked. Candidate allowed under the example policy.
```

Open the stored results in Task costs. Check that the lost acknowledgment produced one mutation and that the false acknowledgment could not pass the candidate. Use the generated batch IDs to replay the decision with the [release CLI](../check_release.py). Full source test commands are in [Contributing](../CONTRIBUTING.md).

## Traceability

| Product requirement | Test evidence | Remaining manual check |
| --- | --- | --- |
| P01, P11 | [Console](../test_console.py), [readiness](../backend/src/tests/test_readiness.py), [smoke](../scripts/smoke.py) | Build from an empty Docker cache on a supported host |
| P02, P03 | [Studio](../backend/src/tests/test_studio.py), [migrations](../backend/src/tests/test_migrations.py) | Publish and reopen two versions in the browser |
| P04, P05 | [Real-time controller](../backend/src/tests/test_realtime.py), [readiness](../backend/src/tests/test_readiness.py) | Test real playout, interruption, speech recognition and negative consent |
| P06, P07 | [Pricing](../test_costing.py), [billing tests](../backend/src/tests/test_studio.py), [CSV](../frontend/src/lib/invoices.test.ts) | Match provider bills to measured units, rounding and retries |
| P08, P09 | [Release CLI](../test_release.py), [paired gate](../backend/src/tests/test_readiness.py), [reviews](../backend/src/tests/test_routes_review.py) | Recheck a disputed result and review the correction process |
| P10 | [Endpoint](../backend/src/tests/test_endpoint.py), [model evaluation](../backend/src/tests/test_evaluation.py), [file parsing](../backend/src/tests/test_file_parser.py) | Exercise the selected model, speech and test-agent accounts |

## Trial release checklist

Record the source revision, deployment target, provider configuration names, rates, fixture IDs, run IDs and reviewer decision in a private release record. Never include raw credentials.

- [ ] Complete a clean installation and inspect all CI jobs, including provider-specific tests.
- [ ] Enable private access, reject invalid credentials and verify the operator boundary. Use separate workspaces for unrelated teams.
- [ ] Run at least one microphone conversation and one paired automated test. Exercise a real inbound number if telephony is in scope.
- [ ] Try early consent, interruption during confirmation, a corrected reference, conditional approval and a refusal. Verify exactly the expected record changes.
- [ ] Exercise the configured sandbox with a dropped response, conflicting version and worker restart. Reconcile uncertain writes against the original operation ID.
- [ ] Inspect application and provider logs with synthetic markers. Confirm recording consent, retention, export protection and deletion procedures.
- [ ] Measure p95 first audio, failure and disconnect rates, recognition errors and recovery under representative simultaneous calls. A controller exercise measures code execution only.
- [ ] Reconcile active components against actual charges. Review the impact model separately. Run quality and budget checks on matched suites.
- [ ] Restore a backup into an isolated instance and open historical reports. Confirm that saved prices and evidence still agree.

Any unresolved consent, duplicate-write, unauthorized access or misleading-confirmation finding should stop the trial until reviewed. The checklist requires operational sign-off outside the application.
