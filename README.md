# Voice QA

**Find out what a voice agent spends to complete a task correctly.** Test the same conversation across versions, inspect what changed in the underlying record, and decide whether improved quality justifies the cost.

[Business requirements](docs/BRD.md) · [Product requirements](docs/PRD.md) · [Low-level design](docs/LLD.md) · [Operator guide](docs/OPERATIONS.md) · [Verification](docs/VERIFICATION.md)

## Try the refund experiment

Choose the setup that fits your review. Run commands from this directory. On Windows use `py -3` in place of `python3`.

| Experience | Requirements | How to open |
| --- | --- | --- |
| Sample replay | Browser only | Open [demo/index.html](demo/index.html) from the extracted folder. It uses prerecorded **data** and browser speech where supported. |
| Standalone console | Python 3.10+ with SQLite | Run `python3 start.py`. A browser opens on a local port. macOS also has `Start Voice QA.command`. |
| Full workspace | Docker Engine with Compose v2 and internet for the first build | Run `docker compose up --build -d qa`. Open [Task costs](http://127.0.0.1:8080/costs) once ready. |
| Live conversations | Full workspace and provider credentials | Follow [Live voice setup](docs/OPERATIONS.md#live-voice). Live calls incur provider charges. |

The first three paths need no API keys. The standalone console has its own journal. The full workspace includes Agent studio, Optimize, evaluation, review, cost reporting and release checks.

In the standalone console, choose **Compare recovery → Issue refund**. Open **Success response without a write**, then **Write succeeded, reply lost**. Compare the record, spoken confirmation and charge for each attempt.

| Default synthetic workload | Baseline | Verify and retry once |
| --- | ---: | ---: |
| QA passes, including two correct refusals | 5 / 10 | 7 / 10 |
| Verified changes | 3 / 8 | 5 / 8 |
| Agent spend across the eight change attempts | $0.2865 | $0.3205 |
| Modeled cost per verified change | $6.76 | $3.06 |
| Modeled cost per QA pass | $4.07 | $2.20 |

Both policies face the same ten scripted cases. The second spends slightly more on the agent, completes two additional refunds and avoids one handoff. The numbers assume **$5 per handoff**. Replace illustrative rates with your own before making financial decisions.

## Run the full acceptance check

With Python 3.10+ and a running Docker engine, use a **fresh workspace with default rates**.

```sh
python3 scripts/doctor.py --full
docker compose up --build -d --wait --wait-timeout 150 qa
python3 scripts/smoke.py
```

The smoke test saves one synthetic agent, two revisions and 20 calls. It verifies stored reports and blocks the unsafe baseline. It prints the candidate, baseline and revision IDs. The candidate clears the example thresholds despite three failing cases. Inspect those failures before selecting real thresholds.

- [Agent studio](http://127.0.0.1:8080/studio) lets you publish versions, run a suite or try a call.
- [Task costs](http://127.0.0.1:8080/costs) shows estimates, adjustments, task comparisons and release decisions.
- [Review](http://127.0.0.1:8080/review) holds failed or uncertain cases for investigation.
- [API explorer](http://127.0.0.1:8080/docs) contains the generated HTTP contracts.

Stop with `docker compose down`. Data stays in the named volume. For troubleshooting, configuration, sandbox contracts and live tests, see the [operator guide](docs/OPERATIONS.md).

## Scope and safety

This release targets **one trusted workspace per installation**. Docker binds the web service to loopback. Default development mode permits local access without a password. Use synthetic fixtures, keep secrets in the ignored root `.env` and enable [private access](docs/OPERATIONS.md#private-access) before handling sensitive test material. Audio recording is opt-in for studio calls. The local database contains transcripts, tool inputs, evidence and review notes.

Production use requires separate validation of live providers, load, retention and access controls. See [security boundaries](SECURITY.md) and [what has been tested](docs/VERIFICATION.md). No public deployment or shared tenant access is implied.

## Repository guide

| Directory | Purpose |
| --- | --- |
| [backend/src/api](backend/src/api) | FastAPI, SQLAlchemy, workflow engine, real-time worker, evaluation and pricing |
| [backend/alembic](backend/alembic) | Database migrations |
| [frontend/src](frontend/src) | React and TypeScript workspace |
| [demo](demo) | Static replay, browser console and fixture generator |
| [scripts](scripts) | Local prerequisite and HTTP acceptance checks |
| [docs](docs) | Business, product, engineering and operations references |

For a change, start with [contributing](CONTRIBUTING.md). [GitHub Actions](.github/workflows/ci.yml) defines console, frontend, backend and container checks without customer credentials.
