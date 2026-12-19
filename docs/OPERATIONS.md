# Installation and operation

[Project](../README.md) · [Design](LLD.md) · [Checks](VERIFICATION.md) · [Security](../SECURITY.md)

Work from the extracted repository root. Use a private machine and synthetic test records. On Windows, use Docker Desktop with Linux containers, run commands in PowerShell and substitute `py -3` for `python3`.

## Local console

```sh
python3 scripts/doctor.py
python3 start.py
```

Python 3.10+ with SQLite is sufficient. The script prints a loopback URL and opens a browser. Use `python3 start.py --no-browser --port 8091` for a fixed port. Stop with Ctrl+C. The journal defaults to `.local/calls.sqlite3`. The standalone console and Docker workspace have separate histories. Browser speech availability and network use depend on the browser.

To review sample data with no server, open `demo/index.html` from disk. Choose **Compare recovery** and select the refund task. Test the interactive server when assessing persistence or input handling.

## Full workspace

Install Docker Engine and the Compose v2 plugin or Docker Desktop. Start the engine. The full app can run the scripted suite with no environment file. Internet access is required for a new build. Only the host-side diagnostic scripts require host Python.

```sh
python3 scripts/doctor.py --full
docker compose up --build -d --wait --wait-timeout 150 qa
docker compose ps
python3 scripts/smoke.py
```

Open [Task costs](http://127.0.0.1:8080/costs). The smoke test saves 20 synthetic runs and assumes default rates. Repeating it creates another agent. It does not reset the database or contact a voice service. To preserve a workspace with custom rates, exercise the UI manually or use a separate fresh installation with its own Compose project name and available port.

The default container runs migrations, serves the React app at the same origin as the API and uses the `qa-data` volume at `/app/data`. The macOS shortcut `Start Full Platform.command` starts both services. An unconfigured worker exits cleanly.

| Check | Success means | What to inspect on failure |
| --- | --- | --- |
| [Health](http://127.0.0.1:8080/health) | API process responds | Container status and port 8080 |
| [Readiness](http://127.0.0.1:8080/ready) | Critical database tables are readable and the rate input can be loaded | Migration output, mount permissions and valid rates |
| [Voice status](http://127.0.0.1:8080/realtime/status) | Lists missing settings and optional bindings | Compose environment and recreated containers |
| [API explorer](http://127.0.0.1:8080/docs) | HTTP schema is available | API access and protected-mode credentials |

## Configuration

Copy [.env.example](../.env.example) to `.env` in the project root **once**, preserving any existing file. On macOS or Linux use `cp -n .env.example .env`. On Windows use `if (!(Test-Path .env)) { Copy-Item .env.example .env }`. Edit the file locally. Ignore blank optional values. Recreate services with `docker compose up -d --build qa worker` after changes. A simple restart can keep old settings.

| Feature | Server settings | Additional requirement |
| --- | --- | --- |
| Static replay, standalone and scripted Studio | None | Synthetic records only |
| Model-assisted Optimize | `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` | A model account with access and quota. With both configured the model factory can fall back from Anthropic to OpenAI. |
| Local catalog voice in Optimize | Model settings plus `SARVAM_API_KEY` | Optional `AGENT_SPEAKER` and `CALLER_SPEAKER` |
| Live Agent studio | `LIVEKIT_URL`, `LIVEKIT_API_KEY`, `LIVEKIT_API_SECRET`, `DEEPGRAM_API_KEY` | WebSocket room URL, dispatch and speech permissions, active worker |
| Live advisor | `OPENAI_API_KEY` and optional `QA_CHAT_MODEL` | Read-only policy assistance. Without the advisor the controller uses local knowledge search. |
| Custom voice selection | `QA_VOICE`, `QA_CALLER_VOICE` | Supported English speech voices |
| Connected test agent | `QA_AGENT_URL`, optional `QA_AGENT_TOKEN`, `QA_AGENT_NAME`, `QA_AGENT_PROMPT`, `QA_AGENT_OPENING` | Compatible turn interface and model settings for the chosen QA flow |
| External catalog | `PROVIDER_API_BASE_URL`, `PROVIDER_WORKSPACE_ID`, `PROVIDER_API_KEY`, `PROVIDER_CALL_URL`, `PROVIDER_TOOLS_BASE_URL` | Matching catalog, voice configuration, tools and call APIs. Leave unset for built-in agents. |
| Sandbox | `QA_TOOL_URL`, `QA_TOOL_TOKEN`, `QA_TOOL_REVISION` | Compatible HTTPS service and explicit browser opt-in |
| Inbound SIP | `QA_SIP_TRUNK_ID`, `QA_SIP_REVISION` | Number, trunk, room routing and published version |

Optional Python extras in [pyproject.toml](../backend/pyproject.toml) cover indexing, diagnostics, tracing and local speech dependencies. Install and configure the associated services separately when using those paths. The base Docker image installs the main dependency set. Do not assume a service is connected because its name appears in Settings.

## Private access

The bundled UI supports a single trusted operator at `127.0.0.1` or `localhost`. The default development profile is for local synthetic demonstrations. To require private access, set these three fields in the root `.env`.

| Field | Value |
| --- | --- |
| `APP_ENV` | `production` |
| `QA_API_KEY` | A strong, random, server-side CLI key |
| `QA_WORKSPACE_PASSWORD` | A different random ASCII secret for the browser |

Generate each secret independently, for example with `python3 -c "import secrets; print(secrets.token_urlsafe(32))"` in a private terminal. Store them in a password manager. Run `python3 scripts/doctor.py --full`, recreate the containers and open the local app. Enter username `qa` and the workspace password in the browser's HTTP Basic prompt. The application assigns the authenticated workspace a fixed operator label. Close the private browser session to clear cached credentials.

The command-line scripts read `QA_API_KEY` from the shell environment. They do not parse the Compose file. Set the same key privately for the command session. Keep the key out of arguments, screenshots and frontend environment variables. Outside development, a missing server key yields 503 on application routes. Health probes remain accessible. The environment name alone cannot make the application ready for shared hosting.

## Live voice

1. In Agent studio, publish a version of Returns desk. Use the revision UUID from the smoke test or the `id` of the saved revision returned by `GET /studio/agents`. The logical agent ID and the revision UUID are different.
2. Configure the room and speech settings above. Run `python3 scripts/doctor.py --voice`. This checks configuration presence without opening a room or exposing values.
3. Run `docker compose up -d --build qa worker`. Check `docker compose ps -a` and `docker compose logs --tail 40 worker` privately. Wait for the named `qa-realtime` worker to register.
4. For a paid microphone test, select **One verified change**, leave sandbox and recording unchecked, grant microphone access and supply the four digits `2814`. Let the change prompt finish and say “Yes, please confirm.” Inspect the saved receipt and usage.
5. Select **Caller declines, no change** on a fresh call. Give the reference and say “No, keep it.” Require zero writes and a passing refusal result.
6. To create a release-ready test batch, run the paired command below. It starts **two simultaneous billable voice calls** using isolated test records. Replace uppercase placeholders with the corresponding saved UUIDs.

```sh
python3 check_voice.py REVISION_UUID --paired
python3 check_release.py BATCH_UUID --min-pass 1 --max-usd 4
```

For one standalone billable call use `python3 check_voice.py REVISION_UUID --calls 1 --parallel 1`. Independent calls support up to 20 total and eight concurrent. Only `--paired` creates a voice release batch. The paired command expects one authorized change and one correct refusal. The gate applies task-specific limits. A single success does not establish load capacity.

For a comparison use `python3 check_release.py CANDIDATE_UUID --baseline BASELINE_UUID --min-pass 0.60 --max-usd 4 --max-growth 0`. Set `--require-reconciled` when charges for both batches are complete. Release CLI exit codes are 0 allowed, 1 blocked and 2 invalid input, connection or response. A gate result records an assessment. It does not deploy software.

## Integration contracts

### Turn-based test endpoint

Configure one HTTPS POST endpoint, without credentials or a query string in the URL. Use isolated session state. The client sends optional bearer authorization and an `Idempotency-Key` of `session_id:turn_index`. The initial greeting is local. Caller turns start at zero.

```json
{"session_id":"fixture-17","turn_index":0,"message":"My reference is 2814."}
```

Example response with optional tool and cost data follows.

```json
{
  "message": "May I issue the requested refund?",
  "is_terminal": false,
  "tool_calls": [
    {"name":"lookup","arguments":{"reference":"2814"},"output":{"ok":true},"duration_ms":32}
  ],
  "usage":{"model_cost_usd":0.003}
}
```

The client accepts messages up to 3,000 characters and at most 32 tool events. It rejects redirects and oversized replies. The endpoint must provide all required evidence for its evaluation. Tool reports from a remote service do not establish an independent verified-change receipt.

### Sandbox record service

Bind one saved revision to an HTTPS POST endpoint. Each request carries bearer authentication, `action`, `revision_id`, `operation_id` and `reference`. Identifiers and values are strings. The service must enforce the revision, fixture identity, optimistic version check and deduplication. The following examples use a placeholder operation ID.

| Action | Additional request fields | Required success response |
| --- | --- | --- |
| `lookup` | None | `{"ok":true,"reference":"2814","value":"Refund pending","version":"1"}` |
| `apply` | `tool`, `expected`, `target`, `version` and the operation ID as `Idempotency-Key` | `{"ok":true}`. Save a receipt atomically with the record. |
| `read_back` | None | `{"ok":true,"reference":"2814","value":"Refund of 35 dollars issued","version":"2","operation_id":"OP","tool":"issue_refund"}` |

Return the actual operation ID instead of `OP`. A timeout or ambiguous acknowledgment requires checking the original read-back. Never retry an uncertain external mutation manually without reviewing the target system. Use a new synthetic fixture or restore its initial state before another test. Automated and SIP calls always use isolated records.

### Inbound calls

Map the test number to the inbound trunk and configure the room dispatch rule using [sip-rule.example.json](../sip-rule.example.json). Match the trunk ID and saved revision in the environment. Verify the SIP participant identity and the worker registration with a real inbound test. The handler accepts inbound calls only.

## Data, recovery and troubleshooting

- `docker compose down` preserves the named volume. Avoid volume deletion while any evidence is needed. For a consistent backup, stop both services, snapshot the volume including the database, rate file and audio, and rehearse restoring a copy in a separate environment.
- For 401, verify browser credentials or the CLI environment. For 409, refresh the version or invoice and review the current state. For 422, inspect the schema. For 429, wait for active sessions to finish. For 502 or stalled calls, check room dispatch and the worker. For 503, distinguish readiness, missing service configuration and missing voice settings.
- On a disconnected call, poll the job and inspect the record before retrying. A failed transport may occur after a successful remote write. Preserve the operation ID.
- If the app is inaccessible, check Docker, port 8080, package downloads and `docker compose logs --tail 50 qa`. Avoid sharing raw logs or rendered Compose configuration. For a browser-only fallback use the local console.
- Keep exported JSON, recordings and invoice files in protected storage outside the repository. Apply a deletion policy to originals, exports, provider copies and backups. No automatic retention scheduler is included.
