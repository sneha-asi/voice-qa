# Security and data boundaries

This project is intended for isolated evaluation with synthetic records. The deployment unit is one trusted workspace. It has no hosted tenant separation, role-based access model or automatic data expiration.

## Before connecting a provider

- Keep the default loopback binding. Use the [private access instructions](docs/OPERATIONS.md#private-access) and separate secrets for browser and automation. Serve any remote access through authenticated TLS infrastructure with a verified identity boundary. Do not expose the development profile publicly.
- Only the server should receive credentials. Keep the root `.env` private. Do not place secrets in `VITE_*` values, browser storage, exported JSON, CI artifacts or Git. Rotate credentials if exposed.
- Set provider spending limits and scope permissions to isolated fixtures. The optional advisor can request read tools. A microphone sandbox can perform a real mutation. Bind it to the exact test revision and implement authorization and idempotency at the service.
- Keep verification enabled for external TLS connections. Use a trusted certificate chain for private services.
- Treat uploaded documents, caller speech, tool outputs and retrieved passages as untrusted. Review rules and generated prompts before calling an external system.

## Data handling

The service stores transcripts, test references, tool arguments and outputs, usage, costs, review notes and optional audio. Browser speech, Optimize voice integrations and connected services may process audio externally. Review their data handling terms and obtain consent before recording. Use only synthetic data for demonstrations.

Routine application messages omit caller and agent speech excerpts and review note text in the updated simulation and review paths. Third-party SDKs, traces and exceptions can have independent logging behavior. Inspect the complete deployment with synthetic markers before accepting sensitive inputs. Apply local storage encryption, access controls, retention and deletion to database files, recordings, exports and backups.

For a suspected issue, stop affected calls, preserve the minimum redacted evidence, revoke exposed credentials and check unresolved writes. Share reproduction steps privately with the repository operator. Keep customer records and raw logs out of public discussions.
