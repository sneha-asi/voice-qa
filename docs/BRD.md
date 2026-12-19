# Business requirements · Voice QA

[Project](../README.md) / Business / [Product](PRD.md) / [Engineering](LLD.md)

**Decision owner** — the service owner responsible for customer outcomes and agent spend

**Scope** — private evaluation of a voice workflow before a release

**Evidence** — recorded test artifacts, configurable rates, human decisions and supplied invoice lines

## 1. Decision to support

A support team can reduce average call duration by transferring harder calls or declaring success too early. Both behaviors may improve a dashboard while increasing the work customers and staff must repeat. The release owner needs to answer three questions together.

1. Did the agent perform the intended action with consent?
2. What did all the attempts cost, including failed attempts and human follow-up?
3. Against the same tests, which changes are safe and economical enough to release?

Voice QA produces evidence for that decision. The team retains responsibility for the release, the rate card and the operating policy.

## 2. Buyers, users and responsibilities

| Role | Decision | Evidence required |
| --- | --- | --- |
| Service owner | Which version to trial and how much it may cost | Comparable cases, completed actions, failure burden and a release recommendation |
| QA lead | Whether the suite covers harmful failures | Goals, scenario list, disputed cases and regression history |
| Voice engineer | Whether to change the prompt, retry logic or tool integration | Ordered turns, tool results, timing, interruption and record evidence |
| Operations reviewer | Whether a handoff or refusal was handled correctly | Intent, consent, expected record and recorded outcome |
| Finance analyst | Whether an estimate supports a business case | Units, source rates, manual invoice revisions, exclusions and sensitivity |
| Deployment owner | Whether a test environment can handle the data and workload | Installation checks, provider permissions, access policy and recovery evidence |

These are business responsibilities. The packaged application uses a single operator workspace and does not implement separate access roles.

## 3. Business requirements and acceptance evidence

| ID | Need | Evidence for acceptance | Product |
| --- | --- | --- | --- |
| B01 | Reproduce a release decision without customer data or paid services | Run a fixed baseline and candidate from a blank installation. Recover both reports after the run. | P01–P03 |
| B02 | Distinguish a business outcome from a spoken assurance | A fabricated acknowledgment fails. A lost reply can be recovered through a matching record. A refusal cannot inflate completed-change counts. | P03–P05 |
| B03 | Explain the full cost of a successful task | An analyst can reproduce totals from individual ledger lines, including failed attempts, and identify assumptions. | P06–P07 |
| B04 | Prevent apparent savings from hiding degraded service | A lower spend cannot clear the default release check after a false confirmation or regression. The decision names its reasons. | P08–P09 |
| B05 | Connect a team's test agent and voice environment | The operator can configure credentials externally and identify which routes require a compatible sandbox or telephone service. | P04, P10 |
| B06 | Make review and cost revisions accountable | The original estimate and evaluation remain available. A disputed suite is blocked. The next charge revision cannot silently overwrite a newer one. | P07–P09 |
| B07 | Enable reproducible handoff | A new operator can follow documented commands, inspect health, run an acceptance test and stop the installation without deleting the data. | P01, P11 |

## 4. Measurement policy

Define the unit of work before selecting a metric. Compare two versions only for the same task, channel, test population and business assumptions. Keep safety results visible next to cost. Each business impact amount is a policy input.

| Metric | Numerator | Denominator | Interpretation |
| --- | --- | --- | --- |
| QA pass rate | Passed graded cases | All graded cases | Includes safe refusals when the requested goal was to decline |
| Verified change rate | QA passes with a verified single change | Graded cases explicitly requesting change | Excludes refusal scenarios and unverified external outcomes |
| Cost per QA pass | Agent spend and impact on graded attempts | QA passes | Cost to meet the suite's full success criteria |
| Cost per verified change | Agent spend and impact across graded change attempts | Verified changes | Unit economics of completing the requested operation |
| Reconciliation coverage | Graded calls with full charge coverage | Graded calls | Coverage of supplied amounts, without independent invoice authentication |
| Waste estimate | Attributed agent spend on failed or repeated effort | Agent spend, if shown as a share | A diagnostic subset already included in spend |

A zero denominator means unavailable. Ungraded spend and missing prices must remain visible outside the graded ratio. A release check blocks incomplete batches. A manual impact estimate remains an assumption after provider spend is reconciled. Test caller charges, QA models and operating staff costs beyond the configured impact are outside agent spend.

## 5. Worked release decision

The returns desk experiment contains eight attempted refunds and two refusal tests per version. One policy trusts acknowledgments. The other verifies the record and retries a known pre-write timeout once.

| Input or outcome | Baseline | Candidate |
| --- | ---: | ---: |
| Verified refunds | 3 | 5 |
| Successful refusal tests | 2 | 2 |
| Handoffs | 4 | 3 |
| Agent spend on refund attempts | $0.28649909 | $0.32051109 |
| Cost per verified refund at $0 handoff cost | $0.0955 | $0.0641 |
| Cost per verified refund at $5 handoff cost | $6.76 | $3.06 |
| Cost per verified refund at $10 handoff cost | $13.43 | $6.06 |

At $5, the candidate calculation is `($0.32051109 + 3 × $5) ÷ 5 = $3.064102218`. Model the same ten-case mix when comparing QA passes. Changing the denominator to seven while retaining the change-only numerator would mix populations.

**Recommendation for the sample** — advance the candidate to supervised testing. The candidate still fails the outage, conflict and false acknowledgment cases. Inspect each result and the handoff path. The 60% per-task floor and $4 ceiling in the smoke test illustrate a policy. Their suitability for customer traffic has not been established.

## 6. Trial and decision rights

| Stage | Owner | Evidence needed to advance |
| --- | --- | --- |
| Reproducibility | Engineering | Fresh build, no-key suite, verified stored evidence and repeatable release check |
| Controlled voice trial | QA | Synthetic microphone and automated calls, matched receipts, negative consent checks, interruptions and worker loss |
| Cost validation | Finance | Agreed rate units, handoff model, matched provider amounts and a documented explanation of variances |
| Deployment decision | Service and deployment owners | Representative case mix, approved limits, independent review of false passes, capacity results and retention controls |

Before projecting savings, measure representative arrival volumes, task mix and follow-up cost over a fixed period. Estimate spend as the sum of **attempt volume × observed cost per attempt** for each task and channel. Recalculate verified outcomes separately. This avoids multiplying attempts by a cost whose denominator is completions. No revenue, adoption or savings forecast is assumed.

## 7. Constraints and open decisions

- An external test agent may report a successful tool without independent proof. Require a matching system-of-record check before counting it as a verified change.
- The default workload is intentionally fault-heavy. The service owner must select realistic frequencies and set a minimum sample size.
- A controlled trial needs a named approver for recordings, storage duration and deletion. A hosted multi-tenant product also needs separate identity, authorization and customer-specific secret management.
- Automated production monitoring, outgoing telephone campaigns, provider invoice ingestion and deployment automation are outside the delivered decision flow.

[Review the product acceptance criteria](PRD.md) · [Reproduce the experiment](VERIFICATION.md)
