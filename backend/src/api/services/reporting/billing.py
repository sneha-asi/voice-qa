"""Invoice reconciliation overlays immutable usage. Every revision is a full set of component overrides."""

from copy import deepcopy
from decimal import Decimal, ROUND_HALF_UP
from typing import Literal
from collections import Counter
from uuid import UUID

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from api.costing import totals
from api.db.models import CostAdjustment, TestRunSession, BatchRun, ReviewCase, ReviewStatus

Component = Literal[
    "Speech to text", "Language model", "Model estimate", "Text to speech", "Telephony", "Tools", "Platform"
]


def rounded(value):
    return float(Decimal(str(value)).quantize(Decimal("0.00000001"), rounding=ROUND_HALF_UP))


class Adjustment(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    run_id: UUID
    version: int = Field(ge=0, strict=True)
    source: str = Field(min_length=1, max_length=160)
    amounts: dict[Component, Decimal]

    @field_validator("source")
    @classmethod
    def validate_source(cls, value):
        if any(ord(c) < 32 for c in value):
            raise ValueError("Use a single-line invoice reference")
        return value

    @field_validator("amounts")
    @classmethod
    def amounts_usd(cls, value):
        for amount in value.values():
            if not amount.is_finite() or not 0 <= amount <= 1_000_000 or amount.as_tuple().exponent < -8:
                raise ValueError("Supply nonnegative USD charges with at most eight decimal places")
        return value


class ImportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    preview: bool = True
    changes: list[Adjustment] = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def unique_runs(self):
        if len({x.run_id for x in self.changes}) != len(self.changes):
            raise ValueError("Combine all charges for each run into one row")
        return self


def overlay(summary, adjustment):
    if not adjustment or not (summary or {}).get("economics"):
        return summary
    out = deepcopy(summary)
    e = out["economics"]
    e["billing"] = {
        "version": adjustment.version,
        "source": adjustment.source,
        "amounts": adjustment.amounts,
        "original_agent_usd": e["agent_usd"],
        "original_total_usd": e["total_usd"],
    }
    changed = adjustment.amounts
    pending = []
    for line in e["ledger"]:
        key = line["component"]
        if key not in changed:
            if line["usd"] or line["quantity"]:
                pending.append(key)
            continue
        old = Decimal(str(line["usd"]))
        portion = Decimal(str(line.get("waste_share", 0)))
        if "waste_share" not in line and old:
            portion = Decimal(str(line["waste_usd"])) / old
        if e["passed"] is False:
            portion = Decimal(1)
        new = Decimal(str(changed[key]))
        line.update(
            usd=rounded(new),
            waste_usd=rounded(new * portion),
            original_usd=float(old),
            charge_source="invoice",
        )
    e["agent_usd"] = rounded(sum(Decimal(str(l["usd"])) for l in e["ledger"]))
    e["waste_usd"] = rounded(sum(Decimal(str(l["waste_usd"])) for l in e["ledger"]))
    e["total_usd"] = rounded(Decimal(str(e["agent_usd"])) + Decimal(str(e["failure_usd"])))
    e["billing"]["remaining"] = pending
    e["pricing_status"] = ("partial" if pending else "reconciled") if changed else "estimated"
    e["estimated"] = e["pricing_status"] != "reconciled" or bool(e["failure_usd"])
    return out


async def adjustments(db, keys):
    result = {}
    ids = list(keys)
    for start in range(0, len(ids), 400):
        query = (
            select(CostAdjustment)
            .where(CostAdjustment.run_id.in_(ids[start : start + 400]))
            .order_by(CostAdjustment.version.desc())
        )
        for row in await db.scalars(query):
            result.setdefault(row.run_id, row)
    return result


async def adjusted(db, run):
    if not (run.cost_summary or {}).get("economics"):
        return run.cost_summary
    return overlay(run.cost_summary, (await adjustments(db, [run.id])).get(run.id))


async def reconcile(db, body, user):
    indexed = {str(c.run_id): c for c in body.changes}
    runs = {
        r.id: r for r in await db.scalars(select(TestRunSession).where(TestRunSession.id.in_(indexed.keys())))
    }
    previous = await adjustments(db, indexed)
    results = []
    pending = []
    for key, change in indexed.items():
        run = runs.get(key)
        if not run or not run.completed_at or not (run.cost_summary or {}).get("economics"):
            raise HTTPException(422, "No completed priced run for " + key)
        before = previous.get(key)
        if (before.version if before else 0) != change.version:
            raise HTTPException(409, "Refresh the ledger. A newer revision exists for " + key)
        amounts = {k: rounded(v) for k, v in change.amounts.items()}
        original = run.cost_summary["economics"]
        if set(amounts) - {r["component"] for r in original["ledger"]}:
            raise HTTPException(422, "Unknown component for " + key)
        if not before and not amounts:
            raise HTTPException(422, "No charges provided for " + key)
        item = CostAdjustment(
            run_id=key, version=change.version + 1, source=change.source, amounts=amounts, created_by=user
        )
        updated = overlay(run.cost_summary, item)["economics"]
        results.append(
            dict(
                run_id=key,
                before=overlay(run.cost_summary, before)["economics"]["total_usd"],
                after=updated["total_usd"],
                pricing=updated["pricing_status"],
                version=item.version,
            )
        )
        pending.append(item)
    if not body.preview:
        try:
            db.add_all(pending)
            await db.flush()
        except IntegrityError as exc:
            await db.rollback()
            raise HTTPException(409, "Concurrent adjustment. Refresh the ledger.") from exc
    return dict(preview=body.preview, rows=results)


class Policy(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    batch_id: UUID
    baseline_id: UUID | None = None
    min_pass_rate: float = Field(default=0.80, ge=0, le=1)
    max_per_success_usd: float = Field(ge=0, le=1000000)
    max_increase_pct: float = Field(default=0, ge=0, le=1000000)
    block_false_confirmations: bool = True
    require_reconciled: bool = False


async def gate(db, policy):
    reasons = []

    async def load(key, title):
        batch = await db.get(BatchRun, str(key))
        if not batch:
            raise HTTPException(404, title + " suite not found")
        runs = (await db.scalars(select(TestRunSession).where(TestRunSession.batch_run_id == str(key)))).all()
        changes = await adjustments(db, [r.id for r in runs])
        disputed = await db.scalar(
            select(ReviewCase.id).join(TestRunSession, TestRunSession.id == ReviewCase.session_id)
            .where(TestRunSession.batch_run_id == str(key), ReviewCase.status == ReviewStatus.overridden)
            .limit(1)
        )
        if disputed:
            reasons.append(title + " suite has a disputed verdict. Resolve with a new run.")
        records = []
        for r in runs:
            e = (overlay(r.cost_summary, changes.get(r.id)) or {}).get("economics")
            if r.agent_config_type == "realtime":
                usage = (r.cost_summary or {}).get("agent") or {}
                if usage.get("transport_error") or (r.cost_summary or {}).get("failure"):
                    reasons.append(title + " voice transport failed for " + r.id)
                if usage.get("missing_usage") and (e or {}).get("pricing_status") != "reconciled":
                    reasons.append(title + " voice model usage is incomplete for " + r.id)
            if r.completed_at and e and e.get("passed") is not None:
                records.append(dict(**e, case=r.test_case_id, run_id=r.id))
        if not records or len(records) != len(runs) or len(records) != batch.total_runs:
            reasons.append(title + " suite is incomplete, ungraded or missing prices")
        if policy.require_reconciled and any(x.get("pricing_status") != "reconciled" for x in records):
            reasons.append(title + " suite includes unreconciled provider spend")
        return records

    rows = await load(policy.batch_id, "Current")
    before = await load(policy.baseline_id, "Baseline") if policy.baseline_id else []
    regressions = []
    if policy.baseline_id:
        if policy.baseline_id == policy.batch_id:
            reasons.append("Choose two different suites")

        def scope(group):
            return Counter((row["agent"], row["task"], row["mode"], row["case"]) for row in group)

        if scope(rows) != scope(before):
            reasons.append("Suites have different agents, modes, tasks or cases")
        else:
            wins = Counter(r["case"] for r in rows if r["passed"])
            previous_wins = Counter(r["case"] for r in before if r["passed"])
            losses = previous_wins - wins
            regressions = [x["run_id"] for x in rows if not x["passed"] and losses[x["case"]]]
            if regressions:
                reasons.append("Previously passing test cases regressed")
    if any(x.get("rate_fallback") and x.get("pricing_status") != "reconciled" for x in rows + before):
        reasons.append("Fallback rates used without confirmed charges")
    false = [x["run_id"] for x in rows if (x.get("proof") or {}).get("false_confirmation")]
    if false and policy.block_false_confirmations:
        reasons.append("False confirmation detected")
    groups = []
    for task in sorted({x["task"] for x in rows}):
        a = totals([r for r in rows if r["task"] == task])
        b = totals([r for r in before if r["task"] == task]) if before else None
        cost = a["per_success_usd"]
        if cost is None:
            reasons.append(task + " has zero successful outcomes")
        elif cost > policy.max_per_success_usd:
            reasons.append(task + " exceeds the cost ceiling")
        if a["passed"] / a["attempts"] < policy.min_pass_rate:
            reasons.append(task + " is below the pass floor")
        if b and b["attempts"]:
            if a["passed"] * b["attempts"] < b["passed"] * a["attempts"]:
                reasons.append(task + " pass rate regressed")
            old = b["per_success_usd"]
            if (
                old is not None
                and cost is not None
                and Decimal(str(cost)) * 100
                > Decimal(str(old)) * (100 + Decimal(str(policy.max_increase_pct)))
            ):
                reasons.append(task + " exceeds allowed cost growth")
        groups.append(dict(task=task, current=a, baseline=b))
    return dict(
        allowed=not reasons,
        reasons=reasons,
        tasks=groups,
        false_confirmations=false,
        regressions=regressions,
        summary=totals(rows),
        policy=policy.model_dump(mode="json"),
    )
