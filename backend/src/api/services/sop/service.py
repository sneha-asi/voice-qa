"""SOPService — SOP Upload + Gap Analysis (S4.2.2, F-SOP)."""
from __future__ import annotations

import json
import logging
import re

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from api.db.models import ConversationTurn, SOPDocument
from api.llm.interfaces import LLMInterface, LLMMessage
from api.schemas.sop import ApplySOPResponse, GapReport, SOPCallReport

logger = logging.getLogger(__name__)

# Right-sized token budgets (S2.2.2 discipline): parsing emits a section tree,
# gap analysis emits a per-requirement verdict tree — both modest.
# Real SOPs have many sections/requirements; the gap + call reports echo every
# requirement back with evidence + recommendation, so the response is large.
# These are sized for real documents (a too-small budget truncates the JSON
# mid-stream and the report comes back empty).
_PARSE_MAX_TOKENS = 4000
_GAP_MAX_TOKENS = 8000
_CALL_MAX_TOKENS = 8000
_APPLY_MAX_TOKENS = 6000  # rewriting a full system prompt can be long

_VALID_STATUSES = {"covered", "partial", "gap"}
_VALID_CALL_STATUSES = {"followed", "violated", "not_applicable"}


PARSE_SYSTEM_PROMPT = """You are an operations analyst. You break a Standard Operating Procedure (SOP) for a customer-service agent into a clean, structured checklist.

Given the raw SOP text, split it into logical sections. For each section, extract the atomic, testable requirements it places on the agent. A requirement is a single thing the agent MUST do — phrase each one as "Agent must ...". Split compound instructions into separate requirements.

## Output Format
Return ONLY a JSON array of sections (no markdown, no commentary):
[
  {
    "id": "s1",
    "title": "<short section heading>",
    "content": "<1-2 sentence summary of the section>",
    "requirements": [
      "Agent must ...",
      "Agent must ..."
    ]
  }
]

Rules:
- Use sequential ids: s1, s2, s3, ...
- Every requirement is a single sentence starting with "Agent must".
- Do not invent requirements that are not in the SOP.
- If the SOP is short, a single section is fine."""


GENERATE_SYSTEM_PROMPT = """You are an operations expert who writes Standard Operating Procedures (SOPs) for customer-service agents.

You are given an agent's role / system prompt. Infer the agent's domain and purpose, then draft the SOP that a HIGH-QUALITY agent in this role should follow — best-practice procedures for this kind of work, not just a restatement of the prompt. Include the steps a good agent must take even if the prompt omits them (identity verification, confirming details before actions, handling exceptions, proper closure), so the SOP is a meaningful standard to measure against.

Split the SOP into logical sections. For each section, list atomic, testable requirements phrased as "Agent must ...".

## Output Format
Return ONLY a JSON array of sections (no markdown, no commentary):
[
  {
    "id": "s1",
    "title": "<short section heading>",
    "content": "<1-2 sentence summary>",
    "requirements": ["Agent must ...", "Agent must ..."]
  }
]

Rules:
- Sequential ids: s1, s2, ...
- Every requirement is a single sentence starting with "Agent must".
- Ground the SOP in the agent's actual domain; do not invent an unrelated process."""


GAP_SYSTEM_PROMPT = """You are a QA analyst comparing an agent's system prompt against the requirements of its Standard Operating Procedure (SOP).

You are given:
1. The SOP requirements, grouped by section.
2. The agent's current system prompt.

For EACH requirement, decide whether the prompt covers it:
- "covered": the prompt clearly instructs the agent to do this.
- "partial": the prompt touches on it but is vague, incomplete, or conditional.
- "gap": the prompt does not address this requirement at all.

## Output Format
Return ONLY this JSON object (no markdown, no commentary):
{
  "sections": [
    {
      "section_title": "<section title from the SOP>",
      "requirements": [
        {
          "requirement": "<the exact requirement text>",
          "status": "covered" | "partial" | "gap",
          "prompt_evidence": "<quote/paraphrase from the prompt, or null if a gap>",
          "recommendation": "<concrete prompt edit to close the gap, or null if covered>"
        }
      ]
    }
  ]
}

Rules:
- Echo every requirement back exactly once, under its section.
- status must be one of: covered, partial, gap.
- For a gap, prompt_evidence is null and recommendation is a copy-paste-ready instruction.
- For covered, recommendation is null."""


CALL_SYSTEM_PROMPT = """You are a QA analyst auditing a recorded customer-service call against the agent's Standard Operating Procedure (SOP).

You are given:
1. The SOP requirements, grouped by section.
2. The full transcript of one call (user and agent turns, numbered).

For EACH requirement, decide what the agent ACTUALLY did on this call:
- "followed": the agent did this, evidenced by a specific turn.
- "violated": this requirement applied to this call, but the agent failed to do it (or did it wrong).
- "not_applicable": this requirement was irrelevant to THIS call's situation (e.g. the SOP covers many scenarios and this call only involved one). Do NOT penalise the agent for steps the call never required.

## Output Format
Return ONLY this JSON object (no markdown, no commentary):
{
  "sections": [
    {
      "section_title": "<section title from the SOP>",
      "requirements": [
        {
          "requirement": "<the exact requirement text>",
          "status": "followed" | "violated" | "not_applicable",
          "evidence": "<turn reference like 'turn 4', or null if not_applicable>",
          "reasoning": "<one sentence explaining the verdict>"
        }
      ]
    }
  ]
}

Rules:
- Echo every requirement back exactly once, under its section.
- status must be one of: followed, violated, not_applicable.
- Be strict: if the agent skipped a step that clearly applied, mark it "violated", not "not_applicable".
- evidence must point to the turn that proves the verdict (null only for not_applicable)."""


APPLY_SYSTEM_PROMPT = """You are a senior prompt engineer for production conversational agents.

You are given:
1. The agent's CURRENT system prompt.
2. The agent's Standard Operating Procedure (SOP) requirements, grouped by section.

Rewrite the system prompt so the agent EXPLICITLY follows every SOP requirement. This is how the agent gets "trained" on the SOP — by baking the rules into its instructions.

Hard rules:
- PRESERVE the agent's existing persona, tone, capabilities, tools, variables, and formatting. Do not delete anything it already does well.
- ADD the missing SOP rules in a clear, organized way — prefer a dedicated "## Procedures" or "## Policies" section with concrete, imperative instructions.
- Keep instructions specific and verbatim-usable (e.g. "Always confirm the order number before issuing any credit").
- Do not invent rules that are not in the SOP.
- The result must be a complete, ready-to-use system prompt (not a diff, not commentary).

## Output Format
Return ONLY this JSON object (no markdown fences, no commentary):
{
  "revised_prompt": "<the full revised system prompt>",
  "changes": ["<short bullet of what you added/changed>", "..."]
}"""


class SOPNotFoundError(Exception):
    """Raised when gap analysis is requested for an agent that has no SOP."""

    def __init__(self, agent_id: str) -> None:
        self.agent_id = agent_id
        super().__init__(f"No SOP found for agent_id={agent_id!r}")


class RunTranscriptNotFoundError(Exception):
    """Raised when call analysis is requested for a run with no stored turns."""

    def __init__(self, run_id: str) -> None:
        self.run_id = run_id
        super().__init__(f"No transcript found for run_id={run_id!r}")


class SOPService:
    """Upload, fetch, and gap-analyze Standard Operating Procedures."""

    def __init__(self, db: AsyncSession, llm: LLMInterface) -> None:
        self._db = db
        self._llm = llm

    # ── Upload ────────────────────────────────────────────────────────────────
    async def upload(self, agent_id: str, title: str, content: str) -> SOPDocument:
        """Store the raw SOP, then parse it into sections of requirements.

        The raw text is the source of truth and is persisted first, so an SOP
        survives even if parsing fails (in which case ``sections`` is ``[]``).
        """
        doc = SOPDocument(agent_id=agent_id, title=title, raw_content=content)
        self._db.add(doc)
        await self._db.flush()

        doc.sections = await self._parse_sections(title, content)
        await self._db.flush()
        return doc

    # ── Generate (no-SOP path) ──────────────────────────────────────────────────
    async def generate_sop(self, agent_id: str, agent_prompt: str, title: str | None = None) -> SOPDocument:
        """Draft an SOP from the agent's prompt and store it like an uploaded one.

        For users who don't have a written SOP: the LLM drafts a best-practice
        SOP for the agent's inferred domain. It's persisted as a normal
        SOPDocument so Analyze/Apply/Check work on it unchanged. Always creates
        a row (with non-empty raw_content) even if parsing yields no sections.
        """
        doc_title = (title or "Generated SOP").strip() or "Generated SOP"
        sections = await self._generate_sections(agent_prompt or "")
        raw = self._render_sop_text(doc_title, sections)

        doc = SOPDocument(agent_id=agent_id, title=doc_title, raw_content=raw)
        self._db.add(doc)
        await self._db.flush()
        doc.sections = sections
        await self._db.flush()
        return doc

    async def _generate_sections(self, agent_prompt: str) -> list[dict]:
        """LLM-draft SOP sections from the agent's role/system prompt."""
        messages = [
            LLMMessage(role="system", content=GENERATE_SYSTEM_PROMPT),
            LLMMessage(role="user", content=f"## Agent System Prompt\n{agent_prompt[:8000]}"),
        ]
        response = await self._llm.generate(
            messages=messages, temperature=0.0, max_tokens=_PARSE_MAX_TOKENS
        )
        return self._normalize_sections(self._loads(response.content))

    @staticmethod
    def _render_sop_text(title: str, sections: list[dict]) -> str:
        """Render parsed sections into readable SOP text for raw_content.

        raw_content is NOT NULL, so this always returns a non-empty string.
        """
        lines = [title, ""]
        for s in sections:
            lines.append(f"## {s.get('title', '')}".rstrip())
            if s.get("content"):
                lines.append(str(s["content"]))
            for req in s.get("requirements", []):
                lines.append(f"- {req}")
            lines.append("")
        text = "\n".join(lines).strip()
        return text or f"{title}\n\n(No sections were generated — edit or re-upload.)"

    # ── Read ──────────────────────────────────────────────────────────────────
    async def get_sop(self, agent_id: str) -> SOPDocument | None:
        """Return the most-recently-created SOP for an agent, or None."""
        result = await self._db.execute(
            select(SOPDocument)
            .where(SOPDocument.agent_id == agent_id)
            .order_by(SOPDocument.created_at.desc())
            .limit(1)
        )
        return result.scalar_one_or_none()

    # ── Gap analysis ────────────────────────────────────────────────────────────
    async def analyze_gaps(self, agent_id: str, agent_prompt: str | None) -> dict:
        """Compare the agent's prompt against its latest SOP.

        Raises ``SOPNotFoundError`` if the agent has no SOP. Returns a coverage
        report (matches the ``GapReport`` schema).
        """
        sop = await self.get_sop(agent_id)
        if sop is None:
            raise SOPNotFoundError(agent_id)

        sections = sop.sections or []
        gap_sections = await self._analyze(sections, agent_prompt or "")
        return self._build_report(agent_id, sop.title, gap_sections)

    # ── Call adherence (behavior, not just prompt) ──────────────────────────────
    async def analyze_call(self, agent_id: str, run_id: str) -> dict:
        """Score one run's actual transcript against the agent's latest SOP.

        Raises ``SOPNotFoundError`` if the agent has no SOP, or
        ``RunTranscriptNotFoundError`` if the run has no stored turns. Returns
        an adherence report (matches the ``SOPCallReport`` schema).
        """
        sop = await self.get_sop(agent_id)
        if sop is None:
            raise SOPNotFoundError(agent_id)

        result = await self._db.execute(
            select(ConversationTurn)
            .where(ConversationTurn.session_id == run_id)
            .order_by(ConversationTurn.turn_index)
        )
        turns = result.scalars().all()
        if not turns:
            raise RunTranscriptNotFoundError(run_id)

        sections = sop.sections or []
        transcript = self._format_transcript(turns)
        call_sections = await self._analyze_call(sections, transcript)
        return self._build_call_report(agent_id, run_id, sop.title, call_sections)

    @staticmethod
    def _format_transcript(turns) -> str:
        """Render ordered turns as 'turn N [role]: message' lines for the judge."""
        lines: list[str] = []
        for t in turns:
            role = t.role.value if hasattr(t.role, "value") else str(t.role)
            lines.append(f"turn {t.turn_index} [{role}]: {t.message}")
        return "\n".join(lines)

    async def _analyze_call(self, sections: list[dict], transcript: str) -> list[dict]:
        """LLM-judge each requirement against the actual call transcript."""
        outline = [
            {
                "section_title": s.get("title", ""),
                "requirements": s.get("requirements", []),
            }
            for s in sections
        ]
        messages = [
            LLMMessage(role="system", content=CALL_SYSTEM_PROMPT),
            LLMMessage(
                role="user",
                content=(
                    f"## SOP Requirements\n{json.dumps(outline, indent=2)}\n\n"
                    f"## Call Transcript\n{transcript[:12000]}"
                ),
            ),
        ]
        response = await self._llm.generate(
            messages=messages, temperature=0.0, max_tokens=_CALL_MAX_TOKENS
        )
        parsed = self._loads(response.content)
        if not isinstance(parsed, dict):
            return []
        result = parsed.get("sections", [])
        return result if isinstance(result, list) else []

    def _build_call_report(self, agent_id: str, run_id: str, sop_title: str, call_sections: list[dict]) -> dict:
        """Count followed/violated/not_applicable and assemble an SOPCallReport.

        not_applicable is excluded from the denominator so a single-scenario
        call isn't penalised for SOP steps it never needed.
        """
        followed = violated = not_applicable = 0
        out_sections: list[dict] = []

        for sec in call_sections:
            if not isinstance(sec, dict):
                continue
            out_reqs: list[dict] = []
            for req in sec.get("requirements", []):
                if not isinstance(req, dict):
                    continue
                status = req.get("status")
                if status not in _VALID_CALL_STATUSES:
                    status = "violated"  # unknown/invalid verdict is conservatively a violation
                if status == "followed":
                    followed += 1
                elif status == "not_applicable":
                    not_applicable += 1
                else:
                    violated += 1
                out_reqs.append({
                    "requirement": str(req.get("requirement", "")),
                    "status": status,
                    "evidence": req.get("evidence"),
                    "reasoning": req.get("reasoning"),
                })
            out_sections.append({
                "section_title": str(sec.get("section_title", "")),
                "requirements": out_reqs,
            })

        applicable = followed + violated
        adherence = round(followed / applicable, 4) if applicable else 0.0

        report = {
            "agent_id": agent_id,
            "run_id": run_id,
            "sop_title": sop_title,
            "total_applicable": applicable,
            "followed": followed,
            "violated": violated,
            "not_applicable": not_applicable,
            "adherence_percentage": adherence,
            "sections": out_sections,
        }
        return SOPCallReport(**report).model_dump()

    # ── Apply SOP to prompt (bake the rules in) ─────────────────────────────────
    async def apply_to_prompt(self, agent_id: str, current_prompt: str) -> dict:
        """Rewrite the agent's prompt so it explicitly follows the SOP.

        Raises ``SOPNotFoundError`` if the agent has no SOP. The caller reviews
        the returned ``revised_prompt`` before saving — this never persists the
        change. On any LLM/parse failure the ORIGINAL prompt is returned
        unchanged (never blank out the user's work).
        """
        sop = await self.get_sop(agent_id)
        if sop is None:
            raise SOPNotFoundError(agent_id)

        sections = sop.sections or []
        revised, changes = await self._apply(sections, current_prompt or "")
        return ApplySOPResponse(
            agent_id=agent_id,
            sop_title=sop.title,
            # Defensive: never hand back an empty prompt — fall back to the original.
            revised_prompt=revised or current_prompt,
            changes=changes,
        ).model_dump()

    async def _apply(self, sections: list[dict], current_prompt: str) -> tuple[str, list[str]]:
        """LLM-rewrite the prompt to incorporate the SOP. Returns (prompt, changes).

        Returns ("", []) on parse failure so the caller falls back to the
        original prompt.
        """
        outline = [
            {
                "section_title": s.get("title", ""),
                "requirements": s.get("requirements", []),
            }
            for s in sections
        ]
        messages = [
            LLMMessage(role="system", content=APPLY_SYSTEM_PROMPT),
            LLMMessage(
                role="user",
                content=(
                    f"## Current System Prompt\n{current_prompt[:8000]}\n\n"
                    f"## SOP Requirements\n{json.dumps(outline, indent=2)}"
                ),
            ),
        ]
        response = await self._llm.generate(
            messages=messages, temperature=0.0, max_tokens=_APPLY_MAX_TOKENS
        )
        parsed = self._loads(response.content)
        if not isinstance(parsed, dict):
            return "", []
        revised = parsed.get("revised_prompt")
        changes = parsed.get("changes", [])
        if not isinstance(revised, str) or not revised.strip():
            return "", []
        clean_changes = [c for c in changes if isinstance(c, str)] if isinstance(changes, list) else []
        return revised, clean_changes

    # ── Internal: LLM calls ─────────────────────────────────────────────────────
    async def _parse_sections(self, title: str, content: str) -> list[dict]:
        """LLM-parse the raw SOP into a normalised list of section dicts."""
        messages = [
            LLMMessage(role="system", content=PARSE_SYSTEM_PROMPT),
            LLMMessage(
                role="user",
                content=f"## SOP Title\n{title}\n\n## SOP Text\n{content}",
            ),
        ]
        response = await self._llm.generate(
            messages=messages, temperature=0.0, max_tokens=_PARSE_MAX_TOKENS
        )
        return self._normalize_sections(self._loads(response.content))

    @staticmethod
    def _normalize_sections(parsed) -> list[dict]:
        """Coerce a parsed LLM section array into the canonical section shape.

        Shared by SOP parsing (upload) and SOP generation (no-SOP path) so both
        produce identical ``sections`` structures.
        """
        if not isinstance(parsed, list):
            return []
        sections: list[dict] = []
        for i, raw in enumerate(parsed, start=1):
            if not isinstance(raw, dict):
                continue
            reqs = [r for r in raw.get("requirements", []) if isinstance(r, str)]
            sections.append({
                "id": raw.get("id") or f"s{i}",
                "title": str(raw.get("title", f"Section {i}")),
                "content": str(raw.get("content", "")),
                "requirements": reqs,
            })
        return sections

    async def _analyze(self, sections: list[dict], agent_prompt: str) -> list[dict]:
        """LLM-classify each requirement against the prompt.

        Returns the raw ``sections`` list from the model (verdicts per
        requirement); roll-up/normalisation happens in ``_build_report``.
        """
        outline = [
            {
                "section_title": s.get("title", ""),
                "requirements": s.get("requirements", []),
            }
            for s in sections
        ]
        messages = [
            LLMMessage(role="system", content=GAP_SYSTEM_PROMPT),
            LLMMessage(
                role="user",
                content=(
                    f"## SOP Requirements\n{json.dumps(outline, indent=2)}\n\n"
                    f"## Agent System Prompt\n{agent_prompt[:6000]}"
                ),
            ),
        ]
        response = await self._llm.generate(
            messages=messages, temperature=0.0, max_tokens=_GAP_MAX_TOKENS
        )
        parsed = self._loads(response.content)
        if not isinstance(parsed, dict):
            return []
        result = parsed.get("sections", [])
        return result if isinstance(result, list) else []

    # ── Internal: roll-up ───────────────────────────────────────────────────────
    def _build_report(self, agent_id: str, sop_title: str, gap_sections: list[dict]) -> dict:
        """Count covered/partial/gap verdicts and assemble a GapReport dict."""
        covered = partial = gaps = 0
        out_sections: list[dict] = []

        for sec in gap_sections:
            if not isinstance(sec, dict):
                continue
            out_reqs: list[dict] = []
            for req in sec.get("requirements", []):
                if not isinstance(req, dict):
                    continue
                status = req.get("status")
                if status not in _VALID_STATUSES:
                    status = "gap"  # unknown/invalid verdict counts as a gap
                if status == "covered":
                    covered += 1
                elif status == "partial":
                    partial += 1
                else:
                    gaps += 1
                out_reqs.append({
                    "requirement": str(req.get("requirement", "")),
                    "status": status,
                    "prompt_evidence": req.get("prompt_evidence"),
                    "recommendation": req.get("recommendation"),
                })
            out_sections.append({
                "section_title": str(sec.get("section_title", "")),
                "requirements": out_reqs,
            })

        total = covered + partial + gaps
        coverage = round(covered / total, 4) if total else 0.0

        report = {
            "agent_id": agent_id,
            "sop_title": sop_title,
            "total_requirements": total,
            "covered": covered,
            "partial": partial,
            "gaps": gaps,
            "coverage_percentage": coverage,
            "sections": out_sections,
        }
        # Validate the shape against the schema (raises if we drift), then
        # return a plain dict so callers/tests can index it directly.
        return GapReport(**report).model_dump()

    # ── Internal: JSON helper ────────────────────────────────────────────────────
    @staticmethod
    def _loads(content: str):
        """Parse JSON from an LLM response, robustly.

        Real responses aren't always clean JSON. This tolerates:
          * a complete ```json ... ``` fence,
          * an UNTERMINATED leading fence (```json with no closing ``` — happens
            when a long response is truncated),
          * a prose preamble/epilogue around the JSON.
        Returns the parsed object, or None if nothing parseable is found.
        """
        if not content or not content.strip():
            return None
        text = content.strip()

        # Prefer a complete fenced block when present and non-empty…
        block = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
        if block and block.group(1).strip():
            text = block.group(1).strip()
        else:
            # …otherwise strip a leading, unterminated ```json / ``` fence.
            text = re.sub(r"^```(?:json)?\s*", "", text)

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # Last resort: slice from the first opening bracket to the last closing
        # one, discarding any preamble/trailing prose around the JSON.
        starts = [i for i in (text.find("{"), text.find("[")) if i != -1]
        ends = [i for i in (text.rfind("}"), text.rfind("]")) if i != -1]
        if starts and ends and max(ends) > min(starts):
            try:
                return json.loads(text[min(starts):max(ends) + 1])
            except json.JSONDecodeError as exc:
                logger.error("SOPService: JSON parse failed after salvage: %s", exc)
                return None
        logger.error("SOPService: no parseable JSON found in LLM response")
        return None
