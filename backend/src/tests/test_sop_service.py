"""SOPService tests (SOP Upload + Gap Analysis)."""
from __future__ import annotations

import json
from unittest.mock import AsyncMock

import pytest

from api.llm.interfaces import LLMResponse


def _llm(content: str) -> AsyncMock:
    """An LLM stand-in whose generate() always returns ``content``."""
    mock = AsyncMock()
    mock.generate = AsyncMock(return_value=LLMResponse(content=content, raw=None))
    return mock


def _sections_json() -> str:
    """Two sections: 'Call Opening' (2 requirements), 'Resolution' (1)."""
    return json.dumps([
        {
            "id": "s1",
            "title": "Call Opening",
            "content": "Greet the caller and verify identity.",
            "requirements": [
                "Agent must greet the caller by name.",
                "Agent must verify the caller's order number before proceeding.",
            ],
        },
        {
            "id": "s2",
            "title": "Resolution",
            "content": "Resolve the late-delivery complaint.",
            "requirements": [
                "Agent must fetch the order status before promising a refund.",
            ],
        },
    ])


def _gap_json() -> str:
    """Gap verdicts: covered + gap in Call Opening, partial in Resolution.

    => total 3 requirements, covered 1, partial 1, gaps 1.
    """
    return json.dumps({
        "sections": [
            {
                "section_title": "Call Opening",
                "requirements": [
                    {
                        "requirement": "Agent must greet the caller by name.",
                        "status": "covered",
                        "prompt_evidence": "Prompt says 'greet the caller by name'.",
                        "recommendation": None,
                    },
                    {
                        "requirement": "Agent must verify the caller's order number before proceeding.",
                        "status": "gap",
                        "prompt_evidence": None,
                        "recommendation": "Add: 'Always ask for and confirm the order number first.'",
                    },
                ],
            },
            {
                "section_title": "Resolution",
                "requirements": [
                    {
                        "requirement": "Agent must fetch the order status before promising a refund.",
                        "status": "partial",
                        "prompt_evidence": "Prompt mentions refunds but not checking status first.",
                        "recommendation": "Require a get_order_status tool call before any refund.",
                    },
                ],
            },
        ],
    })


class TestUpload:
    async def test_parses_and_persists_sections(self, db_session):
        from api.services.sop.service import SOPService

        svc = SOPService(db=db_session, llm=_llm(_sections_json()))
        doc = await svc.upload(
            agent_id="agent-123",
            title="Late Delivery",
            content="If the customer reports a late delivery, fetch the order status first.",
        )

        assert doc.agent_id == "agent-123"
        assert doc.title == "Late Delivery"
        # raw content stored verbatim
        assert "late delivery" in doc.raw_content.lower()
        # sections parsed out of the LLM response
        assert doc.sections is not None
        assert len(doc.sections) == 2
        assert doc.sections[0]["title"] == "Call Opening"
        assert len(doc.sections[0]["requirements"]) == 2

    async def test_handles_code_fenced_json(self, db_session):
        from api.services.sop.service import SOPService

        fenced = f"```json\n{_sections_json()}\n```"
        svc = SOPService(db=db_session, llm=_llm(fenced))
        doc = await svc.upload(agent_id="a1", title="T", content="some sop text")

        assert doc.sections is not None
        assert len(doc.sections) == 2

    async def test_malformed_llm_response_keeps_raw_but_empty_sections(self, db_session):
        from api.services.sop.service import SOPService

        svc = SOPService(db=db_session, llm=_llm("this is not json at all"))
        doc = await svc.upload(agent_id="a1", title="T", content="the raw sop body")

        # The SOP still persists (raw content is the source of truth)...
        assert doc.raw_content == "the raw sop body"
        # ...but parsing failed gracefully -> no sections.
        assert doc.sections == []


class TestGetSop:
    async def test_returns_none_when_absent(self, db_session):
        from api.services.sop.service import SOPService

        svc = SOPService(db=db_session, llm=_llm(_sections_json()))
        assert await svc.get_sop("nobody") is None

    async def test_returns_latest_of_two_uploads(self, db_session):
        from api.services.sop.service import SOPService

        svc = SOPService(db=db_session, llm=_llm(_sections_json()))
        await svc.upload(agent_id="agent-7", title="First", content="first body")
        await svc.upload(agent_id="agent-7", title="Second", content="second body")

        latest = await svc.get_sop("agent-7")
        assert latest is not None
        assert latest.title == "Second"


class TestAnalyzeGaps:
    async def test_computes_coverage_rollup(self, db_session):
        from api.services.sop.service import SOPService

        # Uploader parses the SOP into sections; analyzer returns gap verdicts.
        uploader = SOPService(db=db_session, llm=_llm(_sections_json()))
        await uploader.upload(
            agent_id="agent-gap",
            title="Late Delivery",
            content="Greet, verify order, fetch status before refund.",
        )

        analyzer = SOPService(db=db_session, llm=_llm(_gap_json()))
        report = await analyzer.analyze_gaps(
            agent_id="agent-gap",
            agent_prompt="You greet the caller by name and help with refunds.",
        )

        assert report["agent_id"] == "agent-gap"
        assert report["sop_title"] == "Late Delivery"
        assert report["total_requirements"] == 3
        assert report["covered"] == 1
        assert report["partial"] == 1
        assert report["gaps"] == 1
        # coverage_percentage = covered / total (partial does NOT count)
        assert report["coverage_percentage"] == pytest.approx(1 / 3, abs=1e-3)
        assert len(report["sections"]) == 2

    async def test_raises_when_no_sop(self, db_session):
        from api.services.sop.service import SOPService, SOPNotFoundError

        svc = SOPService(db=db_session, llm=_llm(_gap_json()))
        with pytest.raises(SOPNotFoundError):
            await svc.analyze_gaps(agent_id="ghost", agent_prompt="anything")


class TestGenerateSOP:
    """The 'no SOP yet' path — draft an SOP from the agent's prompt, stored like
    any uploaded SOP so Analyze/Apply/Check work on it unchanged."""

    async def test_generates_and_persists_sections(self, db_session):
        from api.services.sop.service import SOPService

        svc = SOPService(db=db_session, llm=_llm(_sections_json()))
        doc = await svc.generate_sop(
            agent_id="agent-gen",
            agent_prompt="You help customers with late-delivery complaints.",
        )

        assert doc.agent_id == "agent-gen"
        assert doc.sections is not None and len(doc.sections) == 2
        assert doc.raw_content.strip()  # never empty (model column is NOT NULL)
        # Persisted like a normal SOP — downstream get_sop finds it.
        latest = await svc.get_sop("agent-gen")
        assert latest is not None and latest.id == doc.id

    async def test_uses_provided_title(self, db_session):
        from api.services.sop.service import SOPService

        svc = SOPService(db=db_session, llm=_llm(_sections_json()))
        doc = await svc.generate_sop(agent_id="a1", agent_prompt="x", title="My Draft SOP")
        assert doc.title == "My Draft SOP"

    async def test_malformed_response_still_creates_sop(self, db_session):
        from api.services.sop.service import SOPService

        svc = SOPService(db=db_session, llm=_llm("not json"))
        doc = await svc.generate_sop(agent_id="a2", agent_prompt="x")
        # SOP row still created (so the user sees something), with no sections.
        assert doc.sections == []
        assert doc.raw_content.strip()


class TestResponseParsingRobustness:
    """Real LLM responses aren't always clean JSON — they may carry a preamble
    or an UNTERMINATED ```json fence (when output is long). These reproduce the
    real-data failure where a big SOP's gap report came back empty."""

    async def test_handles_unterminated_json_fence(self, db_session):
        from api.services.sop.service import SOPService

        uploader = SOPService(db=db_session, llm=_llm(_sections_json()))
        await uploader.upload(agent_id="agent-fence", title="Late Delivery", content="x")

        # Model opened a ```json fence; the closing fence never arrives.
        truncated = "```json\n" + _gap_json()
        analyzer = SOPService(db=db_session, llm=_llm(truncated))
        report = await analyzer.analyze_gaps(agent_id="agent-fence", agent_prompt="p")
        assert report["total_requirements"] == 3
        assert report["covered"] == 1
        assert report["partial"] == 1
        assert report["gaps"] == 1

    async def test_handles_preamble_before_json(self, db_session):
        from api.services.sop.service import SOPService

        uploader = SOPService(db=db_session, llm=_llm(_sections_json()))
        await uploader.upload(agent_id="agent-pre", title="T", content="x")

        preamble = "Sure! Here is the gap analysis you asked for:\n\n" + _gap_json()
        analyzer = SOPService(db=db_session, llm=_llm(preamble))
        report = await analyzer.analyze_gaps(agent_id="agent-pre", agent_prompt="p")
        assert report["total_requirements"] == 3


def _call_json() -> str:
    """Behavior verdicts for one call: followed + violated in Call Opening,
    not_applicable in Resolution => applicable 2, followed 1, violated 1."""
    return json.dumps({
        "sections": [
            {
                "section_title": "Call Opening",
                "requirements": [
                    {"requirement": "Agent must greet the caller by name.",
                     "status": "followed", "evidence": "turn 1", "reasoning": "Agent greeted 'Hi Sarah'."},
                    {"requirement": "Agent must verify the caller's order number before proceeding.",
                     "status": "violated", "evidence": "turn 3", "reasoning": "Agent issued credit without verifying the order number."},
                ],
            },
            {
                "section_title": "Resolution",
                "requirements": [
                    {"requirement": "Agent must fetch the order status before promising a refund.",
                     "status": "not_applicable", "evidence": None, "reasoning": "No refund was discussed on this call."},
                ],
            },
        ],
    })


async def _seed_turns(db_session, run_id: str) -> None:
    """Insert a small agent/user transcript for a run (FK not enforced in SQLite)."""
    from api.db.models import ConversationTurn, TurnRole

    turns = [
        ConversationTurn(session_id=run_id, turn_index=0, role=TurnRole.agent, message="Hi Sarah, how can I help?"),
        ConversationTurn(session_id=run_id, turn_index=1, role=TurnRole.user, message="My package is late."),
        ConversationTurn(session_id=run_id, turn_index=2, role=TurnRole.agent, message="I've credited your shipping."),
    ]
    for t in turns:
        db_session.add(t)
    await db_session.flush()


class TestAnalyzeCall:
    async def test_computes_adherence_rollup(self, db_session):
        from api.services.sop.service import SOPService

        # Upload parses sections; then analyze the real transcript for the run.
        uploader = SOPService(db=db_session, llm=_llm(_sections_json()))
        await uploader.upload(
            agent_id="agent-call",
            title="Late Delivery",
            content="Greet, verify order, fetch status before refund.",
        )
        await _seed_turns(db_session, run_id="run-1")

        analyzer = SOPService(db=db_session, llm=_llm(_call_json()))
        report = await analyzer.analyze_call(agent_id="agent-call", run_id="run-1")

        assert report["agent_id"] == "agent-call"
        assert report["run_id"] == "run-1"
        assert report["sop_title"] == "Late Delivery"
        # 1 followed + 1 violated applicable; 1 not_applicable excluded.
        assert report["followed"] == 1
        assert report["violated"] == 1
        assert report["not_applicable"] == 1
        assert report["total_applicable"] == 2
        assert report["adherence_percentage"] == pytest.approx(0.5, abs=1e-3)
        assert len(report["sections"]) == 2

    async def test_raises_when_no_sop(self, db_session):
        from api.services.sop.service import SOPService, SOPNotFoundError

        await _seed_turns(db_session, run_id="run-2")
        svc = SOPService(db=db_session, llm=_llm(_call_json()))
        with pytest.raises(SOPNotFoundError):
            await svc.analyze_call(agent_id="ghost", run_id="run-2")

    async def test_raises_when_no_transcript(self, db_session):
        from api.services.sop.service import SOPService, RunTranscriptNotFoundError

        uploader = SOPService(db=db_session, llm=_llm(_sections_json()))
        await uploader.upload(agent_id="agent-empty", title="T", content="some sop")

        svc = SOPService(db=db_session, llm=_llm(_call_json()))
        with pytest.raises(RunTranscriptNotFoundError):
            await svc.analyze_call(agent_id="agent-empty", run_id="run-with-no-turns")

    async def test_invalid_status_counts_as_violated(self, db_session):
        from api.services.sop.service import SOPService

        uploader = SOPService(db=db_session, llm=_llm(_sections_json()))
        await uploader.upload(agent_id="agent-bad", title="T", content="some sop")
        await _seed_turns(db_session, run_id="run-3")

        bad = json.dumps({
            "sections": [
                {"section_title": "X", "requirements": [
                    {"requirement": "Agent must do something.", "status": "maybe", "evidence": None, "reasoning": "unclear"},
                ]},
            ],
        })
        svc = SOPService(db=db_session, llm=_llm(bad))
        report = await svc.analyze_call(agent_id="agent-bad", run_id="run-3")
        # Unknown status is treated conservatively as a violation, not a pass.
        assert report["violated"] == 1
        assert report["followed"] == 0


def _apply_json() -> str:
    return json.dumps({
        "revised_prompt": "You are a support agent.\n\nProcedures:\n- Always verify the order number before issuing any credit.\n- Do not credit shipping if the delay was caused by weather.",
        "changes": [
            "Added: verify order number before crediting",
            "Added: no credit on weather-related delays",
        ],
    })


class TestApplyToPrompt:
    async def test_returns_revised_prompt_and_changes(self, db_session):
        from api.services.sop.service import SOPService

        uploader = SOPService(db=db_session, llm=_llm(_sections_json()))
        await uploader.upload(agent_id="agent-ap", title="Late Delivery", content="greet, verify, fetch status")

        applier = SOPService(db=db_session, llm=_llm(_apply_json()))
        result = await applier.apply_to_prompt(
            agent_id="agent-ap",
            current_prompt="You are a support agent.",
        )

        assert result["agent_id"] == "agent-ap"
        assert result["sop_title"] == "Late Delivery"
        assert "verify the order number" in result["revised_prompt"]
        assert len(result["changes"]) == 2

    async def test_raises_when_no_sop(self, db_session):
        from api.services.sop.service import SOPService, SOPNotFoundError

        svc = SOPService(db=db_session, llm=_llm(_apply_json()))
        with pytest.raises(SOPNotFoundError):
            await svc.apply_to_prompt(agent_id="ghost", current_prompt="anything")

    async def test_malformed_response_keeps_original_prompt(self, db_session):
        from api.services.sop.service import SOPService

        uploader = SOPService(db=db_session, llm=_llm(_sections_json()))
        await uploader.upload(agent_id="agent-ap2", title="T", content="some sop")

        # LLM returns junk -> never blank the user's prompt; return it unchanged.
        svc = SOPService(db=db_session, llm=_llm("not json at all"))
        result = await svc.apply_to_prompt(agent_id="agent-ap2", current_prompt="ORIGINAL PROMPT")
        assert result["revised_prompt"] == "ORIGINAL PROMPT"
        assert result["changes"] == []
