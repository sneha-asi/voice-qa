"""API routes for test case management.

Latency optimization (asyncio.gather):
  - SpecBuilder and FlowAnalyzer LLM calls run concurrently.
  - Weaviate is searched once and the results are shared between the two services.
  - Extra scenario DB inserts are batched into a single flush.
"""
import asyncio
import logging
import os
import uuid

from fastapi import APIRouter, Depends, File, Form, Query, Request, UploadFile
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.util import get_remote_address
from sqlalchemy.ext.asyncio import AsyncSession

from api.db.models import TestCaseSource, TestCaseSpec
from api.db.session import get_db_session
from api.llm.factory import get_llm_provider
from api.schemas.test_cases import (
    IngestTestCaseRequest,
    IngestTestCaseResponse,
    ScenarioResponse,
    TestCaseSpecResponse,
    UploadRowError,
    UploadTestCasesResponse,
)
from api.services.ingestion.file_parser import (
    FileParseError,
    FileParserService,
    UnsupportedFormatError,
)
from api.services.ingestion.service import IngestionService

# upload guardrail (max 5 MB per file; row cap is in the parser).
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
from api.services.interpretation.service import SpecBuilderService
from api.services.understanding.service import FlowAnalyzerService
from api.services.understanding.weaviate_client import WeaviateSearchClient

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/test-cases", tags=["test-cases"])
limiter = Limiter(key_func=get_remote_address)


def _error_response(status: int, code: str, message: str, request_id: str, details: dict | None = None) -> JSONResponse:
    """Standard error response."""
    body: dict = {"code": code, "message": message, "request_id": request_id}
    if details:
        body["details"] = details
    return JSONResponse(status_code=status, content={"error": body})


@router.post("/ingest", response_model=IngestTestCaseResponse, status_code=201)
@limiter.limit("10/minute")
async def ingest_test_case(
    request: Request,
    body: IngestTestCaseRequest,
    db: AsyncSession = Depends(get_db_session),
):
    """Ingest a test case, generate structured spec, then build flow graph.

    Latency optimization: scenario and flow LLM calls run concurrently via asyncio.gather.
    Weaviate is searched once (shared between the two services). Extra DB inserts are batched.
    """
    request_id = getattr(request.state, "request_id", "")

    # input size guards
    if body.text and len(body.text.encode()) > 50 * 1024:
        return _error_response(400, "INVALID_INPUT", "Requirement text exceeds 50 KB limit", request_id)
    if body.openapi_spec:
        import json as _json
        spec_size = len(_json.dumps(body.openapi_spec).encode())
        if spec_size > 500 * 1024:
            return _error_response(400, "INVALID_INPUT", "OpenAPI spec exceeds 500 KB limit", request_id)

    # Extract caller identity from X-User-Email header (set by frontend from Google OAuth)
    user_email = request.headers.get("X-User-Email")

    ingestion = IngestionService(db)

    # Ingest — fast (~50ms, single DB insert)
    try:
        if body.text:
            test_case = await ingestion.ingest_text(body.text)
        elif body.openapi_spec:
            test_case = await ingestion.ingest_openapi(body.openapi_spec)
        elif body.yaml_scenario:
            test_case = await ingestion.ingest_yaml(body.yaml_scenario)
        else:
            return _error_response(400, "INVALID_INPUT", "No input provided", request_id)
    except ValueError as e:
        return _error_response(422, "INVALID_SPEC", str(e), request_id)

    # Tag test case with creator identity (used for user-scoped Dashboard)
    if user_email:
        test_case.created_by = user_email

    # Historical retrieval is optional. Both generators receive the same context.
    shared_transcripts: list = []
    if os.getenv("WEAVIATE_URL"):
        _weaviate = WeaviateSearchClient()
        try:
            shared_transcripts = await _weaviate.search_similar_transcripts(
                query_text=test_case.raw_requirement[:1000], limit=5
            )
        except Exception as e:
            logger.warning("Shared Weaviate search failed (non-fatal): %s", e)
        finally:
            _weaviate.close()

    # run LLM calls concurrently — neither touches DB during gather

    llm = get_llm_provider()
    spec_builder = SpecBuilderService(llm=llm, db=db)
    flow_analyzer = FlowAnalyzerService(llm=llm, db=db)

    scenario_result, flow_result = await asyncio.gather(
        spec_builder.build_spec(
            test_case,
            agent_context=body.agent_context,
            scenario_count=body.scenario_count,
            transcripts=shared_transcripts,
        ),
        flow_analyzer.analyze(
            test_case,
            agent_context=body.agent_context,
            transcripts=shared_transcripts,
        ),
        return_exceptions=True,
    )

    scenarios_raw: list[dict] = []
    flow_graph: dict | None = None

    if isinstance(scenario_result, Exception):
        logger.warning("SpecBuilder failed, test case saved without structured_spec: %s", scenario_result)
    else:
        scenarios_raw = scenario_result or []

    if isinstance(flow_result, Exception):
        logger.warning("FlowAnalyzer failed, test case saved without flow_graph: %s", flow_result)
    else:
        flow_graph = flow_result

    # Merge both outputs into primary test_case and flush ONCE (replaces two sequential flushes)
    if scenarios_raw:
        happy_path = dict(scenarios_raw[0])
        if flow_graph:
            happy_path["flow_graph"] = flow_graph
        test_case.structured_spec = happy_path
    elif flow_graph:
        test_case.structured_spec = {"flow_graph": flow_graph}
    await db.flush()

    # Build scenario response list — primary scenario first (happy_path)
    scenario_responses: list[ScenarioResponse] = []

    if scenarios_raw:
        scenario_responses.append(ScenarioResponse(
            test_case_id=test_case.id,
            scenario_type=scenarios_raw[0].get("scenario_type", "happy_path"),
            label=scenarios_raw[0].get("label", "Happy Path"),
            spec=TestCaseSpecResponse.model_validate(test_case),
        ))

        # Extra scenarios: create all ORM objects first, then ONE batch flush
        if len(scenarios_raw) > 1:
            extra_tcs_data: list[tuple[TestCaseSpec, dict]] = []
            for scenario_dict in scenarios_raw[1:]:
                try:
                    extra_tc = TestCaseSpec(
                        id=str(uuid.uuid4()),
                        raw_requirement=test_case.raw_requirement,
                        source=test_case.source,
                        structured_spec=scenario_dict,
                        created_by=user_email,
                    )
                    db.add(extra_tc)
                    extra_tcs_data.append((extra_tc, scenario_dict))
                except Exception as e:
                    logger.warning(
                        "Failed to prepare extra scenario '%s': %s",
                        scenario_dict.get("scenario_type", "?"), e,
                    )

            if extra_tcs_data:
                await db.flush()  # single flush for all extra inserts
                for extra_tc, scenario_dict in extra_tcs_data:
                    scenario_responses.append(ScenarioResponse(
                        test_case_id=extra_tc.id,
                        scenario_type=scenario_dict.get("scenario_type", "unknown"),
                        label=scenario_dict.get("label", scenario_dict.get("scenario_type", "Scenario").replace("_", " ").title()),
                        spec=TestCaseSpecResponse.model_validate(extra_tc),
                    ))

    logger.info(
        "POST /test-cases/ingest → test_case_id=%s scenarios=%d (request_id=%s)",
        test_case.id, len(scenario_responses), request_id,
    )

    return IngestTestCaseResponse(
        test_case_id=test_case.id,
        spec=TestCaseSpecResponse.model_validate(test_case),
        scenarios=scenario_responses,
    )


@router.post("/upload", response_model=UploadTestCasesResponse, status_code=201)
@limiter.limit("10/minute")
async def upload_test_cases(
    request: Request,
    file: UploadFile = File(...),
    agent_id: str | None = Form(None),
    db: AsyncSession = Depends(get_db_session),
):
    """Bulk-create test cases from an uploaded CSV / JSON / XLSX file.

    Each valid row becomes a TestCaseSpec (source=text; parsed fields packed into
    structured_spec — no new DB column/enum, so this feature needs no migration).
    Returns a per-row success/error report. Limits: max 5 MB, max 200 rows.
    """
    request_id = getattr(request.state, "request_id", "")
    user_email = request.headers.get("X-User-Email")

    # Size guard — check the declared size first, then the actual bytes.
    if file.size is not None and file.size > MAX_UPLOAD_BYTES:
        return _error_response(400, "INVALID_INPUT", "File exceeds the 5 MB limit", request_id)

    content = await file.read()
    if len(content) > MAX_UPLOAD_BYTES:
        return _error_response(400, "INVALID_INPUT", "File exceeds the 5 MB limit", request_id)
    if not content:
        return _error_response(400, "INVALID_INPUT", "Uploaded file is empty", request_id)

    # Format is inferred from the filename extension (.csv / .json / .xlsx).
    try:
        file_format = FileParserService.infer_format(file.filename or "")
    except UnsupportedFormatError as exc:
        return _error_response(400, "INVALID_INPUT", str(exc), request_id)

    # Parse + validate. File-level problems (bad format, missing required column,
    # >200 rows, unparseable) come back as FileParseError → 400.
    parser = FileParserService()
    try:
        result = await parser.parse(content=content, file_format=file_format)
    except FileParseError as exc:
        return _error_response(400, "INVALID_INPUT", str(exc), request_id)

    if result.total_rows == 0:
        return _error_response(400, "INVALID_INPUT", "No test cases found in the uploaded file.", request_id)

    # Persist every valid row, then flush ONCE so the UUID defaults are assigned.
    created: list[TestCaseSpec] = []
    for row in result.rows:
        structured = row.to_structured_spec()
        if agent_id:
            structured["agent_id"] = agent_id  # link to an agent without a schema change
        tc = TestCaseSpec(
            raw_requirement=row.raw_requirement,
            source=TestCaseSource.text,
            structured_spec=structured,
            created_by=user_email,
        )
        db.add(tc)
        created.append(tc)
    if created:
        await db.flush()

    created_ids = [tc.id for tc in created]
    errors = [
        UploadRowError(row=e.row, field=e.field, message=e.message) for e in result.errors
    ]

    logger.info(
        "POST /test-cases/upload → imported=%d failed=%d format=%s created_by=%s (request_id=%s)",
        len(created_ids), result.failed, file_format, user_email, request_id,
    )

    return UploadTestCasesResponse(
        imported=len(created_ids),
        failed=result.failed,
        errors=errors,
        test_case_ids=created_ids,
    )


@router.get("/{test_case_id}", response_model=TestCaseSpecResponse)
async def get_test_case(
    request: Request,
    test_case_id: str,
    db: AsyncSession = Depends(get_db_session),
):
    """Get a single test case by ID."""
    ingestion = IngestionService(db)
    test_case = await ingestion.get_test_case(test_case_id)
    if not test_case:
        request_id = getattr(request.state, "request_id", "")
        return _error_response(404, "NOT_FOUND", f"Test case {test_case_id} not found", request_id)
    return TestCaseSpecResponse.model_validate(test_case)


@router.get("", response_model=list[TestCaseSpecResponse])
async def list_test_cases(
    db: AsyncSession = Depends(get_db_session),
    created_by: str | None = Query(None, description="Filter by creator email (Google OAuth)"),
):
    """List test cases ordered by created_at DESC.

    Optional filter:
    - created_by: return only test cases created by this user (Google email)
    """
    ingestion = IngestionService(db)
    test_cases = await ingestion.list_test_cases(created_by=created_by)
    return [TestCaseSpecResponse.model_validate(tc) for tc in test_cases]
