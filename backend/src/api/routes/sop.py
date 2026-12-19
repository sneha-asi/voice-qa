"""API routes for the SOP feature — upload, fetch, and gap-analyze (S4.2.3)."""
import logging

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse
from slowapi import Limiter
from slowapi.util import get_remote_address
from sqlalchemy.ext.asyncio import AsyncSession

from api.db.session import get_db_session
from api.llm.factory import get_llm_provider
from api.schemas.sop import (
    AnalyzeCallRequest,
    AnalyzeGapsRequest,
    ApplySOPRequest,
    ApplySOPResponse,
    GapReport,
    GenerateSOPRequest,
    SOPCallReport,
    SOPResponse,
    SOPUploadRequest,
    SOPUploadResponse,
)
from api.services.sop.service import (
    RunTranscriptNotFoundError,
    SOPNotFoundError,
    SOPService,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["sop"])
limiter = Limiter(key_func=get_remote_address)

# Guardrail: SOPs are text documents, not media. Keep uploads small.
_MAX_FILE_BYTES = 2 * 1024 * 1024  # 2 MB


def _error(status: int, code: str, message: str, request_id: str, details: dict | None = None) -> JSONResponse:
    body: dict = {"code": code, "message": message, "request_id": request_id}
    if details:
        body["details"] = details
    return JSONResponse(status_code=status, content={"error": body})


def _extract_text(filename: str, data: bytes) -> str:
    """Pull plain text out of an uploaded SOP file.

    .txt is decoded directly (no dependency). .docx and .pdf are extracted via
    optional libraries; if those aren't installed we raise ValueError so the
    route can tell the user to paste the text instead.
    """
    name = (filename or "").lower()

    if name.endswith((".txt", ".md")) or not name:
        return data.decode("utf-8", errors="replace")

    if name.endswith(".docx"):
        try:
            import io
            import docx  # python-docx (optional)
        except ImportError as exc:
            raise ValueError(
                "DOCX support is not installed on the server. "
                "Open the document and paste its text into the upload box instead."
            ) from exc
        import zipfile
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                if sum(x.file_size for x in archive.infolist()) > 24 * 1024 * 1024:
                    raise ValueError("Document exceeds size limit")
            document = docx.Document(io.BytesIO(data))
        except Exception as exc:
            raise ValueError("Cannot read this DOCX. Check the document or paste the text.") from exc
        return "\n".join(p.text for p in document.paragraphs if p.text.strip())

    if name.endswith(".pdf"):
        try:
            import io
            import pypdf  # optional
        except ImportError as exc:
            raise ValueError(
                "PDF support is not installed on the server. "
                "Copy the text out of the PDF and paste it into the upload box instead."
            ) from exc
        try:
            reader = pypdf.PdfReader(io.BytesIO(data))
            return "\n".join((page.extract_text() or "") for page in reader.pages)
        except Exception as exc:
            raise ValueError("Cannot read this PDF. Check the document or paste the text.") from exc

    raise ValueError(f"Unsupported file type: {filename}. Upload a .txt, .docx, or .pdf, or paste the text.")


@router.post("/sop/upload", response_model=SOPUploadResponse, status_code=201)
@limiter.limit("20/minute")
async def upload_sop(
    request: Request,
    body: SOPUploadRequest,
    db: AsyncSession = Depends(get_db_session),
):
    """Upload an SOP by pasting its text. Stores it and parses it into sections."""
    request_id = getattr(request.state, "request_id", "")
    try:
        svc = SOPService(db=db, llm=get_llm_provider())
        doc = await svc.upload(agent_id=body.agent_id, title=body.title, content=body.content)
        return SOPUploadResponse(
            sop_id=doc.id,
            agent_id=doc.agent_id,
            title=doc.title,
            sections_count=len(doc.sections or []),
        )
    except Exception as exc:
        logger.exception("Failed to upload SOP: %s", exc)
        return _error(500, "INTERNAL_ERROR", "Internal server error", request_id)


@router.post("/sop/generate", response_model=SOPUploadResponse, status_code=201)
@limiter.limit("10/minute")
async def generate_sop(
    request: Request,
    body: GenerateSOPRequest,
    db: AsyncSession = Depends(get_db_session),
):
    """Draft an SOP from the agent's prompt (for users who don't have one)."""
    request_id = getattr(request.state, "request_id", "")
    try:
        svc = SOPService(db=db, llm=get_llm_provider())
        doc = await svc.generate_sop(
            agent_id=body.agent_id, agent_prompt=body.agent_prompt, title=body.title
        )
        return SOPUploadResponse(
            sop_id=doc.id,
            agent_id=doc.agent_id,
            title=doc.title,
            sections_count=len(doc.sections or []),
        )
    except Exception as exc:
        logger.exception("Failed to generate SOP: %s", exc)
        return _error(500, "INTERNAL_ERROR", "Internal server error", request_id)


@router.post("/sop/upload-file", response_model=SOPUploadResponse, status_code=201)
@limiter.limit("20/minute")
async def upload_sop_file(
    request: Request,
    agent_id: str = Form(...),
    title: str = Form(...),
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db_session),
):
    """Upload an SOP as a file (.txt / .docx / .pdf). Extracts text, then parses."""
    request_id = getattr(request.state, "request_id", "")
    try:
        data = await file.read(_MAX_FILE_BYTES + 1)
        if len(data) > _MAX_FILE_BYTES:
            return _error(
                400, "INVALID_INPUT",
                "File too large — SOPs must be under 2 MB.", request_id,
            )
        try:
            content = _extract_text(file.filename or "", data)
        except ValueError as exc:
            return _error(400, "INVALID_INPUT", str(exc), request_id)

        if not content.strip():
            return _error(
                400, "INVALID_INPUT",
                "Could not read any text from the uploaded file.", request_id,
            )

        svc = SOPService(db=db, llm=get_llm_provider())
        doc = await svc.upload(agent_id=agent_id, title=title, content=content)
        return SOPUploadResponse(
            sop_id=doc.id,
            agent_id=doc.agent_id,
            title=doc.title,
            sections_count=len(doc.sections or []),
        )
    except Exception as exc:
        logger.exception("Failed to upload SOP file: %s", exc)
        return _error(500, "INTERNAL_ERROR", "Internal server error", request_id)


@router.get("/sop/{agent_id}", response_model=SOPResponse | None)
async def get_sop(
    agent_id: str,
    request: Request,
    db: AsyncSession = Depends(get_db_session),
):
    """Return the latest stored SOP for an agent, or null if none exists."""
    request_id = getattr(request.state, "request_id", "")
    try:
        svc = SOPService(db=db, llm=get_llm_provider())
        doc = await svc.get_sop(agent_id)
        if doc is None:
            return None
        return SOPResponse.model_validate(doc)
    except Exception as exc:
        logger.exception("Failed to get SOP: %s", exc)
        return _error(500, "INTERNAL_ERROR", "Internal server error", request_id)


@router.post("/sop/analyze", response_model=GapReport)
@limiter.limit("10/minute")
async def analyze_gaps(
    request: Request,
    body: AnalyzeGapsRequest,
    db: AsyncSession = Depends(get_db_session),
):
    """Compare the agent's prompt against its SOP and return a coverage report."""
    request_id = getattr(request.state, "request_id", "")

    if not (body.agent_prompt or "").strip():
        return _error(
            400, "INVALID_INPUT",
            "agent_prompt is required to analyze gaps.", request_id,
            details={"field": "agent_prompt", "issue": "missing"},
        )

    try:
        svc = SOPService(db=db, llm=get_llm_provider())
        report = await svc.analyze_gaps(agent_id=body.agent_id, agent_prompt=body.agent_prompt)
        return report
    except SOPNotFoundError:
        return _error(
            404, "NOT_FOUND",
            f"No SOP found for agent {body.agent_id}. Upload an SOP first.", request_id,
        )
    except Exception as exc:
        logger.exception("Failed to analyze SOP gaps: %s", exc)
        return _error(500, "INTERNAL_ERROR", "Internal server error", request_id)


@router.post("/sop/analyze-call", response_model=SOPCallReport)
@limiter.limit("10/minute")
async def analyze_call(
    request: Request,
    body: AnalyzeCallRequest,
    db: AsyncSession = Depends(get_db_session),
):
    """Score one completed run's actual transcript against the agent's SOP."""
    request_id = getattr(request.state, "request_id", "")
    try:
        svc = SOPService(db=db, llm=get_llm_provider())
        report = await svc.analyze_call(agent_id=body.agent_id, run_id=body.run_id)
        return report
    except SOPNotFoundError:
        return _error(
            404, "NOT_FOUND",
            f"No SOP found for agent {body.agent_id}. Upload an SOP first.", request_id,
        )
    except RunTranscriptNotFoundError:
        return _error(
            404, "NOT_FOUND",
            f"No transcript found for run {body.run_id}. Run a simulation first.", request_id,
        )
    except Exception as exc:
        logger.exception("Failed to analyze SOP call adherence: %s", exc)
        return _error(500, "INTERNAL_ERROR", "Internal server error", request_id)


@router.post("/sop/apply", response_model=ApplySOPResponse)
@limiter.limit("10/minute")
async def apply_sop_to_prompt(
    request: Request,
    body: ApplySOPRequest,
    db: AsyncSession = Depends(get_db_session),
):
    """Rewrite the agent's system prompt to bake in the SOP's requirements.

    Returns the revised prompt for the caller to review — it does NOT save or
    deploy anything. The frontend loads it into the prompt editor.
    """
    request_id = getattr(request.state, "request_id", "")
    try:
        svc = SOPService(db=db, llm=get_llm_provider())
        result = await svc.apply_to_prompt(agent_id=body.agent_id, current_prompt=body.current_prompt)
        return result
    except SOPNotFoundError:
        return _error(
            404, "NOT_FOUND",
            f"No SOP found for agent {body.agent_id}. Upload an SOP first.", request_id,
        )
    except Exception as exc:
        logger.exception("Failed to apply SOP to prompt: %s", exc)
        return _error(500, "INTERNAL_ERROR", "Internal server error", request_id)
