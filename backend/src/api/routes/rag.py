"""API routes for RAG pipeline — Weaviate keyword search over past conversations."""
import logging

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from api.services.understanding.weaviate_client import WeaviateSearchClient, _collection_name

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/rag", tags=["rag"])

_MAX_QUERY_LENGTH = 2000
_MAX_LIMIT = 20


def _error(status: int, code: str, message: str, request_id: str, details: dict | None = None) -> JSONResponse:
    body: dict = {"code": code, "message": message, "request_id": request_id}
    if details:
        body["details"] = details
    return JSONResponse(status_code=status, content={"error": body})


@router.get("/search")
async def search_transcripts(
    query: str,
    limit: int = 5,
    request: Request = None,
):
    """Keyword search over past conversations in Weaviate.

    Returns matching transcripts with conversation_id, content preview, and relevance score.
    """
    request_id = getattr(request.state, "request_id", "") if request else ""

    if not query.strip():
        return _error(400, "INVALID_INPUT", "query parameter is required", request_id)

    if len(query) > _MAX_QUERY_LENGTH:
        return _error(400, "INVALID_INPUT", f"query exceeds max length of {_MAX_QUERY_LENGTH} characters", request_id)

    # Enforce both lower and upper bounds on limit
    safe_limit = max(1, min(limit, _MAX_LIMIT))

    client = WeaviateSearchClient()
    try:
        results = await client.search_similar_transcripts(query, limit=safe_limit)
    except KeyError:
        # Security: do not leak env var names in the response
        return _error(503, "WEAVIATE_NOT_CONFIGURED", "Weaviate is not configured", request_id)
    finally:
        client.close()

    return {
        "query": query,
        "total": len(results),
        "results": [
            {
                "conversation_id": r.conversation_id,
                "content": r.content[:500],
                "relevance_score": round(r.score, 4),
                "metadata": {"turns_preview": r.turns[:300] if r.turns else None},
            }
            for r in results
        ],
    }


@router.get("/status")
async def rag_status(request: Request):
    """Check Weaviate connectivity and collection status."""
    request_id = getattr(request.state, "request_id", "") if request else ""

    client = WeaviateSearchClient()
    try:
        count = await client.count_objects()
        return {
            "status": "connected",
            "collection": _collection_name(),
            "sample_count": count,
        }
    except KeyError:
        # Security: do not leak env var names in the response
        return {"status": "not_configured", "error": "Weaviate is not configured"}
    except Exception as e:
        # Security: do not reflect raw exception bodies (may contain API keys)
        logger.warning("Weaviate status check failed: %s", str(e)[:200])
        return {"status": "unavailable", "error": "Weaviate connection failed"}
    finally:
        client.close()
