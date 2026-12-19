"""Search call transcripts using BM25 over GraphQL."""
import asyncio
import json
import logging
import os
import re
from dataclasses import dataclass
from urllib.parse import urlparse

import httpx

logger = logging.getLogger(__name__)


def _ssl_verify() -> bool:
    return True


def _collection_name() -> str:
    name = os.getenv("WEAVIATE_COLLECTION", "CallTranscript")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise ValueError("Invalid WEAVIATE_COLLECTION")
    return name


@dataclass
class TranscriptResult:
    conversation_id: str
    turns: str
    content: str
    score: float


class WeaviateSearchClient:
    """BM25 search over call transcripts via direct HTTP REST."""

    def __init__(self) -> None:
        self._base_url: str | None = None
        self._headers: dict[str, str] = {}

    def close(self) -> None:
        pass

    def _get_config(self) -> tuple[str, dict[str, str]]:
        if self._base_url:
            return self._base_url, self._headers
        raw_url = os.environ["WEAVIATE_URL"].rstrip("/")
        if not raw_url:
            raise KeyError("WEAVIATE_URL")
        api_key = os.environ.get("WEAVIATE_API_KEY", "")
        self._base_url = raw_url
        self._headers = {"Content-Type": "application/json"}
        if api_key:
            self._headers["Authorization"] = f"Bearer {api_key}"
        return self._base_url, self._headers

    def _search_sync(self, query_text: str, limit: int) -> list[TranscriptResult]:
        base_url, headers = self._get_config()
        collection = _collection_name()
        graphql_query = {
            "query": """
            {
                Get {
                    %s(
                        bm25: { query: "%s", properties: ["content"] }
                        limit: %d
                    ) {
                        conversation_id
                        content
                        turns
                        _additional { score }
                    }
                }
            }
            """ % (collection, query_text[:1000].replace('"', '\\"').replace('\n', ' '), limit)
        }
        with httpx.Client(timeout=10, verify=_ssl_verify()) as client:
            resp = client.post(f"{base_url}/v1/graphql", headers=headers, json=graphql_query)
            resp.raise_for_status()
            data = resp.json()

        results = []
        for obj in data.get("data", {}).get("Get", {}).get(collection, []):
            score = float(obj.get("_additional", {}).get("score", 0))
            results.append(TranscriptResult(
                conversation_id=str(obj.get("conversation_id", "")),
                turns=str(obj.get("turns", "[]")),
                content=str(obj.get("content", "")),
                score=score,
            ))
        return results

    def _count_sync(self) -> int:
        base_url, headers = self._get_config()
        collection = _collection_name()
        graphql_query = {"query": "{ Aggregate { %s { meta { count } } } }" % collection}
        with httpx.Client(timeout=5, verify=_ssl_verify()) as client:
            resp = client.post(f"{base_url}/v1/graphql", headers=headers, json=graphql_query)
            resp.raise_for_status()
            data = resp.json()
        return int(data.get("data", {}).get("Aggregate", {}).get(collection, [{}])[0].get("meta", {}).get("count", 0))


    @staticmethod
    def parse_turns_to_text(turns_json: str, max_chars: int = 800) -> str:
        try:
            turns = json.loads(turns_json)
            if not isinstance(turns, list):
                return turns_json[:max_chars]
            lines = []
            for turn in turns:
                role = str(turn.get("role", "unknown")).capitalize()
                text = str(turn.get("text", turn.get("message", "")))
                lines.append(f"{role}: {text}")
            return "\n".join(lines)[:max_chars]
        except Exception:
            return turns_json[:max_chars]

    async def search_similar_transcripts(self, query_text: str, limit: int = 5) -> list[TranscriptResult]:
        try:
            return await asyncio.to_thread(self._search_sync, query_text, limit)
        except KeyError:
            raise
        except Exception as exc:
            logger.warning("Weaviate search unavailable — FlowAnalyzer will proceed with LLM only: %s", str(exc)[:100])
            return []

    async def count_objects(self) -> int:
        return await asyncio.to_thread(self._count_sync)
