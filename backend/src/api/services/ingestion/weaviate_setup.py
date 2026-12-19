"""Weaviate collection setup — pure REST (no gRPC)."""

import os

import httpx

from api.services.understanding.weaviate_client import _collection_name

COLLECTION_NAME = _collection_name()

COLLECTION_SCHEMA = {
    "class": COLLECTION_NAME,
    "description": (
        "Indexed call transcripts. "
        "Used for RAG-based flow analysis (F3) and STT/TTS recommendations (F10)."
    ),
    "vectorizer": "none",
    "properties": [
        {"name": "content",         "dataType": ["text"],   "description": "Full conversation transcript."},
        {"name": "conversation_id", "dataType": ["text"],   "description": "UUID from source filename.", "skipVectorization": True},
        {"name": "turns",           "dataType": ["text"],   "description": "JSON array of all turns.",   "skipVectorization": True},
        {"name": "agent_id",        "dataType": ["text"],   "description": "Agent identifier.",           "skipVectorization": True},
        {"name": "started_at",      "dataType": ["text"],   "description": "Timestamp of first turn.",   "skipVectorization": True},
        {"name": "turn_count",      "dataType": ["int"],    "description": "Total turn count.",          "skipVectorization": True},
        {"name": "language_hint",   "dataType": ["text"],   "description": "en | hi | hi-en.",           "skipVectorization": True},
        {"name": "source",          "dataType": ["text"],   "description": "local_upload | data_harvester.", "skipVectorization": True},
    ],
}


def _headers() -> dict:
    api_key = os.environ.get("WEAVIATE_API_KEY", "")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _base_url() -> str:
    return os.environ["WEAVIATE_URL"].rstrip("/")


def collection_exists() -> bool:
    """Return True if CallTranscript already exists."""
    url = f"{_base_url()}/v1/schema/{COLLECTION_NAME}"
    resp = httpx.get(url, headers=_headers(), timeout=15)
    return resp.status_code == 200


def ensure_collection() -> None:
    """Create CallTranscript if it does not exist. Safe to re-run."""
    if collection_exists():
        print(f"[weaviate] Collection '{COLLECTION_NAME}' already exists — skipping create.")
        return

    url = f"{_base_url()}/v1/schema"
    resp = httpx.post(url, headers=_headers(), json=COLLECTION_SCHEMA, timeout=15)
    resp.raise_for_status()
    print(f"[weaviate] Collection '{COLLECTION_NAME}' created successfully.")


# ---------------------------------------------------------------------------
# Weaviate Python client — used only for iterator-based reads (get_existing_ids).
# Collection creation uses REST above. skip_init_checks=True avoids gRPC probe.
# ---------------------------------------------------------------------------

def get_client():  # noqa: ANN201
    """Return a weaviate Python client for read operations (skip_init_checks=True)."""
    import weaviate
    from urllib.parse import urlparse
    from weaviate.auth import AuthApiKey

    raw_url = os.environ["WEAVIATE_URL"]
    api_key = os.environ.get("WEAVIATE_API_KEY", "")
    parsed = urlparse(raw_url)
    secure = parsed.scheme == "https"
    host = parsed.hostname
    http_port = parsed.port or (443 if secure else 80)

    return weaviate.connect_to_custom(
        http_host=host,
        http_port=http_port,
        http_secure=secure,
        grpc_host=host,
        grpc_port=50051,
        grpc_secure=secure,
        auth_credentials=AuthApiKey(api_key) if api_key else None,
        skip_init_checks=True,
    )
