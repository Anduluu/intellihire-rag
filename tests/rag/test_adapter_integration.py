"""RAGPort adapter against the real local index (Postgres+pgvector with the P0 corpus + bge-m3).

Skipped unless the rag extra is installed, `docker compose -f rag/docker-compose.yml up -d` is
running, the schema is migrated and the corpus is indexed. No data is written.
"""

from __future__ import annotations

import importlib.util

import pytest

if any(
    importlib.util.find_spec(m) is None
    for m in ("psycopg", "psycopg_pool", "pgvector", "numpy", "sentence_transformers")
):
    pytest.skip("rag extra not installed", allow_module_level=True)

import psycopg  # noqa: E402

from rag.contracts import RetrievalSource  # noqa: E402
from rag.index import config  # noqa: E402
from rag.index.db import db_reachable  # noqa: E402


def _indexed() -> bool:
    if not db_reachable():
        return False
    try:
        with psycopg.connect(config.get_dsn(), connect_timeout=2) as conn:
            has_owner_col = conn.execute(
                "SELECT count(*) FROM information_schema.columns "
                "WHERE table_name = 'chunks' AND column_name = 'candidate_id'"
            ).fetchone()[0]
            n = conn.execute(
                "SELECT count(*) FROM chunks WHERE namespace = 'technical'"
            ).fetchone()[0]
        return bool(has_owner_col) and n > 1000
    except psycopg.Error:
        return False


pytestmark = pytest.mark.skipif(
    not _indexed(), reason="local Postgres index not reachable / not migrated / not loaded"
)

S = RetrievalSource
# (query, sources a correct top-5 may come from, text that must appear in at least one top-5 chunk)
CASES = [
    (
        "How does PagedAttention manage the KV cache to avoid memory fragmentation?",
        {"vllm", "paper-pagedattention-vllm"},
        "pagedattention",
    ),
    (
        "Django select_related to avoid N+1 queries",
        {"django"},
        "select_related",
    ),
    (
        "How does Kafka achieve exactly-once semantics?",
        {"kafka-docs", "kafka-config-reference"},
        "exactly",
    ),
]
