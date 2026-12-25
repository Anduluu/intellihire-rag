"""RAGPort adapter behaviour against a fake retrieval backend (CI needs no DB or model)."""

from __future__ import annotations

import asyncio
import threading

import pytest

from rag.adapter import RAGAdapter, RAGUnavailableError, create_rag_adapter
from rag.contracts import Competency, RetrievalResponse, RetrievalSource
from rag.retrieval.lazy import LazySingleton, SerializedEmbedder
from rag.settings import RAGSettings
from tests.rag.adapter_helpers import (
    FakeBackend,
    make_passage,
    make_request,
    make_result,
)

S = RetrievalSource


# ---------------------------------------------------------------- RAGPort contract


async def test_rag_port_contract_matches_the_shared_mock_contract():
    """Same assertions as tests/agent/contracts/test_rag_port_contract.py, on the real adapter."""
    from rag.contracts import RetrievalRequest

    adapter = RAGAdapter(FakeBackend())
    request = RetrievalRequest(
        request_id="retrieval-1",
        interview_id="interview-1",
        source=S.TECHNICAL,
        intent="question_context",
        competency=Competency.OWNERSHIP,
        difficulty=2,
        query="candidate ownership",
    )
    response = await adapter.retrieve(request)
    assert isinstance(response, RetrievalResponse)
    assert response.contract_version == "2.0"
    assert response.request_id == request.request_id
    assert isinstance(response.chunks, list)
    assert response.latency_ms is not None and response.latency_ms >= 0
    assert response.partial is False


# ---------------------------------------------------------------- request -> intent mapping


# ---------------------------------------------------------------- async behaviour


async def test_blocking_backend_does_not_block_the_event_loop():
    ticks = 0

    async def ticker():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    task = asyncio.create_task(ticker())
    try:
        await RAGAdapter(FakeBackend(delay=0.3)).retrieve(make_request())
    finally:
        task.cancel()
    assert ticks >= 15  # a blocked loop would have produced ~0


async def test_concurrent_calls_overlap_and_responses_do_not_cross():
    barrier = threading.Barrier(4, timeout=5)  # all four calls must be in flight at once

    def handler(intent, role):
        barrier.wait()
        return make_result([make_passage(f"id-{intent.query}", text=f"answer to {intent.query}")])

    backend = FakeBackend(handler)
    adapter = RAGAdapter(backend)
    requests = [make_request(query=f"q{i}", request_id=f"r{i}") for i in range(4)]
    responses = await asyncio.gather(*(adapter.retrieve(r) for r in requests))
    assert backend.max_active == 4 and len(backend.threads) == 4
    for i, response in enumerate(responses):
        assert response.request_id == f"r{i}"
        assert response.chunks[0].content == f"answer to q{i}"


async def test_many_concurrent_mixed_sources_with_one_failure_do_not_poison_the_rest():
    def handler(intent, role):
        if intent.query == "bad":
            raise ConnectionError("x")
        return make_result([make_passage(f"id-{intent.query}", namespace=intent.namespaces[0])])

    adapter = RAGAdapter(FakeBackend(handler))
    sources = [S.TECHNICAL, S.QUESTION, S.JOB]
    requests = [
        make_request(sources[i % 3], query="bad" if i == 5 else f"q{i}", request_id=f"r{i}")
        for i in range(30)
    ]
    results = await asyncio.gather(*(adapter.retrieve(r) for r in requests), return_exceptions=True)
    assert isinstance(results[5], ConnectionError)
    ok = [r for i, r in enumerate(results) if i != 5]
    assert all(isinstance(r, RetrievalResponse) and len(r.chunks) == 1 for r in ok)


# ---------------------------------------------------------------- lazy model singleton


def test_lazy_singleton_builds_once_under_contention():
    built = []

    def factory():
        built.append(1)
        threading.Event().wait(0.05)  # widen the race window
        return object()

    lazy = LazySingleton(factory)
    results, start = [], threading.Barrier(16)

    def worker():
        start.wait()
        results.append(lazy.get())

    threads = [threading.Thread(target=worker) for _ in range(16)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(built) == 1 and len({id(r) for r in results}) == 1 and lazy.loaded


def test_lazy_singleton_retries_after_a_failed_build():
    attempts = []

    def factory():
        attempts.append(1)
        if len(attempts) == 1:
            raise OSError("download failed")
        return "model"

    lazy = LazySingleton(factory)
    with pytest.raises(OSError):
        lazy.get()
    assert not lazy.loaded and lazy.get() == "model"


def test_serialized_embedder_never_runs_two_encodes_at_once():
    state = {"active": 0, "max": 0}
    guard = threading.Lock()

    class Model:
        meta = {"model": "fake"}

        def encode(self, texts, batch_size=None):
            with guard:
                state["active"] += 1
                state["max"] = max(state["max"], state["active"])
            threading.Event().wait(0.02)
            with guard:
                state["active"] -= 1
            return texts

    embedder = SerializedEmbedder(LazySingleton(Model))
    threads = [threading.Thread(target=embedder.encode, args=(["x"],)) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert state["max"] == 1 and embedder.meta == {"model": "fake"}


# ---------------------------------------------------------------- settings / factory


def test_statement_and_lock_timeouts_are_configurable_and_default_above_the_router_timeout():
    default = RAGSettings()
    assert default.statement_timeout_ms == 2500 and default.lock_timeout_ms == 1000
    s = RAGSettings.from_env({"RAG_STATEMENT_TIMEOUT_MS": "1800", "RAG_LOCK_TIMEOUT_MS": "200"})
    assert (s.statement_timeout_ms, s.lock_timeout_ms) == (1800, 200)
    for bad in ({"RAG_STATEMENT_TIMEOUT_MS": "0"}, {"RAG_LOCK_TIMEOUT_MS": "-5"}):
        with pytest.raises(ValueError):
            RAGSettings.from_env(bad)


def test_pool_connection_options_set_statement_and_lock_timeout():
    pytest.importorskip("psycopg_pool")
    from rag.retrieval.pool import PooledRetriever

    kwargs = PooledRetriever.connection_kwargs(3.0, 2500, 1000)
    assert kwargs["options"] == "-c statement_timeout=2500 -c lock_timeout=1000"
    assert kwargs["connect_timeout"] == 3


def test_dsn_ignores_a_generic_database_url():
    from rag.index import config

    other = "postgresql://backend:pw@prod-db:5432/app"
    assert "prod-db" not in config.get_dsn({"DATABASE_URL": other})
    assert config.get_dsn({"DATABASE_URL": other, "RAG_DATABASE_URL": "postgresql://r@h/x"}) == (
        "postgresql://r@h/x"
    )


def test_settings_from_env():
    s = RAGSettings.from_env(
        {
            "RAG_DATABASE_URL": "postgresql://u:p@db:5432/x",
            "RAG_ROLE": "recommender",
            "RAG_RERANK": "true",
            "RAG_POOL_MAX": "8",
            "RAG_POOL_TIMEOUT_SECONDS": "0.5",
            "RAG_DEVICE": "cpu",
            "RAG_FILTER_DIFFICULTY": "0",
            "RAG_DROP_LOW_CONFIDENCE": "yes",
        }
    )
    assert (s.role, s.rerank, s.pool_max, s.pool_timeout_seconds) == ("recommender", True, 8, 0.5)
    assert (s.device, s.filter_difficulty, s.drop_low_confidence) == ("cpu", False, True)
    assert RAGSettings.from_env({}) == RAGSettings()


@pytest.mark.parametrize(
    "env",
    [{"RAG_ROLE": "root"}, {"RAG_RERANK": "maybe"}, {"RAG_POOL_MIN": "0"}, {"RAG_POOL_MAX": "x"}],
)
def test_settings_reject_bad_values(env):
    with pytest.raises(ValueError):
        RAGSettings.from_env(env)


def test_factory_raises_a_clear_error_when_the_extra_is_missing(monkeypatch):
    import importlib.util

    real = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a: None if name == "psycopg_pool" else real(name, *a),
    )
    with pytest.raises(RAGUnavailableError, match=r"rag/requirements\.txt"):
        create_rag_adapter(RAGSettings())


def test_factory_raises_a_clear_error_when_the_database_is_unreachable_without_leaking_secrets():
    import importlib.util

    needed = ("psycopg", "psycopg_pool", "pgvector", "numpy", "sentence_transformers")
    if any(importlib.util.find_spec(m) is None for m in needed):  # avoid importing torch here
        pytest.skip("rag extra not installed")
    settings = RAGSettings(
        database_url="postgresql://user:s3cr3t@127.0.0.1:1/nodb", connect_timeout_seconds=1.0
    )
    with pytest.raises(RAGUnavailableError) as info:
        create_rag_adapter(settings)
    assert "127.0.0.1:1/nodb" in str(info.value) and "s3cr3t" not in str(info.value)
