"""Unit tests for src/retrieval/pipeline.py — metric instrumentation."""
from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from src.config import Settings
from src.observability.tracer import RAGTracer
from src.retrieval.pipeline import vector_search_pipeline


@pytest.fixture
def settings():
    return Settings(semantic_cache_url="", db_url="sqlite+aiosqlite:///./operational.db")


@pytest.fixture
def noop_tracer():
    return RAGTracer(public_key="", secret_key="", host="")


@pytest.mark.asyncio
async def test_rag_agent_iterations_observed_simple(settings, noop_tracer):
    """rag_agent_iterations is observed once for a simple (non-complex) query."""
    mock_client = AsyncMock()

    with (
        patch("src.retrieval.pipeline._expand_and_search", new=AsyncMock(return_value=[])),
        patch("src.retrieval.pipeline.rerank", new=AsyncMock(return_value=[])),
        patch("src.retrieval.pipeline.rag_agent_iterations") as mock_metric,
        patch("src.retrieval.pipeline.rag_chunks_per_query"),
        patch("src.retrieval.pipeline.rag_retrieval_confidence"),
    ):
        await vector_search_pipeline(
            query="test query",
            client=mock_client,
            settings=settings,
            tracer=noop_tracer,
            trace_id="t1",
            complexity="simple",
        )

    mock_metric.observe.assert_called_once_with(1.0)


@pytest.mark.asyncio
async def test_rag_agent_iterations_observed_complex(noop_tracer):
    """rag_agent_iterations reflects the actual iteration count for complex queries."""
    mock_client = AsyncMock()
    mock_chunk = {"content": "x", "content_hash": "h1", "rerank_score": 0.9, "score": 0.9}

    # _grade_chunks returns (accepted, sufficient=True) so the loop exits after 1 iteration
    with (
        patch(
            "src.retrieval.pipeline._expand_and_search",
            new=AsyncMock(return_value=[mock_chunk]),
        ),
        patch("src.retrieval.pipeline.rerank", new=AsyncMock(return_value=[mock_chunk])),
        patch(
            "src.retrieval.pipeline._grade_chunks",
            new=AsyncMock(return_value=([mock_chunk], True)),
        ),
        patch("src.retrieval.pipeline.rag_agent_iterations") as mock_metric,
        patch("src.retrieval.pipeline.rag_chunks_per_query"),
        patch("src.retrieval.pipeline.rag_retrieval_confidence"),
    ):
        settings_complex = Settings(
            semantic_cache_url="",
            db_url="sqlite+aiosqlite:///./operational.db",
            max_retrieval_iterations=3,
        )
        await vector_search_pipeline(
            query="complex query",
            client=mock_client,
            settings=settings_complex,
            tracer=noop_tracer,
            trace_id="t2",
            complexity="complex",
        )

    mock_metric.observe.assert_called_once()
    observed_val = mock_metric.observe.call_args[0][0]
    assert observed_val >= 1.0


# --- Models that actually ran (evaluation metadata) -----------------------------

_CHUNK = {"content": "x", "content_hash": "h1", "rerank_score": 0.9, "score": 0.9}


def _metric_patches():
    return (
        patch("src.retrieval.pipeline.rag_agent_iterations"),
        patch("src.retrieval.pipeline.rag_chunks_per_query"),
        patch("src.retrieval.pipeline.rag_retrieval_confidence"),
    )


async def _run(settings, noop_tracer, complexity, reranked, grade=None):
    m1, m2, m3 = _metric_patches()
    grader = patch(
        "src.retrieval.pipeline._grade_chunks",
        new=AsyncMock(return_value=grade or ([_CHUNK], True)),
    )
    with (
        patch("src.retrieval.pipeline._expand_and_search", new=AsyncMock(return_value=[_CHUNK])),
        patch("src.retrieval.pipeline.rerank", new=AsyncMock(return_value=reranked)),
        grader as graded, m1, m2, m3,
    ):
        _, metadata = await vector_search_pipeline(
            query="q", client=AsyncMock(), settings=settings, tracer=noop_tracer,
            trace_id="t", complexity=complexity,
        )
    return metadata, graded


@pytest.mark.asyncio
async def test_simple_query_reports_expansion_and_embedding_models_only(settings, noop_tracer):
    metadata, graded = await _run(settings, noop_tracer, "simple", [_CHUNK])
    graded.assert_not_called()
    assert metadata["models"] == {
        "query_expansion": settings.local_llm().model,
        "embedding": settings.embedding_model,
    }


@pytest.mark.asyncio
async def test_complex_query_reports_the_grader_only_when_it_ran(settings, noop_tracer):
    metadata, graded = await _run(settings, noop_tracer, "complex", [_CHUNK])
    graded.assert_awaited_once()
    assert metadata["models"]["retrieval_grader"] == settings.local_llm().model

    # Nothing survived reranking: the grader never runs, so it is not claimed.
    metadata, graded = await _run(settings, noop_tracer, "complex", [])
    graded.assert_not_called()
    assert "retrieval_grader" not in metadata["models"]


@pytest.mark.asyncio
async def test_reported_model_is_the_resolved_provider_model(noop_tracer):
    ollama = Settings(
        semantic_cache_url="", local_provider="ollama", ollama_model_router="llama3.2:3b",
    )
    metadata, _ = await _run(ollama, noop_tracer, "simple", [_CHUNK])
    # Under ollama the configured local_model is not what runs.
    assert metadata["models"]["query_expansion"] == "llama3.2:3b"
