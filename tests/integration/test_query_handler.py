"""Integration tests for src/generation/query_handler.py."""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.api.routes.query import QueryRequest
from src.api.routes.query import query as query_route
from src.config import Settings
from src.evaluation.sql_ground_truth import load_golden_cases
from src.generation.alignment_gate import AlignmentDecision
from src.generation.faithfulness_gate import GateDecision
from src.generation.query_handler import _direct_sql_answer, handle_query
from src.ingestion.schema_indexer import _SCHEMA_DESCRIPTIONS
from src.observability.tracer import RAGTracer
from src.retrieval.cache import SemanticCache
from src.retrieval.text_to_sql import CURATED_VIEW_COLUMNS

_SQL_GOLDEN = load_golden_cases("eval_data/golden_dataset.json")
# The judge is always mocked explicitly: an environment with no key abstains.
_GATE = "src.generation.query_handler.check_faithfulness"
_PASSED = GateDecision("passed")
# The alignment gate runs before faithfulness and is mocked the same way, so a
# real (network) judge call never happens in this file's unit-scoped tests.
_ALIGN = "src.generation.query_handler.check_alignment"
_ALIGNED = AlignmentDecision("passed")


def _wire(answer: str, is_abstention: bool = False) -> str:
    """Build a raw generator reply matching the GenerationResult JSON contract."""
    import json

    return json.dumps({"is_abstention": is_abstention, "answer": answer})


def _make_chunk(content: str = "The minimum staffing is 5.", doc_type: str = "compliance") -> dict:
    return {
        "content": content,
        "doc_type": doc_type,
        "venue": "Westbrook",
        "date": "2026-01-01",
        "shift_id": None,
        "page_num": 1,
        "rerank_score": 0.85,
        "content_hash": "abc123",
        "score": 0.85,
    }


def test_direct_sql_answer_only_accepts_one_safe_scalar() -> None:
    assert _direct_sql_answer([{"staff_count": 17}]) == "Staff count: 17."
    assert _direct_sql_answer([{"shift_id": "SH-006", "staff_count": 20}]) is None
    assert _direct_sql_answer([{"staff_count": 17}, {"staff_count": 18}]) is None
    assert _direct_sql_answer([{"met": True}]) is None
    assert _direct_sql_answer([{"answer": "first\nsecond"}]) is None


@pytest.fixture
def settings():
    return Settings(
        anthropic_api_key="",
        openai_api_key="",
        ollama_url="http://localhost:11434",
        db_url="sqlite+aiosqlite:///./operational.db",
        semantic_cache_url="",
    )


@pytest.fixture
def tracer():
    return RAGTracer(public_key="", secret_key="", host="")


@pytest.fixture
def cache(settings):
    return SemanticCache("", settings.embedding_model)


@pytest.mark.asyncio
async def test_vector_query_happy_path(settings, tracer, cache):
    mock_client = AsyncMock()
    mock_chunk = _make_chunk()

    with (
        patch(
            "src.generation.query_handler.classify_intent",
            return_value={"tool": "vector_search", "complexity": "simple"},
        ),
        patch(
            "src.generation.query_handler.vector_search_pipeline",
            return_value=([mock_chunk], {}),
        ),
        patch(
            "src.generation.query_handler.generate_local",
            return_value=_wire("The answer is 5 staff."),
        ),
        patch(_ALIGN, return_value=_ALIGNED),
        patch(_GATE, return_value=_PASSED),
    ):
        result = await handle_query(
            "What is minimum staffing?", mock_client, settings, tracer, cache
        )

    assert "answer" in result
    assert "trace_id" in result
    assert result["tool"] == "vector_search"
    assert len(result["citations"]) >= 1
    assert result["citations"][0]["doc_type"] == "compliance"


@pytest.mark.asyncio
async def test_bare_yes_no_draft_is_retried_once_then_kept_if_complete(settings, tracer, cache):
    mock_client = AsyncMock()
    mock_chunk = _make_chunk()

    with (
        patch(
            "src.generation.query_handler.classify_intent",
            return_value={"tool": "vector_search", "complexity": "simple"},
        ),
        patch(
            "src.generation.query_handler.vector_search_pipeline",
            return_value=([mock_chunk], {}),
        ),
        patch(
            "src.generation.query_handler.generate_local",
            side_effect=[
                _wire("No."),
                _wire("No — minimum staffing is 5, and only 3 were on shift."),
            ],
        ) as local_answer,
        patch(_ALIGN, return_value=_ALIGNED),
        patch(_GATE, return_value=_PASSED),
    ):
        result = await handle_query(
            "Did they meet minimum staffing?", mock_client, settings, tracer, cache
        )

    assert local_answer.call_count == 2
    assert result["answer"] == "No — minimum staffing is 5, and only 3 were on shift."
    assert result["latency_components"]["final_generation_retried_bare_yes_no"] is True
    assert len(result["citations"]) >= 1


@pytest.mark.asyncio
async def test_bare_yes_no_draft_still_bare_after_retry_abstains(settings, tracer, cache):
    mock_client = AsyncMock()
    mock_chunk = _make_chunk()

    with (
        patch(
            "src.generation.query_handler.classify_intent",
            return_value={"tool": "vector_search", "complexity": "simple"},
        ),
        patch(
            "src.generation.query_handler.vector_search_pipeline",
            return_value=([mock_chunk], {}),
        ),
        patch(
            "src.generation.query_handler.generate_local",
            side_effect=[_wire("No."), _wire("Yes.")],
        ) as local_answer,
        patch(_ALIGN, return_value=_ALIGNED),
        patch(_GATE, return_value=_PASSED),
    ):
        result = await handle_query(
            "Did they meet minimum staffing?", mock_client, settings, tracer, cache
        )

    assert local_answer.call_count == 2
    assert result["answer"] == "insufficient context"
    assert result["citations"] == []


@pytest.mark.asyncio
async def test_tabular_query_path(settings, tracer, cache):
    mock_client = AsyncMock()
    sql_result = {
        "rows": [{"venue": "Westbrook", "staff_count": 10}],
        "sql_used": "SELECT venue, staff_count FROM v_shift_summary",
        "view_names": ["v_shift_summary"],
        "trace_id": "t1",
    }

    with (
        patch(
            "src.generation.query_handler.classify_intent",
            return_value={"tool": "text_to_sql", "complexity": "simple"},
        ),
        patch("src.generation.query_handler.embed_query", return_value=[0.1] * 384),
        patch(
            "src.generation.query_handler.find_relevant_views",
            return_value=[{
                "view_name": "v_shift_summary",
                "columns": ["venue", "staff_count"],
                "description": "x",
            }],
        ),
        patch("src.generation.query_handler.text_to_sql_tool", return_value=sql_result),
        patch(
            "src.generation.query_handler.generate_local",
            return_value=_wire("10 staff worked."),
        ),
        patch(_ALIGN, return_value=_ALIGNED),
        patch(_GATE, return_value=_PASSED),
    ):
        result = await handle_query("How many staff?", mock_client, settings, tracer, cache)

    assert result["tool"] == "text_to_sql"
    assert any("sql_used" in c for c in result["citations"])
    assert result["answer"] == "10 staff worked."
    assert result["latency_components"]["direct_sql_response"] is False


@pytest.mark.asyncio
async def test_simple_scalar_sql_skips_answer_llm_but_is_judged(settings, tracer, cache):
    sql_result = {
        "rows": [{"staff_count": 17}],
        "sql_used": "SELECT staff_count FROM v_peak_staffing WHERE shift_id = 'SH-010'",
        "view_names": ["v_peak_staffing"],
        "latency": {"candidate_llm_calls": [{"latency_ms": 4.0, "timed_out": False}]},
    }
    with (
        patch("src.generation.query_handler.classify_intent", return_value={
            "tool": "text_to_sql", "complexity": "simple",
        }),
        patch("src.generation.query_handler.embed_query", return_value=[0.1] * 384),
        patch("src.generation.query_handler.find_relevant_views", return_value=[]),
        patch("src.generation.query_handler.text_to_sql_tool", return_value=sql_result) as sql_tool,
        patch("src.generation.query_handler.generate_local") as answer_llm,
        patch(_ALIGN, return_value=_ALIGNED),
        patch(_GATE, return_value=_PASSED) as gate,
    ):
        result = await handle_query(
            "What was the staff count?", AsyncMock(), settings, tracer, cache
        )
    assert result["answer"] == "Staff count: 17."
    assert result["latency_components"]["direct_sql_response"] is True
    assert result["latency_components"]["final_generation_ms"] == 0
    assert result["latency_components"]["sql"] == sql_result["latency"]
    assert sql_tool.call_args.kwargs["simple_sql"] is True
    assert result["citations"][0]["sql_used"] == sql_result["sql_used"]
    answer_llm.assert_not_called()
    assert "staff_count" in gate.call_args.kwargs["evidence"] and result["faithfulness_gate"] == {
        "outcome": "passed"}


@pytest.mark.asyncio
@pytest.mark.parametrize("case_id,status", [
    (18, "partial_schema_support"),
    (23, "unsupported_by_schema"),
])
async def test_schema_guard_returns_no_sql_rows_or_citations(
    settings, tracer, cache, case_id: int, status: str
):
    with (
        patch("src.generation.query_handler.classify_intent", return_value={
            "tool": "hybrid", "complexity": "complex",
        }),
        patch("src.generation.query_handler.vector_search_pipeline", return_value=(
            [_make_chunk()], {"retrieval_ms": 7.0, "reranking_ms": 3.0},
        )),
        patch("src.generation.query_handler.embed_query", return_value=[0.1] * 384),
        patch("src.generation.query_handler.find_relevant_views", return_value=[]),
        patch("src.retrieval.text_to_sql.generate_sql", new_callable=AsyncMock) as generate,
        patch("src.retrieval.text_to_sql.validate_sql", new_callable=AsyncMock) as validate,
        patch("src.retrieval.text_to_sql.execute_sql", new_callable=AsyncMock) as execute,
        patch("src.generation.query_handler.generate_local") as local_answer,
        patch("src.generation.query_handler.generate_cloud") as cloud_answer,
    ):
        result = await handle_query(
            _SQL_GOLDEN[case_id]["question"], AsyncMock(), settings, tracer, cache
        )
    assert result["schema_status"] == status
    assert result["rows"] == []
    assert result["citations"] == []
    assert result["missing_schema"]
    assert result["answer"].startswith("insufficient context:")
    assert result["latency_components"]["retrieval_ms"] == 7.0
    assert result["latency_components"]["reranking_ms"] == 3.0
    assert "unattributed_ms" in result["latency_components"]
    generate.assert_not_awaited()
    validate.assert_not_awaited()
    execute.assert_not_awaited()
    local_answer.assert_not_called()
    cloud_answer.assert_not_called()


def test_curated_schema_exposes_supervisor_and_shift_incident_count() -> None:
    assert "supervisor" in CURATED_VIEW_COLUMNS["v_shift_details"]
    assert {"shift_id", "incident_count"} <= CURATED_VIEW_COLUMNS["v_incident_by_shift"]
    indexed = {d["view_name"]: set(d["columns"]) for d in _SCHEMA_DESCRIPTIONS}
    assert "supervisor" in indexed["v_shift_details"]
    assert {"shift_id", "incident_count"} <= indexed["v_incident_by_shift"]


@pytest.mark.asyncio
@pytest.mark.parametrize("case_id", [10, 11, 20])
async def test_supported_schema_cases_reach_sql_execution(settings, tracer, cache, case_id: int):
    rows = [{"shift_id": "SH-003", "supervisor": "A. Lee", "incident_count": 2}]
    with (
        patch("src.generation.query_handler.classify_intent", return_value={
            "tool": "hybrid" if case_id == 20 else "text_to_sql", "complexity": "complex",
        }),
        patch("src.generation.query_handler.vector_search_pipeline", return_value=([], {})),
        patch("src.generation.query_handler.embed_query", return_value=[0.1] * 384),
        patch("src.generation.query_handler.find_relevant_views", return_value=[]),
        patch("src.retrieval.text_to_sql.generate_sql", new_callable=AsyncMock,
              return_value=["SELECT shift_id, supervisor FROM v_shift_details"]) as generate,
        patch("src.retrieval.text_to_sql.validate_sql", new_callable=AsyncMock,
              return_value=(True, "")) as validate,
        patch("src.retrieval.text_to_sql.execute_sql", new_callable=AsyncMock,
              return_value=rows) as execute,
        patch("src.generation.query_handler.generate_local", return_value=_wire("A. Lee; 2.")),
        patch("src.generation.query_handler.generate_cloud", return_value=_wire("A. Lee; 2.")),
        patch(_ALIGN, return_value=_ALIGNED),
        patch(_GATE, return_value=_PASSED),
    ):
        result = await handle_query(
            _SQL_GOLDEN[case_id]["question"], AsyncMock(), settings, tracer, cache
        )
    assert "schema_status" not in result
    generate.assert_awaited()
    validate.assert_awaited()
    execute.assert_awaited()
    assert result["citations"][-1]["row_count"] == 1


@pytest.mark.asyncio
async def test_query_api_exposes_structured_schema_guard_result() -> None:
    request = MagicMock()
    guarded = {
        "answer": "insufficient context: No curated view exposes supervisor.",
        "citations": [], "rows": [], "schema_status": "unsupported_by_schema",
        "missing_schema": [{
            "kind": "field", "name": "supervisor",
            "detail": "No curated view exposes supervisor.",
        }],
        "trace_id": "trace", "route": "simple", "tool": "text_to_sql", "latency_ms": 1.0,
    }
    with patch("src.generation.query_handler.handle_query", return_value=guarded):
        response = await query_route(
            request, QueryRequest(query="Who supervised shift SH-003?"), MagicMock()
        )
    payload = response.model_dump(exclude_none=True)
    assert payload["schema_status"] == "unsupported_by_schema"
    assert payload["rows"] == []
    assert payload["missing_schema"][0]["name"] == "supervisor"
    assert payload["sql_citations"] == []
    assert payload["vector_citations"] == []


@pytest.mark.asyncio
async def test_cache_hit_skips_retrieval(settings, tracer):
    # This is a handler control-flow test. Semantic similarity is covered by
    # test_cache; avoiding model construction keeps the bypass assertion local.
    cache = SemanticCache("", settings.embedding_model)
    cached_resp = {
        "answer": "cached answer",
        "citations": [],
        "abstained": False,  # explicit bool required to count as a hit (query_handler.py:126-135)
        "trace_id": "cached-trace",
        "route": "simple",
        "tool": "vector_search",
        "latency_ms": 10.0,
    }
    mock_client = AsyncMock()

    with (
        patch.object(cache, "get", return_value=cached_resp),
        patch("src.generation.query_handler.classify_intent") as route,
        patch("src.generation.query_handler.vector_search_pipeline") as retrieval,
    ):
        result = await handle_query("same query again", mock_client, settings, tracer, cache)

    assert result["answer"] == "cached answer"
    assert result["trace_id"] == "cached-trace"
    route.assert_not_called()
    retrieval.assert_not_called()


@pytest.mark.asyncio
async def test_empty_results_returns_insufficient_context(settings, tracer, cache):
    mock_client = AsyncMock()

    with (
        patch(
            "src.generation.query_handler.classify_intent",
            return_value={"tool": "vector_search", "complexity": "simple"},
        ),
        patch("src.generation.query_handler.vector_search_pipeline", return_value=([], {})),
    ):
        result = await handle_query("unknowable question", mock_client, settings, tracer, cache)

    assert result["answer"] == "insufficient context"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        "insufficient context",
        "I cannot find any information about the price of a schooner of beer at "
        "Westbrook Demo Club in the provided context.",
        "I'm unable to provide the price of a schooner of beer at Westbrook Demo Club as the "
        "information is not included in the provided context.",
        "The price of a schooner of beer at Westbrook Demo Club is not provided "
        "in the given context.",
        "No information about a dress code for entry to Westbrook Demo Club is "
        "provided in the given context.",
        "I cannot find information about the cost to book a function room at "
        "Westbrook Demo Club in the provided context.",
        "The provided context does not contain information about when Westbrook "
        "Demo Club was founded.",
        "The provided context does not include information about when Westbrook "
        "Demo Club was founded.",
        "No information provided in the given context about a dress code for entry to "
        "Westbrook Demo Club.",
        "No information provided about a dress code for entry to Westbrook Demo Club in the "
        "given context.",
        "Based on the provided context, there is no information about the cost to book "
        "a function room at Westbrook Demo Club.",
        "I'm unable to provide the cost to book a function room at Westbrook Demo Club as the "
        "information is not present in the given context.",
        "The context provided does not contain information about a member loyalty "
        "program at Westbrook Demo Club.",
        "The provided context does not contain any information about a member loyalty "
        "program at Westbrook Demo Club.",
        "The context provided does not include any information about a member loyalty "
        "program at Westbrook Demo Club. Therefore, I cannot provide an answer to this "
        "question based on the given context.",
    ],
)
async def test_generated_abstention_clears_citations(settings, tracer, cache, answer):
    """An explicit is_abstention=true must never present unrelated evidence, and
    the prose in the ignored `answer` field must never leak into the response —
    only the canonical 'insufficient context' wording is ever shown (D-006: no
    free-text regex classifies new generation output)."""
    mock_client = AsyncMock()

    with (
        patch(
            "src.generation.query_handler.classify_intent",
            return_value={"tool": "vector_search", "complexity": "simple"},
        ),
        patch(
            "src.generation.query_handler.vector_search_pipeline",
            return_value=([_make_chunk()], {}),
        ),
        patch(
            "src.generation.query_handler.generate_local",
            return_value=_wire(answer, is_abstention=True),
        ),
        patch(_ALIGN, return_value=_ALIGNED),
        patch(_GATE, return_value=_PASSED),
    ):
        result = await handle_query("unsupported question", mock_client, settings, tracer, cache)

    assert result["answer"] == "insufficient context"
    assert result["citations"] == []
    assert result["faithfulness_gate"] == {"outcome": "skipped_generated_abstention"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        "No information about a dress code for entry to Westbrook Demo Club is "
        "provided in the given context.",
        "I cannot find information about the cost to book a function room at "
        "Westbrook Demo Club in the provided context.",
    ],
)
async def test_cached_live_abstention_clears_stale_citations(settings, tracer, cache, answer):
    cached = {
        "answer": answer,
        "citations": [{"doc_type": "procedure"}],
        "abstained": True,
        "trace_id": "cached-trace",
        "route": "simple",
        "tool": "vector_search",
        "latency_ms": 1.0,
    }
    with patch.object(cache, "get", return_value=cached):
        result = await handle_query("member loyalty", AsyncMock(), settings, tracer, cache)
    assert result["citations"] == []


@pytest.mark.asyncio
async def test_cached_supported_answer_keeps_citations(settings, tracer, cache):
    cached = {
        "answer": "The procedure requires two signatures.",
        "citations": [{"doc_type": "procedure"}],
        "abstained": False,
        "trace_id": "cached-trace",
        "route": "simple",
        "tool": "vector_search",
        "latency_ms": 1.0,
    }
    with patch.object(cache, "get", return_value=cached):
        result = await handle_query("signature requirement", AsyncMock(), settings, tracer, cache)
    assert result["citations"] == cached["citations"]


@pytest.mark.asyncio
async def test_legacy_cache_entry_without_abstained_key_is_a_miss(settings, tracer, cache):
    """Refuse side: an entry with no `abstained` key is not served (query_handler.py:126-135).

    Retrieval and generation run instead, and the stale legacy answer is not returned.
    """
    legacy = {
        "answer": "legacy answer",
        "citations": [{"doc_type": "procedure"}],
        "trace_id": "cached-trace",
        "route": "simple",
        "tool": "vector_search",
        "latency_ms": 1.0,
    }
    with (
        patch.object(cache, "get", return_value=legacy),
        patch(
            "src.generation.query_handler.classify_intent",
            return_value={"tool": "vector_search", "complexity": "simple"},
        ),
        patch(
            "src.generation.query_handler.vector_search_pipeline",
            return_value=([_make_chunk()], {}),
        ) as retrieval,
        patch(
            "src.generation.query_handler.generate_local",
            return_value=_wire("Fresh answer."),
        ),
        patch(_ALIGN, return_value=_ALIGNED),
        patch(_GATE, return_value=_PASSED),
    ):
        result = await handle_query("signature requirement", AsyncMock(), settings, tracer, cache)
    retrieval.assert_awaited_once()
    assert result["answer"] == "Fresh answer."


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["input", "output"])
async def test_pii_span_logged(settings, cache, stage):
    """Input- and output-path redaction must each emit a pii_redaction Langfuse span."""
    mock_tracer = MagicMock()
    mock_tracer.start_trace.return_value = ("trace-pii", MagicMock())

    with (
        patch(
            "src.generation.query_handler.classify_intent",
            return_value={"tool": "vector_search", "complexity": "simple"},
        ),
        patch(
            "src.generation.query_handler.vector_search_pipeline",
            return_value=([_make_chunk()], {}),
        ),
        patch("src.generation.query_handler.generate_local", return_value=_wire("answer text")),
        patch(_ALIGN, return_value=_ALIGNED),
        patch(_GATE, return_value=_PASSED),
    ):
        await handle_query("hello world", AsyncMock(), settings, mock_tracer, cache)

    spans = [
        c for c in mock_tracer.log_span.call_args_list
        if c.kwargs.get("name") == "pii_redaction"
        and c.kwargs.get("metadata", {}).get("stage") == stage
    ]
    assert spans, f"expected a pii_redaction span with stage={stage}"


# PLAN-009: schema-capability fallback boundary and evidence-aware redaction.
def _sql_route_patches(sql_result: dict):
    return (
        patch("src.generation.query_handler.classify_intent", return_value={
            "tool": "text_to_sql", "complexity": "simple",
        }),
        patch("src.generation.query_handler.embed_query", return_value=[0.1] * 384),
        patch("src.generation.query_handler.find_relevant_views", return_value=[]),
        patch("src.generation.query_handler.text_to_sql_tool", return_value=sql_result),
    )


@pytest.mark.asyncio
async def test_schema_capability_gap_falls_back_to_document_retrieval(settings, tracer, cache):
    # Both fields are required (query_handler.py:299-302): failure_kind is authoritative.
    sql_result = {"rows": [], "error": "no valid candidates",
                  "fallback_reason": "schema_capability_gap",
                  "failure_kind": "schema_capability_gap"}
    chunk = _make_chunk("Total patron count (peak): 312", doc_type="shift_log")
    route, embed, views, sql_tool = _sql_route_patches(sql_result)
    with (
        route, embed, views, sql_tool,
        patch("src.generation.query_handler.vector_search_pipeline",
              return_value=([chunk], {})) as retrieval,
        patch("src.generation.query_handler.generate_local", return_value=_wire("312 patrons.")),
        patch(_ALIGN, return_value=_ALIGNED),
        patch(_GATE, return_value=_PASSED),
    ):
        result = await handle_query(
            "What was the peak patron count during shift SH-001?", AsyncMock(),
            settings, tracer, cache,
        )
    retrieval.assert_awaited_once()
    assert result["tool"] == "text_to_sql"
    assert result["answer"] == "312 patrons."
    assert result["citations"][0]["snippet"] == "Total patron count (peak): 312"
    assert result["latency_components"]["sql_schema_fallback"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_kind", ["candidate_alias_rejected", None])
async def test_fallback_reason_alone_does_not_fall_back_to_documents(
    settings, tracer, cache, failure_kind
):
    """Refuse side: query_handler.py:299-302 needs failure_kind == "schema_capability_gap"
    too; an alias-only rejection or a missing failure_kind keeps fallback_reason only for
    compatibility and must not trigger document retrieval."""
    sql_result = {"rows": [], "error": "no valid candidates",
                  "fallback_reason": "schema_capability_gap"}
    if failure_kind is not None:
        sql_result["failure_kind"] = failure_kind
    route, embed, views, sql_tool = _sql_route_patches(sql_result)
    with (
        route, embed, views, sql_tool,
        patch("src.generation.query_handler.vector_search_pipeline") as retrieval,
    ):
        result = await handle_query(
            "What was the peak patron count during shift SH-001?", AsyncMock(),
            settings, tracer, cache,
        )
    retrieval.assert_not_called()
    assert result["latency_components"]["sql_schema_fallback"] is False


@pytest.mark.asyncio
async def test_valid_sql_with_zero_rows_does_not_fall_back(settings, tracer, cache):
    sql_result = {"rows": [], "sql_used": "SELECT supervisor FROM v_shift_details "
                  "WHERE shift_id = 'SH-999'", "view_names": ["v_shift_details"]}
    route, embed, views, sql_tool = _sql_route_patches(sql_result)
    with (
        route, embed, views, sql_tool,
        patch("src.generation.query_handler.vector_search_pipeline") as retrieval,
    ):
        result = await handle_query(
            "Who supervised shift SH-999?", AsyncMock(), settings, tracer, cache
        )
    retrieval.assert_not_called()
    assert result["answer"] == "insufficient context"
    assert result["latency_components"]["sql_schema_fallback"] is False


def _name_flagging_engines(names: tuple[str, ...]):
    """Fake Presidio engines that flag every occurrence of `names` as PERSON."""
    def analyze(text, **_):
        results = []
        for name in names:
            start = text.find(name)
            while start != -1:
                results.append(MagicMock(start=start, end=start + len(name), entity_type="PERSON"))
                start = text.find(name, start + 1)
        return results

    def anonymize(text, analyzer_results):
        for r in sorted(analyzer_results, key=lambda r: r.start, reverse=True):
            text = text[:r.start] + "<PERSON>" + text[r.end:]
        return MagicMock(text=text)

    return MagicMock(analyze=analyze), MagicMock(anonymize=anonymize)


@pytest.mark.asyncio
async def test_supervisor_name_from_sql_row_is_not_redacted(settings, tracer, cache):
    sql_result = {"rows": [{"supervisor": "J. Thompson"}],
                  "sql_used": "SELECT supervisor FROM v_shift_details WHERE shift_id = 'SH-003'",
                  "view_names": ["v_shift_details"]}
    route, embed, views, sql_tool = _sql_route_patches(sql_result)
    with (
        route, embed, views, sql_tool,
        patch("src.guardrails.pii_redactor._get_engines",
              return_value=_name_flagging_engines(("J. Thompson",))),
        patch(_ALIGN, return_value=_ALIGNED),
        patch(_GATE, return_value=_PASSED),
    ):
        result = await handle_query(
            "Who supervised shift SH-003?", AsyncMock(), settings, tracer, cache
        )
    assert result["answer"] == "Supervisor: J. Thompson."


_ROLE_QUESTION = "Did Westbrook Demo Club meet its security staffing requirement on 2026-05-25?"
_ROLE_ROWS = [{
    "venue": "Westbrook Demo Club", "date": "2026-05-25", "role": "security",
    "required_count": 3, "count": 2, "gap": -1,
}]


async def _run_role_question(settings, tracer, cache, sql_used: str, view: str):
    """Real check_alignment with only its judge call mocked; returns (result, judge, cache_set)."""
    sql_result = {"rows": _ROLE_ROWS, "sql_used": sql_used, "view_names": [view]}
    route, embed, views, sql_tool = _sql_route_patches(sql_result)
    keyed = settings.model_copy(update={"openrouter_api_key": "test-key"})
    with (
        route, embed, views, sql_tool,
        patch("src.generation.query_handler.generate_local",
              return_value=_wire("No, only 2 of 3 security staff were on shift.")),
        patch("src.generation.alignment_gate.chat", AsyncMock(return_value="yes")) as judge,
        patch(_GATE, return_value=_PASSED),
        patch.object(cache, "set", AsyncMock()) as cache_set,
    ):
        result = await handle_query(_ROLE_QUESTION, AsyncMock(), keyed, tracer, cache)
    return result, judge, cache_set


@pytest.mark.asyncio
async def test_unprovable_role_abstains_without_judge_or_cache(settings, tracer, cache):
    """Refuse side: v_peak_staffing has no `role` column, so the row's role is not trusted
    (alignment_constraints.py:46,77-78) -> indeterminate -> skipped_due_to_alignment
    (query_handler.py:452-466); not in DETERMINISTIC_REJECT_REASONS so never cached."""
    result, judge, cache_set = await _run_role_question(
        settings, tracer, cache,
        "SELECT * FROM v_peak_staffing", "v_peak_staffing",
    )
    judge.assert_not_awaited()
    assert result["faithfulness_gate"] == {"outcome": "skipped_due_to_alignment"}
    assert result["alignment_gate"]["outcome"] == "indeterminate"
    assert result["citations"] == []
    cache_set.assert_not_awaited()


@pytest.mark.asyncio
async def test_provable_role_reaches_judge_and_delivers_answer(settings, tracer, cache):
    """Answer side: v_staffing_gap exposes `role`, the row matches, so the semantic judge
    runs and the draft is delivered with its SQL citation."""
    result, judge, _ = await _run_role_question(
        settings, tracer, cache,
        "SELECT * FROM v_staffing_gap", "v_staffing_gap",
    )
    judge.assert_awaited_once()
    assert result["answer"] == "No, only 2 of 3 security staff were on shift."
    assert result["alignment_gate"] == {"outcome": "passed"}
    assert result["faithfulness_gate"] == {"outcome": "passed"}
    assert any("sql_used" in c for c in result["citations"])


async def _run_with_raw_reply(settings, tracer, cache, raw: str):
    """Run a vector query whose generator returns `raw`; returns (result, cache_set)."""
    with (
        patch("src.generation.query_handler.classify_intent",
              return_value={"tool": "vector_search", "complexity": "simple"}),
        patch("src.generation.query_handler.vector_search_pipeline",
              return_value=([_make_chunk()], {})),
        patch("src.generation.query_handler.generate_local", return_value=raw),
        patch(_ALIGN, return_value=_ALIGNED),
        patch(_GATE, return_value=_PASSED),
        patch.object(cache, "set", AsyncMock()) as cache_set,
    ):
        result = await handle_query(
            "What is minimum staffing?", AsyncMock(), settings, tracer, cache
        )
    return result, cache_set


@pytest.mark.asyncio
async def test_prose_wrapped_json_reply_is_insufficient_context_and_not_cached(
    settings, tracer, cache
):
    """Refuse side: parse_generation_result returns None for prose around the JSON
    (generation_result.py:36-46) -> query_handler.py:395-402 answers "insufficient context"
    with generation_cacheable=False."""
    raw = 'Sure:\n' + _wire("The answer is 5 staff.") + '\nThanks.'
    result, cache_set = await _run_with_raw_reply(settings, tracer, cache, raw)
    assert result["answer"] == "insufficient context"
    assert result["citations"] == []
    cache_set.assert_not_awaited()


@pytest.mark.asyncio
async def test_bare_json_reply_is_delivered_and_cached(settings, tracer, cache):
    """Answer side: the same payload with nothing around it parses and is delivered."""
    result, cache_set = await _run_with_raw_reply(
        settings, tracer, cache, _wire("The answer is 5 staff.")
    )
    assert result["answer"] == "The answer is 5 staff."
    assert len(result["citations"]) >= 1
    cache_set.assert_awaited_once()


# --- Evaluation-only evidence (EvalEvidence) ----------------------------------
#
# handle_query fills an EvalEvidence sink only when one is passed. These tests
# pin that the sink never changes the response or the cache payload, records
# only the stages/models that actually ran, and captures the exact context
# blocks of the prompt supplied to generation, and only on explicit opt-in.
#
# Gate model ids come only from the gates' own `chat` call boundary, so the
# default helpers below run the REAL alignment and faithfulness gates with just
# their `chat` mocked (and a fake key so they reach it). Passing `align=`/`gate=`
# instead mocks the whole gate function with a fixed outcome: no `chat` call
# happens, so no gate model may be recorded whatever that outcome says.

import asyncio  # noqa: E402
import inspect  # noqa: E402

from src.generation import query_handler as _qh  # noqa: E402
from src.generation.query_handler import EvalEvidence  # noqa: E402

_ALIGN_CHAT = "src.generation.alignment_gate.chat"
_GATE_CHAT = "src.generation.faithfulness_gate.chat"
_FAKE_KEY = "test-key-not-real"

_LONG_CHUNK = "Minimum staffing at Westbrook on 2026-01-01 is 5 licensed staff. " * 8
_VOLATILE = ("trace_id", "latency_ms", "latency_components")


def _stable(payload: dict) -> dict:
    return {k: v for k, v in payload.items() if k not in _VOLATILE}


def _gate_patches(align=None, gate=None, align_chat=None, gate_chat=None):
    """Real gates with only `chat` mocked, unless a whole-gate outcome is given."""
    return (
        patch(_ALIGN, return_value=align) if align is not None
        else patch(_ALIGN_CHAT, align_chat or AsyncMock(return_value="yes")),
        patch(_GATE, return_value=gate) if gate is not None
        else patch(_GATE_CHAT, gate_chat or AsyncMock(return_value="yes")),
    )


def _vector_patches(chunk: dict, local=None, **gates):
    return (
        patch("src.generation.query_handler.classify_intent",
              return_value={"tool": "vector_search", "complexity": "simple"}),
        patch("src.generation.query_handler.vector_search_pipeline", return_value=(
            [chunk], {"models": {"query_expansion": "small/x", "embedding": "emb/y"}},
        )),
        patch("src.generation.query_handler.generate_local",
              return_value=_wire("Minimum staffing is 5.")) if local is None else local,
        *_gate_patches(**gates),
    )


def _keyed(settings):
    return settings.model_copy(update={"openrouter_api_key": _FAKE_KEY})


async def _run_vector(settings, tracer, chunk, evidence=None, *, keyed=True, **kwargs):
    cache = MagicMock()
    cache.get = AsyncMock(return_value=None)
    cache.set = AsyncMock()
    patches = _vector_patches(chunk, **kwargs)
    run_settings = _keyed(settings) if keyed else settings
    with patches[0], patches[1], patches[2] as local, patches[3] as align, patches[4] as gate:
        extra = {} if evidence is None else {"eval_evidence": evidence}
        result = await handle_query(
            "What is minimum staffing?", AsyncMock(), run_settings, tracer, cache, **extra
        )
    _run_vector.align, _run_vector.gate = align, gate
    return result, cache, local


def test_eval_evidence_is_keyword_only_and_off_by_default() -> None:
    param = inspect.signature(handle_query).parameters["eval_evidence"]
    assert param.kind is inspect.Parameter.KEYWORD_ONLY
    assert param.default is None
    assert EvalEvidence().capture_generation_contexts is False


@pytest.mark.asyncio
async def test_eval_evidence_never_changes_response_or_cache_payload(settings, tracer):
    chunk = _make_chunk(content=_LONG_CHUNK)
    plain, plain_cache, _ = await _run_vector(settings, tracer, chunk)
    evidence = EvalEvidence(capture_generation_contexts=True)
    captured, captured_cache, _ = await _run_vector(settings, tracer, chunk, evidence)

    assert set(captured) == set(plain)
    assert _stable(captured) == _stable(plain)
    plain_cache.set.assert_awaited_once()
    captured_cache.set.assert_awaited_once()
    plain_payload = plain_cache.set.await_args.args[1]
    cached_payload = captured_cache.set.await_args.args[1]
    assert set(cached_payload) == set(plain_payload)
    assert _stable(cached_payload) == _stable(plain_payload)
    # Evidence exists, yet none of it leaked into the response or the cache.
    assert evidence.generation_contexts and evidence.models
    for payload in (captured, cached_payload):
        text = repr(payload)
        assert _LONG_CHUNK not in text
        assert "generation_contexts" not in text and "eval_evidence" not in text
        assert "models" not in payload and "stages" not in payload


@pytest.mark.asyncio
async def test_default_evidence_records_models_without_capturing_contexts(settings, tracer):
    evidence = EvalEvidence()
    await _run_vector(settings, tracer, _make_chunk(), evidence)

    assert evidence.cache_hit is False
    assert evidence.generation_prompt_built is True
    assert evidence.generation_contexts is None  # lightweight metadata only
    assert evidence.stages == [
        "router", "retrieval", "generation", "alignment_gate", "faithfulness_gate",
    ]
    local = settings.local_llm()
    assert evidence.models == {
        "router": settings.local_llm(settings.router_model).model,
        "query_expansion": "small/x",
        "embedding": "emb/y",
        "generation": local.model,
        "alignment_gate": settings.gate_model,
        "faithfulness_gate": settings.gate_model,
    }
    assert evidence.generation_skipped_reason is None


@pytest.mark.asyncio
async def test_captured_contexts_are_verbatim_blocks_of_the_generation_prompt(settings, tracer):
    chunk = _make_chunk(content=_LONG_CHUNK)
    evidence = EvalEvidence(capture_generation_contexts=True)
    _, _, local = await _run_vector(settings, tracer, chunk, evidence)

    supplied_prompt = local.call_args.kwargs["prompt"]
    assert evidence.generation_contexts, "full capture recorded no contexts"
    for block in evidence.generation_contexts:
        assert block in supplied_prompt
    # The metadata the generator saw (date/venue/shift/page) is part of the
    # evidence, not just the chunk body.
    (block,) = evidence.generation_contexts
    assert block.startswith(
        "[1] doc_type=compliance venue=Westbrook date=2026-01-01 shift_id=None page=1\n"
    )
    assert block.endswith(_LONG_CHUNK)


@pytest.mark.asyncio
async def test_hybrid_capture_includes_sql_table_and_document_blocks(settings, tracer, cache):
    rows = [{"shift_id": "SH-003", "staff_count": 4}]
    sql_result = {
        "rows": rows, "sql_used": "SELECT shift_id, staff_count FROM v_staffing",
        "view_names": ["v_staffing"], "trace_id": "t",
        "latency": {"candidate_llm_calls": [
            {"model": "openai/gpt-oss-120b", "phase": "primary"},
            {"model": "qwen/qwen3-30b-a3b-instruct-2507", "phase": "fallback"},
        ]},
    }
    evidence = EvalEvidence(capture_generation_contexts=True)
    with (
        patch("src.generation.query_handler.classify_intent",
              return_value={"tool": "hybrid", "complexity": "complex"}),
        patch("src.generation.query_handler.vector_search_pipeline",
              return_value=([_make_chunk()], {})),
        patch("src.generation.query_handler.embed_query", return_value=[0.1] * 384),
        patch("src.generation.query_handler.find_relevant_views", return_value=[]),
        patch("src.generation.query_handler.text_to_sql_tool", return_value=sql_result),
        patch("src.generation.query_handler.generate_local",
              return_value=_wire("SH-003 had 4 staff.")) as local,
        patch(_ALIGN, return_value=_ALIGNED),
        patch(_GATE, return_value=_PASSED),
    ):
        await handle_query(
            "How many staff on SH-003?", AsyncMock(), settings, tracer, cache,
            eval_evidence=evidence,
        )

    prompt = local.call_args.kwargs["prompt"]
    sql_block, doc_block = evidence.generation_contexts
    assert sql_block.startswith("## Database Result (SQL)\nshift_id | staff_count\n--- | ---\n")
    assert doc_block.startswith("[1] doc_type=compliance venue=Westbrook date=2026-01-01 page=1")
    assert sql_block in prompt and doc_block in prompt
    assert evidence.models["sql_candidate"] == [
        "openai/gpt-oss-120b", "qwen/qwen3-30b-a3b-instruct-2507",
    ]
    assert evidence.models["embedding"] == settings.embedding_model
    assert evidence.stages[:4] == ["router", "retrieval", "sql_schema_linking", "sql"]


@pytest.mark.asyncio
async def test_direct_sql_answer_records_no_generation_model(settings, tracer, cache):
    sql_result = {
        "rows": [{"staff_count": 17}], "sql_used": "SELECT staff_count FROM v",
        "view_names": ["v"], "trace_id": "t",
        "latency": {"candidate_llm_calls": [{"model": "openai/gpt-oss-120b"}]},
    }
    evidence = EvalEvidence(capture_generation_contexts=True)
    align_patch, gate_patch = _gate_patches()
    with (
        patch("src.generation.query_handler.classify_intent",
              return_value={"tool": "text_to_sql", "complexity": "simple"}),
        patch("src.generation.query_handler.embed_query", return_value=[0.1] * 384),
        patch("src.generation.query_handler.find_relevant_views", return_value=[]),
        patch("src.generation.query_handler.text_to_sql_tool", return_value=sql_result),
        patch("src.generation.query_handler.generate_local") as local,
        patch("src.generation.query_handler.generate_cloud") as cloud,
        align_patch,
        gate_patch,
    ):
        result = await handle_query(
            "How many staff?", AsyncMock(), _keyed(settings), tracer, cache,
            eval_evidence=evidence,
        )

    assert result["answer"] == "Staff count: 17."
    local.assert_not_called()
    cloud.assert_not_called()
    assert "generation" not in evidence.stages and "generation" not in evidence.models
    assert evidence.generation_skipped_reason == "direct_sql_answer"
    assert evidence.generation_prompt_built is False
    assert evidence.generation_contexts is None
    assert evidence.models["sql_candidate"] == ["openai/gpt-oss-120b"]
    # Both gates still judged the direct answer, through their chat boundary.
    assert evidence.models["alignment_gate"] == settings.gate_model
    assert evidence.models["faithfulness_gate"] == settings.gate_model


@pytest.mark.asyncio
async def test_no_context_records_no_generation_or_gate_models(settings, tracer, cache):
    evidence = EvalEvidence()
    with (
        patch("src.generation.query_handler.classify_intent",
              return_value={"tool": "vector_search", "complexity": "simple"}),
        patch("src.generation.query_handler.vector_search_pipeline", return_value=([], {})),
        patch(_ALIGN) as align,
        patch(_GATE) as gate,
    ):
        result = await handle_query(
            "Unknown?", AsyncMock(), settings, tracer, cache, eval_evidence=evidence,
        )
    assert result["faithfulness_gate"]["outcome"] == "skipped_no_context"
    align.assert_not_called()
    gate.assert_not_called()
    assert evidence.stages == ["router", "retrieval"]
    assert set(evidence.models) == {"router"}  # the patched pipeline reported no models
    assert evidence.generation_skipped_reason == "no_context"
    assert evidence.generation_prompt_built is False


@pytest.mark.asyncio
async def test_schema_guard_records_no_sql_candidate_model(settings, tracer, cache):
    guarded = {
        "rows": [], "sql_used": None, "view_names": [], "trace_id": "t",
        "schema_status": "unsupported_by_schema",
        "missing_schema": [{"kind": "field", "name": "x", "detail": "No view has x."}],
        "explanation": "No view has x.",
        "latency": {"candidate_llm_calls": [], "attempts": []},
    }
    evidence = EvalEvidence()
    with (
        patch("src.generation.query_handler.classify_intent",
              return_value={"tool": "text_to_sql", "complexity": "simple"}),
        patch("src.generation.query_handler.embed_query", return_value=[0.1] * 384),
        patch("src.generation.query_handler.find_relevant_views", return_value=[]),
        patch("src.generation.query_handler.text_to_sql_tool", return_value=guarded),
    ):
        await handle_query("x?", AsyncMock(), settings, tracer, cache, eval_evidence=evidence)
    assert "sql_candidate" not in evidence.models
    assert "generation" not in evidence.models
    assert evidence.stages == ["router", "sql_schema_linking", "sql"]
    assert evidence.generation_skipped_reason == "schema_guard"


_GATE_STAGES = ("alignment_gate", "faithfulness_gate")


def _assert_gate_absent(evidence: EvalEvidence, stage: str) -> None:
    """A gate that never crossed its `chat` boundary is claimed nowhere."""
    assert stage not in evidence.stages
    assert stage not in evidence.models


def _assert_gate_present(evidence: EvalEvidence, stage: str, model: str) -> None:
    assert stage in evidence.stages
    assert evidence.models[stage] == model


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "alignment",
    [
        AlignmentDecision("passed"),
        AlignmentDecision("rejected", "semantic_mismatch"),
        AlignmentDecision("judge_error", "unknown", "RuntimeError"),
        AlignmentDecision("rejected", "date_mismatch"),
        AlignmentDecision("indeterminate", "unknown"),
    ],
)
async def test_alignment_outcome_never_implies_a_model_call(settings, tracer, alignment):
    """A gate function that never reached `chat` claims no stage or model, whatever it returns."""
    evidence = EvalEvidence()
    gate_chat = AsyncMock(return_value="yes")
    await _run_vector(settings, tracer, _make_chunk(), evidence, align=alignment,
                      gate_chat=gate_chat)
    _assert_gate_absent(evidence, "alignment_gate")
    if alignment.passed:  # faithfulness ran for real and crossed its boundary
        gate_chat.assert_awaited_once()
        _assert_gate_present(evidence, "faithfulness_gate", settings.gate_model)
    else:  # a failed alignment skips the faithfulness gate entirely
        gate_chat.assert_not_awaited()
        _assert_gate_absent(evidence, "faithfulness_gate")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "decision",
    [
        GateDecision("passed"),
        GateDecision("rejected"),
        GateDecision("judge_error", "RuntimeError"),
        GateDecision("skipped_no_api_key"),
    ],
)
async def test_faithfulness_outcome_never_implies_a_model_call(settings, tracer, decision):
    evidence = EvalEvidence()
    await _run_vector(settings, tracer, _make_chunk(), evidence, gate=decision)
    _assert_gate_absent(evidence, "faithfulness_gate")
    _assert_gate_present(evidence, "alignment_gate", settings.gate_model)  # real, called


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("chat", "outcome"),
    [
        (AsyncMock(return_value="yes"), {"outcome": "passed"}),
        (AsyncMock(return_value="no"), {"outcome": "rejected", "reason": "semantic_mismatch"}),
        (AsyncMock(return_value="maybe"), {"outcome": "indeterminate", "reason": "unknown"}),
        (AsyncMock(side_effect=RuntimeError("provider down")),
         {"outcome": "judge_error", "reason": "unknown", "exception_class": "RuntimeError"}),
    ],
)
async def test_alignment_model_is_recorded_at_the_chat_boundary(settings, tracer, chat, outcome):
    """Recorded once the call is issued, including when the provider then raises."""
    evidence = EvalEvidence()
    result, _, _ = await _run_vector(settings, tracer, _make_chunk(), evidence, align_chat=chat)
    chat.assert_awaited_once()
    assert result["alignment_gate"] == outcome
    _assert_gate_present(evidence, "alignment_gate", settings.gate_model)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("chat", "outcome"),
    [
        (AsyncMock(return_value="yes"), {"outcome": "passed"}),
        (AsyncMock(return_value="no"), {"outcome": "rejected"}),
        (AsyncMock(side_effect=ConnectionError("refused")),
         {"outcome": "judge_error", "exception_class": "ConnectionError"}),
    ],
)
async def test_faithfulness_model_is_recorded_at_the_chat_boundary(
    settings, tracer, chat, outcome
):
    evidence = EvalEvidence()
    result, _, _ = await _run_vector(settings, tracer, _make_chunk(), evidence, gate_chat=chat)
    chat.assert_awaited_once()
    assert result["faithfulness_gate"] == outcome
    _assert_gate_present(evidence, "faithfulness_gate", settings.gate_model)
    _assert_gate_present(evidence, "alignment_gate", settings.gate_model)


@pytest.mark.asyncio
async def test_gates_without_a_key_never_reach_chat_or_claim_a_stage(settings, tracer):
    evidence = EvalEvidence()
    align_chat, gate_chat = AsyncMock(return_value="yes"), AsyncMock(return_value="yes")
    result, _, _ = await _run_vector(settings, tracer, _make_chunk(), evidence, keyed=False,
                                     align_chat=align_chat, gate_chat=gate_chat)
    align_chat.assert_not_awaited()
    gate_chat.assert_not_awaited()
    assert result["alignment_gate"]["outcome"] == "indeterminate"
    for stage in _GATE_STAGES:
        _assert_gate_absent(evidence, stage)
    assert evidence.stages == ["router", "retrieval", "generation"]


@pytest.mark.asyncio
async def test_deterministic_alignment_rejection_claims_no_gate_stage(settings, tracer, cache):
    """A caller filter the SQL row contradicts is rejected before the judge's `chat`."""
    sql_result = {
        "rows": [{"shift_id": "SH-003", "staff_count": 4}],
        "sql_used": "SELECT shift_id, staff_count FROM v_staffing",
        "view_names": ["v_staffing"], "trace_id": "t",
        "latency": {"candidate_llm_calls": [{"model": "openai/gpt-oss-120b"}]},
    }
    evidence = EvalEvidence()
    align_chat, gate_chat = AsyncMock(return_value="yes"), AsyncMock(return_value="yes")
    with (
        patch("src.generation.query_handler.classify_intent",
              return_value={"tool": "text_to_sql", "complexity": "simple"}),
        patch("src.generation.query_handler.embed_query", return_value=[0.1] * 384),
        patch("src.generation.query_handler.find_relevant_views", return_value=[]),
        patch("src.generation.query_handler.text_to_sql_tool", return_value=sql_result),
        patch("src.generation.query_handler.generate_local",
              return_value=_wire("SH-003 had 4 staff.")),
        patch(_ALIGN_CHAT, align_chat),
        patch(_GATE_CHAT, gate_chat),
    ):
        result = await handle_query(
            "How many staff on the shift?", AsyncMock(), _keyed(settings), tracer, cache,
            filters={"shift_id": "SH-999"}, eval_evidence=evidence,
        )
    assert result["alignment_gate"] == {"outcome": "rejected", "reason": "filter_mismatch"}
    align_chat.assert_not_awaited()
    gate_chat.assert_not_awaited()
    for stage in _GATE_STAGES:
        _assert_gate_absent(evidence, stage)
    assert evidence.models["sql_candidate"] == ["openai/gpt-oss-120b"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("chunk", "budget"),
    [
        # No content and no provenance metadata: nothing to show the judge.
        ({"content": "", "rerank_score": 0.85, "score": 0.85, "content_hash": "e"}, None),
        # Evidence longer than the budget: judging a cut picture fails closed.
        (None, 4),
    ],
    ids=["empty_evidence", "truncated_evidence"],
)
async def test_indeterminate_alignment_before_chat_claims_no_gate_stage(
    settings, tracer, chunk, budget
):
    run_settings = settings if budget is None else settings.model_copy(
        update={"token_budget_per_query": budget}
    )
    evidence = EvalEvidence()
    align_chat, gate_chat = AsyncMock(return_value="yes"), AsyncMock(return_value="yes")
    result, _, _ = await _run_vector(
        run_settings, tracer, chunk or _make_chunk(content=_LONG_CHUNK), evidence,
        align_chat=align_chat, gate_chat=gate_chat,
    )
    assert result["alignment_gate"] == {"outcome": "indeterminate", "reason": "unknown"}
    align_chat.assert_not_awaited()
    gate_chat.assert_not_awaited()
    for stage in _GATE_STAGES:
        _assert_gate_absent(evidence, stage)
    assert "generation" in evidence.stages


@pytest.mark.asyncio
async def test_faithfulness_skipped_before_chat_claims_only_alignment(settings, tracer):
    """Alignment sees the chunk's provenance metadata and calls its judge;
    faithfulness renders content only, finds none, and skips before `chat`."""
    metadata_only = {**_make_chunk(content=""), "chunk_id": "c-1"}
    evidence = EvalEvidence()
    align_chat, gate_chat = AsyncMock(return_value="yes"), AsyncMock(return_value="yes")
    result, _, _ = await _run_vector(settings, tracer, metadata_only, evidence,
                                     align_chat=align_chat, gate_chat=gate_chat)
    align_chat.assert_awaited_once()
    gate_chat.assert_not_awaited()
    assert result["alignment_gate"] == {"outcome": "passed"}
    assert result["faithfulness_gate"]["outcome"] == "skipped_no_context"
    _assert_gate_present(evidence, "alignment_gate", settings.gate_model)
    _assert_gate_absent(evidence, "faithfulness_gate")
    assert evidence.stages == ["router", "retrieval", "generation", "alignment_gate"]


async def _hang(*args, **kwargs):
    await asyncio.Event().wait()


@pytest.mark.asyncio
async def test_alignment_timeout_after_the_chat_boundary_still_records_the_model(
    settings, tracer, monkeypatch
):
    monkeypatch.setattr(_qh, "ALIGNMENT_TIMEOUT_S", 0.05)
    evidence = EvalEvidence()
    chat = AsyncMock(side_effect=_hang)
    result, _, _ = await _run_vector(settings, tracer, _make_chunk(), evidence, align_chat=chat)
    chat.assert_awaited_once()
    assert result["alignment_gate"]["outcome"] == "timeout"
    _assert_gate_present(evidence, "alignment_gate", settings.gate_model)
    _assert_gate_absent(evidence, "faithfulness_gate")


@pytest.mark.asyncio
async def test_faithfulness_timeout_after_the_chat_boundary_still_records_the_model(
    settings, tracer, monkeypatch
):
    monkeypatch.setattr(_qh, "FAITHFULNESS_TIMEOUT_S", 0.05)
    evidence = EvalEvidence()
    chat = AsyncMock(side_effect=_hang)
    result, _, _ = await _run_vector(settings, tracer, _make_chunk(), evidence, gate_chat=chat)
    chat.assert_awaited_once()
    assert result["faithfulness_gate"]["outcome"] == "timeout"
    _assert_gate_present(evidence, "faithfulness_gate", settings.gate_model)


@pytest.mark.asyncio
async def test_without_evidence_the_gates_are_called_exactly_as_before(settings, tracer):
    """Default-off: no recorder argument is passed, so product calls are unchanged."""
    await _run_vector(settings, tracer, _make_chunk(), align=_ALIGNED, gate=_PASSED)
    assert "call_recorder" not in _run_vector.align.await_args.kwargs
    assert "call_recorder" not in _run_vector.gate.await_args.kwargs

    evidence = EvalEvidence()
    await _run_vector(settings, tracer, _make_chunk(), evidence, align=_ALIGNED, gate=_PASSED)
    assert callable(_run_vector.align.await_args.kwargs["call_recorder"])
    assert callable(_run_vector.gate.await_args.kwargs["call_recorder"])


@pytest.mark.asyncio
async def test_gate_recording_never_changes_response_or_cache_payload(settings, tracer):
    plain, plain_cache, _ = await _run_vector(settings, tracer, _make_chunk())
    evidence = EvalEvidence()
    recorded, recorded_cache, _ = await _run_vector(settings, tracer, _make_chunk(), evidence)
    assert evidence.models["alignment_gate"] and evidence.models["faithfulness_gate"]
    assert _stable(recorded) == _stable(plain)
    assert _stable(recorded_cache.set.await_args.args[1]) == _stable(
        plain_cache.set.await_args.args[1]
    )


@pytest.mark.asyncio
async def test_cloud_generation_records_the_cloud_model(tracer, cache):
    settings = Settings(
        openrouter_api_key="test-key-not-real", semantic_cache_url="",
        db_url="sqlite+aiosqlite:///./operational.db",
    )
    evidence = EvalEvidence()
    with (
        patch("src.generation.query_handler.classify_intent",
              return_value={"tool": "vector_search", "complexity": "complex"}),
        patch("src.generation.query_handler.vector_search_pipeline",
              return_value=([_make_chunk()], {})),
        patch("src.generation.query_handler.generate_cloud",
              return_value=_wire("Minimum staffing is 5.")),
        patch("src.generation.query_handler.generate_local") as local,
        patch(_ALIGN, return_value=_ALIGNED),
        patch(_GATE, return_value=_PASSED),
    ):
        await handle_query("q?", AsyncMock(), settings, tracer, cache, eval_evidence=evidence)
    local.assert_not_called()
    assert evidence.models["generation"] == settings.cloud_model


@pytest.mark.asyncio
async def test_cache_hit_evidence_claims_no_stage(settings, tracer):
    cache = SemanticCache("", settings.embedding_model)
    cached_resp = {
        "answer": "cached answer", "citations": [], "abstained": False,
        "trace_id": "cached-trace", "route": "simple", "tool": "vector_search",
        "latency_ms": 10.0,
    }
    evidence = EvalEvidence(capture_generation_contexts=True)
    with patch.object(cache, "get", return_value=cached_resp):
        result = await handle_query(
            "same query again", AsyncMock(), settings, tracer, cache, eval_evidence=evidence,
        )
    assert result == cached_resp
    assert evidence.cache_hit is True
    assert evidence.generation_skipped_reason == "cache_hit"
    assert evidence.stages == [] and evidence.models == {}
    assert evidence.generation_contexts is None


@pytest.mark.asyncio
async def test_public_query_route_never_requests_eval_evidence() -> None:
    response_body = {
        "answer": "ok", "citations": [], "trace_id": "t", "route": "simple",
        "tool": "vector_search", "latency_ms": 1.0, "abstained": False,
    }
    with patch(
        "src.generation.query_handler.handle_query", new=AsyncMock(return_value=response_body)
    ) as handler:
        response = await query_route(MagicMock(), QueryRequest(query="q?"), MagicMock())
    assert "eval_evidence" not in handler.await_args.kwargs
    assert set(response.model_dump(exclude_none=True)) == {
        "answer", "vector_citations", "sql_citations", "trace_id", "route", "tool",
        "latency_ms",
    }
