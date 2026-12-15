"""Unit tests for src/generation/alignment_gate.py."""
from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from src.generation.alignment_gate import AlignmentDecision, check_alignment

_MODEL = "mistralai/mistral-nemo"
_BASE_URL = "https://openrouter.ai/api/v1"


# v_peak_staffing has no `role` column (src/ingestion/structured_loader.py:107-116);
# v_staffing_gap does (structured_loader.py:96-100). The alignment gate only trusts a
# role it can prove, so tests that expect a role to pass must read from a view that
# actually exposes it (CURATED_VIEW_COLUMNS, via src/generation/sql_constraint_proof.py:31-44).
_GAP_SQL = "SELECT * FROM v_staffing_gap"


def _sql(rows, sql_used="SELECT * FROM v_peak_staffing"):
    return {"rows": rows, "sql_used": sql_used}


async def _check(**kwargs):
    defaults = dict(
        query="Did Westbrook Demo Club meet its security staffing requirement on 2026-05-25?",
        answer="Yes, Westbrook Demo Club met its security staffing requirement on 2026-05-25.",
        chunks=[],
        sql_result=None,
        filters=None,
        model=_MODEL,
        api_key="test-key",
        base_url=_BASE_URL,
    )
    defaults.update(kwargs)
    return await check_alignment(**defaults)


@pytest.mark.asyncio
async def test_role_mismatch_rejected_before_judge_is_called():
    # The known slip-through: question names "security", SQL rows carry floor_staff.
    rows = [
        {
            "venue": "Westbrook Demo Club",
            "date": "2026-05-25",
            "role": "floor_staff",
            "required_count": 3,
            "count": 5,
            "gap": 2,
        }
    ]
    with patch("src.generation.alignment_gate.chat", AsyncMock()) as chat:
        decision = await _check(sql_result=_sql(rows))
    assert decision == AlignmentDecision("rejected", "role_mismatch")
    chat.assert_not_awaited()


@pytest.mark.asyncio
async def test_matching_security_role_defers_to_judge_and_passes():
    rows = [
        {
            "venue": "Westbrook Demo Club",
            "date": "2026-05-25",
            "role": "security",
            "required_count": 3,
            "count": 2,
            "gap": -1,
        }
    ]
    with patch("src.generation.alignment_gate.chat", AsyncMock(return_value="yes")) as chat:
        decision = await _check(sql_result=_sql(rows, _GAP_SQL))
    assert decision == AlignmentDecision("passed")
    chat.assert_awaited_once()


@pytest.mark.asyncio
async def test_role_mismatch_on_view_with_role_column_rejected_before_judge():
    """v_staffing_gap exposes `role` (sql_schema.py:25-27), so the row value is decisive."""
    rows = [
        {
            "venue": "Westbrook Demo Club",
            "date": "2026-05-25",
            "role": "floor_staff",
            "required_count": 3,
            "count": 5,
            "gap": 2,
        }
    ]
    with patch("src.generation.alignment_gate.chat", AsyncMock()) as chat:
        decision = await _check(sql_result=_sql(rows, _GAP_SQL))
    assert decision == AlignmentDecision("rejected", "role_mismatch")
    chat.assert_not_awaited()


@pytest.mark.asyncio
async def test_date_mismatch_rejected_before_judge_is_called():
    rows = [{"venue": "Westbrook Demo Club", "date": "2026-05-24", "role": "security"}]
    with patch("src.generation.alignment_gate.chat", AsyncMock()) as chat:
        decision = await _check(sql_result=_sql(rows))
    assert decision == AlignmentDecision("rejected", "date_mismatch")
    chat.assert_not_awaited()


@pytest.mark.asyncio
async def test_venue_filter_mismatch_rejected():
    rows = [{"venue": "Other Venue", "date": "2026-05-25", "role": "security"}]
    with patch("src.generation.alignment_gate.chat", AsyncMock()) as chat:
        decision = await _check(
            sql_result=_sql(rows), filters={"venue": "Westbrook Demo Club"}
        )
    assert decision == AlignmentDecision("rejected", "venue_mismatch")
    chat.assert_not_awaited()


@pytest.mark.asyncio
async def test_unprojected_role_proven_by_source_predicate_defers_to_judge_and_passes():
    """Answer side: rows omit `role`, but v_staffing_gap has it and the WHERE pins it.

    The outer predicate is a proof (sql_constraint_proof.py:31-44); venue and date are
    projected and match, so only the semantic judge remains.
    """
    rows = [{"venue": "Westbrook Demo Club", "date": "2026-05-25", "required_count": 3}]
    sql_used = "SELECT venue, date, required_count FROM v_staffing_gap WHERE role = 'security'"
    with patch("src.generation.alignment_gate.chat", AsyncMock(return_value="yes")) as chat:
        decision = await _check(sql_result=_sql(rows, sql_used))
    assert decision == AlignmentDecision("passed")
    chat.assert_awaited_once()


@pytest.mark.asyncio
async def test_role_predicate_on_view_without_role_column_is_not_a_proof():
    """Refuse side: v_peak_staffing has no `role` (sql_schema.py:32-34), so a literal
    `role = 'security'` in the SQL text proves nothing -> indeterminate, judge not called
    (alignment_constraints.py:46,77-78)."""
    rows = [{"venue": "Westbrook Demo Club", "date": "2026-05-25", "required_count": 3}]
    sql_used = "SELECT * FROM v_peak_staffing WHERE role = 'security'"
    with patch("src.generation.alignment_gate.chat", AsyncMock(return_value="yes")) as chat:
        decision = await _check(sql_result=_sql(rows, sql_used))
    assert decision == AlignmentDecision("indeterminate", "unknown")
    chat.assert_not_awaited()


@pytest.mark.asyncio
async def test_missing_role_column_without_provable_predicate_is_indeterminate_not_silent_pass():
    rows = [{"venue": "Westbrook Demo Club", "date": "2026-05-25", "required_count": 3}]
    sql_used = "SELECT * FROM v_peak_staffing"
    with patch("src.generation.alignment_gate.chat", AsyncMock()) as chat:
        decision = await _check(sql_result=_sql(rows, sql_used), api_key="")
    assert decision == AlignmentDecision("indeterminate", "unknown")
    chat.assert_not_awaited()


@pytest.mark.asyncio
async def test_vector_only_no_explicit_role_date_defers_to_semantic_judge():
    chunks = [{"content": "The evacuation procedure names two assembly points."}]
    with patch("src.generation.alignment_gate.chat", AsyncMock(return_value="yes")):
        decision = await _check(
            query="What does the evacuation procedure say about assembly points?",
            answer="Two assembly points are named.",
            chunks=chunks,
        )
    assert decision == AlignmentDecision("passed")


@pytest.mark.asyncio
async def test_semantic_judge_no_is_rejected():
    chunks = [{"content": "Unrelated leave policy text."}]
    with patch("src.generation.alignment_gate.chat", AsyncMock(return_value="no")):
        decision = await _check(
            query="What does the evacuation procedure say about assembly points?",
            answer="Two assembly points are named.",
            chunks=chunks,
        )
    assert decision == AlignmentDecision("rejected", "semantic_mismatch")


@pytest.mark.asyncio
async def test_malformed_judge_reply_is_indeterminate():
    chunks = [{"content": "Some evidence."}]
    with patch("src.generation.alignment_gate.chat", AsyncMock(return_value="maybe")):
        decision = await _check(
            query="What does the evacuation procedure say?",
            answer="Some answer.",
            chunks=chunks,
        )
    assert decision == AlignmentDecision("indeterminate", "unknown")


@pytest.mark.asyncio
async def test_judge_error_fails_closed():
    chunks = [{"content": "Some evidence."}]
    with patch(
        "src.generation.alignment_gate.chat", AsyncMock(side_effect=RuntimeError("boom"))
    ):
        decision = await _check(
            query="What does the evacuation procedure say?",
            answer="Some answer.",
            chunks=chunks,
        )
    assert decision == AlignmentDecision("judge_error", "unknown")


@pytest.mark.asyncio
async def test_no_api_key_is_indeterminate_without_calling_judge():
    chunks = [{"content": "Some evidence."}]
    with patch("src.generation.alignment_gate.chat", AsyncMock()) as chat:
        decision = await _check(
            query="What does the evacuation procedure say?",
            answer="Some answer.",
            chunks=chunks,
            api_key="",
        )
    assert decision == AlignmentDecision("indeterminate", "unknown")
    chat.assert_not_awaited()


@pytest.mark.asyncio
async def test_no_evidence_at_all_is_indeterminate():
    with patch("src.generation.alignment_gate.chat", AsyncMock()) as chat:
        decision = await _check(
            query="What does the evacuation procedure say?", answer="Some answer.", chunks=[]
        )
    assert decision == AlignmentDecision("indeterminate", "unknown")
    chat.assert_not_awaited()


@pytest.mark.asyncio
async def test_multiple_roles_in_rows_one_matching_one_not_is_rejected():
    # Caller filters must apply to every answer-bearing row, not just some.
    rows = [
        {"venue": "Westbrook Demo Club", "date": "2026-05-25", "role": "security"},
        {"venue": "Westbrook Demo Club", "date": "2026-05-25", "role": "floor_staff"},
    ]
    with patch("src.generation.alignment_gate.chat", AsyncMock()) as chat:
        decision = await _check(sql_result=_sql(rows))
    assert decision == AlignmentDecision("rejected", "role_mismatch")
    chat.assert_not_awaited()


def test_decision_as_dict_never_leaks_evidence_or_raw_judge_output():
    decision = AlignmentDecision("rejected", "semantic_mismatch")
    assert decision.as_dict() == {"outcome": "rejected", "reason": "semantic_mismatch"}
    assert set(decision.as_dict()) == {"outcome", "reason"}


# --- Evaluation-only call recorder (default None) --------------------------------
#
# The recorder is invoked at the `chat` call boundary with the resolved model id:
# once the provider call is issued (even if it then raises or is cancelled), and
# never on a path that returns before the judge.

_VECTOR_ARGS = dict(
    query="What does the evacuation procedure say about assembly points?",
    answer="Two assembly points are named.",
    chunks=[{"content": "The evacuation procedure names two assembly points."}],
)


def test_call_recorder_is_keyword_only_and_defaults_to_none():
    import inspect

    param = inspect.signature(check_alignment).parameters["call_recorder"]
    assert param.kind is inspect.Parameter.KEYWORD_ONLY
    assert param.default is None


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", ["yes", "no", "perhaps"])
async def test_recorder_receives_the_model_when_the_judge_is_called(reply):
    recorded: list[str] = []
    with patch("src.generation.alignment_gate.chat", AsyncMock(return_value=reply)) as chat:
        await _check(**_VECTOR_ARGS, call_recorder=recorded.append)
    chat.assert_awaited_once()
    assert recorded == [_MODEL]


@pytest.mark.asyncio
async def test_recorder_runs_before_chat_so_a_provider_exception_keeps_the_record():
    order: list[str] = []

    async def failing_chat(**kwargs):
        order.append("chat")
        raise RuntimeError("provider down")

    with patch("src.generation.alignment_gate.chat", failing_chat):
        decision = await _check(
            **_VECTOR_ARGS, call_recorder=lambda model: order.append(f"record:{model}")
        )
    assert decision == AlignmentDecision("judge_error", "unknown", "RuntimeError")
    assert order == [f"record:{_MODEL}", "chat"]


@pytest.mark.asyncio
async def test_recorder_keeps_the_record_when_chat_is_cancelled():
    import asyncio

    recorded: list[str] = []

    async def hanging_chat(**kwargs):
        await asyncio.Event().wait()

    with patch("src.generation.alignment_gate.chat", hanging_chat):
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(
                _check(**_VECTOR_ARGS, call_recorder=recorded.append), timeout=0.05
            )
    assert recorded == [_MODEL]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kwargs",
    [
        # hard-constraint rejection
        dict(sql_result=_sql([{"venue": "Westbrook Demo Club", "date": "2026-05-24",
                               "role": "security"}])),
        # no key
        dict(_VECTOR_ARGS, api_key=""),
        # no evidence at all
        dict(),
    ],
)
async def test_recorder_is_not_called_when_the_judge_is_never_reached(kwargs):
    recorded: list[str] = []
    with patch("src.generation.alignment_gate.chat", AsyncMock(return_value="yes")) as chat:
        await _check(**kwargs, call_recorder=recorded.append)
    chat.assert_not_awaited()
    assert recorded == []


@pytest.mark.asyncio
async def test_no_recorder_leaves_the_decision_unchanged():
    with patch("src.generation.alignment_gate.chat", AsyncMock(return_value="yes")) as chat:
        plain = await _check(**_VECTOR_ARGS)
        recorded = await _check(**_VECTOR_ARGS, call_recorder=lambda model: None)
    assert plain == recorded == AlignmentDecision("passed")
    assert chat.await_args_list[0] == chat.await_args_list[1]
