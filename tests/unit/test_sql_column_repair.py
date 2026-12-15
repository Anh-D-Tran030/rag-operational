"""One-shot repair of a hallucinated column, and temperature-pinned SQL generation.

Only the LLM (``chat``) is mocked. Validation and execution run for real against a
throwaway SQLite database seeded from the committed fixtures.
"""
import asyncio
import contextlib
import json
import sqlite3
import threading
import time
from unittest.mock import AsyncMock, patch

import aiosqlite
import pytest
import pytest_asyncio

from src.config import Settings
from src.evaluation.sql_ground_truth import load_golden_cases
from src.ingestion.structured_loader import seed_database
from src.retrieval.sql_column_repair import (
    EXISTS_IN_OTHER_VIEW,
    UNKNOWN_EVERYWHERE,
    classify_missing_column,
    missing_column_name,
    referenced_views,
)
from src.retrieval.sql_database import execute_sql
from src.retrieval.sql_schema import CURATED_VIEW_COLUMNS
from src.retrieval.text_to_sql import generate_sql, text_to_sql_tool

QUESTION = (
    "On which May 2026 shifts did Westbrook Demo Club fall short of its required "
    "floor-staff count?"
)
BAD = (
    "SELECT date, shift_type, count, required_count FROM v_staffing_gap "
    "WHERE role = 'floor_staff' AND gap < 0 AND date LIKE '2026-05-%'"
)
GOOD = (
    "SELECT date, count, required_count FROM v_staffing_gap "
    "WHERE role = 'floor_staff' AND gap < 0 AND date LIKE '2026-05-%'"
)
SIGNOFF_QUESTION = load_golden_cases("eval_data/golden_dataset.json")[14]["question"]
UNKNOWN = "SELECT signoff_person FROM v_shift_summary WHERE date = '2026-05-28'"


def _env(sql: str) -> str:
    return json.dumps({"sql": sql})


@pytest_asyncio.fixture
async def settings(tmp_path):
    db_url = f"sqlite+aiosqlite:///{tmp_path / 'operational.db'}"
    await seed_database(db_url, "data/fixtures")
    return Settings(_env_file=None, openrouter_api_key="fake", db_url=db_url)


def _chat(*replies):
    return patch("src.retrieval.text_to_sql.chat", AsyncMock(side_effect=list(replies)))


@pytest.mark.parametrize("error,column", [
    ("no such column: shift_type", "shift_type"),
    ("(sqlite3.OperationalError) no such column: g.shift_type\n[SQL: EXPLAIN ...]", "shift_type"),
    ("no such table: x", None),
])
def test_missing_column_name_handles_alias_prefix(error, column):
    assert missing_column_name(error) == column


def test_classifier_separates_other_view_from_unknown():
    used = referenced_views(BAD, CURATED_VIEW_COLUMNS)
    assert used == ["v_staffing_gap"]
    kind, owners = classify_missing_column("shift_type", used, CURATED_VIEW_COLUMNS)
    assert kind == EXISTS_IN_OTHER_VIEW and "v_shift_summary" in owners
    assert classify_missing_column("signoff_person", used, CURATED_VIEW_COLUMNS) == (
        UNKNOWN_EVERYWHERE, [],
    )


@pytest.mark.asyncio
async def test_column_from_another_view_gets_exactly_one_repair(settings):
    with _chat(_env(BAD), _env(GOOD)) as chat:
        result = await text_to_sql_tool(QUESTION, [], settings, "t", simple_sql=True)
    assert chat.await_count == 2
    prompt = chat.await_args_list[1].kwargs["prompt"]
    assert "no such column: shift_type" in prompt
    assert BAD in prompt
    assert "count, date, gap, required_count, role, venue" in prompt  # v_staffing_gap columns
    assert "exists in: " in prompt and "v_shift_summary" in prompt
    assert result["sql_used"] == GOOD
    assert "error" not in result and "failure_kind" not in result


@pytest.mark.asyncio
async def test_column_unknown_to_every_view_is_not_repaired(settings):
    with _chat(_env(UNKNOWN), _env(GOOD)) as chat:
        result = await text_to_sql_tool(SIGNOFF_QUESTION, [], settings, "t", simple_sql=True)
    assert chat.await_count == 1
    assert result["rows"] == [] and result["failure_kind"] == "schema_capability_gap"


@pytest.mark.asyncio
async def test_failed_repair_stops_after_one_call(settings):
    with _chat(_env(BAD), _env(BAD), _env(GOOD)) as chat:
        result = await text_to_sql_tool(QUESTION, [], settings, "t", simple_sql=True)
    assert chat.await_count == 2
    assert result["rows"] == [] and result["failure_kind"] == "schema_capability_gap"


@pytest.mark.asyncio
@pytest.mark.parametrize("unsafe", [
    "DROP TABLE shift_records",
    "DELETE FROM shift_records",
    "SELECT date FROM v_staffing_gap; DROP TABLE shift_records",
])
async def test_unsafe_repair_is_rejected_by_existing_checks(settings, unsafe):
    with _chat(_env(BAD), _env(unsafe)) as chat:
        result = await text_to_sql_tool(QUESTION, [], settings, "t", simple_sql=True)
    assert chat.await_count == 2
    assert result["rows"] == [] and "sql_used" not in result
    path = settings.db_url.removeprefix("sqlite+aiosqlite:///")
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM shift_records").fetchone()[0] > 0


@pytest.mark.asyncio
async def test_sql_generation_is_pinned_to_temperature_zero():
    with _chat(_env(GOOD)) as chat:
        await generate_sql(QUESTION, [], "m", "k", "https://example.test", n_candidates=1)
    assert chat.await_args.kwargs["temperature"] == 0.0


@pytest.mark.asyncio
async def test_retry_does_not_resend_identical_request_at_temperature_zero():
    with _chat("", _env(GOOD)) as chat:
        await generate_sql(QUESTION, [], "m", "k", "https://example.test", n_candidates=1)
        calls = chat.await_args_list
    assert len(calls) == 2
    assert calls[0].kwargs["prompt"] == calls[1].kwargs["prompt"]
    assert [c.kwargs["temperature"] for c in calls] == [0.0, 0.3]


# About 15 s of pure SQLite work, far beyond the 0.2 s bound used below.
_SLOW_SQL = (
    "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c WHERE x < 100000000) "
    "SELECT count(*) FROM c"
)


_REAL_INTERRUPT = aiosqlite.Connection.interrupt


def _aiosqlite_workers() -> set[threading.Thread]:
    return {t for t in threading.enumerate() if "_connection_worker" in t.name}


async def _assert_new_workers_exit(before: set[threading.Thread], deadline_s: float = 2.0) -> None:
    """Poll until every aiosqlite worker created after ``before`` has exited."""
    started = time.monotonic()
    while True:
        leftover = [t for t in _aiosqlite_workers() - before if t.is_alive()]
        if not leftover:
            return
        elapsed = time.monotonic() - started
        if elapsed > deadline_s:
            details = ", ".join(f"{t.name} (ident={t.ident})" for t in leftover)
            pytest.fail(f"aiosqlite worker(s) still alive after {elapsed:.2f}s: {details}")
        await asyncio.sleep(0.01)


def _failing_interrupt(captured: list):
    async def interrupt(self):
        captured.append(self)
        raise ValueError("simulated interrupt failure")

    return interrupt


async def _release(captured: list) -> None:
    # The simulated failure leaves the statement running; stop it for real so
    # background cleanup finishes. A closed connection has nothing left to stop.
    for driver in captured:
        with contextlib.suppress(ValueError, sqlite3.ProgrammingError):
            await _REAL_INTERRUPT(driver)


@pytest.mark.asyncio
async def test_execute_sql_timeout_interrupts_a_busy_query(settings, tmp_path):
    """wait_for must bound execute_sql even while SQLite is busy inside one statement."""
    unrelated = await aiosqlite.connect(tmp_path / "unrelated.db")
    try:
        before = _aiosqlite_workers()
        assert unrelated._thread in before
        started = time.monotonic()
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(execute_sql(_SLOW_SQL, settings.db_url), timeout=0.2)
        assert time.monotonic() - started < 2.0
        await _assert_new_workers_exit(before)
        assert unrelated._thread.is_alive()
    finally:
        await unrelated.close()


@pytest.mark.asyncio
async def test_execute_sql_interrupt_failure_keeps_timeout(settings, monkeypatch):
    """A failing interrupt must not turn the caller's timeout into another error."""
    captured: list = []
    monkeypatch.setattr(aiosqlite.Connection, "interrupt", _failing_interrupt(captured))
    before = _aiosqlite_workers()
    started = time.monotonic()
    try:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(execute_sql(_SLOW_SQL, settings.db_url), timeout=0.2)
        assert time.monotonic() - started < 2.0
        assert captured, "execute_sql must attempt the interrupt"
    finally:
        await _release(captured)
    await _assert_new_workers_exit(before)


@pytest.mark.asyncio
async def test_execute_sql_interrupt_failure_keeps_cancellation(settings, monkeypatch):
    """A failing interrupt must not replace a direct task cancellation."""
    captured: list = []
    monkeypatch.setattr(aiosqlite.Connection, "interrupt", _failing_interrupt(captured))
    before = _aiosqlite_workers()
    task = asyncio.ensure_future(execute_sql(_SLOW_SQL, settings.db_url))
    try:
        await asyncio.sleep(0.2)  # let the statement start; not a cleanup check
        started = time.monotonic()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert time.monotonic() - started < 2.0
        assert captured, "execute_sql must attempt the interrupt"
    finally:
        await _release(captured)
    await _assert_new_workers_exit(before)


@pytest.mark.asyncio
async def test_execute_sql_returns_rows_and_wraps_errors(settings):
    rows = await execute_sql("SELECT 1 AS val", settings.db_url)
    assert rows == [{"val": 1}]
    with pytest.raises(RuntimeError, match="^SQL execution failed: "):
        await execute_sql("SELECT nope FROM v_staffing_gap", settings.db_url)
