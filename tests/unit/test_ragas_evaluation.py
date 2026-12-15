"""Offline tests for the RAGAS baseline harness.

Nothing here touches a network service. The real `ragas==0.4.3` evaluate()
path is exercised with a local stub judge LLM and stub embeddings; a separate
interpreter proves `asyncio.run()` exits without the historical nest_asyncio
traceback, with a control that reproduces that traceback the old way.
"""
from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.run_eval as run_eval  # noqa: E402
from src.evaluation.eval_reporting import (  # noqa: E402
    EvidenceDirectoryError,
    EvidenceLog,
    ForbiddenContentError,
    MixedRunEvidenceError,
    file_mode,
    finite_or_none,
    prepare_evidence_dir,
    read_evidence_log,
)
from src.evaluation.ragas_runner import (  # noqa: E402
    NOT_APPLICABLE_REASONS,
    RAGAS_METRIC_KEYS,
    EvaluationIncomplete,
    _citation_ids,
    _ndcg_at_k,
    _reciprocal_rank,
    run_ragas_eval,
)
from src.generation.query_handler import GENERATION_SKIP_REASONS, EvalEvidence  # noqa: E402

EVAL_MODULES = ("ragas", "langchain_community", "datasets")
SECRET = "sk-or-v1-THIS-IS-A-FAKE-SECRET-VALUE-0123456789"
PERFECT = {k: 1.0 for k in RAGAS_METRIC_KEYS}
_GOLDEN = [
    {"question": "What is minimum staffing at Westbrook?", "ground_truth": "Five staff.",
     "evidence_chunk_ids": ["sec-1"], "category": "vector"},
    {"question": "How many incidents on SH-003?", "ground_truth": "Two.",
     "evidence_chunk_ids": [], "category": "sql"},
    {"question": "Who won the 1998 cup?", "ground_truth": "Not in the corpus.",
     "evidence_chunk_ids": [], "category": "unanswerable"},
]
_FULL_BLOCK = (
    "[1] doc_type=compliance venue=Westbrook date=2026-01-01 shift_id=None page=1\n"
    + "Minimum staffing is five licensed staff. " * 30
)


def _require_eval_extra() -> None:
    missing = [m for m in EVAL_MODULES if importlib.util.find_spec(m) is None]
    if not missing:
        return
    if os.environ.get("RAG_EVAL_REQUIRED") == "1":
        pytest.fail(f"missing eval packages {missing}")
    pytest.skip(f"missing eval packages {missing}")


# --- Local stub judge for the real ragas path -----------------------------------


def make_stub_judge(broken_metric: str | None = None):
    """Return (llm, embeddings) satisfying ragas' legacy metrics with no network.

    Replies are chosen by the JSON-schema title ragas embeds in each prompt.
    `broken_metric="faithfulness"` makes that metric's prompts unparseable, so
    ragas itself yields NaN for it.
    """
    from langchain_core.outputs import Generation, LLMResult
    from ragas.embeddings import BaseRagasEmbeddings
    from ragas.llms import BaseRagasLLM

    replies = {
        "StatementGeneratorOutput": {"statements": ["Minimum staffing is five."]},
        "NLIStatementOutput": {"statements": [
            {"statement": "Minimum staffing is five.", "reason": "stated", "verdict": 1}]},
        "ResponseRelevanceOutput": {"question": "What is minimum staffing?", "noncommittal": 0},
        "Verification": {"reason": "useful", "verdict": 1},
        "ContextRecallClassifications": {"classifications": [
            {"statement": "Five staff.", "reason": "in context", "attributed": 1}]},
    }
    broken_titles = {"faithfulness": ("StatementGeneratorOutput", "NLIStatementOutput")}.get(
        broken_metric or "", ()
    )

    class StubJudgeLLM(BaseRagasLLM):
        calls: list[str] = []

        def generate_text(self, prompt, n=1, temperature=0.01, stop=None, callbacks=None):
            text = prompt.to_string()
            for title, reply in replies.items():
                if f'"title": "{title}"' in text:
                    StubJudgeLLM.calls.append(title)
                    body = "not json" if title in broken_titles else json.dumps(reply)
                    return LLMResult(generations=[[Generation(text=body) for _ in range(n)]])
            raise AssertionError("unexpected ragas prompt")

        async def agenerate_text(self, prompt, n=1, temperature=0.01, stop=None, callbacks=None):
            return self.generate_text(prompt, n, temperature, stop, callbacks)

        def is_finished(self, response) -> bool:
            return True

    class StubEmbeddings(BaseRagasEmbeddings):
        def embed_query(self, text):
            return [1.0, 0.0, 0.0]

        def embed_documents(self, texts):
            return [[1.0, 0.0, 0.0] for _ in texts]

        async def aembed_query(self, text):
            return self.embed_query(text)

        async def aembed_documents(self, texts):
            return self.embed_documents(texts)

    StubJudgeLLM.calls = []
    return StubJudgeLLM(), StubEmbeddings()


# --- Fakes standing in for handle_query -------------------------------------------


def fake_handler(*, cache_hit: bool = False, answer: str = "Minimum staffing is five."):
    """Answers like handle_query and fills EvalEvidence the way the real one does."""
    seen: list[EvalEvidence] = []

    async def handle(question: str, *, eval_evidence: EvalEvidence) -> dict:
        seen.append(eval_evidence)
        eval_evidence.cache_hit = cache_hit
        if cache_hit:
            eval_evidence.skipped_generation("cache_hit")
            return {"answer": "cached", "citations": [], "abstained": False,
                    "route": "simple", "tool": "vector_search", "latency_ms": 1.0}
        if "1998" in question:  # nothing retrieved: no generation, no gates
            eval_evidence.stages += ["router", "retrieval"]
            eval_evidence.models.update({"router": "r/m", "embedding": "e/m"})
            eval_evidence.skipped_generation("no_context")
            return {"answer": "insufficient context", "citations": [], "route": "simple",
                    "tool": "vector_search", "latency_ms": 2.0,
                    "latency_components": {"router_ms": 1.0},
                    "faithfulness_gate": {"outcome": "skipped_no_context"}}
        eval_evidence.stages += ["router", "retrieval", "generation",
                                 "alignment_gate", "faithfulness_gate"]
        eval_evidence.models.update({"router": "r/m", "embedding": "e/m",
                                     "generation": "g/m", "faithfulness_gate": "j/m",
                                     "alignment_gate": "j/m"})
        eval_evidence.generation_prompt_built = True
        if eval_evidence.capture_generation_contexts:
            eval_evidence.generation_contexts = [_FULL_BLOCK]
        return {
            "answer": answer,
            "citations": [{"chunk_id": "c1", "section_ids": ["sec-1"],
                           "snippet": _FULL_BLOCK[:200]}],
            "abstained": False, "route": "simple", "tool": "vector_search",
            "latency_ms": 12.5, "latency_components": {"router_ms": 1.0, "retrieval_ms": 4.0},
            "alignment_gate": {"outcome": "passed"},
            "faithfulness_gate": {"outcome": "passed"},
        }

    handle.seen = seen
    return handle


def perfect_judge(rows: list[dict]) -> list[dict]:
    return [dict(PERFECT) for _ in rows]


@pytest.fixture
def golden(tmp_path) -> str:
    path = tmp_path / "golden.json"
    path.write_text(json.dumps(_GOLDEN), encoding="utf-8")
    return str(path)


def _identity(dataset_path: str, run_id: str = "run-test-0001", context_mode="snippet") -> dict:
    return {
        "run_id": run_id,
        "harness": {"name": "test", "files": {"a.py": "0" * 64}, "sha256": "1" * 64,
                    "context_mode": context_mode, "packages": {}},
        "product": {"commit": "abc", "dirty": False, "dirty_paths": [],
                    "dirty_patch_sha256": None},
        "dataset": {"path": dataset_path, "sha256": "2" * 64, "evaluated_sha256": "2" * 64,
                    "cases": len(json.loads(Path(dataset_path).read_text()))},
        "models": {"judge": "judge/m"},
    }


async def _run_with_evidence(out_dir, golden, handle_fn, judge_fn=perfect_judge, **kwargs):
    return await run_eval.run_with_evidence(
        out_dir=out_dir, dataset_path=golden, identity=_identity(golden),
        forbidden=(SECRET,), handle_fn=handle_fn, judge_fn=judge_fn, **kwargs,
    )


def _all_artifact_text(out_dir: Path) -> str:
    return "".join(p.read_text(encoding="utf-8") for p in sorted(out_dir.iterdir()))


# --- Retrieval metric helpers -------------------------------------------------------


def test_retrieval_metrics_rank_ids():
    assert _reciprocal_rank(["a", "b"], {"b"}) == 0.5
    assert _ndcg_at_k(["a", "b"], {"a"}) == 1.0
    assert _ndcg_at_k(["a"], set()) == 0.0
    assert _citation_ids([{"section_ids": ["s1", "s2"]}, {"chunk_id": "c"}, {}]) == [
        "s1", "s2", "c",
    ]


def test_finite_or_none_rejects_nan_inf_bool_and_accepts_numpy():
    np = pytest.importorskip("numpy")
    assert finite_or_none(np.float64(0.5)) == 0.5
    assert finite_or_none(np.float32(0.25)) == 0.25
    for bad in (float("nan"), float("inf"), None, True, "0.9", np.float64("nan")):
        assert finite_or_none(bad) is None


# --- Runner: context modes and per-case evidence ---------------------------------


@pytest.mark.asyncio
async def test_default_run_is_snippet_mode_yet_records_models(golden):
    handle = fake_handler()
    records: list[dict] = []
    scores = await run_ragas_eval(golden, handle, judge_fn=perfect_judge, case_records=records)

    assert [e.capture_generation_contexts for e in handle.seen] == [False, False, False]
    assert all(e.generation_contexts is None for e in handle.seen)
    first = records[0]
    assert first["context_mode"] == "snippet"
    assert first["judge_context_source"] == "citation_snippets"
    assert first["contexts"] == [_FULL_BLOCK[:200]]
    assert first["models"]["generation"] == "g/m"  # independent of full capture
    assert records[2]["models"] == {"router": "r/m", "embedding": "e/m"}
    assert "generation" not in records[2]["stages"]
    # Generation never ran for case 3: retained, but never judged or counted.
    assert first["ragas_applicability"] == "applicable"
    assert first["ragas_not_applicable_reason"] is None
    assert records[2]["ragas_applicability"] == "not_applicable"
    assert records[2]["ragas_not_applicable_reason"] == "no_context"
    assert records[2]["ragas"] is None and records[2]["contexts"] == []
    assert scores["faithfulness"] == 1.0 and scores["faithfulness_n"] == 2.0
    assert scores["faithfulness_missing"] == 0.0
    assert (scores["total_cases"], scores["judged_cases"], scores["not_applicable_cases"]) == (
        3.0, 2.0, 1.0,
    )
    assert scores["retrieval_cases"] == 1.0 and scores["mrr"] == 1.0


@pytest.mark.asyncio
async def test_full_mode_judges_the_generation_blocks(golden):
    handle = fake_handler()
    records: list[dict] = []
    judged_rows: list[dict] = []

    def judge(rows):
        judged_rows.extend(rows)
        return perfect_judge(rows)

    await run_ragas_eval(
        golden, handle, judge_fn=judge, case_records=records, capture_full_contexts=True,
    )
    assert all(e.capture_generation_contexts for e in handle.seen)
    assert judged_rows[0]["retrieved_contexts"] == [_FULL_BLOCK]
    assert records[0]["judge_context_source"] == "generation_prompt"
    # Generation never ran for the unanswerable case: it is never shown to the
    # judge at all, rather than judged with an empty or borrowed context.
    assert len(judged_rows) == 2
    assert all(r["user_input"] != _GOLDEN[2]["question"] for r in judged_rows)
    assert records[2]["judge_context_source"] == "not_judged"
    assert records[2]["contexts"] == [] and records[2]["ragas"] is None
    assert records[2]["ragas_not_applicable_reason"] == "no_context"


@pytest.mark.asyncio
async def test_full_mode_refuses_generation_without_captured_contexts(golden):
    async def handle(question: str, *, eval_evidence: EvalEvidence) -> dict:
        eval_evidence.cache_hit = False
        eval_evidence.stages += ["router", "generation"]
        eval_evidence.generation_prompt_built = True  # but contexts never captured
        return {"answer": "x", "citations": []}

    with pytest.raises(EvaluationIncomplete) as info:
        await run_ragas_eval(golden, handle, judge_fn=perfect_judge, capture_full_contexts=True)
    assert info.value.error_class == "GenerationEvidenceUnavailable"
    assert info.value.case_ids == [1]


@pytest.mark.asyncio
@pytest.mark.parametrize("full", [False, True])
async def test_cached_responses_are_not_applicable_and_never_judged(golden, full):
    def judge(rows):
        raise AssertionError("a case whose generation never ran reached RAGAS")

    records: list[dict] = []
    scores = await run_ragas_eval(
        golden, fake_handler(cache_hit=True), judge_fn=judge, case_records=records,
        capture_full_contexts=full,
    )
    assert [r["ragas_applicability"] for r in records] == ["not_applicable"] * 3
    assert {r["ragas_not_applicable_reason"] for r in records} == {"cache_hit"}
    assert scores["judged_cases"] == 0.0 and scores["not_applicable_cases"] == 3.0
    assert "faithfulness_n" not in scores and scores["faithfulness_missing"] == 0.0


def _skipping_handler(reasons: dict[str, str | None]):
    """Generation never runs; `reasons` maps a question fragment to the recorded reason."""

    async def handle(question: str, *, eval_evidence: EvalEvidence) -> dict:
        eval_evidence.cache_hit = False
        eval_evidence.stages.append("router")
        for fragment, reason in reasons.items():
            if fragment in question and reason is not None:
                eval_evidence.skipped_generation(reason)
        return {"answer": "Staff count: 5.", "citations": [], "abstained": False,
                "route": "simple", "tool": "text_to_sql", "latency_ms": 1.0}

    return handle


def test_not_applicable_reasons_are_a_stable_enum():
    assert NOT_APPLICABLE_REASONS == (
        "cache_hit", "schema_guard", "no_context", "direct_sql_answer", "generation_not_invoked",
    )
    # Every reason the handler can record is a runner reason, verbatim.
    assert set(GENERATION_SKIP_REASONS) <= set(NOT_APPLICABLE_REASONS)
    with pytest.raises(ValueError):
        EvalEvidence().skipped_generation("because")


@pytest.mark.asyncio
async def test_each_skip_reason_is_recorded_and_unnamed_skips_are_generation_not_invoked(golden):
    records: list[dict] = []
    handle = _skipping_handler(
        {"minimum staffing": "direct_sql_answer", "SH-003": "schema_guard", "1998": None}
    )
    calls: list[list[dict]] = []
    scores = await run_ragas_eval(
        golden, handle, case_records=records,
        judge_fn=lambda rows: calls.append(rows) or perfect_judge(rows),
    )
    assert calls == []
    assert [r["ragas_not_applicable_reason"] for r in records] == [
        "direct_sql_answer", "schema_guard", "generation_not_invoked",
    ]
    assert scores["judged_cases"] == 0.0


@pytest.mark.asyncio
async def test_a_handler_that_ignores_eval_evidence_fails_the_run(golden):
    async def legacy_handler(question: str, **_: object) -> dict:
        return {"answer": "x", "citations": []}

    with pytest.raises(EvaluationIncomplete) as info:
        await run_ragas_eval(golden, legacy_handler, judge_fn=perfect_judge)
    assert info.value.error_class == "EvalEvidenceUnavailable"
    assert info.value.case_ids == [1]


@pytest.mark.asyncio
async def test_judge_row_count_mismatch_is_incomplete(golden):
    with pytest.raises(EvaluationIncomplete) as info:
        await run_ragas_eval(golden, fake_handler(), judge_fn=lambda rows: rows[:-1])
    assert info.value.error_class == "RowCountMismatch"


@pytest.mark.asyncio
async def test_judge_runs_off_the_event_loop_thread(golden):
    loop_thread = threading.get_ident()
    judge_threads: list[int] = []

    def judge(rows):
        judge_threads.append(threading.get_ident())
        return perfect_judge(rows)

    await run_ragas_eval(golden, fake_handler(), judge_fn=judge)
    assert judge_threads and loop_thread not in judge_threads


# --- Durable, private, single-run evidence ---------------------------------------


@pytest.mark.asyncio
async def test_complete_run_writes_private_durable_evidence(tmp_path, golden):
    out = tmp_path / "evidence"
    payload = await _run_with_evidence(out, golden, fake_handler())

    assert payload["status"] == "complete" and payload["passed"] is True
    assert file_mode(out) == 0o700
    assert sorted(p.name for p in out.iterdir()) == ["cases.jsonl", "report.json", "report.md"]
    for path in out.iterdir():
        assert file_mode(path) == 0o600, path.name

    events = read_evidence_log(out / "cases.jsonl", run_id="run-test-0001")
    assert [e["event"] for e in events] == (
        ["run_started"] + ["case_collected"] * 3 + ["case_judged"] * 2 + ["run_completed"]
    )
    assert [e["case_id"] for e in events if e["event"] == "case_judged"] == [1, 2]
    report = json.loads((out / "report.json").read_text())
    case = report["cases"][0]
    for key in ("case_id", "category", "route", "tool", "answered", "abstained",
                "citation_ids", "alignment_gate", "faithfulness_gate",
                "latency_components", "models", "stages", "ragas"):
        assert key in case, key
    assert case["category"] == "vector" and case["answered"] is True
    assert case["citation_ids"] == ["sec-1"]
    assert case["ragas"] == PERFECT
    assert report["cases"][2]["abstained"] is True  # from the structured gate outcome
    # The not-applicable case is retained as operational evidence.
    na_case = report["cases"][2]
    assert na_case["ragas_applicability"] == "not_applicable" and na_case["ragas"] is None
    assert na_case["ragas_not_applicable_reason"] == "no_context"
    assert na_case["route"] == "simple" and na_case["models"] == {
        "router": "r/m", "embedding": "e/m",
    }
    aggregates = report["aggregates"]
    assert aggregates["denominators"]["cases"] == 3
    assert aggregates["denominators"]["judged"] == 2
    assert aggregates["denominators"]["not_applicable"] == 1
    assert aggregates["not_applicable_by_reason"] == {"no_context": 1}
    assert aggregates["metric_denominators"] == {k: 2 for k in RAGAS_METRIC_KEYS}
    assert all(aggregates["metrics"][k]["n"] == 2 for k in RAGAS_METRIC_KEYS)
    assert aggregates["by_category"]["unanswerable"]["not_applicable"] == 1
    assert aggregates["by_category"]["unanswerable"]["judged"] == 0
    markdown = (out / "report.md").read_text()
    assert "PASS" in markdown
    assert "| judged | 2 |" in markdown and "| not_applicable | 1 |" in markdown
    assert "| not applicable: no_context | 1 |" in markdown
    assert "| metric n: faithfulness | 2 |" in markdown
    assert "not applicable (no_context)" in markdown


@pytest.mark.asyncio
async def test_zero_judged_cases_is_an_explicit_failure(tmp_path, golden):
    out = tmp_path / "evidence"
    payload = await _run_with_evidence(out, golden, fake_handler(cache_hit=True))
    assert payload["status"] == "complete" and payload["passed"] is False
    dens = payload["aggregates"]["denominators"]
    assert (dens["cases"], dens["judged"], dens["not_applicable"]) == (3, 0, 3)
    assert payload["aggregates"]["not_applicable_by_reason"] == {"cache_hit": 3}
    assert any("no case was RAGAS-judged (3 not applicable of 3)" in f
               for f in payload["failures"])
    for key in RAGAS_METRIC_KEYS:
        assert any(f.startswith(f"{key}: zero denominator") for f in payload["failures"]), key
    assert len(payload["cases"]) == 3  # retained as operational evidence
    assert "FAIL: zero denominator" in (out / "report.md").read_text()


def test_a_case_neither_judged_nor_not_applicable_fails_acceptance():
    from src.evaluation.eval_reporting import ragas_acceptance_failures, summarize_ragas_cases

    cases = [
        {"case_id": 1, "category": "v", "ragas_applicability": "applicable", "ragas": PERFECT,
         "retrieval": {"reciprocal_rank": 1.0, "ndcg_at_10": 1.0}},
        {"case_id": 2, "category": "v", "ragas_applicability": "applicable", "ragas": None,
         "retrieval": None},
    ]
    agg = summarize_ragas_cases(cases, RAGAS_METRIC_KEYS)
    failures = ragas_acceptance_failures("complete", 2, cases, agg, run_eval.THRESHOLDS)
    assert any("neither judged nor not-applicable: [2]" in f for f in failures)


@pytest.mark.asyncio
async def test_one_metric_with_a_zero_denominator_fails_alone(tmp_path, golden):
    def judge(rows):
        return [{**PERFECT, "context_recall": None} for _ in rows]

    payload = await _run_with_evidence(tmp_path / "evidence", golden, fake_handler(),
                                       judge_fn=judge)
    assert payload["passed"] is False
    assert payload["aggregates"]["metric_denominators"]["context_recall"] == 0
    assert payload["aggregates"]["metric_denominators"]["faithfulness"] == 2
    assert any(f.startswith("context_recall: zero denominator") for f in payload["failures"])
    assert not any(f.startswith("faithfulness:") for f in payload["failures"])


def test_non_empty_evidence_directory_is_refused(tmp_path):
    out = tmp_path / "evidence"
    out.mkdir()
    (out / "cases.jsonl").write_text("{}\n")
    with pytest.raises(EvidenceDirectoryError):
        prepare_evidence_dir(out)
    assert (out / "cases.jsonl").read_text() == "{}\n"  # untouched


@pytest.mark.asyncio
async def test_a_second_run_into_the_same_directory_is_refused(tmp_path, golden):
    out = tmp_path / "evidence"
    await _run_with_evidence(out, golden, fake_handler())
    before = (out / "cases.jsonl").read_bytes()
    with pytest.raises(EvidenceDirectoryError):
        await _run_with_evidence(out, golden, fake_handler())
    assert (out / "cases.jsonl").read_bytes() == before


def test_empty_existing_directory_is_made_private(tmp_path):
    out = tmp_path / "evidence"
    out.mkdir(mode=0o755)
    os.chmod(out, 0o755)
    prepare_evidence_dir(out)
    assert file_mode(out) == 0o700


def test_evidence_log_is_exclusive_and_stamped_per_run(tmp_path):
    path = tmp_path / "cases.jsonl"
    with EvidenceLog(path, "run-a") as log:
        log.append({"event": "x"})
        log.append({"event": "y", "run_id": "forged"})
    assert file_mode(path) == 0o600
    events = read_evidence_log(path, run_id="run-a")
    assert [(e["run_id"], e["seq"]) for e in events] == [("run-a", 0), ("run-a", 1)]
    with pytest.raises(FileExistsError):
        EvidenceLog(path, "run-b")
    with pytest.raises(MixedRunEvidenceError):
        read_evidence_log(path, run_id="run-b")


def test_reader_rejects_mixed_runs_and_drops_only_a_torn_tail(tmp_path):
    path = tmp_path / "cases.jsonl"
    rows = [{"event": "a", "run_id": "r1", "seq": 0}, {"event": "b", "run_id": "r2", "seq": 1}]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(MixedRunEvidenceError):
        read_evidence_log(path)

    path.write_text(json.dumps({"event": "a", "run_id": "r1", "seq": 0}) + "\n{\"torn")
    assert [e["event"] for e in read_evidence_log(path)] == ["a"]

    path.write_text(json.dumps({"event": "a", "run_id": "r1", "seq": 1}) + "\n")
    with pytest.raises(MixedRunEvidenceError):
        read_evidence_log(path)


# --- Incomplete runs ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_interruption_during_collection_keeps_completed_cases(tmp_path, golden):
    out = tmp_path / "evidence"
    inner = fake_handler()
    blocked = asyncio.Event()

    async def handle(question, *, eval_evidence):
        if "1998" in question:
            blocked.set()
            await asyncio.Event().wait()  # never returns: interrupted here
        return await inner(question, eval_evidence=eval_evidence)

    task = asyncio.create_task(_run_with_evidence(out, golden, handle))
    await blocked.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    report = json.loads((out / "report.json").read_text())
    assert report["status"] == "incomplete" and report["passed"] is False
    assert report["stop_reason"] == "interrupted"
    assert report["error_class"] == "CancelledError"
    assert [c["case_id"] for c in report["cases"]] == [1, 2]
    events = read_evidence_log(out / "cases.jsonl", run_id="run-test-0001")
    assert events[-1]["event"] == "run_incomplete"
    assert events[-1]["cases_collected"] == 2


@pytest.mark.asyncio
async def test_interruption_during_judging_keeps_judged_batches(tmp_path, golden):
    out = tmp_path / "evidence"
    entered, release = threading.Event(), threading.Event()
    batches = 0

    def judge(rows):
        nonlocal batches
        batches += 1
        if batches == 2:
            entered.set()
            release.wait(timeout=30)
        return perfect_judge(rows)

    # batch_size=1: cases 1 and 2 are the judged rows (case 3 is not applicable),
    # so the second batch is case 2.
    task = asyncio.create_task(
        _run_with_evidence(out, golden, fake_handler(), judge_fn=judge, batch_size=1)
    )
    try:
        await asyncio.to_thread(entered.wait, 30)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()

    report = json.loads((out / "report.json").read_text())
    assert report["status"] == "incomplete" and report["stop_reason"] == "interrupted"
    assert [c["ragas"] is not None for c in report["cases"]] == [True, False, False]
    assert any("not every case" in f for f in report["failures"])


@pytest.mark.asyncio
async def test_unexpected_failure_records_only_the_exception_class(tmp_path, golden):
    out = tmp_path / "evidence"

    def judge(rows):
        raise RuntimeError(f"provider said: bad key {SECRET} for https://example.invalid")

    payload = await _run_with_evidence(out, golden, fake_handler(), judge_fn=judge)
    assert payload["status"] == "incomplete"
    assert payload["stop_reason"] == "evaluation_incomplete"
    assert payload["error_class"] == "RuntimeError"
    assert len(payload["cases"]) == 3  # collected cases retained
    text = _all_artifact_text(out)
    assert SECRET not in text and "provider said" not in text


@pytest.mark.asyncio
async def test_handler_failure_is_an_incomplete_run_with_only_its_class(tmp_path, golden):
    out = tmp_path / "evidence"

    async def handle(question, *, eval_evidence):
        raise MemoryError("detail that must not be persisted")

    payload = await _run_with_evidence(out, golden, handle)
    assert payload["status"] == "incomplete" and payload["passed"] is False
    report = json.loads((out / "report.json").read_text())
    assert report["stop_reason"] == "evaluation_incomplete"
    assert report["error_class"] == "MemoryError"
    events = read_evidence_log(out / "cases.jsonl")
    assert [e["event"] for e in events][-2:] == ["case_failed", "run_incomplete"]
    assert "must not be persisted" not in _all_artifact_text(out)


@pytest.mark.asyncio
async def test_a_secret_in_case_content_is_never_persisted(tmp_path, golden):
    out = tmp_path / "evidence"
    with pytest.raises(ForbiddenContentError):
        await _run_with_evidence(out, golden, fake_handler(answer=f"key is {SECRET}"))
    report = json.loads((out / "report.json").read_text())
    assert report["status"] == "incomplete" and report["error_class"] == "ForbiddenContentError"
    assert report["cases"] == []
    assert SECRET not in _all_artifact_text(out)


@pytest.mark.asyncio
async def test_nan_scores_and_zero_denominators_fail_explicitly(tmp_path, golden):
    out = tmp_path / "evidence"

    def judge(rows):
        return [{**PERFECT, "faithfulness": float("nan")} for _ in rows]

    payload = await _run_with_evidence(out, golden, fake_handler(), judge_fn=judge)
    assert payload["status"] == "complete" and payload["passed"] is False
    assert any("faithfulness: missing/NaN score for case ids [1, 2]" in f
               for f in payload["failures"])
    assert any("faithfulness: zero denominator" in f for f in payload["failures"])
    def _reject_constant(token: str):
        raise AssertionError(f"non-finite JSON literal {token} in report")

    # NaN became an explicit null: strict JSON, no NaN/Infinity literal anywhere.
    report = json.loads((out / "report.json").read_text(), parse_constant=_reject_constant)
    assert [c["ragas"] and c["ragas"]["faithfulness"] for c in report["cases"]] == [
        None, None, None,
    ]

    empty = tmp_path / "empty.json"
    empty.write_text("[]")
    payload = await run_eval.run_with_evidence(
        out_dir=tmp_path / "evidence-empty", dataset_path=str(empty),
        identity=_identity(str(empty)), forbidden=(), handle_fn=fake_handler(),
        judge_fn=perfect_judge,
    )
    assert payload["passed"] is False
    assert any("no cases" in f for f in payload["failures"])
    assert any("no case was RAGAS-judged" in f for f in payload["failures"])
    assert any(f.startswith("mrr: zero denominator") for f in payload["failures"])


# --- Harness identity and secrets ------------------------------------------------------


def test_harness_identity_hashes_every_evidence_shaping_file():
    identity = run_eval._harness_identity("snippet", 10, 0)
    for path in (
        "scripts/run_eval.py", "src/evaluation/ragas_runner.py",
        "src/evaluation/eval_reporting.py", "src/generation/query_handler.py",
        "src/generation/prompts.py", "src/retrieval/pipeline.py",
        # Gate call-boundary recording decides which gate models are evidence.
        "src/generation/alignment_gate.py", "src/generation/faithfulness_gate.py",
    ):
        expected = hashlib.sha256((REPO_ROOT / path).read_bytes()).hexdigest()
        assert identity["files"][path] == expected, path
    assert identity["context_mode"] == "snippet"
    assert identity["judge_run_config"] == {"max_retries": 0, "max_workers": 4}
    assert identity["packages"]["ragas"] == "0.4.3"
    assert identity["not_applicable_reasons"] == list(NOT_APPLICABLE_REASONS)


def test_harness_digest_changes_when_a_gate_recorder_file_changes(monkeypatch, tmp_path):
    for path in run_eval.HARNESS_FILES:
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((REPO_ROOT / path).read_bytes())
    monkeypatch.setattr(run_eval, "REPO_ROOT", tmp_path)
    before = run_eval._harness_identity("snippet", 10, 0)["sha256"]
    for gate in ("src/generation/alignment_gate.py", "src/generation/faithfulness_gate.py"):
        (tmp_path / gate).write_text((tmp_path / gate).read_text() + "\n# changed\n")
        after = run_eval._harness_identity("snippet", 10, 0)["sha256"]
        assert after != before, gate
        before = after


def test_dirty_patch_hash_covers_diff_and_untracked_content(monkeypatch, tmp_path):
    (tmp_path / "new.py").write_text("x = 1\n")
    outputs = {
        ("rev-parse", "HEAD"): b"abc123\n",
        ("status", "--porcelain", "--untracked-files=all"): b" M src/a.py\n?? new.py\n",
        ("diff", "--binary", "HEAD"): b"diff --git a/src/a.py b/src/a.py\n+change\n",
        ("ls-files", "--others", "--exclude-standard", "-z"): b"new.py\0.eval-runs/old/x\0",
    }
    monkeypatch.setattr(run_eval, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(run_eval, "_git", lambda *args: outputs[args])
    first = run_eval._product_identity()
    assert first["commit"] == "abc123" and first["dirty"] is True
    assert first["dirty_paths"] == ["new.py", "src/a.py"]

    (tmp_path / "new.py").write_text("x = 2\n")
    assert run_eval._product_identity()["dirty_patch_sha256"] != first["dirty_patch_sha256"]
    outputs[("diff", "--binary", "HEAD")] = b"diff --git a/src/a.py b/src/a.py\n+other\n"
    third = run_eval._product_identity()
    assert len({first["dirty_patch_sha256"], third["dirty_patch_sha256"]}) == 2

    monkeypatch.setattr(run_eval, "_git", lambda *args: None)
    assert run_eval._product_identity()["commit"] is None


def test_identity_contains_no_secret_or_environment_dump(monkeypatch, golden):
    monkeypatch.setenv("WANDB_API_KEY", SECRET)
    settings = run_eval.Settings(openrouter_api_key="sk-or-another-fake-key-987654")
    forbidden = run_eval._forbidden_values(settings)
    assert SECRET in forbidden and "sk-or-another-fake-key-987654" in forbidden
    identity = run_eval.build_identity(
        run_id="r", settings=settings, dataset_path=golden, context_mode="snippet",
        batch_size=10, limit=0,
    )
    text = json.dumps(identity)
    assert not any(value in text for value in forbidden)
    assert "PATH" not in identity and "environ" not in text


# --- CLI defaults ---------------------------------------------------------------------------


def test_cli_full_context_capture_defaults_off():
    assert run_eval.build_parser().parse_args([]).context_mode == "snippet"
    assert run_eval.build_parser().parse_args(["--context-mode", "full"]).context_mode == "full"
    with pytest.raises(SystemExit):
        run_eval.build_parser().parse_args(["--context-mode", "everything"])


@pytest.mark.asyncio
async def test_main_without_a_key_writes_nothing(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    out = tmp_path / "evidence"
    monkeypatch.setattr(sys, "argv", ["run_eval.py", "--out-dir", str(out)])
    assert await run_eval.main() == 1
    assert not out.exists()


# --- Real ragas==0.4.3 evaluate() path, offline -------------------------------------


@pytest.mark.asyncio
async def test_real_ragas_scores_every_row_offline(golden):
    _require_eval_extra()
    llm, embeddings = make_stub_judge()
    records: list[dict] = []
    scores = await run_ragas_eval(
        golden, fake_handler(), judge_llm=llm, judge_embeddings=embeddings,
        case_records=records, batch_size=2,
    )
    assert llm.calls, "the stub judge was never consulted by ragas"
    judged = [r for r in records if r["ragas_applicability"] == "applicable"]
    assert [r["case_id"] for r in judged] == [1, 2]
    for record in judged:
        assert set(record["ragas"]) >= set(RAGAS_METRIC_KEYS)
        assert all(record["ragas"][k] is not None for k in RAGAS_METRIC_KEYS), record["ragas"]
    assert records[2]["ragas"] is None
    assert scores["faithfulness_n"] == 2.0 and scores["not_applicable_cases"] == 1.0


@pytest.mark.asyncio
async def test_real_ragas_nan_becomes_an_explicit_failure(tmp_path, golden):
    _require_eval_extra()
    llm, embeddings = make_stub_judge(broken_metric="faithfulness")
    payload = await run_eval.run_with_evidence(
        out_dir=tmp_path / "evidence", dataset_path=golden, identity=_identity(golden),
        forbidden=(), handle_fn=fake_handler(), judge_llm=llm, judge_embeddings=embeddings,
    )
    assert payload["status"] == "complete" and payload["passed"] is False
    judged = [c for c in payload["cases"] if c["ragas"] is not None]
    assert [c["case_id"] for c in judged] == [1, 2]
    assert all(c["ragas"]["faithfulness"] is None for c in judged)
    assert all(c["ragas"]["context_recall"] is not None for c in judged)
    assert any("faithfulness: missing/NaN score for case ids [1, 2]" in f
               for f in payload["failures"])


_SHUTDOWN_SCRIPT = r'''
import asyncio, importlib.util, json, sys, warnings
sys.path.insert(0, sys.argv[1])
spec = importlib.util.spec_from_file_location("ragas_eval_tests", sys.argv[2])
tests = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tests)
mode, out_dir, golden = sys.argv[3], sys.argv[4], sys.argv[5]
llm, embeddings = tests.make_stub_judge()


async def harness():
    # The real CLI path: run_with_evidence -> run_ragas_eval -> ragas evaluate().
    import scripts.run_eval as run_eval
    payload = await run_eval.run_with_evidence(
        out_dir=out_dir, dataset_path=golden, identity=tests._identity(golden),
        forbidden=(), handle_fn=tests.fake_handler(), judge_llm=llm,
        judge_embeddings=embeddings, batch_size=2,
    )
    report({"status": payload["status"], "passed": payload["passed"],
            "judged": payload["aggregates"]["denominators"]["judged"],
            "not_applicable": payload["aggregates"]["denominators"]["not_applicable"],
            "scores": [c["ragas"] for c in payload["cases"] if c["ragas"] is not None]})


async def historical():
    # The old code path: evaluate() called on the event-loop thread, after the
    # loop's default executor exists, with ragas' default allow_nest_asyncio.
    from ragas import EvaluationDataset, evaluate
    from ragas.dataset_schema import SingleTurnSample
    from ragas.metrics import Faithfulness
    await asyncio.to_thread(lambda: None)
    rows = [SingleTurnSample(user_input="q", response="a", retrieved_contexts=["c"],
                             reference="r")]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = evaluate(EvaluationDataset(samples=rows), metrics=[Faithfulness(llm=llm)],
                          llm=llm, embeddings=embeddings, show_progress=False)
    report({"scores": [dict(r) for r in result.scores]})


def report(result):
    # Printed from inside the loop: the historical failure happens later, in
    # asyncio.run()'s default-executor shutdown, and must not hide this.
    result["nest_asyncio_applied"] = hasattr(asyncio, "_nest_patched")
    result["judge_calls"] = len(llm.calls)
    print("RESULT " + json.dumps(result, default=float), flush=True)


asyncio.run(harness() if mode == "harness" else historical())
print("EXITED_CLEANLY", flush=True)
'''


def _run_shutdown_script(tmp_path: Path, mode: str, golden: str) -> subprocess.CompletedProcess:
    script = tmp_path / "shutdown_check.py"
    script.write_text(_SHUTDOWN_SCRIPT, encoding="utf-8")
    return subprocess.run(
        [sys.executable, "-B", str(script), str(REPO_ROOT), str(Path(__file__).resolve()),
         mode, str(tmp_path / f"evidence-{mode}"), golden],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=240,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )


def _result(proc: subprocess.CompletedProcess) -> dict:
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    assert lines, f"no result; rc={proc.returncode}\nstderr tail:\n{proc.stderr[-2000:]}"
    return json.loads(lines[-1][len("RESULT "):])


def test_asyncio_run_exits_cleanly_through_the_real_ragas_path(tmp_path, golden):
    _require_eval_extra()
    proc = _run_shutdown_script(tmp_path, "harness", golden)
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert "Traceback" not in proc.stderr
    assert "Timeout should be used inside a task" not in proc.stderr
    assert "EXITED_CLEANLY" in proc.stdout
    result = _result(proc)
    assert result["nest_asyncio_applied"] is False
    assert result["judge_calls"] > 0
    assert result["status"] == "complete" and result["passed"] is True
    assert (result["judged"], result["not_applicable"]) == (2, 1)
    assert len(result["scores"]) == 2
    for row in result["scores"]:
        assert all(row[k] is not None for k in RAGAS_METRIC_KEYS), row


def test_control_the_historical_on_loop_call_reproduces_the_traceback(tmp_path, golden):
    """Proves the clean-exit test above can detect the failure it guards against."""
    _require_eval_extra()
    proc = _run_shutdown_script(tmp_path, "historical", golden)
    result = _result(proc)
    assert result["nest_asyncio_applied"] is True and result["judge_calls"] > 0
    assert proc.returncode != 0
    assert "EXITED_CLEANLY" not in proc.stdout
    assert "Timeout should be used inside a task" in proc.stderr
