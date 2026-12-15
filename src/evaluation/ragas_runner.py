"""Offline RAGAS evaluation runner.

Runs the golden dataset through `handle_query_fn`, collects per-row contexts and
answers, and computes the standard RAG quality metrics
(faithfulness, answer_relevancy, context_precision, context_recall) plus the
retrieval metrics MRR and nDCG@10. Aggregate (mean) scores are returned; when a
W&B run handle is supplied the per-metric means are pushed to that run.

RAGAS 0.4 API notes:
- Metrics are instantiated objects from ragas.metrics._* (still recognised by
  evaluate() via the Metric base class).
- answer_relevancy requires strictness=1 because OpenRouter returns n=1 completions;
  the default strictness=3 would request n=3 and hang.
- Embeddings for answer_relevancy use LangchainEmbeddingsWrapper so that
  embed_query() is available (the native RAGAS HuggingFaceEmbeddings only has
  embed_text(); LangchainEmbeddingsWrapper bridges the two APIs).
- evaluate() accepts EvaluationDataset of SingleTurnSample objects; result.scores
  is a list[dict] (one per row); its keys are ragas' real metric names, e.g.
  `llm_context_precision_with_reference`, not `context_precision`.

Harness evidence (offline-testable; only the default judge touches a provider):
- Every case is run with an evaluation-only `EvalEvidence` sink, so each record
  carries the stages that ran and the model ids actually invoked, whatever the
  context mode. The complete generation context blocks are captured only with
  `capture_full_contexts=True` (off by default).
- Each golden case becomes a durable record (id, category, route, tool, answer
  state, citation ids, judged contexts, gate outcomes, timings, model ids, then
  per-row RAGAS scores) appended to an optional `EvidenceLog` before it is kept.
- RAGAS judges generated answers only. A case whose final generation never
  crossed its model call boundary (cache hit, schema guard, no context, direct
  SQL answer) is kept as operational evidence with
  `ragas_applicability = "not_applicable"` and a stable reason from
  `NOT_APPLICABLE_REASONS`; it is never submitted to RAGAS and is excluded from
  every RAGAS denominator.
- Any handler/judge failure stops the run with `EvaluationIncomplete`, which
  carries only case ids and an exception class name. There is no retry and no
  score-driven rerun.
- The synchronous RAGAS `evaluate()` runs in a worker thread with
  `allow_nest_asyncio=False`. Called on the event-loop thread it applies
  `nest_asyncio`, which patches the running loop so that `asyncio.run()`'s
  default-executor shutdown raises "Timeout should be used inside a task".
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import time
from typing import Awaitable, Callable

from src.evaluation.eval_reporting import EvidenceLog, finite_or_none

CITATION_LIMIT = 10
SNIPPET_CONTEXT_CHARS = 600
# Real ragas score-dict names (precision is not called context_precision).
RAGAS_METRIC_KEYS = (
    "faithfulness",
    "answer_relevancy",
    "llm_context_precision_with_reference",
    "context_recall",
)
# Judge settings recorded in the harness identity; changing them changes scores.
JUDGE_RUN_CONFIG = {"max_retries": 0, "max_workers": 4}
ANSWER_RELEVANCY_STRICTNESS = 1
_SCHEMA_GUARD_STATUSES = frozenset({"unsupported_by_schema", "partial_schema_support"})
RAGAS_APPLICABLE = "applicable"
RAGAS_NOT_APPLICABLE = "not_applicable"
# Stable reasons a case is not RAGAS-judged. The first four mirror the
# handler's GENERATION_SKIP_REASONS; `generation_not_invoked` covers a case
# whose generation never ran without the handler naming why.
NOT_APPLICABLE_REASONS = (
    "cache_hit", "schema_guard", "no_context", "direct_sql_answer", "generation_not_invoked",
)


class EvaluationIncomplete(RuntimeError):
    """The run stopped before every case was collected and judged.

    Carries only case ids and a safe exception class name, never provider text.
    """

    def __init__(self, message: str, *, error_class: str, case_ids: list[int]) -> None:
        super().__init__(message)
        self.error_class = error_class
        self.case_ids = list(case_ids)


def _reciprocal_rank(predicted: list[str], relevant: set[str]) -> float:
    for rank, doc_id in enumerate(predicted, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def _ndcg_at_k(predicted: list[str], relevant: set[str], k: int = 10) -> float:
    if not relevant:
        return 0.0
    dcg = 0.0
    for rank, doc_id in enumerate(predicted[:k], start=1):
        if doc_id in relevant:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def _citation_ids(citations: list[dict]) -> list[str]:
    """Flatten citations into a rank-ordered list of evidence ids.

    A single citation can carry several ids — a chunk spanning numbered clauses, or
    one SQL citation holding every returned row — so its ids occupy consecutive
    ranks in their original order. Citations with no evidence id contribute no rank
    rather than a snippet fallback, which could never match and only depressed MRR.
    """
    ids: list[str] = []
    for c in citations[:CITATION_LIMIT]:
        section_ids = c.get("section_ids") or []
        if section_ids:
            ids.extend(str(s) for s in section_ids)
        elif c.get("chunk_id"):
            ids.append(str(c["chunk_id"]))
    return ids


def _snippet_contexts(citations: list[dict]) -> list[str]:
    # Legacy behaviour: truncate each context to 600 chars so the faithfulness
    # prompt stays within the model's output token budget. Full snippets can
    # exceed 2 000 chars each and cause IncompleteOutputException when batched.
    raw = [str(c.get("snippet", c.get("sql_used", ""))) for c in citations]
    return [ctx[:SNIPPET_CONTEXT_CHARS] for ctx in raw if ctx] or [""]


def _answer_state(response: dict) -> tuple[bool | None, str]:
    """Abstention from explicit structured signals only, never from answer prose."""
    if isinstance(response.get("abstained"), bool):
        return response["abstained"], "response.abstained"
    if response.get("schema_status") in _SCHEMA_GUARD_STATUSES:
        return True, "schema_status"
    if (response.get("faithfulness_gate") or {}).get("outcome") == "skipped_no_context":
        return True, "faithfulness_gate"
    return None, "unknown"


def _gate(decision: object) -> dict | None:
    if not isinstance(decision, dict):
        return None
    return {k: str(decision[k]) for k in ("outcome", "reason", "exception_class") if k in decision}


def ragas_applicability(evidence: dict) -> tuple[str, str | None]:
    """(applicability, reason): judged only if final generation actually ran.

    Decided from the stage recorded at generation's model call boundary, never
    from the answer text or a gate outcome.
    """
    if "generation" in (evidence.get("stages") or []):
        return RAGAS_APPLICABLE, None
    reason = evidence.get("generation_skipped_reason")
    if reason not in NOT_APPLICABLE_REASONS:
        reason = "generation_not_invoked"
    return RAGAS_NOT_APPLICABLE, reason


def _case_record(
    case_id: int,
    case: dict,
    response: dict,
    evidence: dict,
    contexts: list[str],
    context_mode: str,
    judge_context_source: str,
    handler_wall_ms: float,
    applicability: str,
    not_applicable_reason: str | None,
) -> dict:
    citations = response.get("citations", []) or []
    abstained, abstained_source = _answer_state(response)
    relevant = [str(x) for x in case.get("evidence_chunk_ids", []) or []]
    predicted = _citation_ids(citations)
    # Unanswerable cases carry no evidence ids; scoring them would report 0.0 for
    # correct refusals and silently drag the retrieval means down.
    retrieval = None
    if relevant:
        retrieval = {
            "reciprocal_rank": _reciprocal_rank(predicted, set(relevant)),
            "ndcg_at_10": _ndcg_at_k(predicted, set(relevant), k=10),
        }
    return {
        "case_id": case_id,
        "category": case.get("category"),
        "question_sha256": hashlib.sha256(case["question"].encode("utf-8")).hexdigest(),
        "question": case["question"],
        "reference": case["ground_truth"],
        "answer": str(response.get("answer", "")),
        "route": response.get("route"),
        "tool": response.get("tool"),
        "abstained": abstained,
        "answered": None if abstained is None else not abstained,
        "abstained_source": abstained_source,
        "schema_status": response.get("schema_status"),
        "citation_ids": predicted,
        "expected_evidence_ids": relevant,
        "retrieval": retrieval,
        "alignment_gate": _gate(response.get("alignment_gate")),
        "faithfulness_gate": _gate(response.get("faithfulness_gate")),
        "latency_ms": finite_or_none(response.get("latency_ms")),
        "latency_components": response.get("latency_components"),
        "handler_wall_ms": round(handler_wall_ms, 2),
        "cache_hit": evidence.get("cache_hit"),
        "stages": evidence.get("stages", []),
        "models": evidence.get("models", {}),
        "ragas_applicability": applicability,
        "ragas_not_applicable_reason": not_applicable_reason,
        "context_mode": context_mode,
        "judge_context_source": judge_context_source,
        "contexts": contexts,
        "ragas": None,
    }


def _ragas_judge(judge_llm, judge_embeddings) -> Callable[[list[dict]], list[dict]]:
    """Build the default synchronous judge: one real ragas evaluate() per batch.

    Must be called off the event-loop thread (run_ragas_eval uses a worker
    thread); `allow_nest_asyncio=False` then makes evaluate() run its own fresh
    loop instead of patching a running one.
    """
    import warnings

    from ragas import EvaluationDataset, evaluate
    from ragas.dataset_schema import SingleTurnSample
    from ragas.metrics import (
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
    )
    from ragas.metrics._answer_relevance import AnswerRelevancy
    from ragas.run_config import RunConfig

    metrics = [
        Faithfulness(llm=judge_llm),
        # strictness=1: OpenRouter returns n=1 completion; default strictness=3
        # requests n=3 and hangs because OpenRouter ignores the n parameter.
        AnswerRelevancy(
            llm=judge_llm, embeddings=judge_embeddings, strictness=ANSWER_RELEVANCY_STRICTNESS
        ),
        LLMContextPrecisionWithReference(llm=judge_llm),
        LLMContextRecall(llm=judge_llm),
    ]

    def _judge(rows: list[dict]) -> list[dict]:
        ds = EvaluationDataset(samples=[SingleTurnSample(**row) for row in rows])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            result = evaluate(
                ds,
                metrics=metrics,
                llm=judge_llm,
                embeddings=judge_embeddings,
                # max_retries=0: don't retry on IncompleteOutputException.
                # max_workers=4: default 16 spins up too many concurrent LLM
                # calls and exhausts RAM on memory-constrained machines.
                run_config=RunConfig(**JUDGE_RUN_CONFIG),
                allow_nest_asyncio=False,
            )
        return list(result.scores)

    return _judge


async def run_ragas_eval(
    golden_dataset_path: str,
    handle_query_fn: Callable[..., Awaitable[dict]],
    wandb_run=None,
    judge_llm=None,
    judge_embeddings=None,
    batch_size: int = 10,
    *,
    capture_full_contexts: bool = False,
    evidence_log: EvidenceLog | None = None,
    case_records: list[dict] | None = None,
    judge_fn: Callable[[list[dict]], list[dict]] | None = None,
) -> dict:
    """Run RAGAS metrics over the golden dataset.

    Args:
      golden_dataset_path: path to a JSON list of `{question, ground_truth,
        evidence_chunk_ids, category}` records; case ids are 1-based positions.
      handle_query_fn: async callable `(question, *, eval_evidence)` returning
        the `handle_query` response dict (`answer`, `citations`, ...). It must
        fill the given `EvalEvidence`; a handler that ignores it fails the run.
      wandb_run: optional `wandb.Run` to receive `wandb.log({...})` aggregates.
      judge_llm: RAGAS InstructorLLM from llm_factory(); required for OpenRouter
        routing (the default OpenAI backend has the wrong base_url).
      judge_embeddings: LangchainEmbeddingsWrapper around a local HuggingFace model.
        Required for answer_relevancy; must expose embed_query().
      capture_full_contexts: evaluation-only opt-in, off by default. The judge
        sees the exact context blocks inserted into the generation prompt
        instead of the legacy 600-char citation snippets.
      evidence_log: append-only checkpoint receiving one event per collected
        case and per judged row, so completed cases survive interruption.
      case_records: optional list that receives every per-case record, filled
        in place so a caller still has them if the run stops early.
      judge_fn: synchronous `rows -> per-row score dicts` (one batch per call);
        defaults to the real ragas evaluate(). Always run in a worker thread.

    Returns:
      mean per ragas metric (real key names, e.g. `llm_context_precision_with_reference`)
      over judged cases only, plus `mrr`/`ndcg_at_10`, each with a matching
      `<key>_n` denominator, a `<key>_missing` count of missing/NaN judged rows
      for each RAGAS metric, and `total_cases`/`judged_cases`/
      `not_applicable_cases` counts. Zero judged cases is not raised here; it is
      an explicit acceptance failure (see `ragas_acceptance_failures`).

    Raises:
      EvaluationIncomplete: a case or judge batch failed, the judge returned the
        wrong number of rows, or required evaluation evidence was unavailable.
    """
    # Lazy: the runner module stays importable without the product stack.
    from src.generation.query_handler import EvalEvidence

    if judge_fn is None:
        judge_fn = _ragas_judge(judge_llm, judge_embeddings)
    records = case_records if case_records is not None else []
    context_mode = "full" if capture_full_contexts is True else "snippet"

    def _log(event: dict) -> None:
        if evidence_log is not None:
            evidence_log.append(event)

    def _stop(case_ids: list[int], stage: str, error_class: str, message: str):
        _log({"event": "case_failed", "case_ids": case_ids, "stage": stage,
              "error_class": error_class})
        return EvaluationIncomplete(message, error_class=error_class, case_ids=case_ids)

    with open(golden_dataset_path) as fh:
        golden = json.load(fh)

    rows: list[dict] = []
    judged_records: list[dict] = []
    for case_id, case in enumerate(golden, start=1):
        sink = EvalEvidence(capture_generation_contexts=context_mode == "full")
        started = time.monotonic()
        try:
            response = await handle_query_fn(case["question"], eval_evidence=sink)
        except Exception as exc:
            raise _stop(
                [case_id], "handle_query", type(exc).__name__,
                f"case {case_id} failed in handle_query: {type(exc).__name__}",
            ) from exc
        wall_ms = (time.monotonic() - started) * 1000
        evidence = sink.as_dict()
        if evidence["cache_hit"] is None:
            raise _stop(
                [case_id], "evidence", "EvalEvidenceUnavailable",
                f"case {case_id}: the handler did not record evaluation evidence",
            )
        applicability, na_reason = ragas_applicability(evidence)
        if applicability == RAGAS_NOT_APPLICABLE:
            # Generation never ran: operational evidence only, never judged.
            contexts, source = [], "not_judged"
        elif context_mode == "full":
            if not evidence["generation_prompt_built"] or evidence["generation_contexts"] is None:
                raise _stop(
                    [case_id], "evidence", "GenerationEvidenceUnavailable",
                    f"case {case_id}: generation contexts were not captured",
                )
            contexts = [str(c) for c in evidence["generation_contexts"]] or [""]
            source = "generation_prompt"
        else:
            contexts = _snippet_contexts(response.get("citations", []) or [])
            source = "citation_snippets"
        record = _case_record(
            case_id, case, response, evidence, contexts, context_mode, source, wall_ms,
            applicability, na_reason,
        )
        # Persist first: a record that cannot be written is never reported.
        _log({"event": "case_collected", "case": record})
        records.append(record)
        if applicability != RAGAS_APPLICABLE:
            continue
        judged_records.append(record)
        rows.append({
            "user_input": case["question"],
            "response": record["answer"],
            "retrieved_contexts": contexts,
            "reference": case["ground_truth"],
        })

    # Evaluate in batches to bound peak RAM usage (RAGAS holds all samples +
    # intermediate LLM payloads in memory during evaluate()).
    all_row_scores: list[dict] = []
    for batch_start in range(0, len(rows), batch_size):
        batch = rows[batch_start : batch_start + batch_size]
        batch_records = judged_records[batch_start : batch_start + batch_size]
        batch_ids = [r["case_id"] for r in batch_records]
        started = time.monotonic()
        try:
            # Off the event-loop thread: see the module docstring (nest_asyncio).
            batch_scores = [dict(r) for r in await asyncio.to_thread(judge_fn, batch)]
        except Exception as exc:
            raise _stop(
                batch_ids, "judge", type(exc).__name__,
                f"judging cases {batch_ids} failed: {type(exc).__name__}",
            ) from exc
        judge_ms = round((time.monotonic() - started) * 1000, 2)
        if len(batch_scores) != len(batch):
            raise _stop(
                batch_ids, "judge", "RowCountMismatch",
                f"judge returned {len(batch_scores)} rows for {len(batch)} cases {batch_ids}",
            )
        for record, row_scores in zip(batch_records, batch_scores):
            scores_row = {str(k): finite_or_none(v) for k, v in row_scores.items()}
            for key in RAGAS_METRIC_KEYS:
                scores_row.setdefault(key, None)
            _log({"event": "case_judged", "case_id": record["case_id"],
                  "ragas": scores_row, "judge_batch_ms": judge_ms})
            record["ragas"] = scores_row
            record["judge_batch_ms"] = judge_ms
        all_row_scores.extend(batch_scores)

    # result.scores is a list[dict] — one per row. Aggregate to means.
    agg: dict[str, list[float]] = {}
    for row_scores in all_row_scores:
        for k, v in row_scores.items():
            real = finite_or_none(v)
            if real is not None:
                agg.setdefault(k, []).append(real)
    # PLAN-003 §2.4/§8: `<k>_n` denominators distinguish a real 0.0 from all-NaN.
    scores: dict[str, float] = {}
    for k, vs in agg.items():
        scores[k] = sum(vs) / len(vs)
        scores[f"{k}_n"] = float(len(vs))
    for k in RAGAS_METRIC_KEYS:
        scores[f"{k}_missing"] = float(len(all_row_scores) - len(agg.get(k, [])))
    retrieval = [r["retrieval"] for r in records if r["retrieval"] is not None]
    mrr_scores = [r["reciprocal_rank"] for r in retrieval]
    ndcg_scores = [r["ndcg_at_10"] for r in retrieval]
    scores["mrr"] = sum(mrr_scores) / len(mrr_scores) if mrr_scores else 0.0
    scores["ndcg_at_10"] = sum(ndcg_scores) / len(ndcg_scores) if ndcg_scores else 0.0
    scores["retrieval_cases"] = float(len(mrr_scores))
    scores["total_cases"] = float(len(records))
    scores["judged_cases"] = float(len(rows))
    scores["not_applicable_cases"] = float(len(records) - len(rows))

    if wandb_run is not None:
        wandb_run.log(scores)

    return scores
