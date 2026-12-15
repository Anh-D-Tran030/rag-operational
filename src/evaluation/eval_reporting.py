"""Stable JSON and Markdown output for SQL and RAGAS evaluation evidence."""
from __future__ import annotations

import json
import math
import numbers
import os
import stat
import tempfile
from pathlib import Path
from statistics import median, quantiles
from typing import Any


def write_json_report(path: str | Path, payload: dict[str, Any]) -> None:
    """Write one UTF-8 JSON report with deterministic formatting."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


SIMPLE_SQL_IDS = frozenset({9, 10, 11, 12, 13})
LATENCY_TARGET_MS = {"simple_sql": 1000, "complex_sql": 4000}


def summarize_latencies(
    sql_cases: list[dict[str, Any]],
    hybrid: dict[str, Any] | None,
    unanswerable: dict[str, Any],
) -> dict[str, Any]:
    """Summarize observed component timings by query type, in milliseconds."""
    samples: dict[tuple[str, str], list[float]] = {}

    def add(query_type: str, component: str, value: Any) -> None:
        if isinstance(value, (int, float)) and value >= 0:
            samples.setdefault((query_type, component), []).append(float(value))

    for case in sql_cases:
        query_type = "simple_sql" if case["query_id"] in SIMPLE_SQL_IDS else "complex_sql"
        for component, value in case.get("latency", {}).items():
            add(query_type, component, value)
        if case.get("attempts"):
            add(query_type, "sql_attempts_ms", sum(
                attempt["latency_ms"] for attempt in case["attempts"]
            ))
    if hybrid is not None:
        add("hybrid", "total_ms", hybrid.get("latency_ms"))
    for case in unanswerable.get("cases", []):
        add("unanswerable", "total_ms", case.get("latency_ms"))

    summary: dict[str, Any] = {}
    for (query_type, component), values in sorted(samples.items()):
        p50 = median(values)
        p95 = quantiles(values, n=100, method="inclusive")[94] if len(values) > 1 else values[0]
        target = LATENCY_TARGET_MS.get(query_type) if component == "total_ms" else None
        summary.setdefault(query_type, {})[component] = {
            "count": len(values), "p50_ms": round(p50, 2), "p95_ms": round(p95, 2),
            "target_ms": target,
            "p50_meets_target": p50 < target if target is not None else None,
            "p95_meets_target": p95 < target if target is not None else None,
        }
    return summary


def render_sql_markdown(payload: dict[str, Any]) -> str:
    """Render SQL aggregates, per-case evidence and the separate hybrid study."""
    metrics = payload["metrics"]
    execution_scope = payload.get(
        "evaluation_scope", "12 SQL cases; hybrid case 22 reported separately"
    )
    execution_heading = (
        "all 12 SQL cases"
        if execution_scope == "12 SQL cases; hybrid case 22 reported separately"
        else execution_scope
    )
    lines = [
        "# SQL evaluation",
        "",
        "Result correctness compares returned values and view-backed semantic assertions; "
        "it never compares raw SQL strings.",
        "",
        f"## Execution metrics ({execution_heading})",
        "",
        "| metric | value |",
        "|---|---:|",
    ]
    for name in (
        "route_accuracy",
        "sql_execution_success_rate",
        "result_correctness",
        "wrong_but_runnable_rate",
        "sql_error_rate",
        "self_correction_rate",
    ):
        lines.append(f"| {name} | {metrics[name]:.4f} |")
    lines.extend([
        "",
        "## Model accuracy on schema-supported cases",
        "",
        "| metric | value |",
        "|---|---:|",
        "| model_accuracy_on_supported_cases | "
        f"{metrics['model_accuracy_on_supported_cases']:.4f} |",
        "| supported_case_result_correctness | "
        f"{metrics['supported_case_result_correctness']:.4f} |",
        "| supported_wrong_but_runnable_rate | "
        f"{metrics['supported_wrong_but_runnable_rate']:.4f} |",
        f"| supported_execution_success_rate | {metrics['supported_execution_success_rate']:.4f} |",
        f"| supported_case_count | {metrics['supported_case_count']} |",
        "",
        "## Schema coverage gaps",
        "",
        "| metric | value |",
        "|---|---:|",
        f"| partial_case_count | {metrics['schema_coverage_gaps']['partial_case_count']} |",
        f"| unsupported_case_count | {metrics['schema_coverage_gaps']['unsupported_case_count']} |",
        "| unsupported_by_schema_rate | "
        f"{metrics['schema_coverage_gaps']['unsupported_by_schema_rate']:.4f} |",
    ])
    if "schema_guard_abstention_count" in metrics:
        lines.extend([
            f"| unsupported_by_schema_count | {metrics['unsupported_by_schema_count']} |",
            f"| partial_schema_support_count | {metrics['partial_schema_support_count']} |",
            f"| schema_guard_abstention_count | {metrics['schema_guard_abstention_count']} |",
        ])
    lines.extend([
        "", "## Per-case outcomes", "",
        "| id | schema support | route | route accepted | executed | result correct | "
        "wrong-but-runnable | self-corrected | total ms |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for case in payload["cases"]:
        lines.append(
            f"| {case['query_id']} | {_cell(case['schema_support'])} | "
            f"{_cell(case['predicted_route'])} | "
            f"{case['route_correct']} | {case['execution_succeeded']} | {case['result_correct']} | "
            f"{case['wrong_but_runnable']} | {case['self_corrected']} | "
            f"{case['latency']['total_ms']:.2f} |"
        )
    if "latency_by_query_type" in payload:
        lines.extend([
            "", "## Latency by component and query type", "",
            "Targets apply to end-to-end SQL latency: simple < 1000 ms; complex < 4000 ms.",
            "Simple SQL cases: 9–13. Complex SQL cases: 16–21 and 23.",
            "", "| query type | component | n | p50 ms | p95 ms | "
            "target ms | p50 pass | p95 pass |",
            "|---|---|---:|---:|---:|---:|---|---|",
        ])
        for query_type, components in payload["latency_by_query_type"].items():
            for component, stats in components.items():
                target = stats["target_ms"] if stats["target_ms"] is not None else "—"
                lines.append(
                    f"| {query_type} | {component} | {stats['count']} | "
                    f"{stats['p50_ms']:.2f} | {stats['p95_ms']:.2f} | {target} | "
                    f"{stats['p50_meets_target']} | {stats['p95_meets_target']} |"
                )
    hybrid = payload.get("hybrid_case_study")
    if hybrid is not None:
        lines.extend([
            "",
            "## Hybrid case 22 — single end-to-end case study",
            "",
            "This is one case and is not reported as an aggregate metric.",
            "",
            "| component | passed |",
            "|---|---:|",
            f"| Router selected hybrid | {hybrid['router_selected_hybrid']} |",
            f"| Document evidence retrieved | {hybrid['document_evidence_retrieved']} |",
            f"| SQL/result correct | {hybrid['sql_result_correct']} |",
            f"| Final answer correct | {hybrid['final_answer_correct']} |",
            "",
            "## Hybrid and adversarial evaluation",
            "",
            "Defined cases and any blocked human decisions are recorded in the JSON evidence pack.",
            "",
            "Production reranker configuration was observed but not changed by this run.",
        ])
    return "\n".join(lines) + "\n"


def write_sql_markdown(path: str | Path, payload: dict[str, Any]) -> None:
    """Write the human-readable SQL evidence report."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_sql_markdown(payload), encoding="utf-8")


# --- RAGAS baseline evidence -------------------------------------------------
#
# Model-judged RAGAS dimension scores are reported per dimension with their
# denominators. They are never folded into a generic "correct" label, and they
# are kept apart from deterministic SQL result correctness (scripts/evaluate_sql.py).
#
# Evidence files can hold questions, answers, retrieved documents and SQL rows,
# so the directory is private (0700) and every file in it is 0600.

EVIDENCE_DIR_MODE = 0o700
EVIDENCE_FILE_MODE = 0o600


class ForbiddenContentError(RuntimeError):
    """An artifact would have contained a value that must never be persisted."""


class EvidenceDirectoryError(RuntimeError):
    """The evidence directory is unusable: not a directory, or not empty."""


class MixedRunEvidenceError(RuntimeError):
    """An evidence log holds events from more than one run, or out of sequence."""


def _guard(text: str, forbidden: tuple[str, ...]) -> None:
    # The offending value is deliberately not echoed.
    if any(value and value in text for value in forbidden):
        raise ForbiddenContentError("refusing to persist an artifact containing a secret value")


def finite_or_none(value: Any) -> float | None:
    """A real score, or None for missing/NaN/inf/non-numeric (never coerced to 0).

    Accepts numpy scalars (ragas returns ``np.float64`` for some metrics).
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _dumps(payload: Any, **kwargs: Any) -> str:
    # allow_nan=False: a NaN must already have become an explicit null.
    return json.dumps(payload, ensure_ascii=False, allow_nan=False, **kwargs)


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def prepare_evidence_dir(path: str | Path) -> Path:
    """Create a private (0700) evidence directory, refusing one that has content.

    A fresh directory per run is what stops two runs' evidence being mixed; an
    existing empty directory is accepted and made private.
    """
    target = Path(path)
    if target.is_symlink():
        raise EvidenceDirectoryError("evidence directory must not be a symlink")
    if target.exists():
        if not target.is_dir():
            raise EvidenceDirectoryError("evidence path exists and is not a directory")
        if any(target.iterdir()):
            raise EvidenceDirectoryError(
                "evidence directory is not empty; use a new directory per run"
            )
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        os.mkdir(target, EVIDENCE_DIR_MODE)
    # mkdir honours the umask; chmod makes the mode exact either way.
    os.chmod(target, EVIDENCE_DIR_MODE)
    return target


def atomic_write_text(path: str | Path, text: str, forbidden: tuple[str, ...] = ()) -> None:
    """Replace `path` with `text` atomically (0600): readers see old or new, never half."""
    _guard(text, forbidden)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    try:
        os.fchmod(fd, EVIDENCE_FILE_MODE)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    _fsync_dir(target.parent)


def atomic_write_json(
    path: str | Path, payload: dict[str, Any], forbidden: tuple[str, ...] = ()
) -> None:
    atomic_write_text(path, _dumps(payload, indent=2, sort_keys=True) + "\n", forbidden)


class EvidenceLog:
    """Append-only JSONL checkpoint owned by exactly one run.

    The file is created exclusively (an existing log is refused) with mode
    0600. Every event is stamped with the run id and a sequence number, then
    flushed and fsynced, so completed cases survive an interruption and a
    reader can prove the log holds a single, gap-free run. A log without a
    terminal `run_completed` event is, by definition, an incomplete run.
    """

    def __init__(self, path: str | Path, run_id: str, forbidden: tuple[str, ...] = ()) -> None:
        if not run_id:
            raise ValueError("an evidence log needs a run id")
        self.path = Path(path)
        self.run_id = run_id
        self._forbidden = tuple(v for v in forbidden if v)
        self._seq = 0
        fd = os.open(
            self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND, EVIDENCE_FILE_MODE
        )
        os.fchmod(fd, EVIDENCE_FILE_MODE)
        self._fh = os.fdopen(fd, "a", encoding="utf-8")
        _fsync_dir(self.path.parent)

    def append(self, event: dict[str, Any]) -> None:
        stamped = {**event, "run_id": self.run_id, "seq": self._seq}
        line = _dumps(stamped, sort_keys=True)
        _guard(line, self._forbidden)
        self._fh.write(line + "\n")
        self._fh.flush()
        os.fsync(self._fh.fileno())
        self._seq += 1

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()

    def __enter__(self) -> EvidenceLog:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def read_evidence_log(path: str | Path, run_id: str | None = None) -> list[dict[str, Any]]:
    """Read every complete event of one run; a torn final line (crash mid-write) is dropped.

    Raises MixedRunEvidenceError if events carry more than one run id, a run id
    other than `run_id`, or a sequence that is not 0, 1, 2, ...
    """
    events: list[dict[str, Any]] = []
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(lines):
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            if index == len(lines) - 1:
                break  # torn final write
            raise MixedRunEvidenceError("corrupt event before the end of the log") from None
    run_ids = {e.get("run_id") for e in events}
    if len(run_ids) > 1 or (events and run_id is not None and run_ids != {run_id}):
        raise MixedRunEvidenceError("evidence log holds events from another run")
    if [e.get("seq") for e in events] != list(range(len(events))):
        raise MixedRunEvidenceError("evidence log sequence is not contiguous")
    return events


def evidence_log_complete(events: list[dict[str, Any]]) -> bool:
    return bool(events) and events[-1].get("event") == "run_completed"


def file_mode(path: str | Path) -> int:
    """Permission bits of `path` (for evidence privacy checks)."""
    return stat.S_IMODE(os.stat(path).st_mode)


def metric_summary(values: list[Any]) -> dict[str, Any]:
    """Mean over real scores with its denominator and the count of missing/NaN rows."""
    real = [v for v in (finite_or_none(x) for x in values) if v is not None]
    return {
        "mean": sum(real) / len(real) if real else None,
        "n": len(real),
        "missing": len(values) - len(real),
    }


def _is_judged(case: dict[str, Any]) -> bool:
    return case.get("ragas_applicability") == "applicable" and case.get("ragas") is not None


def summarize_ragas_cases(
    cases: list[dict[str, Any]], metric_keys: tuple[str, ...]
) -> dict[str, Any]:
    """Per-dimension, retrieval, per-category and answer-state aggregates.

    RAGAS metrics are computed over judged cases only. A `not_applicable` case
    (generation never ran) is counted, with its reason, but never enters a
    RAGAS denominator. `metric_denominators` gives each metric's own `n`.
    """
    judged = [c for c in cases if _is_judged(c)]
    not_applicable = [c for c in cases if c.get("ragas_applicability") == "not_applicable"]
    na_reasons: dict[str, int] = {}
    for case in not_applicable:
        reason = str(case.get("ragas_not_applicable_reason"))
        na_reasons[reason] = na_reasons.get(reason, 0) + 1
    abstained = [c.get("abstained") for c in cases]
    retrieval = [c["retrieval"] for c in cases if c.get("retrieval") is not None]
    categories: dict[str, Any] = {}
    for category in sorted({str(c.get("category")) for c in cases}):
        members = [c for c in cases if str(c.get("category")) == category]
        members_judged = [c for c in members if _is_judged(c)]
        categories[category] = {
            "cases": len(members),
            "judged": len(members_judged),
            "not_applicable": sum(
                1 for c in members if c.get("ragas_applicability") == "not_applicable"
            ),
            "metrics": {
                k: metric_summary([c["ragas"].get(k) for c in members_judged])
                for k in metric_keys
            },
        }
    metrics = {k: metric_summary([c["ragas"].get(k) for c in judged]) for k in metric_keys}
    return {
        "denominators": {
            "cases": len(cases),
            "judged": len(judged),
            "not_applicable": len(not_applicable),
            "answered": sum(1 for a in abstained if a is False),
            "abstained": sum(1 for a in abstained if a is True),
            "answer_state_unknown": sum(1 for a in abstained if a is None),
            "retrieval_cases": len(retrieval),
        },
        "not_applicable_by_reason": dict(sorted(na_reasons.items())),
        "metric_denominators": {k: summary["n"] for k, summary in metrics.items()},
        "metrics": metrics,
        "retrieval": {
            "mrr": metric_summary([r["reciprocal_rank"] for r in retrieval]),
            "ndcg_at_10": metric_summary([r["ndcg_at_10"] for r in retrieval]),
        },
        "by_category": categories,
    }


def ragas_acceptance_failures(
    status: str,
    expected_cases: int,
    cases: list[dict[str, Any]],
    aggregates: dict[str, Any],
    thresholds: dict[str, float],
) -> list[str]:
    """Every reason the run cannot be accepted; empty means it passed.

    An incomplete run, a case neither judged nor marked not-applicable, a
    missing/NaN score on any judged row, zero judged cases and a zero
    denominator (any RAGAS metric or retrieval) are explicit failures, never
    averaged away. Not-applicable cases are excluded from every RAGAS
    denominator, so they can neither fail nor dilute a metric.
    """
    failures: list[str] = []
    if status != "complete":
        failures.append(f"evaluation {status}: not every case was collected and judged")
    dens = aggregates["denominators"]
    judged, not_applicable = dens["judged"], dens["not_applicable"]
    if expected_cases <= 0:
        failures.append("zero denominator: the evaluated dataset has no cases")
    if dens["cases"] != expected_cases:
        failures.append(f"collected {dens['cases']} of {expected_cases} cases")
    unaccounted = [
        c["case_id"] for c in cases
        if not _is_judged(c) and c.get("ragas_applicability") != "not_applicable"
    ]
    if unaccounted:
        failures.append(f"cases neither judged nor not-applicable: {unaccounted}")
    if judged <= 0:
        failures.append(
            f"zero denominator: no case was RAGAS-judged "
            f"({not_applicable} not applicable of {dens['cases']})"
        )
    for key, threshold in thresholds.items():
        summary = aggregates["metrics"].get(key) or {"mean": None, "n": 0, "missing": 0}
        missing_ids = [
            c["case_id"] for c in cases
            if _is_judged(c) and finite_or_none(c["ragas"].get(key)) is None
        ]
        if missing_ids:
            failures.append(f"{key}: missing/NaN score for case ids {missing_ids}")
        if summary["mean"] is None or summary["n"] <= 0:
            failures.append(f"{key}: zero denominator, no real scores (n={summary['n']})")
        elif summary["mean"] < threshold:
            failures.append(f"{key}: {summary['mean']:.4f} < {threshold} threshold")
    for key, summary in aggregates["retrieval"].items():
        if summary["n"] <= 0:
            failures.append(f"{key}: zero denominator, no case with evidence ids was scored")
    return failures


def _score(value: Any) -> str:
    real = finite_or_none(value)
    return "—" if real is None else f"{real:.4f}"


def _applicability_text(case: dict[str, Any]) -> str:
    if case.get("ragas_applicability") == "not_applicable":
        return f"not applicable ({case.get('ragas_not_applicable_reason')})"
    return str(case.get("ragas_applicability") or "—")


def render_ragas_markdown(payload: dict[str, Any]) -> str:
    """Human-readable view of the RAGAS evidence JSON (the JSON is authoritative)."""
    agg = payload["aggregates"]
    dens = agg["denominators"]
    labels = payload.get("metric_labels", {})
    thresholds = payload.get("thresholds", {})
    harness = payload["harness"]
    product = payload["product"]
    lines = [
        "# RAGAS baseline evaluation",
        "",
        f"**Status:** {_cell(payload['status'])}",
    ]
    if payload.get("stop_reason"):
        lines.append(
            f"**Stopped:** {_cell(payload['stop_reason'])} "
            f"({_cell(payload.get('error_class') or '—')})"
        )
    lines.extend([
        "",
        "RAGAS scores are model-judged quality dimensions, reported per dimension with "
        "their denominators. They are not a correctness label; deterministic SQL result "
        "correctness is reported separately by `scripts/evaluate_sql.py`.",
        "",
        "## Identity",
        "",
        "| field | value |",
        "|---|---|",
        f"| run id | {_cell(payload['run_id'])} |",
        f"| product commit | {_cell(product.get('commit'))} |",
        f"| product worktree dirty | {_cell(product.get('dirty'))} |",
        f"| product dirty patch sha256 | {_cell(product.get('dirty_patch_sha256') or '—')} |",
        f"| dataset | {_cell(payload['dataset']['path'])} |",
        f"| dataset sha256 | {_cell(payload['dataset']['sha256'])} |",
        f"| evaluated cases sha256 | {_cell(payload['dataset']['evaluated_sha256'])} |",
        f"| harness sha256 | {_cell(harness['sha256'])} |",
        f"| context mode | {_cell(harness['context_mode'])} |",
    ])
    for path, digest in sorted(harness.get("files", {}).items()):
        lines.append(f"| file: {_cell(path)} | {_cell(digest)} |")
    for name, version in sorted(harness.get("packages", {}).items()):
        lines.append(f"| package: {_cell(name)} | {_cell(version)} |")
    for role, model in sorted(payload.get("models", {}).items()):
        lines.append(f"| configured model: {_cell(role)} | {_cell(model)} |")
    lines.extend([
        "", "## Denominators", "", "| count | value |", "|---|---:|",
        f"| expected cases | {payload['dataset']['cases']} |",
    ])
    lines.extend(f"| {k} | {v} |" for k, v in dens.items())
    lines.extend(
        f"| not applicable: {_cell(reason)} | {count} |"
        for reason, count in agg.get("not_applicable_by_reason", {}).items()
    )
    lines.extend(
        f"| metric n: {_cell(labels.get(k, k))} | {n} |"
        for k, n in agg.get("metric_denominators", {}).items()
    )
    lines.extend([
        "", "## RAGAS dimensions", "",
        "| metric | mean | n | missing/NaN | threshold |", "|---|---:|---:|---:|---:|",
    ])
    for key, summary in agg["metrics"].items():
        lines.append(
            f"| {_cell(labels.get(key, key))} | {_score(summary['mean'])} | {summary['n']} | "
            f"{summary['missing']} | {thresholds.get(key, '—')} |"
        )
    lines.extend(["", "## Retrieval", "", "| metric | mean | n |", "|---|---:|---:|"])
    for key, summary in agg["retrieval"].items():
        lines.append(f"| {key} | {_score(summary['mean'])} | {summary['n']} |")
    metric_keys = list(agg["metrics"])
    lines.extend([
        "", "## By category", "",
        "| category | cases | judged | not applicable | " + " | ".join(
            _cell(labels.get(k, k)) + " (n)" for k in metric_keys
        ) + " |",
        "|---|---:|---:|---:|" + "---:|" * len(metric_keys),
    ])
    for category, summary in agg["by_category"].items():
        cells = [
            f"{_score(summary['metrics'][k]['mean'])} ({summary['metrics'][k]['n']})"
            for k in metric_keys
        ]
        lines.append(
            f"| {_cell(category)} | {summary['cases']} | {summary['judged']} | "
            f"{summary.get('not_applicable', 0)} | "
            + " | ".join(cells) + " |"
        )
    lines.extend([
        "", "## Per-case evidence", "",
        "| id | category | tool | route | abstained | RAGAS | alignment | faithfulness gate | "
        "models | " + " | ".join(_cell(labels.get(k, k)) for k in metric_keys) + " |",
        "|---:|---|---|---|---|---|---|---|---|" + "---:|" * len(metric_keys),
    ])
    for case in payload["cases"]:
        ragas = case.get("ragas") or {}
        models = case.get("models") or {}
        model_text = "; ".join(
            f"{role}={','.join(m) if isinstance(m, list) else m}"
            for role, m in sorted(models.items())
        ) or "—"
        lines.append(
            f"| {case['case_id']} | {_cell(case.get('category'))} | {_cell(case.get('tool'))} | "
            f"{_cell(case.get('route'))} | {_cell(case.get('abstained'))} | "
            f"{_cell(_applicability_text(case))} | "
            f"{_cell((case.get('alignment_gate') or {}).get('outcome', '—'))} | "
            f"{_cell((case.get('faithfulness_gate') or {}).get('outcome', '—'))} | "
            f"{_cell(model_text)} | "
            + " | ".join(_score(ragas.get(k)) for k in metric_keys) + " |"
        )
    lines.extend(["", "## Acceptance", ""])
    if payload["failures"]:
        lines.extend(f"- FAIL: {_cell(line)}" for line in payload["failures"])
    else:
        lines.append(
            "- PASS: complete, every judged row scored, every threshold met "
            "(not-applicable cases excluded from RAGAS denominators)."
        )
    return "\n".join(lines) + "\n"
