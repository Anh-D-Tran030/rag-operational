"""Run RAGAS + retrieval eval against the live stack and write durable evidence.

Requires QDRANT_URL, OLLAMA_URL and OPENROUTER_API_KEY. Both the pipeline under
test and the RAGAS judge are routed through OpenRouter; answer_relevancy needs an
embedder, which runs locally because OpenRouter serves chat only.

Exits 1 if a PLAN threshold (0.9/0.8/0.8/0.8) fails, any judged row has a
missing/NaN score, no case was judged, a metric or retrieval denominator is
zero, or the run is incomplete.

Only cases whose final generation actually ran are submitted to RAGAS. A case
where generation never ran (cache hit, schema guard, no context, direct SQL
answer) is kept in the evidence with `ragas_applicability = "not_applicable"`
and a stable reason, and is excluded from every RAGAS denominator; the report
states total, judged and not-applicable counts (by reason) and each metric's
own denominator.

Context mode defaults to `snippet` (the legacy 600-char citation snippets).
`--context-mode full` is the explicit evaluation-only opt-in that judges the
exact context blocks inserted into the generation prompt. Per-case model ids
are recorded in both modes.

Evidence goes to a new private (0700) --out-dir; a non-empty directory is
refused. `cases.jsonl` is append-only, created exclusively and fsynced per
event, every event carrying this run's id, so completed cases survive an
interruption and two runs can never be mixed. `report.json`/`report.md` are
replaced atomically and say `"status": "incomplete"` from the moment the run
starts until every case has been collected and judged. All evidence files are
0600. There is no automatic retry and no score-driven rerun.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

from qdrant_client import AsyncQdrantClient

from src.config import Settings
from src.evaluation.eval_reporting import (
    EvidenceLog,
    atomic_write_json,
    atomic_write_text,
    prepare_evidence_dir,
    ragas_acceptance_failures,
    render_ragas_markdown,
    summarize_ragas_cases,
)
from src.evaluation.ragas_runner import (
    ANSWER_RELEVANCY_STRICTNESS,
    JUDGE_RUN_CONFIG,
    NOT_APPLICABLE_REASONS,
    RAGAS_METRIC_KEYS,
    SNIPPET_CONTEXT_CHARS,
    EvaluationIncomplete,
    run_ragas_eval,
)
from src.generation.query_handler import EvalEvidence, handle_query
from src.observability.tracer import RAGTracer
from src.retrieval.cache import SemanticCache

INSTALL_HINT = "install with `pip install -e .[eval]`"
# ragas_runner/_build_judge import these lazily inside function bodies, so a
# module-level try/except here would never see the missing extra (PLAN-003 §2.4).
EVAL_MODULES = ("ragas", "langchain_community", "datasets")


def _missing_eval_extra() -> list[str]:
    return [m for m in EVAL_MODULES if importlib.util.find_spec(m) is None]

GOLDEN_PATH = "eval_data/golden_dataset.json"
# PLAN thresholds keyed by ragas' real score-dict names (it names its
# precision metric llm_context_precision_with_reference, not context_precision).
THRESHOLDS = {
    "faithfulness": 0.9,
    "answer_relevancy": 0.8,
    "llm_context_precision_with_reference": 0.8,
    "context_recall": 0.8,
}
METRIC_LABELS = {"llm_context_precision_with_reference": "context_precision"}
CONTEXT_MODES = ("snippet", "full")
DEFAULT_CONTEXT_MODE = "snippet"
REPO_ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_ROOT = ".eval-runs"
# Every file that decides what is captured, what the judge sees, how it is
# scored and how evidence is reported: prompt rendering (prompts.py), the
# evaluation-only capture and generation-skip reasons (query_handler.py), the
# gates' `chat` call-boundary recorders (alignment_gate.py, faithfulness_gate.py),
# retrieval model evidence (pipeline.py), RAGAS applicability and judging
# (ragas_runner.py) and reporting. Hashed individually from disk, so a dirty
# worktree is still identified exactly.
HARNESS_FILES = (
    "scripts/run_eval.py",
    "src/evaluation/ragas_runner.py",
    "src/evaluation/eval_reporting.py",
    "src/generation/query_handler.py",
    "src/generation/prompts.py",
    "src/generation/generation_result.py",
    "src/generation/alignment_gate.py",
    "src/generation/faithfulness_gate.py",
    "src/retrieval/pipeline.py",
    "src/config.py",
)
# Library versions that change judging, embedding or dataset handling.
IDENTITY_PACKAGES = (
    "ragas", "datasets", "langchain-community", "langchain-core", "openai",
    "instructor", "sentence-transformers", "flashrank",
)
_SECRET_ENV_NAME = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD)", re.IGNORECASE)
_MIN_SECRET_LEN = 8


def _build_handle_fn(
    settings: Settings,
    qdrant_client: AsyncQdrantClient,
    tracer: RAGTracer,
    cache: SemanticCache,
):
    async def _fn(question: str, eval_evidence: EvalEvidence | None = None) -> dict:
        return await handle_query(
            query=question,
            qdrant_client=qdrant_client,
            settings=settings,
            tracer=tracer,
            cache=cache,
            eval_evidence=eval_evidence,
        )

    return _fn


def _build_judge(settings: Settings):
    """Return (llm, embeddings) for RAGAS, both independent of OpenAI.

    Uses the RAGAS 0.4 llm_factory API (InstructorLLM over openai.OpenAI) so that
    the base_url is honoured correctly when routing through OpenRouter.

    Embeddings are wrapped with LangchainEmbeddingsWrapper so that embed_query() is
    available — AnswerRelevancy calls embed_query() internally and the native RAGAS
    HuggingFaceEmbeddings only exposes embed_text().
    """
    from langchain_community.embeddings import HuggingFaceEmbeddings as LCHFEmbeddings
    from openai import OpenAI
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import llm_factory

    client = OpenAI(
        api_key=settings.openrouter_api_key,
        base_url=settings.openrouter_base_url,
        max_retries=0,  # RAGAS handles retries at a higher level; SDK retries cause loops
        timeout=60.0,   # hard per-request timeout — the SDK default is 10 min, and
                        # one hung OpenRouter call otherwise deadlocks the eval
    )
    llm = llm_factory(model=settings.judge_model, client=client)
    device = os.environ.get("RAG_EMBEDDER_DEVICE")
    if not device:
        try:
            import torch  # noqa: PLC0415

            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"
    embeddings = LangchainEmbeddingsWrapper(
        LCHFEmbeddings(
            model_name=settings.embedding_model,
            model_kwargs={"device": device},
        )
    )
    print(f"[eval] RAGAS embedder device: {device}", flush=True)
    return llm, embeddings


def _subset_path(limit: int) -> str:
    """Write the first `limit` golden entries to a temp file and return its path."""
    with open(GOLDEN_PATH) as fh:
        golden = json.load(fh)
    tmp = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
    json.dump(golden[:limit], tmp)
    tmp.close()
    return tmp.name


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git(*args: str) -> bytes | None:
    try:
        return subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, check=True, timeout=30,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def _product_identity() -> dict:
    """HEAD plus, when dirty, a hash of exactly how the tree differs from it.

    The patch hash covers the binary diff of tracked files against HEAD and the
    path and content hash of every untracked, non-ignored file (prior evidence
    under .eval-runs/ excluded). No file contents are stored, only hashes/paths.
    """
    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain", "--untracked-files=all")
    diff = _git("diff", "--binary", "HEAD")
    untracked = _git("ls-files", "--others", "--exclude-standard", "-z")
    if commit is None or status is None or diff is None or untracked is None:
        return {"commit": None, "dirty": None, "dirty_paths": None, "dirty_patch_sha256": None}
    paths = sorted(
        p for p in untracked.decode("utf-8", "surrogateescape").split("\0")
        if p and not p.startswith(f"{EVIDENCE_ROOT}/")
    )
    status_paths = sorted({
        line[3:] for line in status.decode("utf-8", "surrogateescape").splitlines()
        if line[3:] and not line[3:].startswith(f"{EVIDENCE_ROOT}/")
    })
    dirty = bool(diff) or bool(paths)
    patch_sha = None
    if dirty:
        digest = hashlib.sha256(b"diff\0" + diff)
        for path in paths:
            data = (REPO_ROOT / path).read_bytes()
            digest.update(b"untracked\0" + path.encode() + b"\0" + _sha256_bytes(data).encode())
        patch_sha = digest.hexdigest()
    return {
        "commit": commit.decode().strip(),
        "dirty": dirty,
        "dirty_paths": status_paths,
        "dirty_patch_sha256": patch_sha,
    }


def _package_versions() -> dict:
    versions: dict[str, str | None] = {}
    for name in IDENTITY_PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _harness_identity(context_mode: str, batch_size: int, limit: int) -> dict:
    files = {path: _sha256_bytes((REPO_ROOT / path).read_bytes()) for path in HARNESS_FILES}
    digest = hashlib.sha256()
    for path, file_sha in sorted(files.items()):
        digest.update(path.encode() + b"\0" + file_sha.encode() + b"\0")
    return {
        "name": "scripts/run_eval.py",
        "files": files,
        "sha256": digest.hexdigest(),
        "python": platform.python_version(),
        "packages": _package_versions(),
        "context_mode": context_mode,
        "snippet_context_chars": SNIPPET_CONTEXT_CHARS,
        "batch_size": batch_size,
        "limit": limit,
        "judge_run_config": dict(JUDGE_RUN_CONFIG),
        "answer_relevancy_strictness": ANSWER_RELEVANCY_STRICTNESS,
        "metric_keys": list(RAGAS_METRIC_KEYS),
        "not_applicable_reasons": list(NOT_APPLICABLE_REASONS),
    }


def _dataset_identity(dataset_path: str) -> dict:
    evaluated = Path(dataset_path).read_bytes()
    return {
        "path": GOLDEN_PATH,
        "sha256": _sha256_bytes(Path(GOLDEN_PATH).read_bytes()),
        "evaluated_sha256": _sha256_bytes(evaluated),
        "cases": len(json.loads(evaluated)),
    }


def _configured_models(settings: Settings) -> dict:
    """Configured model ids only: never keys, URLs or an environment dump.

    What actually ran for each case is recorded per case under `models`.
    """
    return {
        "judge": settings.judge_model,
        "judge_embedding": settings.embedding_model,
        "router": settings.router_model,
        "cloud": settings.cloud_model,
        "local": settings.local_model,
        "gate": settings.gate_model,
        "embedding": settings.embedding_model,
        "local_provider": settings.local_provider,
    }


def _forbidden_values(settings: Settings) -> tuple[str, ...]:
    """Secret values that must never appear in any persisted artifact.

    Held in memory only to refuse writes; never logged or persisted.
    """
    values = {
        settings.openrouter_api_key, settings.anthropic_api_key, settings.openai_api_key,
        settings.qdrant_api_key, settings.langfuse_secret_key, settings.langfuse_public_key,
    }
    values.update(v for k, v in os.environ.items() if _SECRET_ENV_NAME.search(k))
    return tuple(sorted(v for v in values if v and len(v) >= _MIN_SECRET_LEN))


def build_identity(
    *, run_id: str, settings: Settings, dataset_path: str, context_mode: str,
    batch_size: int, limit: int,
) -> dict:
    return {
        "run_id": run_id,
        "harness": _harness_identity(context_mode, batch_size, limit),
        "product": _product_identity(),
        "dataset": _dataset_identity(dataset_path),
        "models": _configured_models(settings),
    }


def build_report(
    *,
    status: str,
    stop_reason: str | None,
    error_class: str | None,
    detail: str | None,
    cases: list[dict],
    identity: dict,
    started_at: str,
) -> dict:
    """Assemble the evidence payload: aggregates, denominators, failures and identity."""
    aggregates = summarize_ragas_cases(cases, RAGAS_METRIC_KEYS)
    failures = ragas_acceptance_failures(
        status, identity["dataset"]["cases"], cases, aggregates, THRESHOLDS
    )
    if detail:
        failures.insert(0, detail)
    elif stop_reason:
        failures.insert(0, f"run stopped ({stop_reason}): {error_class}")
    return {
        "schema": "ragas-baseline/3",
        "status": status,
        "stop_reason": stop_reason,
        "error_class": error_class,
        "started_at": started_at,
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **identity,
        "thresholds": THRESHOLDS,
        "metric_labels": METRIC_LABELS,
        "aggregates": aggregates,
        "failures": failures,
        "passed": not failures,
        "cases": cases,
    }


def write_report(out_dir: Path, payload: dict, forbidden: tuple[str, ...]) -> None:
    atomic_write_json(out_dir / "report.json", payload, forbidden)
    atomic_write_text(out_dir / "report.md", render_ragas_markdown(payload), forbidden)


async def run_with_evidence(
    *,
    out_dir: Path,
    dataset_path: str,
    identity: dict,
    forbidden: tuple[str, ...],
    handle_fn,
    capture_full_contexts: bool = False,
    batch_size: int = 10,
    judge_llm=None,
    judge_embeddings=None,
    judge_fn=None,
) -> dict:
    """Run the evaluation and always leave evidence whose status is truthful.

    The report is marked incomplete before any case runs and rewritten in a
    `finally`, so a failure or interruption keeps the completed cases, an
    explicit incomplete status and only a safe exception class. An
    EvaluationIncomplete becomes a recorded failure; any other exception,
    including an interruption, is recorded and then re-raised.
    """
    out_dir = prepare_evidence_dir(out_dir)
    run_id = identity["run_id"]
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    cases: list[dict] = []
    status, stop_reason, error_class, detail = "incomplete", None, None, None
    with EvidenceLog(out_dir / "cases.jsonl", run_id, forbidden) as log:
        log.append({"event": "run_started", "started_at": started_at, "identity": identity})
        write_report(out_dir, build_report(
            status=status, stop_reason=None, error_class=None, detail=None,
            cases=cases, identity=identity, started_at=started_at,
        ), forbidden)
        try:
            await run_ragas_eval(
                golden_dataset_path=dataset_path,
                handle_query_fn=handle_fn,
                wandb_run=None,
                judge_llm=judge_llm,
                judge_embeddings=judge_embeddings,
                batch_size=batch_size,
                capture_full_contexts=capture_full_contexts,
                evidence_log=log,
                case_records=cases,
                judge_fn=judge_fn,
            )
            status = "complete"
        except EvaluationIncomplete as exc:
            stop_reason, error_class, detail = "evaluation_incomplete", exc.error_class, str(exc)
        except Exception as exc:
            stop_reason, error_class = "error", type(exc).__name__
            raise
        except BaseException as exc:  # KeyboardInterrupt, task cancellation
            stop_reason, error_class = "interrupted", type(exc).__name__
            raise
        finally:
            payload = build_report(
                status=status, stop_reason=stop_reason, error_class=error_class,
                detail=detail, cases=cases, identity=identity, started_at=started_at,
            )
            if status == "complete":
                log.append({"event": "run_completed", "passed": payload["passed"]})
            else:
                log.append({"event": "run_incomplete", "stop_reason": stop_reason,
                            "error_class": error_class, "cases_collected": len(cases)})
            write_report(out_dir, payload, forbidden)
    return payload


def _print_summary(payload: dict) -> None:
    agg = payload["aggregates"]
    header = f"{'Metric':<20} | {'Score':>6} | {'n':>4} | {'NaN':>4}"
    print(header)
    print("-" * len(header))
    rows = [*agg["metrics"].items(), *agg["retrieval"].items()]
    for key, summary in rows:
        label = METRIC_LABELS.get(key, key)
        mean = summary["mean"] if summary["mean"] is not None else float("nan")
        print(f"{label:<20} | {mean:>6.2f} | {summary['n']:>4} | {summary['missing']:>4}")
    dens = agg["denominators"]
    print(
        f"\nstatus {payload['status']}: {dens['cases']} of {payload['dataset']['cases']} "
        f"cases collected; {dens['judged']} RAGAS-judged, {dens['not_applicable']} not "
        f"applicable ({dens['retrieval_cases']} with evidence ids)"
    )
    for reason, count in agg.get("not_applicable_by_reason", {}).items():
        print(f"  not applicable: {reason} = {count}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Score only the first N golden entries (0 = all). Use for a cheap smoke run.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="Samples per RAGAS evaluate() call; smaller = less peak RAM. Default 10.",
    )
    parser.add_argument(
        "--context-mode",
        choices=CONTEXT_MODES,
        default=DEFAULT_CONTEXT_MODE,
        help="Judge contexts: 'snippet' (default) = legacy 600-char citation snippets; "
        "'full' = evaluation-only capture of the exact context blocks in the "
        "generation prompt. Model ids are recorded per case in both modes.",
    )
    parser.add_argument(
        "--out-dir",
        default="",
        help=f"New evidence directory (default {EVIDENCE_ROOT}/ragas-<UTC>-<run id>); "
        "a non-empty directory is refused.",
    )
    return parser


async def main() -> int:
    args = build_parser().parse_args()

    missing = _missing_eval_extra()
    if missing:
        print(f"missing eval packages {missing} ({INSTALL_HINT})", file=sys.stderr)
        return 1

    settings = Settings(
        qdrant_url=os.environ.get("QDRANT_URL", "http://localhost:6333"),
        ollama_url=os.environ.get("OLLAMA_URL", "http://localhost:11434"),
        semantic_cache_url="",  # disabled for eval
    )
    if not settings.openrouter_api_key:
        print("OPENROUTER_API_KEY is not set; nothing to evaluate.", file=sys.stderr)
        return 1

    run_id = uuid.uuid4().hex
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.out_dir or f"{EVIDENCE_ROOT}/ragas-{stamp}-{run_id[:8]}")
    # Refuse a reused directory before any model or client is built.
    prepare_evidence_dir(out_dir)
    dataset_path = _subset_path(args.limit) if args.limit else GOLDEN_PATH
    try:
        identity = build_identity(
            run_id=run_id, settings=settings, dataset_path=dataset_path,
            context_mode=args.context_mode, batch_size=args.batch_size, limit=args.limit,
        )
        qdrant_client = AsyncQdrantClient(url=settings.qdrant_url)
        try:
            tracer = RAGTracer(
                public_key=settings.langfuse_public_key,
                secret_key=settings.langfuse_secret_key,
                host=settings.langfuse_host,
            )
            cache = SemanticCache(cache_url="", embedding_model=settings.embedding_model)
            handle_fn = _build_handle_fn(settings, qdrant_client, tracer, cache)
            judge_llm, judge_embeddings = _build_judge(settings)
            payload = await run_with_evidence(
                out_dir=out_dir,
                dataset_path=dataset_path,
                identity=identity,
                forbidden=_forbidden_values(settings),
                handle_fn=handle_fn,
                capture_full_contexts=args.context_mode == "full",
                batch_size=args.batch_size,
                judge_llm=judge_llm,
                judge_embeddings=judge_embeddings,
            )
        finally:
            await qdrant_client.close()
    except Exception as exc:
        # Only the class: a provider message can carry request details.
        print(f"FAIL: run stopped ({type(exc).__name__}); evidence: {out_dir}", file=sys.stderr)
        return 1
    finally:
        if dataset_path != GOLDEN_PATH:
            Path(dataset_path).unlink(missing_ok=True)

    _print_summary(payload)
    print(f"evidence: {out_dir}")
    for line in payload["failures"]:
        print(f"FAIL: {line}", file=sys.stderr)
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
