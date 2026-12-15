"""Prompt templates for RAG generation and retrieval grading.

Each generation prompt is assembled from context blocks rendered by exactly one
helper per block kind. ``render_vector_rag_prompt``/``render_hybrid_prompt``
return the prompt together with the very block strings inserted into it, so an
evaluation can capture what generation actually saw without a second renderer.
The ``build_*`` functions return only the prompt text.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.generation.generation_result import GENERATION_JSON_INSTRUCTION

_ANSWER_RULES = (
    "Answer only from the provided context.\n"
    "If the question is a yes/no question and you are answering it, the "
    "answer field must be a full sentence that states yes or no and "
    "restates the relevant subject, date, role, or count from the context "
    "-- never just \"Yes.\" or \"No.\"\n\n"
    f"{GENERATION_JSON_INSTRUCTION}\n\n"
)


@dataclass(frozen=True)
class RenderedPrompt:
    """A generation prompt and the context blocks it contains, in prompt order.

    Every element of ``context_blocks`` occurs verbatim in ``prompt``.
    """

    prompt: str
    context_blocks: tuple[str, ...]


def render_vector_context_block(index: int, chunk: dict) -> str:
    """One retrieved chunk as it appears in the vector RAG prompt."""
    meta = (
        f"[{index}] doc_type={chunk.get('doc_type','?')} venue={chunk.get('venue','?')} "
        f"date={chunk.get('date','?')} shift_id={chunk.get('shift_id','?')} "
        f"page={chunk.get('page_num','?')}"
    )
    return f"{meta}\n{chunk.get('content', '')}"


def render_hybrid_document_block(index: int, chunk: dict) -> str:
    """One retrieved chunk as it appears under the hybrid prompt's Document Context."""
    meta = (
        f"[{index}] doc_type={chunk.get('doc_type','?')} venue={chunk.get('venue','?')} "
        f"date={chunk.get('date','?')} page={chunk.get('page_num','?')}"
    )
    return f"{meta}\n{chunk.get('content', '')}"


def render_sql_result_block(sql_result: dict | None) -> str | None:
    """SQL rows as the hybrid prompt's markdown table section, or None without rows."""
    if not (sql_result and sql_result.get("rows")):
        return None
    rows: list[dict] = sql_result["rows"]
    headers = list(rows[0].keys()) if rows else []
    header_line = " | ".join(headers)
    sep_line = " | ".join(["---"] * len(headers))
    data_lines = [" | ".join(str(r.get(h, "")) for h in headers) for r in rows]
    table = "\n".join([header_line, sep_line] + data_lines)
    return f"## Database Result ({sql_result.get('view_name', 'SQL')})\n{table}\n"


def render_vector_rag_prompt(query: str, chunks: list[dict]) -> RenderedPrompt:
    """Vector RAG prompt plus the chunk blocks inserted into it."""
    blocks = tuple(render_vector_context_block(i, c) for i, c in enumerate(chunks, 1))
    context = "\n\n".join(blocks)
    prompt = (
        _ANSWER_RULES
        + f"Context:\n{context}\n\n"
        + f"Question: {query}\n\nJSON:"
    )
    return RenderedPrompt(prompt=prompt, context_blocks=blocks)


def build_vector_rag_prompt(query: str, chunks: list[dict]) -> str:
    """Build a prompt grounded in retrieved document chunks.

    Instructs the LLM to answer only from provided context. Each chunk keeps
    its doc_type/venue/date/page metadata; citations are assembled by the
    caller from that metadata, not requested of the model.
    """
    return render_vector_rag_prompt(query, chunks).prompt


def render_hybrid_prompt(
    query: str,
    chunks: list[dict],
    sql_result: dict | None,
) -> RenderedPrompt:
    """Hybrid prompt plus its SQL block (if any) and chunk blocks, in prompt order."""
    parts: list[str] = [_ANSWER_RULES + f"Question: {query}\n"]
    blocks: list[str] = []

    sql_block = render_sql_result_block(sql_result)
    if sql_block is not None:
        parts.append(sql_block)
        blocks.append(sql_block)

    if chunks:
        document_blocks = [render_hybrid_document_block(i, c) for i, c in enumerate(chunks, 1)]
        parts.append("## Document Context\n" + "\n\n".join(document_blocks))
        blocks.extend(document_blocks)

    parts.append("\nJSON:")
    return RenderedPrompt(prompt="\n".join(parts), context_blocks=tuple(blocks))


def build_hybrid_prompt(
    query: str,
    chunks: list[dict],
    sql_result: dict | None,
) -> str:
    """Build a prompt fusing vector chunks with SQL result rows.

    SQL result rows are formatted as a markdown table. Vector chunks are
    shown below with their metadata; citations are assembled by the caller,
    not requested of the model.
    """
    return render_hybrid_prompt(query, chunks, sql_result).prompt


def build_retrieval_grader_prompt(query: str, chunk: dict) -> str:
    """Build a yes/no grader prompt: is this chunk relevant to the query?"""
    return (
        f"Is the following document chunk relevant to answering the query?\n\n"
        f"Query: {query}\n\n"
        f"Chunk: {chunk.get('content', '')}\n\n"
        "Answer with only 'yes' or 'no'."
    )
