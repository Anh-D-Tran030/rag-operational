"""Unit tests for src/generation/prompts.py."""
from src.generation.prompts import (
    build_hybrid_prompt,
    build_retrieval_grader_prompt,
    build_vector_rag_prompt,
)


def test_vector_prompt_has_doc_type():
    chunks = [{
        "doc_type": "compliance", "content": "Staff must be 5.",
        "page_num": 3, "venue": "Westbrook", "date": "2026-01-01", "shift_id": None,
    }]
    prompt = build_vector_rag_prompt("What is the requirement?", chunks)
    assert "compliance" in prompt
    assert "Staff must be 5." in prompt


def test_vector_prompt_keeps_metadata_without_citation_instruction():
    chunks = [{
        "doc_type": "sop", "content": "Evacuate immediately.",
        "page_num": 1, "venue": "Westbrook", "date": "2026-01-01", "shift_id": None,
    }]
    prompt = build_vector_rag_prompt("What to do in emergency?", chunks)
    # Citations are assembled by the caller; the model is not asked to cite.
    assert "cite" not in prompt.lower()
    assert "page_num" not in prompt
    # The chunk metadata itself stays in the context block.
    assert "doc_type=sop" in prompt
    assert "venue=Westbrook" in prompt
    assert "date=2026-01-01" in prompt
    assert "page=1" in prompt


def test_hybrid_prompt_has_sql_table():
    sql_result = {
        "rows": [
            {"venue": "Westbrook", "staff_count": 12},
            {"venue": "Westbrook", "staff_count": 8},
        ],
        "view_name": "v_shift_summary",
        "sql_used": "SELECT venue, staff_count FROM v_shift_summary",
    }
    chunks = []
    prompt = build_hybrid_prompt("How many staff?", chunks, sql_result)
    assert "venue" in prompt
    assert "staff_count" in prompt
    assert "---" in prompt  # markdown table separator


def test_hybrid_prompt_no_sql():
    chunks = [{
        "doc_type": "shift_log", "content": "Busy night.",
        "page_num": 1, "venue": "Westbrook", "date": "2026-05-01", "shift_id": "SH-001",
    }]
    prompt = build_hybrid_prompt("What happened?", chunks, None)
    assert "Busy night." in prompt


def test_grader_prompt_is_yes_no():
    chunk = {"content": "The minimum staff requirement is 5."}
    prompt = build_retrieval_grader_prompt("What is the minimum staffing?", chunk)
    assert "yes" in prompt.lower() or "no" in prompt.lower()
    assert "minimum" in prompt or "staff" in prompt


# --- Shared context-block rendering --------------------------------------------
#
# Evaluation captures exactly the blocks a prompt was built from; these tests
# pin the prompt text byte-for-byte and prove every block is in the prompt.

import pytest  # noqa: E402

from src.generation.generation_result import GENERATION_JSON_INSTRUCTION  # noqa: E402
from src.generation.prompts import (  # noqa: E402
    render_hybrid_document_block,
    render_hybrid_prompt,
    render_sql_result_block,
    render_vector_context_block,
    render_vector_rag_prompt,
)

_RULES = (
    "Answer only from the provided context.\n"
    "If the question is a yes/no question and you are answering it, the "
    "answer field must be a full sentence that states yes or no and "
    "restates the relevant subject, date, role, or count from the context "
    "-- never just \"Yes.\" or \"No.\"\n\n"
    f"{GENERATION_JSON_INSTRUCTION}\n\n"
)
_C1 = {
    "doc_type": "shift_log", "venue": "Westbrook", "date": "2026-05-01",
    "shift_id": "SH-001", "page_num": 4, "content": "Busy night.\nTwo incidents.",
}
_C2 = {"content": "Bare chunk"}
_SQL = {
    "rows": [
        {"venue": "Westbrook", "staff_count": 12},
        {"venue": "Eastgate", "staff_count": None},
    ],
    "view_name": "v_shift_summary",
}


def test_vector_prompt_text_is_unchanged():
    assert build_vector_rag_prompt("Q?", [_C1, _C2]) == (
        _RULES
        + "Context:\n"
        "[1] doc_type=shift_log venue=Westbrook date=2026-05-01 shift_id=SH-001 page=4\n"
        "Busy night.\nTwo incidents.\n\n"
        "[2] doc_type=? venue=? date=? shift_id=? page=?\nBare chunk\n\n"
        "Question: Q?\n\nJSON:"
    )
    assert build_vector_rag_prompt("Q?", []) == _RULES + "Context:\n\n\nQuestion: Q?\n\nJSON:"


def test_hybrid_prompt_text_is_unchanged():
    assert build_hybrid_prompt("Q?", [_C1, _C2], _SQL) == (
        _RULES + "Question: Q?\n"
        "\n## Database Result (v_shift_summary)\n"
        "venue | staff_count\n--- | ---\nWestbrook | 12\nEastgate | None\n"
        "\n## Document Context\n"
        "[1] doc_type=shift_log venue=Westbrook date=2026-05-01 page=4\n"
        "Busy night.\nTwo incidents.\n\n"
        "[2] doc_type=? venue=? date=? page=?\nBare chunk"
        "\n\nJSON:"
    )
    assert build_hybrid_prompt("Q?", [], None) == _RULES + "Question: Q?\n\n\nJSON:"
    assert build_hybrid_prompt("Q?", [_C2], {"rows": []}) == (
        _RULES + "Question: Q?\n\n## Document Context\n"
        "[1] doc_type=? venue=? date=? page=?\nBare chunk\n\nJSON:"
    )


@pytest.mark.parametrize(
    ("rendered", "expected_blocks"),
    [
        (
            render_vector_rag_prompt("Q?", [_C1, _C2]),
            [render_vector_context_block(1, _C1), render_vector_context_block(2, _C2)],
        ),
        (
            render_hybrid_prompt("Q?", [_C1, _C2], _SQL),
            [
                render_sql_result_block(_SQL),
                render_hybrid_document_block(1, _C1),
                render_hybrid_document_block(2, _C2),
            ],
        ),
        (render_hybrid_prompt("Q?", [], _SQL), [render_sql_result_block(_SQL)]),
        (render_hybrid_prompt("Q?", [_C1], None), [render_hybrid_document_block(1, _C1)]),
        (render_vector_rag_prompt("Q?", []), []),
        (render_hybrid_prompt("Q?", [], None), []),
    ],
)
def test_every_context_block_is_verbatim_in_its_prompt_in_order(rendered, expected_blocks):
    assert list(rendered.context_blocks) == expected_blocks
    position = 0
    for block in rendered.context_blocks:
        found = rendered.prompt.find(block, position)
        assert found >= position, f"block missing or out of order: {block[:40]!r}"
        position = found + len(block)


def test_build_functions_return_the_rendered_prompt():
    assert build_vector_rag_prompt("Q?", [_C1]) == render_vector_rag_prompt("Q?", [_C1]).prompt
    assert build_hybrid_prompt("Q?", [_C1], _SQL) == (
        render_hybrid_prompt("Q?", [_C1], _SQL).prompt
    )


def test_context_blocks_keep_the_metadata_generation_saw():
    block = render_vector_context_block(3, _C1)
    for fragment in ("[3]", "date=2026-05-01", "venue=Westbrook", "shift_id=SH-001", "page=4"):
        assert fragment in block
    sql_block = render_sql_result_block(_SQL)
    assert sql_block.startswith("## Database Result (v_shift_summary)\n")
    assert "--- | ---" in sql_block
    assert render_sql_result_block(None) is None
    assert render_sql_result_block({"rows": []}) is None
