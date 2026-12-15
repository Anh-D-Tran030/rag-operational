"""Pure helpers for the single conditional repair of a hallucinated column.

A ``no such column`` error is ambiguous: either the model invented a column that
another curated view really has (a model error worth one repair), or no curated
view stores it (a genuine schema gap that must keep abstaining). Nothing here
calls a provider or the database.
"""
from __future__ import annotations

import re

EXISTS_IN_OTHER_VIEW = "exists_in_other_view"
UNKNOWN_EVERYWHERE = "unknown_everywhere"

_NO_SUCH_COLUMN = re.compile(r"no such column:\s*\"?([\w.]+)\"?", re.IGNORECASE)
_VIEW_REFERENCE = re.compile(r"\b(?:FROM|JOIN)\s+(v_\w+)", re.IGNORECASE)


def missing_column_name(error: str) -> str | None:
    """Return the bare column of a sqlite ``no such column: [alias.]X`` error."""
    match = _NO_SUCH_COLUMN.search(error)
    return match.group(1).rsplit(".", 1)[-1] if match else None


def referenced_views(sql: str, curated: dict[str, frozenset[str]]) -> list[str]:
    """Curated views named in FROM/JOIN, in order of first use."""
    seen: list[str] = []
    for name in _VIEW_REFERENCE.findall(sql):
        name = name.lower()
        if name in curated and name not in seen:
            seen.append(name)
    return seen


def classify_missing_column(
    column: str, used_views: list[str], curated: dict[str, frozenset[str]]
) -> tuple[str, list[str]]:
    """Classify an unknown column; the list holds the curated views that do have it."""
    owners = [
        view for view, columns in curated.items()
        if column.lower() in columns and view not in used_views
    ]
    return (EXISTS_IN_OTHER_VIEW, owners) if owners else (UNKNOWN_EVERYWHERE, [])


def build_repair_prompt(
    base_prompt: str, failing_sql: str, error: str, column: str,
    used_views: list[str], owners: list[str], curated: dict[str, frozenset[str]],
) -> str:
    """The original prompt plus the failed SQL, the error and the valid columns."""
    valid = "\n".join(
        f"- {view}: {', '.join(sorted(curated[view]))}" for view in used_views
    ) or "- (no curated view recognised in the failed SQL)"
    hint = (
        f"Column '{column}' does not exist in {', '.join(used_views) or 'the view used'}; "
        f"it exists in: {', '.join(owners)}. Use a view that has every column you need, "
        "or drop the column if the question does not require it.\n"
    )
    return (
        f"{base_prompt}\n\n"
        "Your previous SQL failed validation. Write one corrected SELECT.\n"
        f"Failed SQL: {failing_sql}\n"
        f"Error: {error.splitlines()[0].strip()}\n"
        f"Valid columns of the view(s) used:\n{valid}\n"
        f"{hint}"
        'Return exactly one JSON object: {"sql":"<one SQL SELECT statement>"}.'
    )
