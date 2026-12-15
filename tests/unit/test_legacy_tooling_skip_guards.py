"""Skip guards of the legacy Agent OS v1 tooling tests key on the exact source file."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

HERE = Path(__file__).resolve().parent
REQUIRED = ".agent-context/scripts/reopen_plan_amendment.py"
EXPECTED_REASON = (
    f"required legacy source file {REQUIRED} is missing (agent-pipeline "
    "tooling is not part of the RAG project); these tests exercise that file only"
)
GUARDED_MODULES = ("test_reopen_plan_amendment", "test_amendment_chain_transition")


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"_skip_guard_{name}", HERE / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_state(root: Path, state: str) -> None:
    source = root / REQUIRED
    if state in ("dir_present_file_absent", "file_present"):
        source.parent.mkdir(parents=True)
    if state == "file_present":
        source.write_text("# synthetic legacy source\n")


@pytest.mark.parametrize("module_name", GUARDED_MODULES)
@pytest.mark.parametrize(
    ("state", "skip"),
    [("dir_absent", True), ("dir_present_file_absent", True), ("file_present", False)],
)
def test_guard_decision_follows_exact_source_file(
    tmp_path: Path, module_name: str, state: str, skip: bool
) -> None:
    module = _load(module_name)
    _make_state(tmp_path, state)
    mark = module._legacy_skip_mark(tmp_path).mark
    assert mark.name == "skipif"
    assert mark.args == (skip,)
    assert mark.kwargs["reason"] == EXPECTED_REASON


@pytest.mark.parametrize("module_name", GUARDED_MODULES)
def test_module_guard_uses_exact_repository_source(module_name: str) -> None:
    module = _load(module_name)
    assert module.SOURCE_RELPATH == REQUIRED
    assert module.SOURCE == module.ROOT / REQUIRED
    assert module.ROOT == HERE.parents[1]
    live = module.pytestmark.mark
    assert live.name == "skipif"
    assert live.args == (not module.SOURCE.is_file(),)
    assert live.kwargs["reason"] == EXPECTED_REASON
