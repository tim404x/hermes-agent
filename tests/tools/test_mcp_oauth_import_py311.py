"""``tools.mcp_oauth`` / ``tools.mcp.oauth`` must import on every supported interpreter (``requires-python >= 3.11``).

``threading.Lock`` (and ``RLock``) is a factory function, not a class, before Python 3.13. An
eagerly evaluated annotation ``threading.Lock | None`` therefore raises
``TypeError: unsupported operand type(s) for |: 'builtin_function_or_method' and 'NoneType'``
while the module is being imported on 3.11 / 3.12. fbbab5fb37 added one to
``_paste_callback_reader``; every script that imports ``tools.mcp_oauth`` from a 3.11 venv died
with it (an hourly meeting sync ran 8 times with exit 1 before anyone noticed). After the MCP
package move (775a797e2a), ``tools/mcp_oauth.py`` is a generated compat shim forwarding to
``tools/mcp/oauth.py``, and ``tools.mcp_oauth_manager`` / ``tools.mcp_tool`` alias to
``tools.mcp.oauth_manager`` / ``tools.mcp.client``. The suite runs on a newer interpreter, where
the expression is legal, so the check follows compat moves and inspects the syntax tree of both
legacy shims and canonical implementations.
"""
import ast
import importlib
import sys
from pathlib import Path

import pytest

from hermes_agent.compat.finder import Finder, current_name
from hermes_agent.compat.moves import MOVES

REPO = Path(__file__).resolve().parents[2]
_FACTORIES = {"Lock", "RLock"}


def _eager_lock_unions(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    postponed = any(
        isinstance(node, ast.ImportFrom) and node.module == "__future__"
        and any(alias.name == "annotations" for alias in node.names)
        for node in tree.body)
    if postponed:
        return []
    hits = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args = node.args
            annotations = [a.annotation for a in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg)
                           if a is not None and a.annotation is not None]
            if node.returns is not None:
                annotations.append(node.returns)
        elif isinstance(node, ast.AnnAssign):
            annotations = [node.annotation]
        else:
            continue
        for annotation in annotations:
            for sub in ast.walk(annotation):
                if not (isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.BitOr)):
                    continue
                for side in (sub.left, sub.right):
                    if (isinstance(side, ast.Attribute) and side.attr in _FACTORIES
                            and isinstance(side.value, ast.Name) and side.value.id == "threading"):
                        hits.append(f"{path.relative_to(REPO)}:{sub.lineno}")
    return hits


def _source_for_module(module_name: str) -> Path:
    base = REPO.joinpath(*module_name.split("."))
    py_file = base.with_suffix(".py")
    if py_file.is_file():
        return py_file
    pkg_init = base / "__init__.py"
    if pkg_init.is_file():
        return pkg_init
    return py_file


def _resolve_module_paths(module_name: str) -> list[Path]:
    """Return every source file executed when importing *module_name* (legacy shim + canonical target)."""
    canonical = current_name(module_name, MOVES) or module_name
    paths: list[Path] = []
    if module_name != canonical:
        legacy_path = _source_for_module(module_name)
        if legacy_path.is_file():
            paths.append(legacy_path)
    canonical_path = _source_for_module(canonical)
    if canonical_path not in paths:
        paths.append(canonical_path)
    return paths


def test_the_detector_sees_the_regression(tmp_path):
    bad = tmp_path / "bad.py"
    bad.write_text("import threading\n\ndef f(lock: threading.Lock | None = None) -> None: ...\n")
    quoted = tmp_path / "quoted.py"
    quoted.write_text('import threading\n\ndef f(lock: "threading.Lock | None" = None) -> None: ...\n')
    postponed = tmp_path / "postponed.py"
    postponed.write_text("from __future__ import annotations\nimport threading\n\ndef f(lock: threading.Lock | None = None) -> None: ...\n")
    global REPO
    real, REPO = REPO, tmp_path
    try:
        assert _eager_lock_unions(bad) == ["bad.py:3"]
        assert _eager_lock_unions(quoted) == []
        assert _eager_lock_unions(postponed) == []
    finally:
        REPO = real


def test_legacy_shim_check_includes_canonical_implementation():
    resolved = [p.relative_to(REPO).as_posix() for p in _resolve_module_paths("tools.mcp_oauth")]
    assert resolved == ["tools/mcp_oauth.py", "tools/mcp/auth/flows.py"]


@pytest.mark.parametrize(
    "module",
    [
        "tools.mcp_oauth",
        "tools.mcp.auth.flows",
        "tools.mcp_oauth_manager",
        "tools.mcp.auth.coordinator",
        "tools.mcp.auth.storage",
        "tools.mcp_tool",
        "tools.mcp.connection",
        "tools.mcp_tool_discovery",
        "tools.mcp.manager",
    ],
)
def test_mcp_oauth_modules_evaluate_no_lock_union_at_import(module):
    paths = _resolve_module_paths(module)
    assert paths, f"no source file resolved for {module}"
    for path in paths:
        assert path.is_file(), f"expected source file {path} for {module}"
        assert _eager_lock_unions(path) == []


@pytest.mark.parametrize(
    ("legacy_module", "canonical_module"),
    [
        ("tools.mcp_oauth", "tools.mcp.auth.flows"),
        ("tools.mcp_oauth_manager", "tools.mcp.auth.coordinator"),
        ("tools.mcp_tool", "tools.mcp.connection"),
    ],
)
def test_legacy_and_canonical_mcp_module_paths_resolve_identically(legacy_module, canonical_module, monkeypatch):
    for name in [n for n in sys.modules if n == legacy_module or n.startswith(f"{legacy_module}.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [Finder(MOVES), *(f for f in sys.meta_path if not isinstance(f, Finder))])

    legacy = importlib.import_module(legacy_module)
    canonical = importlib.import_module(canonical_module)
    assert legacy is canonical
