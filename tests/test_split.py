"""Splitting model.py into the specdec package must not change any code.

The original model.py is read straight from git history (09306c5, the last
commit before the split). All 37 top-level definitions, 31 functions, 5 classes
and the WORDS constant, have to show up in the package with exactly the same
source text, decorators, docstrings and comments included.
"""

import ast
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = "09306c5"
STEP_HEADER = re.compile(r"^# Step (\d+) - (\w+)$", re.MULTILINE)
FILE_OF_STEP = {
    **dict.fromkeys(range(1, 5), "target"),
    **dict.fromkeys(range(5, 10), "draft_target"),
    **dict.fromkeys(range(10, 12), "ngram"),
    **dict.fromkeys(range(12, 15), "medusa"),
}


def original_model_py():
    try:
        run = subprocess.run(
            ["git", "show", f"{ORIGINAL}:model.py"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"needs the git history (commit {ORIGINAL})")
    return run.stdout


def source_of(node, lines):
    """A definition's full text, from its first decorator to its last line."""
    decorators = [d.lineno for d in getattr(node, "decorator_list", [])]
    start = min(decorators + [node.lineno])
    return "".join(lines[start - 1:node.end_lineno])


def definitions_in(source):
    lines = source.splitlines(keepends=True)
    found = {}
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            found[node.name] = source_of(node, lines)
        if isinstance(node, ast.Assign):
            found.update({t.id: source_of(node, lines) for t in node.targets})
    return found


def package_sources():
    return {path.stem: path.read_text() for path in sorted((ROOT / "specdec").glob("*.py"))}


def package_definitions():
    found = {}
    for file, source in package_sources().items():
        if file != "__init__":  # it only re-exports, and lists the names in __all__
            found.update(definitions_in(source))
    return found


def test_every_definition_moved_without_a_single_change():
    before = definitions_in(original_model_py())
    after = package_definitions()
    assert len(before) == 37
    assert sorted(after) == sorted(before)
    changed = [name for name in before if after[name] != before[name]]
    assert changed == []


def test_each_step_sits_in_the_file_for_its_part():
    steps = {int(n): name for n, name in STEP_HEADER.findall(original_model_py())}
    found = {}
    for file, source in package_sources().items():
        for n, name in STEP_HEADER.findall(source):
            found.setdefault(int(n), []).append((file, name))
    assert sorted(found) == sorted(steps) == list(range(1, 15))
    misplaced = [n for n in steps if found[n] != [(FILE_OF_STEP[n], steps[n])]]
    assert misplaced == []


def test_the_package_adds_only_imports_and_docstrings():
    def is_docstring(node):
        return isinstance(node, ast.Expr) and isinstance(getattr(node.value, "value", None), str)

    allowed = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef)
    sources = package_sources()
    assert sorted(sources) == ["__init__", "draft_target", "medusa", "ngram", "target"]
    for file, source in sources.items():
        for node in ast.parse(source).body:
            if isinstance(node, ast.Assign):
                expected = ["__all__"] if file == "__init__" else ["WORDS"]
                assert [t.id for t in node.targets] == expected, file
                continue
            assert is_docstring(node) or isinstance(node, allowed), (file, ast.dump(node)[:60])


def test_star_import_still_gives_all_37_names():
    namespace = {}
    exec("from specdec import *", namespace)
    missing = [name for name in definitions_in(original_model_py()) if name not in namespace]
    assert missing == []
