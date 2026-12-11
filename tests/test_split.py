"""The package is still the original model.py, split up and with clearer names.

The original is read straight from git history (09306c5, the last commit before
the split). Each of its 37 top-level definitions, 31 functions, 5 classes and the
WORDS constant, has to show up in the package with the same syntax tree once the
renames below are applied to it. Comments and spacing may differ; code may not.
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

# Every change to the code since the original is one of these renames. A key says
# where a rename applies: "*" everywhere, a function or class name for all of it,
# "Class.method" for one method. A plain name renames variables, parameters and
# defs; a name that starts with "." renames an attribute.
RENAMES = {}


class Renamer(ast.NodeTransformer):
    """Applies RENAMES to a syntax tree, innermost scope first."""

    def __init__(self):
        self.scope, self.used = [], set()

    def rename(self, name):
        for depth in range(len(self.scope), -1, -1):
            key = ".".join(self.scope[:depth]) or "*"
            new = RENAMES.get(key, {}).get(name)
            if new:
                self.used.add((key, name))
                return new
        return name

    def visit_FunctionDef(self, node):
        old = node.name
        node.name = self.rename(old)  # in the scope that holds the def
        self.scope.append(old)
        self.generic_visit(node)
        self.scope.pop()
        return node

    visit_ClassDef = visit_FunctionDef

    def visit_Name(self, node):
        node.id = self.rename(node.id)
        return node

    def visit_arg(self, node):
        node.arg = self.rename(node.arg)
        return node

    def visit_Attribute(self, node):
        self.generic_visit(node)
        node.attr = self.rename("." + node.attr)[1:]
        return node


def original_model_py():
    try:
        run = subprocess.run(
            ["git", "show", f"{ORIGINAL}:model.py"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"needs the git history (commit {ORIGINAL})")
    return run.stdout


def definitions(tree):
    """Each top-level function, class and constant of a module, as its dumped syntax tree."""
    found = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            found[node.name] = ast.dump(node)
        if isinstance(node, ast.Assign):
            found.update({t.id: ast.dump(node) for t in node.targets})
    return found


def package_sources():
    return {path.stem: path.read_text() for path in sorted((ROOT / "specdec").glob("*.py"))}


def package_definitions():
    found = {}
    for file, source in package_sources().items():
        if file != "__init__":  # it only re-exports, and lists the names in __all__
            found.update(definitions(ast.parse(source)))
    return found


def renamed_original():
    renamer = Renamer()
    return definitions(renamer.visit(ast.parse(original_model_py()))), renamer.used


def test_every_change_to_the_code_is_a_listed_rename():
    before, _ = renamed_original()
    after = package_definitions()
    assert len(before) == 37
    assert sorted(after) == sorted(before)
    changed = [name for name in before if after[name] != before[name]]
    assert changed == []


def test_every_listed_rename_is_used():
    _, used = renamed_original()
    listed = {(key, old) for key, names in RENAMES.items() for old in names}
    assert sorted(listed - used) == []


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
    missing = [name for name in definitions(ast.parse(original_model_py())) if name not in namespace]
    assert missing == []
