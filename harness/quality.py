"""Static quality checks for generated tests, and safe removal of single tests.

A test is rejected when it can't catch a bug:
  - it has no assertion at all
  - its assertions are trivial (`assert True`, `assert 1 == 1`, `assert x == x`)
  - it only checks mocks (everything mocked, nothing real asserted)

These rules run in the harness, not in the prompt, so the model can't skip them.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

MOCK_NAMES = {"Mock", "MagicMock", "AsyncMock", "patch", "mocker", "create_autospec", "PropertyMock"}
EXPECTATION_CALLS = {"raises", "warns", "deprecated_call", "fail"}  # pytest.raises(...) etc.


@dataclass
class TestFunction:
    __test__ = False

    name: str            # "test_x" or "TestClass::test_x"
    node: ast.FunctionDef | ast.AsyncFunctionDef
    start: int           # first line (including decorators), 1-based
    end: int             # last line, 1-based


@dataclass
class Issue:
    test: str
    problem: str


def find_tests(tree: ast.Module) -> list[TestFunction]:
    tests: list[TestFunction] = []

    def add(node, prefix=""):
        start = min([d.lineno for d in node.decorator_list] + [node.lineno])
        tests.append(TestFunction(prefix + node.name, node, start, node.end_lineno))

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
            add(node)
        elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name.startswith("test"):
                    add(item, node.name + "::")
    return tests


def _call_name(call: ast.Call) -> str:
    f = call.func
    if isinstance(f, ast.Attribute):
        return f.attr
    if isinstance(f, ast.Name):
        return f.id
    return ""


def _is_trivial(test: ast.expr) -> bool:
    if isinstance(test, ast.Constant):                     # assert True / assert 1 / assert "x"
        return True
    if isinstance(test, ast.Compare) and len(test.comparators) == 1:
        left, right = test.left, test.comparators[0]
        if isinstance(left, ast.Constant) and isinstance(right, ast.Constant):
            return True                                     # assert 1 == 1
        if ast.dump(left) == ast.dump(right):
            return True                                     # assert x == x
    return False


def _uses_mocks(func: ast.AST) -> bool:
    for node in ast.walk(func):
        if isinstance(node, ast.Name) and node.id in MOCK_NAMES:
            return True
        if isinstance(node, ast.Attribute) and node.attr in MOCK_NAMES:
            return True
        if isinstance(node, ast.arg) and node.arg == "mocker":
            return True
    return False


def _helper_asserters(tree: ast.Module) -> set[str]:
    """Non-test functions in the file that contain asserts (e.g. check_result(...))."""
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("test"):
            if any(isinstance(n, ast.Assert) for n in ast.walk(node)):
                names.add(node.name)
    return names


def check_test(fn: TestFunction, helpers: set[str]) -> str | None:
    """Return a problem description, or None if the test looks meaningful."""
    real_checks = 0      # asserts on real values, pytest.raises, helper asserters
    trivial = 0
    mock_checks = 0      # mock.assert_called_with(...) and friends
    for node in ast.walk(fn.node):
        if isinstance(node, ast.Assert):
            if _is_trivial(node.test):
                trivial += 1
            else:
                real_checks += 1
        elif isinstance(node, ast.Call):
            name = _call_name(node)
            if name in EXPECTATION_CALLS or name in helpers:
                real_checks += 1
            elif name.startswith("assert_") or name == "assert_called":
                mock_checks += 1
            elif name.startswith("assert") and isinstance(node.func, ast.Attribute) \
                    and isinstance(node.func.value, ast.Name) and node.func.value.id == "self":
                real_checks += 1                            # unittest self.assertEqual(...)
    if real_checks:
        return None
    if trivial:
        return "only trivial assertions (like `assert True` or `assert x == x`)"
    if mock_checks and _uses_mocks(fn.node):
        return "only checks mocks; it must assert on a real result of the code under test"
    return "no assertions"


def check_source(source: str) -> tuple[list[TestFunction], list[Issue]]:
    """Parse a test file and return its tests and any quality issues.

    Raises SyntaxError if the file doesn't parse.
    """
    tree = ast.parse(source)
    tests = find_tests(tree)
    helpers = _helper_asserters(tree)
    issues = [Issue(t.name, p) for t in tests if (p := check_test(t, helpers))]
    return tests, issues


def remove_tests(path: Path, names: set[str]) -> int:
    """Delete the named test functions from a file. Returns how many tests remain.

    Deletes the whole file if no tests remain.
    """
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    tests = find_tests(tree)
    lines = source.splitlines(keepends=True)
    for t in sorted((t for t in tests if t.name in names), key=lambda t: t.start, reverse=True):
        del lines[t.start - 1:t.end]
    remaining = len(tests) - sum(1 for t in tests if t.name in names)
    if remaining == 0:
        path.unlink()
        return 0
    new_source = "".join(lines)
    # a class whose only tests were removed would be empty: give it a body
    try:
        ast.parse(new_source)
    except SyntaxError:
        new_source = _fill_empty_classes(new_source)
    path.write_text(new_source, encoding="utf-8")
    return remaining


def _fill_empty_classes(source: str) -> str:
    out = []
    lines = source.splitlines(keepends=True)
    for i, line in enumerate(lines):
        out.append(line)
        stripped = line.strip()
        if stripped.startswith("class ") and stripped.endswith(":"):
            indent = len(line) - len(line.lstrip())
            nxt = next((l for l in lines[i + 1:] if l.strip()), "")
            if not nxt or len(nxt) - len(nxt.lstrip()) <= indent:
                out.append(" " * (indent + 4) + "pass\n")
    return "".join(out)


def split_nodeid(nodeid: str) -> tuple[str, str]:
    """'tests/test_x.py::TestA::test_b[1-2]|run' -> ('tests/test_x.py', 'TestA::test_b')"""
    nodeid = nodeid.split("|", 1)[0]
    file, _, rest = nodeid.partition("::")
    return file.replace("\\", "/"), rest.split("[", 1)[0]
