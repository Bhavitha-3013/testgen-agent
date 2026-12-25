"""Static quality checks for generated tests, and safe removal of single tests.

A test is rejected when it can't catch a bug:
  - it has no assertion at all
  - its assertions are trivial (`assert True`, `assert 1 == 1`, `assert x == x`)
  - everything is mocked: it calls no real code, only mock objects, and checks only the mocks
    (mocking a collaborator and checking how real code used it is fine)

These rules run in the harness, not in the prompt, so the model can't skip them.
"""

from __future__ import annotations

import ast
import builtins
from dataclasses import dataclass
from pathlib import Path

MOCK_NAMES = {"Mock", "MagicMock", "AsyncMock", "patch", "mocker", "create_autospec", "PropertyMock"}
EXPECTATION_CALLS = {"raises", "warns", "deprecated_call", "fail"}  # pytest.raises(...) etc.
# helper names that by convention assert something (assert_equal, check_result, verify_row, ...)
CHECK_PREFIXES = ("assert", "check", "verify", "expect")
BUILTIN_NAMES = set(dir(builtins))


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


def _mock_names(func: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    """Variable names in the test that hold mock objects."""
    names = {"mocker", "pytest", "monkeypatch"} | MOCK_NAMES

    def is_mock_call(node) -> bool:
        return isinstance(node, ast.Call) and _call_name(node) in MOCK_NAMES

    # @patch(...) decorators inject mocks as the trailing parameters
    patched = sum(1 for d in func.decorator_list if isinstance(d, ast.Call) and _call_name(d) in
                  {"patch", "object", "dict", "multiple"})
    params = [a.arg for a in func.args.args if a.arg != "self"]
    if patched:
        names.update(params[-patched:])
    for node in ast.walk(func):
        if isinstance(node, ast.Assign) and is_mock_call(node.value):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if is_mock_call(item.context_expr) and isinstance(item.optional_vars, ast.Name):
                    names.add(item.optional_vars.id)
    return names


def _root_name(expr: ast.expr) -> str | None:
    while isinstance(expr, (ast.Attribute, ast.Subscript, ast.Call)):
        expr = expr.func if isinstance(expr, ast.Call) else expr.value
    return expr.id if isinstance(expr, ast.Name) else None


def _calls_real_code(func, mocks: set[str]) -> bool:
    """True if the test calls anything that isn't a mock, a builtin or a pytest helper."""
    for node in ast.walk(func):
        if isinstance(node, ast.Call):
            root = _root_name(node.func)
            if root is None or (root not in mocks and root not in BUILTIN_NAMES):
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
    mocks = _mock_names(fn.node)
    real_checks = 0      # asserts on real values, pytest.raises, assert/check helpers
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
            elif name.startswith(CHECK_PREFIXES):
                if _root_name(node.func) in mocks and isinstance(node.func, ast.Attribute):
                    mock_checks += 1                        # fake.assert_called_once_with(...)
                else:
                    real_checks += 1                        # self.assertEqual, assert_equal, check_x
    if real_checks:
        return None
    if mock_checks:
        if _calls_real_code(fn.node, mocks):
            return None    # real code ran with a mocked collaborator, and the interaction is checked
        return "everything is mocked: it never calls the real code under test"
    if trivial:
        return "only trivial assertions (like `assert True` or `assert x == x`)"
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


def remove_tests_from_source(source: str, names: set[str]) -> tuple[str, int]:
    """Return (source without the named tests, number of tests left)."""
    tree = ast.parse(source)
    tests = find_tests(tree)
    lines = source.splitlines(keepends=True)
    for t in sorted((t for t in tests if t.name in names), key=lambda t: t.start, reverse=True):
        end = t.end
        while end < len(lines) and not lines[end].strip():
            end += 1  # the blank lines after a test go with it, so no big gaps are left
        del lines[t.start - 1:end]
    remaining = len(tests) - sum(1 for t in tests if t.name in names)
    new_source = "".join(lines)
    # a class whose only tests were removed would be empty: give it a body
    try:
        ast.parse(new_source)
    except SyntaxError:
        new_source = _fill_empty_classes(new_source)
    return new_source, remaining


def remove_tests(path: Path, names: set[str]) -> int:
    """Delete the named test functions from a file. Returns how many tests remain.

    Deletes the whole file if no tests remain.
    """
    new_source, remaining = remove_tests_from_source(path.read_text(encoding="utf-8"), names)
    if remaining == 0:
        path.unlink()
    else:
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
