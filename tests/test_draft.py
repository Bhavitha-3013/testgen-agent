"""The one-shot draft that whole-repo mode starts from."""
from pathlib import Path

from harness.draft import draft_tests, modules_to_draft, salvage
from harness.providers.base import LLMProvider, LLMTurn
from harness.sandbox import LocalRunner
from harness.tools import Toolbox
from harness.tracker import Tracker

PRACTICE = Path(__file__).resolve().parent.parent / "examples" / "practice_repo"
DRAFT = """```python
from calculator import add, divide

def test_add():
    assert add(2, 3) == 5

def test_wrong():
    assert add(2, 2) == 5

def test_divide():
    assert divide(9, 3) == 3

def test_cut_off():
    assert divide(
```"""


class OneShot(LLMProvider):
    name, model = "fake", "fake"

    def start(self, system, user, tools):
        self.user = user

    def next_turn(self):
        if "calculator" in self.user:
            return LLMTurn(DRAFT, [], 100, 50, "stop")
        raise RuntimeError("Error code: 413 - Request too large")

    def add_tool_results(self, results):
        pass


def test_salvage_keeps_complete_tests():
    code = "def test_a():\n    assert 1 == 1\n\ndef test_b():\n    assert f(\n"
    assert salvage(code) == "def test_a():\n    assert 1 == 1\n"
    assert salvage("x = 1\n") == "x = 1\n"


def test_draft_keeps_passing_tests_and_skips_failed_calls(tmp_path):
    import shutil
    repo = tmp_path / "repo"
    shutil.copytree(PRACTICE, repo, ignore=shutil.ignore_patterns("tests", "__pycache__"))
    toolbox = Toolbox(repo, runner=LocalRunner())
    modules = modules_to_draft(toolbox, ["calculator.py", "string_utils.py"])
    assert modules == ["calculator.py", "string_utils.py"]     # nothing tested yet
    result = draft_tests(OneShot(), toolbox, Tracker(verbose=False), modules, log=lambda *a: None)
    assert result.files == ["tests/test_calculator_draft.py"]
    assert result.tests_written == 3                           # the cut-off test was dropped
    assert result.tests_kept == 2                              # the wrong one was deleted
    assert [test for test, _ in result.removed] == ["tests/test_calculator_draft.py::test_wrong"]
    assert "string_utils.py" in result.errors[0]               # too big: left to the planner
    text = (repo / "tests" / "test_calculator_draft.py").read_text()
    assert "test_wrong" not in text and "test_add" in text


def test_small_request_providers_draft_a_few_functions_per_call(tmp_path):
    from harness.draft import function_groups
    source = "\n".join(f"def f{i}():\n    return {i}\n" for i in range(7)) + "\ndef _private():\n    pass\n"
    assert function_groups(source, 5) == [["f0", "f1", "f2", "f3", "f4"], ["f5", "f6"]]

    import shutil
    repo = tmp_path / "repo"
    shutil.copytree(PRACTICE, repo, ignore=shutil.ignore_patterns("tests", "__pycache__"))

    class Small(OneShot):
        max_context_chars = 6000
        prompts = []

        def start(self, system, user, tools):
            super().start(system, user, tools)
            self.prompts.append(user)

    toolbox = Toolbox(repo, runner=LocalRunner())
    import harness.draft as draft
    old, draft.FUNCTIONS_PER_PART = draft.FUNCTIONS_PER_PART, 2
    try:
        result = draft_tests(Small(), toolbox, Tracker(verbose=False), ["calculator.py"],
                             log=lambda *a: None)
    finally:
        draft.FUNCTIONS_PER_PART = old
    assert len(Small.prompts) > 1 and all("Only write tests for:" in p for p in Small.prompts)
    assert result.files[:2] == ["tests/test_calculator_draft.py", "tests/test_calculator_draft2.py"]


class TooLarge(Exception):
    status_code = 413


def big_module() -> str:
    funcs = "\n\n".join(f"def f{i}(x):\n    return x + {i}  # {'pad ' * 40}" for i in range(60))
    return "import math\n\n\n" + funcs + "\n"


def test_split_source_keeps_imports_and_every_function():
    import ast
    from harness.baseline import split_source
    src = big_module()
    parts = split_source(src, 4000)
    assert len(parts) > 1 and all(p.startswith("import math") for p in parts)
    assert all(len(p) <= 4500 for p in parts) and all(ast.parse(p) for p in parts)
    assert sum(p.count("def f") for p in parts) == 60
    assert split_source("x = 1\n", 4000) == ["x = 1\n"]


class SizeLimited(OneShot):
    """Refuses prompts with the whole big module, answers parts with one passing test."""
    max_context_chars = None
    seen = []

    def next_turn(self):
        self.seen.append(self.user)
        if self.user.count("def f") > 40:
            raise TooLarge("Error code: 413 - Request too large")
        n = re.search(r"def (f\d+)", self.user).group(1)
        return LLMTurn(f"```python\nfrom big import {n}\n\ndef test_{n}():\n    assert {n}(0) == {n[1:]}\n```",
                       [], 100, 50, "stop")


import re  # noqa: E402


def test_too_big_module_is_sent_in_parts(tmp_path, monkeypatch):
    import harness.baseline as baseline
    monkeypatch.setattr(baseline, "PART_CHARS", 4000)
    monkeypatch.setattr(baseline.split_source, "__defaults__", (4000,))
    (tmp_path / "big.py").write_text(big_module())
    result = baseline.run_baseline(SizeLimited(), tmp_path, ["big.py"], Tracker(verbose=False),
                                   log=lambda *a: None)
    assert len(result.files_written) > 1 and not result.errors
    assert "part 1 of" in SizeLimited.seen[1]

    SizeLimited.seen.clear()
    (tmp_path / "tests").mkdir(exist_ok=True)
    for f in (tmp_path / "tests").glob("*.py"):
        f.unlink()
    toolbox = Toolbox(tmp_path, runner=LocalRunner())
    d = draft_tests(SizeLimited(), toolbox, Tracker(verbose=False), ["big.py"], log=lambda *a: None)
    assert len(d.files) > 1 and d.tests_kept == len(d.files)
