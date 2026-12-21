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
    assert "string_utils.py" in result.errors[0]               # too big: left to the planner
    text = (repo / "tests" / "test_calculator_draft.py").read_text()
    assert "test_wrong" not in text and "test_add" in text
