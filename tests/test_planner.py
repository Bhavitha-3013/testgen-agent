import re

from harness.planner import run_planned, source_files
from harness.providers.base import LLMProvider, LLMTurn
from harness.tools import Toolbox
from harness.tracker import Tracker
from harness.workspace import make_workspace


class RecordingProvider(LLMProvider):
    """Remembers each task it's given and finishes immediately."""
    name = model = "recording"

    def __init__(self):
        self.tasks = []

    def start(self, system, user, tools):
        self.tasks.append(user)

    def next_turn(self):
        return LLMTurn("done", stop_reason="end_turn")

    def add_tool_results(self, results):
        pass


def test_one_focused_conversation_per_module_batch(repo):
    (repo / "needs_numpy.py").write_text("import numpy\n\ndef f():\n    return numpy.zeros(1)\n")
    provider = RecordingProvider()
    plan = run_planned(provider, Toolbox(repo), Tracker(verbose=False), batch_size=4, log=lambda *_: None)

    assert plan.skipped == {"needs_numpy.py": ["numpy"]}
    assert "needs_numpy.py" not in {p.module for p in plan.plans}
    # calculator has 7 functions, string_utils 6 -> 2 batches each with batch_size=4
    assert len(provider.tasks) == 4
    files = [re.search(r"NEW file `([^`]+)`", t).group(1) for t in provider.tasks]
    assert sorted(files) == ["tests/test_calculator.py", "tests/test_calculator_2.py",
                             "tests/test_string_utils.py", "tests/test_string_utils_2.py"]
    calc_task = next(t for t in provider.tasks if "tests/test_calculator.py" in t)
    assert "TARGET" in calc_task and "import it as `calculator`" in calc_task


def test_source_files_skip_tests(repo):
    (repo / "tests").mkdir()
    (repo / "tests" / "test_x.py").write_text("")
    (repo / "conftest.py").write_text("")
    assert source_files(repo) == ["calculator.py", "string_utils.py"]


def test_from_scratch_copy_has_no_tests(repo, tmp_path):
    (repo / "tests").mkdir()
    (repo / "tests" / "test_x.py").write_text("")
    (repo / "test_root.py").write_text("")
    (repo / ".git").mkdir()
    copy = make_workspace(repo, tmp_path / "ws")
    names = {p.name for p in copy.rglob("*")}
    assert "calculator.py" in names
    assert not names & {"tests", "test_x.py", "test_root.py", ".git"}
    assert (repo / "tests" / "test_x.py").exists()   # original untouched


def test_docs_and_scripts_are_not_source(repo):
    for d in ("docs", "examples"):
        (repo / d).mkdir()
        (repo / d / "conf.py").write_text("import sys\nsys.path.insert(0, '..')\n")
    (repo / "noxfile.py").write_text("")
    assert source_files(repo) == ["calculator.py", "string_utils.py"]


def test_every_module_gets_a_batch_before_any_gets_a_second(repo):
    provider = RecordingProvider()
    run_planned(provider, Toolbox(repo), Tracker(verbose=False), batch_size=4, log=lambda *_: None)
    files = [re.search(r"NEW file `([^`]+)`", t).group(1) for t in provider.tasks]
    assert [f.endswith("_2.py") for f in files] == [False, False, True, True]
