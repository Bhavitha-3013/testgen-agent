import re

import pytest

from harness.curator import curate
from harness.mutants import _changed_outside_strings, kill_mutants, pick_mutants
from harness.providers.base import LLMProvider, LLMTurn, ToolCall
from harness.sandbox import SURVIVOR_MARK, DockerRunner, parse_survivors
from harness.tools import Toolbox
from harness.tracker import Tracker

docker_only = pytest.mark.skipif(not DockerRunner.available(), reason="Docker is not running")

LOGIC = "--- a.py\n+++ a.py\n@@\n-    if b == 0:\n+    if b == 1:\n"
STRING = "--- a.py\n+++ a.py\n@@\n-    raise E(\"no\")\n+    raise E(\"XXnoXX\")\n"


def test_parse_survivors():
    out = (f"log\n{SURVIVOR_MARK}\n# calc.x_div__mutmut_2: survived\n{LOGIC}"
           f"{SURVIVOR_MARK}\n# calc.x_add__mutmut_1: no tests\n{STRING}\n"
           '{\n    "killed": 1\n}')
    got = parse_survivors(out)
    assert [(m["name"], m["status"]) for m in got] == [("calc.x_div__mutmut_2", "survived"),
                                                       ("calc.x_add__mutmut_1", "no tests")]
    assert "if b == 1" in got[0]["diff"] and "killed" not in got[1]["diff"]


def test_pick_prefers_logic_changes_and_spreads_over_functions():
    assert _changed_outside_strings(LOGIC) and not _changed_outside_strings(STRING)
    ms = [{"name": "m.x_f__mutmut_1", "status": "survived", "diff": STRING},
          {"name": "m.x_f__mutmut_2", "status": "survived", "diff": LOGIC},
          {"name": "m.x_f__mutmut_3", "status": "survived", "diff": LOGIC},
          {"name": "m.x_g__mutmut_1", "status": "no tests", "diff": LOGIC}]
    picked = [m["name"] for m in pick_mutants(ms, 2)]
    assert picked == ["m.x_f__mutmut_2", "m.x_g__mutmut_1"]


def test_protected_tests_survive_cleanup(repo):
    box = Toolbox(repo)
    box.write_test_file("tests/test_a.py", "from calculator import divide\n\n"
                        "def test_div():\n    assert divide(9, 3) == 3\n")
    box.write_test_file("tests/test_a_mutants.py", "from calculator import divide\n\n"
                        "def test_div_exact():\n    assert divide(1, 4) == 0.25\n")
    result = curate(box, protect={"tests/test_a_mutants.py"})
    assert "tests/test_a_mutants.py::test_div_exact" in result.kept


class MutantKiller(LLMProvider):
    """Reads the diffs it's shown and writes a test for divide's zero check."""
    name, model = "fake", "scripted"

    def start(self, system, user, tools):
        self.user, self.step = user, 0

    def next_turn(self):
        self.step += 1
        if self.step == 1:
            assert "```diff" in self.user and "Change 1" in self.user
            path = re.search(r"NEW file `([^`]+)`", self.user).group(1)
            code = ("import pytest\nfrom calculator import divide\n\n"
                    "def test_divide_by_one():\n    assert divide(5, 1) == 5\n\n"
                    "def test_zero_message():\n"
                    "    with pytest.raises(ZeroDivisionError, match='cannot divide by zero'):\n"
                    "        divide(1, 0)\n")
            return LLMTurn("", [ToolCall("c1", "write_test_file", {"path": path, "content": code})],
                           stop_reason="tool_use")
        return LLMTurn("done", stop_reason="end_turn")

    def add_tool_results(self, results):
        pass


@docker_only
def test_mutant_round_raises_the_score(repo):
    box = Toolbox(repo, runner=DockerRunner(timeout=120))
    box.write_test_file("tests/test_calc.py", "from calculator import divide\n\n"
                        "def test_div():\n    assert divide(4, 2) > 0\n")
    before = box.runner.mutation_test(repo, ["calculator.py"])["score"]
    round_ = kill_mutants(MutantKiller(), box, Tracker(verbose=False), ["calculator.py"],
                          log=lambda *_: None)
    assert round_.protected_files == ["tests/test_calculator_mutants.py"]
    assert round_.modules["calculator.py"]["shown"] > 0
    after = box.runner.mutation_test(repo, ["calculator.py"])["score"]
    assert after > before


def test_mutant_file_with_another_name_still_counts(repo, monkeypatch):
    import harness.mutants as mutants

    class OwnName(MutantKiller):
        def next_turn(self):
            self.step += 1
            if self.step == 1:
                code = "from calculator import divide\n\ndef test_one():\n    assert divide(5, 1) == 5\n"
                return LLMTurn("", [ToolCall("c1", "write_test_file",
                                             {"path": "tests/test_my_mutants.py", "content": code})],
                               stop_reason="tool_use")
            return LLMTurn("done", stop_reason="end_turn")

    survivor = {"name": "calculator.x_divide__mutmut_1", "diff": LOGIC, "status": "survived"}
    monkeypatch.setattr(mutants, "mutation_on_passing_tests",
                        lambda *a, **k: {"score": 50.0, "survivors": [survivor]})
    box = Toolbox(repo)
    round_ = kill_mutants(OwnName(), box, Tracker(verbose=False), ["calculator.py"],
                          log=lambda *_: None)
    assert round_.protected_files == ["tests/test_my_mutants.py"]
    assert round_.modules["calculator.py"]["file_written"] is True


def test_mutant_round_prompt_carries_the_code(repo, monkeypatch):
    import harness.mutants as mutants
    from harness.mutants import mutant_function
    assert mutant_function("pkg.mod.x_slugify__mutmut_3") == "slugify"
    assert mutant_function("pkg.xǁTableǁinsert__mutmut_1") == "Table.insert"

    seen = {}

    class Reader(MutantKiller):
        def next_turn(self):
            self.step += 1
            seen.setdefault("task", self.user)
            if self.step == 1:
                return LLMTurn("", [ToolCall("c1", "read_file", {"path": "calculator.py"})],
                               stop_reason="tool_use")
            return LLMTurn("done", stop_reason="end_turn")

        def add_tool_results(self, results):
            seen["read"] = results[0]

    survivor = {"name": "calculator.x_divide__mutmut_1", "diff": LOGIC, "status": "survived"}
    monkeypatch.setattr(mutants, "mutation_on_passing_tests",
                        lambda *a, **k: {"score": 50.0, "survivors": [survivor]})
    box = Toolbox(repo)
    kill_mutants(Reader(), box, Tracker(verbose=False), ["calculator.py"], log=lambda *_: None)
    assert "Function `divide`:" in seen["task"] and "def divide" in seen["task"]
    assert seen["read"].is_error and "Read limit" in seen["read"].content   # write first
    assert box.read_limit is None                                           # restored afterwards
