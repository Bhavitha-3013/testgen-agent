"""run_eval end to end on the practice repo, with a fake LLM (no network, no cost)."""

import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "evals"))
import run_eval  # noqa: E402

from harness.providers.base import LLMProvider, LLMTurn, ToolCall  # noqa: E402
from harness.sandbox import LocalRunner  # noqa: E402

PRACTICE = Path(__file__).resolve().parent.parent / "examples" / "practice_repo"
GOOD = "from calculator import add, divide\n\ndef test_add():\n    assert add(2, 3) == 5\n\n" \
       "def test_divide():\n    assert divide(9, 3) == 3\n"
SLOPPY = "from calculator import add\n\ndef test_add():\n    assert add(2, 3) == 6\n"


class FakeLLM(LLMProvider):
    name, model = "fake", "gemini-3.5-flash-lite"

    def start(self, system, user, tools):
        self.tools, self.user, self.step = tools, user, 0

    def next_turn(self):
        self.step += 1
        if not self.tools:  # baseline: one answer with code, one wrong test
            return LLMTurn(f"```python\n{SLOPPY}```", [], 1000, 200, "stop")
        path = re.search(r"NEW file `([^`]+)`", self.user).group(1)
        if self.step == 1 and "calculator" in path:
            return LLMTurn("", [ToolCall("c1", "write_test_file", {"path": path, "content": GOOD})],
                           1000, 200, "tool_calls")
        return LLMTurn("done", [], 500, 50, "stop")

    def add_tool_results(self, results):
        pass


@pytest.fixture
def eval_env(tmp_path, monkeypatch):
    monkeypatch.setattr(run_eval, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(run_eval, "WORKSPACES", tmp_path / "ws")
    monkeypatch.setattr(run_eval, "ensure_clone", lambda repo: PRACTICE)
    return tmp_path


def test_baseline_and_agent_results(eval_env):
    repo = {"name": "practice", "tag": "local", "mutate": []}
    runner = LocalRunner()
    base = run_eval.run_method("baseline", repo, FakeLLM(), runner, 0.25, False, False)
    agent = run_eval.run_method("agent", repo, FakeLLM(), runner, 0.25, False, False)

    assert base["pass_rate"] < 100 and base["failed"] >= 1       # one-shot tests aren't checked
    assert agent["pass_rate"] == 100 and agent["tests"] == 4   # 2 files x 2 tests, all kept
    assert agent["coverage"] > 0
    assert base["llm_calls"] == 2                                  # one call per module
    assert base["cost_usd"] == pytest.approx(2 * (1000 * 0.30 + 200 * 2.50) / 1e6)
    saved = json.loads((eval_env / "results" / "practice__agent.json").read_text())
    assert saved["coverage"] == agent["coverage"]

    table = run_eval.results_table()
    assert "| practice | baseline |" in table and "| practice | agent |" in table
    assert "baseline" in table and "TestPilot" in table
    assert not any(PRACTICE.joinpath("tests").glob("*.py"))       # original repo untouched


class BrokenLLM(FakeLLM):
    def next_turn(self):
        raise RuntimeError("Error code: 429 - quota exceeded")


def test_failed_repo_is_flagged_not_averaged(eval_env):
    runner = LocalRunner()
    good = {"name": "good", "tag": "x", "mutate": []}
    bad = {"name": "bad", "tag": "x", "mutate": []}
    for method in ("baseline", "agent"):
        run_eval.run_method(method, good, FakeLLM(), runner, 0.25, False, False)
        r = run_eval.run_method(method, bad, BrokenLLM(), runner, 0.25, False, False)
        assert r["status"] == "error" and "429" in " ".join(r["problems"])
        assert "rate limit" in r["problems"][0]
    table = run_eval.results_table()
    assert "Not counted in the averages" in table and "bad / agent: error" in table
    assert "(1 repos, averages)" in table          # only 'good' is averaged
    assert "same 1 repos" in table


class OtherModelLLM(FakeLLM):
    model = "openai/gpt-oss-120b"


def test_table_shows_models_and_skips_mixed_comparisons(eval_env):
    runner = LocalRunner()
    repo = {"name": "practice", "tag": "local", "mutate": []}
    run_eval.run_method("baseline", repo, FakeLLM(), runner, 0.25, False, False)
    run_eval.run_method("agent", repo, OtherModelLLM(), runner, 0.25, False, False)
    table = run_eval.results_table()
    assert "## Results (gemini-3.5-flash-lite, openai/gpt-oss-120b)" in table
    assert "| practice | agent | openai/gpt-oss-120b |" in table
    assert "Not compared" in table and "averages" not in table.split("Not compared")[1].split("\n")[0]
    assert "(1 repos, averages)" not in table


def test_averages_are_per_model(eval_env):
    runner = LocalRunner()
    for name, llm in (("one", FakeLLM()), ("two", OtherModelLLM())):
        repo = {"name": name, "tag": "x", "mutate": []}
        for method in ("baseline", "agent"):
            run_eval.run_method(method, repo, llm, runner, 0.25, False, False)
    table = run_eval.results_table()
    assert "### gemini-3.5-flash-lite" in table and "### openai/gpt-oss-120b" in table
    assert "(2 repos, averages)" not in table and table.count("(1 repos, averages)") == 4


class PaywallLLM(FakeLLM):
    def next_turn(self):
        raise RuntimeError("APIStatusError: Error code: 402 - You need a subscription to access this API.")


def test_paid_plan_error_is_named_and_stops_the_eval(eval_env, monkeypatch):
    repo = {"name": "pay", "tag": "x", "mutate": []}
    r = run_eval.run_method("baseline", repo, PaywallLLM(), LocalRunner(), 0.25, False, False)
    assert "HTTP 402" in r["problems"][0] and "rate limit" not in r["problems"][0]

    ran = []
    monkeypatch.setattr(run_eval, "load_repos", lambda: [repo, {"name": "two", "tag": "x", "mutate": []}])
    monkeypatch.setattr(run_eval, "make_provider", lambda *a: PaywallLLM())
    monkeypatch.setattr(run_eval, "make_runner", lambda *a, **k: LocalRunner())
    monkeypatch.setattr(run_eval, "require_key", lambda *a: None)
    real = run_eval.run_method
    monkeypatch.setattr(run_eval, "run_method", lambda m, repo, *a, **k: ran.append(repo["name"]) or real(m, repo, *a, **k))
    assert run_eval.main(["all", "--provider", "scripted"]) == 2
    assert ran == ["pay"]                     # stopped after the first refused call


def test_a_run_with_no_working_call_keeps_the_earlier_result(eval_env):
    repo = {"name": "keep", "tag": "x", "mutate": []}
    run_eval.run_method("baseline", repo, FakeLLM(), LocalRunner(), 0.25, False, False)
    run_eval.run_method("baseline", repo, PaywallLLM(), LocalRunner(), 0.25, False, False)
    saved = json.loads((eval_env / "results" / "keep__baseline.json").read_text())
    assert saved["status"] == "ok" and saved["llm_calls"] > 0
    assert (eval_env / "results" / "keep__baseline.failed.txt").exists()
    assert "| keep | baseline |" in run_eval.results_table()


def test_mutant_round_skips_the_scored_modules(eval_env, monkeypatch):
    from harness.mutants import MutantRound
    seen = []
    monkeypatch.setattr(run_eval, "DockerRunner", LocalRunner)      # pretend Docker is there
    monkeypatch.setattr(run_eval, "kill_mutants",
                        lambda provider, toolbox, tracker, modules: seen.append(modules) or MutantRound())
    repo = {"name": "practice", "tag": "local", "mutate": ["calculator.py"]}
    r = run_eval.run_method("agent", repo, FakeLLM(), LocalRunner(), 0.25, False, False)
    assert seen and "calculator.py" not in seen[0]
    assert r["mutant_round"]["held_out"] == ["calculator.py"]
