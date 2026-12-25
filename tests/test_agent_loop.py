from harness.agent_loop import build_task, run_agent
from harness.providers.base import LLMTurn, ToolCall
from harness.providers.scripted_provider import ScriptedProvider, demo_script
from harness.tools import Toolbox


def test_demo_script_writes_and_runs_a_test(repo):
    result = run_agent(ScriptedProvider(demo_script()), Toolbox(repo), build_task("calculator.py:divide"))
    assert result.status == "finished"
    assert result.success
    assert result.files_written == ["tests/test_calculator_divide.py"]
    assert (repo / "tests" / "test_calculator_divide.py").exists()


def test_tool_results_are_sent_back_to_the_model(repo):
    provider = ScriptedProvider(demo_script())
    run_agent(provider, Toolbox(repo), "task")
    # one batch of results per tool-calling turn, matched by call id
    assert [batch[0].call_id for batch in provider.received] == ["call_1", "call_2", "call_3", "call_4"]
    assert "4 passed" in provider.received[3][0].content


def test_max_step_limit_stops_a_looping_model(repo):
    looping = [LLMTurn("", [ToolCall(f"c{i}", "list_files", {"directory": "."})], stop_reason="tool_use")
               for i in range(50)]
    result = run_agent(ScriptedProvider(looping), Toolbox(repo), "task", max_steps=3)
    assert result.status == "max_steps"
    assert result.steps == 3
    assert not result.success


def test_tool_errors_go_back_to_the_model_instead_of_crashing(repo):
    script = [LLMTurn("", [ToolCall("c1", "write_test_file", {"path": "calculator.py", "content": ""})],
                      stop_reason="tool_use"),
              LLMTurn("giving up", stop_reason="end_turn")]
    provider = ScriptedProvider(script)
    result = run_agent(provider, Toolbox(repo), "task")
    assert provider.received[0][0].is_error
    assert result.status == "finished" and not result.success


def test_provider_exception_ends_run_cleanly(repo):
    class Broken(ScriptedProvider):
        def next_turn(self):
            raise RuntimeError("no network")

    result = run_agent(Broken([]), Toolbox(repo), "task")
    assert result.status == "error" and "no network" in result.error


def test_build_task_mentions_function():
    assert "`divide`" in build_task("calculator.py:divide")
    assert "`calculator.py`" in build_task("calculator.py:divide")


def test_model_is_reminded_to_write_before_steps_run_out(repo):
    looping = [LLMTurn("", [ToolCall(f"c{i}", "list_files", {"directory": "."})], stop_reason="tool_use")
               for i in range(10)]
    provider = ScriptedProvider(looping)
    run_agent(provider, Toolbox(repo), "task", max_steps=6)
    contents = [batch[0].content for batch in provider.received]
    assert not any("REMINDER" in c for c in contents[:2])
    assert all("REMINDER" in c for c in contents[3:5])


def test_fatal_provider_errors_stop_everything(repo):
    import pytest
    from harness.providers.base import FatalProviderError

    class Fatal(ScriptedProvider):
        def next_turn(self):
            raise FatalProviderError("context too small")

    with pytest.raises(FatalProviderError):
        run_agent(Fatal([]), Toolbox(repo), "task")
