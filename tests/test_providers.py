"""Check each provider adapter builds the right request/history shapes, using fake clients."""
import pytest

import json
from types import SimpleNamespace as NS

from harness.providers.anthropic_provider import AnthropicProvider
from harness.providers.openai_provider import OpenAICompatibleProvider
from harness.tools import ToolResult, Toolbox


def _anthropic_with(response):
    provider = AnthropicProvider.__new__(AnthropicProvider)
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return response

    provider.client = NS(beta=NS(messages=NS(create=create)))
    provider.model, provider.effort, provider.max_tokens = "claude-opus-5-5", "low", 1000
    provider.system, provider.tools, provider.messages = "", [], []
    return provider, calls


def test_anthropic_round_trip(repo):
    content = [NS(type="text", text="Looking."),
               NS(type="tool_use", id="tu_1", name="list_files", input={"directory": "."})]
    response = NS(content=content, stop_reason="tool_use",
                  usage=NS(input_tokens=100, output_tokens=20))
    provider, calls = _anthropic_with(response)
    provider.start("sys", "task", Toolbox(repo).specs())
    turn = provider.next_turn()

    assert turn.tool_calls[0].name == "list_files" and turn.tool_calls[0].id == "tu_1"
    assert (turn.input_tokens, turn.output_tokens) == (100, 20)
    sent = calls[0]
    assert sent["tools"][0]["input_schema"]["required"] == ["directory"]
    assert sent["output_config"] == {"effort": "low"}
    assert provider.messages[1] == {"role": "assistant", "content": content}  # kept unchanged

    provider.add_tool_results([ToolResult("tu_1", "list_files", "a.py")])
    block = provider.messages[2]["content"][0]
    assert block == {"type": "tool_result", "tool_use_id": "tu_1", "content": "a.py", "is_error": False}


def test_anthropic_ignores_tools_on_max_tokens(repo):
    content = [NS(type="tool_use", id="tu_1", name="write_test_file", input={"path": "tests/test_x.py"})]
    provider, _ = _anthropic_with(NS(content=content, stop_reason="max_tokens",
                                     usage=NS(input_tokens=1, output_tokens=1)))
    provider.start("sys", "task", [])
    assert provider.next_turn().tool_calls == []


def test_openai_round_trip(repo):
    tool_call = NS(id="call_9", function=NS(name="read_file", arguments=json.dumps({"path": "calculator.py"})))
    message = NS(content=None, tool_calls=[tool_call],
                 model_dump=lambda exclude_none: {"role": "assistant", "tool_calls": ["..."]})
    response = NS(choices=[NS(message=message, finish_reason="tool_calls")],
                  usage=NS(prompt_tokens=50, completion_tokens=5))
    provider = OpenAICompatibleProvider.__new__(OpenAICompatibleProvider)
    provider.client = NS(chat=NS(completions=NS(create=lambda **kw: response)))
    provider.model, provider.name = "m", "openai"

    provider.start("sys", "task", Toolbox(repo).specs())
    assert provider.tools[0]["function"]["name"] == "list_files"
    turn = provider.next_turn()
    assert turn.tool_calls[0].arguments == {"path": "calculator.py"}
    provider.add_tool_results([ToolResult("call_9", "read_file", "boom", is_error=True)])
    assert provider.messages[-1] == {"role": "tool", "tool_call_id": "call_9", "content": "ERROR: boom"}


def test_openai_404_lists_available_models():
    provider = OpenAICompatibleProvider.__new__(OpenAICompatibleProvider)
    provider.model, provider.name = "gemini-2.5-flash", "gemini"
    provider.client = NS(models=NS(list=lambda: [NS(id="models/gemini-3.5-flash-lite"),
                                                  NS(id="models/embedding-001")]))

    class NotFound(Exception):
        status_code = 404
        body = {"error": {"message": "model not found"}}

    msg = provider.describe_error(NotFound("Error code: 404"))
    assert "model not found" in msg
    assert "gemini-3.5-flash-lite" in msg and "embedding" not in msg
    assert "--model" in msg


def test_openai_history_is_compacted_before_each_call(repo):
    sent = []
    big_file = "def test_x():\n    assert 1 + 1 == 2\n" * 50

    def reply(i):
        tool_call = NS(id=f"call_{i}", function=NS(
            name="write_test_file", arguments=json.dumps({"path": "tests/test_a.py", "content": big_file})))
        dumped = {"role": "assistant", "tool_calls": [
            {"id": f"call_{i}", "type": "function",
             "function": {"name": "write_test_file",
                          "arguments": json.dumps({"path": "tests/test_a.py", "content": big_file})}}]}
        message = NS(content=None, tool_calls=[tool_call], model_dump=lambda exclude_none: dumped)
        return NS(choices=[NS(message=message, finish_reason="tool_calls")],
                  usage=NS(prompt_tokens=1, completion_tokens=1))

    def create(**kw):
        sent.append(json.loads(json.dumps(kw["messages"])))  # snapshot of what was sent
        return reply(len(sent))

    provider = OpenAICompatibleProvider.__new__(OpenAICompatibleProvider)
    provider.client = NS(chat=NS(completions=NS(create=create)))
    provider.model, provider.name = "m", "openai"
    provider.start("sys", "task with context", Toolbox(repo).specs())
    for i in range(3):
        provider.next_turn()
        provider.add_tool_results([ToolResult(f"call_{i + 1}", "run_tests", "x" * 5000)])

    third = sent[2]
    assert third[1]["content"] == "task with context"           # the task itself is never trimmed
    older_tool, latest_tool = third[3], third[5]
    assert len(older_tool["content"]) < 400 and "trimmed" in older_tool["content"]
    assert latest_tool["content"] == "x" * 5000                  # latest result stays complete
    older_args = json.loads(third[2]["tool_calls"][0]["function"]["arguments"])
    assert older_args["content"].startswith("<") and "read_file" in older_args["content"]
    latest_args = json.loads(third[4]["tool_calls"][0]["function"]["arguments"])
    assert latest_args["content"] == big_file
    assert len(json.dumps(third)) < len(json.dumps(sent[1])) + 6000


def test_rate_limit_waits_are_printed(capsys):
    import logging
    from harness.providers import show_retries
    show_retries()
    logging.getLogger("openai._base_client").info("Retrying request in %f seconds (retry %i of %s)", 4.0, 1, 6)
    assert "waiting: Retrying request in 4.000000 seconds" in capsys.readouterr().out


def test_temporary_errors_are_retried_with_backoff():
    from harness.providers.base import LLMProvider

    class APIConnectionError(Exception):
        pass

    class RateLimit(Exception):
        status_code = 429

    class BadRequest(Exception):
        status_code = 400

    class P(LLMProvider):
        start = next_turn = add_tool_results = None

    P.__abstractmethods__ = frozenset()
    errors = [APIConnectionError("Connection error."), RateLimit("429")]
    waits = []

    def flaky():
        if errors:
            raise errors.pop(0)
        return "ok"

    assert P().call_api(flaky, sleep=waits.append) == "ok"
    assert waits == [15, 30]

    def bad():
        raise BadRequest("400")

    with pytest.raises(BadRequest):
        P().call_api(bad, sleep=waits.append)
    assert waits == [15, 30]          # no retry for a real error
