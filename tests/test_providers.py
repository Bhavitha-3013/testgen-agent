"""Check each provider adapter builds the right request/history shapes, using fake clients."""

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
