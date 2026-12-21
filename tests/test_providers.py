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
    assert "directory" in sent["tools"][0]["input_schema"]["properties"]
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
                 model_dump=lambda exclude_none: {"role": "assistant", "tool_calls": ["..."],
                                                  "reasoning": "long hidden thoughts"})
    response = NS(choices=[NS(message=message, finish_reason="tool_calls")],
                  usage=NS(prompt_tokens=50, completion_tokens=5))
    provider = OpenAICompatibleProvider.__new__(OpenAICompatibleProvider)
    provider.client = NS(chat=NS(completions=NS(create=lambda **kw: response)))
    provider.model, provider.name = "m", "openai"

    provider.start("sys", "task", Toolbox(repo).specs())
    assert provider.tools[0]["function"]["name"] == "list_files"
    turn = provider.next_turn()
    assert turn.tool_calls[0].arguments == {"path": "calculator.py"}
    assert "reasoning" not in provider.messages[-1]   # Groq rejects it when sent back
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


def _bare_provider():
    from harness.providers.base import LLMProvider

    class P(LLMProvider):
        start = next_turn = add_tool_results = None

    P.__abstractmethods__ = frozenset()
    return P()


def test_groq_and_ollama_use_openai_compatible_endpoints(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    from harness.providers import FREE_PROVIDERS, make_provider

    groq = make_provider("groq")
    assert groq.name == "groq" and groq.model == "openai/gpt-oss-120b"
    assert str(groq.client.base_url).startswith("https://api.groq.com/openai/v1")
    assert groq.client.api_key == "gsk_test"
    assert groq.min_interval >= 2 and groq.tokens_per_minute == 8000

    ollama = make_provider("ollama", "qwen3:4b")
    assert ollama.name == "ollama" and ollama.model == "qwen3:4b"
    assert str(ollama.client.base_url).startswith("http://localhost:11434/v1")
    assert set(FREE_PROVIDERS) == {"groq", "ollama"}


def test_retry_after_parsing():
    from harness.providers.base import retry_after_seconds
    assert retry_after_seconds("Please try again in 7m12.5s.") == 432.5
    assert retry_after_seconds("Please try again in 1h2m3s") == 3723
    assert retry_after_seconds("Please try again in 850ms") == 0.85
    assert retry_after_seconds("no hint here") is None


def test_daily_limit_stops_with_a_clear_message():
    from harness.providers.base import DailyLimitReached

    class RateLimit(Exception):
        status_code = 429

    provider = _bare_provider()
    provider.name, provider.model = "groq", "openai/gpt-oss-120b"
    waits = []

    def over_daily():
        raise RateLimit("Rate limit reached on tokens per day (TPD): Limit 200000, Used 199500. "
                        "Please try again in 3h10m.")

    with pytest.raises(DailyLimitReached, match="run the same command again tomorrow"):
        provider.call_api(over_daily, sleep=waits.append)
    assert waits == []   # no pointless 7-minute backoff dance

    errors = [RateLimit("tokens per day (TPD) ... Please try again in 40s")]

    def short_daily():
        if errors:
            raise errors.pop()
        return "ok"

    assert provider.call_api(short_daily, sleep=waits.append) == "ok"
    assert waits == [41]  # a short wait for a rolling daily window is fine


def test_tokens_per_minute_pacing(monkeypatch):
    import time
    monkeypatch.delenv("LLM_TOKENS_PER_MINUTE", raising=False)
    provider = _bare_provider()
    provider.tokens_per_minute = 8000
    waits = []
    assert provider.call_api(lambda: "first", sleep=waits.append) == "first"
    assert waits == []                       # nothing recorded yet: no wait
    now = time.monotonic()
    provider.record_tokens(4000, now=now)
    provider.record_tokens(3500, now=now)
    provider.call_api(lambda: "x", sleep=waits.append)
    assert len(waits) == 1 and 55 < waits[0] <= 60   # 7,500 used + ~3,500 next > 8,000: wait
    monkeypatch.setenv("LLM_TOKENS_PER_MINUTE", "0")  # can be switched off
    provider.record_tokens(9000)
    provider.call_api(lambda: "x", sleep=waits.append)
    assert len(waits) == 1


def test_groq_requests_are_shrunk_to_fit_the_free_tier(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    monkeypatch.delenv("LLM_MAX_REQUEST_TOKENS", raising=False)
    from harness.providers.openai_provider import OpenAICompatibleProvider as O
    provider = O.groq()
    assert provider.extra_args["max_completion_tokens"] == 2048
    assert provider.extra_args["reasoning_effort"] == "low"
    assert provider.batch_size == 2 and provider.max_read_chars == 6000

    provider.start("system", "task", [])
    big = "x" * 30_000
    for i in range(3):  # three rounds, each with a large file read
        provider.messages.append({"role": "assistant", "tool_calls": [
            {"id": f"c{i}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]})
        provider.messages.append({"role": "tool", "tool_call_id": f"c{i}", "content": big})
    provider.fit_request()
    assert provider.estimate_tokens() <= provider.max_request_tokens - 2048
    assert provider.messages[0]["content"] == "system" and provider.messages[1]["content"] == "task"
    assert provider.messages[-1]["role"] == "tool"            # still a valid conversation
    assert "cut to fit" in provider.messages[-1]["content"]


def test_qwen_on_groq_gets_no_gpt_oss_only_settings(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    from harness.providers.openai_provider import OpenAICompatibleProvider as O
    assert "reasoning_effort" not in O.groq("qwen/qwen3.8-27b").extra_args


def test_malformed_tool_call_is_sent_back_for_another_try(repo):
    class BadRequest(Exception):
        status_code = 400

    ok_msg = NS(content="done", tool_calls=None,
                model_dump=lambda exclude_none: {"role": "assistant", "content": "done"})
    ok = NS(choices=[NS(message=ok_msg, finish_reason="stop")],
            usage=NS(prompt_tokens=10, completion_tokens=2, total_tokens=12))
    errors = [BadRequest("Error code: 400 - Failed to parse tool call arguments as JSON "
                         "{'message': 'Failed to parse tool call arguments as JSON', 'code': 'tool_use_failed'}")]
    seen = []

    def create(**kw):
        seen.append([m.get("content") for m in kw["messages"]])
        if errors:
            raise errors.pop()
        return ok

    provider = OpenAICompatibleProvider.__new__(OpenAICompatibleProvider)
    provider.client = NS(chat=NS(completions=NS(create=create)))
    provider.model, provider.name = "openai/gpt-oss-120b", "groq"
    provider.start("sys", "task", Toolbox(repo).specs())
    turn = provider.next_turn()
    assert turn.text == "done" and len(seen) == 2
    assert "rejected" in seen[1][-1] and "fewer tests" in seen[1][-1]

    def always_bad(**kw):
        raise BadRequest("Error code: 400 - Tool call validation failed")
    provider.client = NS(chat=NS(completions=NS(create=always_bad)))
    with pytest.raises(BadRequest):
        provider.next_turn()


def test_other_bad_requests_are_not_retried(repo):
    class BadRequest(Exception):
        status_code = 400
    calls = []

    def create(**kw):
        calls.append(1)
        raise BadRequest("Error code: 400 - invalid model")
    provider = OpenAICompatibleProvider.__new__(OpenAICompatibleProvider)
    provider.client = NS(chat=NS(completions=NS(create=create)))
    provider.model, provider.name = "m", "groq"
    provider.start("sys", "task", [])
    with pytest.raises(BadRequest):
        provider.next_turn()
    assert len(calls) == 1


def test_ollama_is_set_up_for_a_laptop(monkeypatch):
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    from harness.providers.openai_provider import OpenAICompatibleProvider as O
    provider = O.ollama()
    assert provider.client.timeout == 1800 and provider.client.max_retries == 1
    assert provider.backoff_retries == 1 and provider.max_request_tokens == 12000
    assert provider.batch_size == 2 and provider.max_context_chars == 6000
    provider.start("system", "task", [])
    assert provider.messages[0]["content"].endswith("/no_think")       # qwen3: no long thinking
    assert O.ollama("llama3.1:8b").system_suffix == ""


def test_ollama_context_too_small_stops_with_a_fix(monkeypatch):
    from harness.providers.base import FatalProviderError
    from harness.providers.openai_provider import OpenAICompatibleProvider as O
    msg = NS(content="ok", tool_calls=None, model_dump=lambda exclude_none: {"role": "assistant", "content": "ok"})

    def reply(prompt_tokens):
        return NS(choices=[NS(message=msg, finish_reason="stop")],
                  usage=NS(prompt_tokens=prompt_tokens, completion_tokens=5, total_tokens=prompt_tokens + 5))

    provider = O.ollama()
    provider.start("system", "x" * 40_000, [])       # about 12,500 tokens
    provider.client = NS(chat=NS(completions=NS(create=lambda **kw: reply(4096))))
    with pytest.raises(FatalProviderError, match="Context length"):
        provider.next_turn()
    provider.start("system", "x" * 40_000, [])
    provider.client = NS(chat=NS(completions=NS(create=lambda **kw: reply(11_000))))
    assert provider.next_turn().text == "ok"         # the whole prompt was read
