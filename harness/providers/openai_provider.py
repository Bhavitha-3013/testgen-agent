"""OpenAI-compatible adapter (Chat Completions with function tools).

Also used for Gemini, Groq and Ollama, which all offer an OpenAI-compatible endpoint.
"""

from __future__ import annotations

import json
import os

from harness.providers.base import FatalProviderError, LLMProvider, LLMTurn, ToolCall
from harness.tools import ToolResult, ToolSpec

KEEP_CHARS = 300  # how much of an older tool result stays in the history

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
# Cheap, current Flash-Lite model. (2.5 models are closed to new users, so they return 404.)
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"

# Groq: free API key, no card. Free tier for gpt-oss-120b (Dec 2026): 30 requests/min,
# 8,000 tokens/min, 1,000 requests/day, 200,000 tokens/day.
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
GROQ_TOKENS_PER_MINUTE = 8000
# Every Groq chat model has the same 8,000 tokens/minute free limit, and Groq refuses (HTTP 413)
# any single request bigger than that, counting the reply's max size too. So requests are kept
# under GROQ_MAX_REQUEST_TOKENS: small batches, partial file reads, and a trimmed history.
GROQ_MAX_REQUEST_TOKENS = 6500
GROQ_MAX_OUTPUT_TOKENS = 2048   # reply room always kept free
GROQ_TOTAL_TOKENS = 7600        # input + reply room, a little under the 8,000 limit
CHARS_PER_TOKEN = 3.2  # rough and on the safe side for code and JSON
# Groq checks tool calls itself and answers HTTP 400 when a call is malformed. Instead of ending
# the conversation, the error goes back to the model, which tries again (this many times).
TOOL_CALL_RETRIES = 3
BAD_TOOL_CALL_MARKERS = ("tool_use_failed", "Tool call validation failed",
                         "Failed to parse tool call arguments")


def is_bad_tool_call(exc: Exception) -> bool:
    return getattr(exc, "status_code", None) == 400 and \
        any(m in str(exc) + str(getattr(exc, "body", "")) for m in BAD_TOOL_CALL_MARKERS)


def bad_tool_call_feedback(exc: Exception) -> str:
    text = str(exc)
    hint = ""
    if "parse tool call arguments as JSON" in text:
        hint = (" The arguments were not valid JSON, probably because the reply was too long and "
                "got cut off. Write fewer tests per file (at most 6), and use a second test file "
                "for more.")
    message = text.split("{'message'")[0].strip()[:400]
    return (f"Your last tool call was rejected: {message}.{hint} Call the tool again with valid "
            "JSON and only the parameter names listed in the tool's schema "
            "(list_files: directory; read_file: path, start_line, end_line; "
            "write_test_file: path, content; run_tests: path).")

# Ollama: runs models on your own computer, free and with no limits (but slower).
OLLAMA_BASE_URL = "http://localhost:11434/v1"
DEFAULT_OLLAMA_MODEL = "qwen3:8b"
# Ollama cuts prompts longer than its context length WITHOUT an error (default 4,096 tokens on
# most laptops). The prompts are kept under OLLAMA_MAX_REQUEST_TOKENS, so set Ollama's context
# length to 16k (Ollama app > Settings > Context length) or more.
OLLAMA_MAX_REQUEST_TOKENS = 12000
OLLAMA_TIMEOUT = 1800  # seconds: a laptop CPU can take many minutes for one long reply


class ContextTooSmall(FatalProviderError):
    """Ollama cut the prompt because its context length is set too small."""


class OpenAICompatibleProvider(LLMProvider):
    max_request_tokens: int = 0   # 0 = no size limit per request
    extra_args: dict = {}         # extra request fields, e.g. max_completion_tokens (replace, don't mutate)

    system_suffix: str = ""       # added to the system prompt (e.g. qwen3's "/no_think")

    def __init__(self, model: str, api_key: str | None = None,
                 base_url: str | None = None, name: str = "openai",
                 timeout: float | None = None, max_retries: int = 6) -> None:
        from openai import OpenAI  # imported lazily so it stays optional

        # extra retries: free tiers rate-limit (HTTP 429); the SDK waits and retries for us
        extra = {"timeout": timeout} if timeout else {}
        self.client = OpenAI(api_key=api_key, base_url=base_url, max_retries=max_retries, **extra)
        self.model = model
        self.name = name
        self.tools: list[dict] = []
        self.messages: list[dict] = []

    @classmethod
    def openai(cls, model: str | None = None) -> "OpenAICompatibleProvider":
        return cls(model or os.getenv("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL, name="openai")

    @classmethod
    def gemini(cls, model: str | None = None) -> "OpenAICompatibleProvider":
        # Pass the Gemini key explicitly; otherwise the OpenAI SDK looks for OPENAI_API_KEY.
        provider = cls(model or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL,
                       api_key=os.getenv("GEMINI_API_KEY"), base_url=GEMINI_BASE_URL,
                       name="gemini")
        provider.min_interval = 4.0  # free tier allows roughly 15 requests a minute
        return provider

    @classmethod
    def groq(cls, model: str | None = None) -> "OpenAICompatibleProvider":
        provider = cls(model or os.getenv("GROQ_MODEL") or DEFAULT_GROQ_MODEL,
                       api_key=os.getenv("GROQ_API_KEY"), base_url=GROQ_BASE_URL, name="groq")
        provider.min_interval = 2.5  # under 30 requests a minute
        provider.tokens_per_minute = GROQ_TOKENS_PER_MINUTE
        provider.max_request_tokens = GROQ_MAX_REQUEST_TOKENS
        provider.extra_args = {"max_completion_tokens": GROQ_MAX_OUTPUT_TOKENS}
        if provider.model.startswith("openai/gpt-oss"):
            provider.extra_args["reasoning_effort"] = "low"  # reasoning counts as output tokens
        provider.batch_size = 2
        provider.max_read_chars = 6000
        provider.max_context_chars = 6000
        return provider

    @classmethod
    def ollama(cls, model: str | None = None) -> "OpenAICompatibleProvider":
        # Ollama ignores the key, but the OpenAI SDK refuses to start without one.
        provider = cls(model or os.getenv("OLLAMA_MODEL") or DEFAULT_OLLAMA_MODEL, api_key="ollama",
                       base_url=os.getenv("OLLAMA_BASE_URL") or OLLAMA_BASE_URL, name="ollama",
                       timeout=OLLAMA_TIMEOUT, max_retries=1)
        provider.backoff_retries = 1  # a timeout on a laptop won't pass by waiting
        # Short prompts: they must fit Ollama's context, and a laptop reads them slowly.
        provider.max_request_tokens = OLLAMA_MAX_REQUEST_TOKENS
        provider.batch_size = 2
        provider.max_read_chars = 6000
        provider.max_context_chars = 6000
        if provider.model.startswith("qwen3"):
            provider.system_suffix = "\n/no_think"  # qwen3's switch for no long hidden reasoning
        return provider

    def start(self, system: str, user: str, tools: list[ToolSpec]) -> None:
        self.tools = [
            {"type": "function",
             "function": {"name": t.name, "description": t.description,
                          "parameters": t.parameters}}
            for t in tools
        ]
        self.messages = [{"role": "system", "content": system + self.system_suffix},
                         {"role": "user", "content": user}]

    def compact_history(self) -> None:
        """Shrink everything before the latest assistant turn.

        Each call resends the whole conversation, so old file contents and old test output
        would be paid for again and again. The latest turn stays complete; older tool results
        are cut to their first lines, and test files the model wrote earlier are replaced by a
        note (they are on disk, so the model can read_file them if needed).
        """
        last_assistant = max((i for i, m in enumerate(self.messages) if m.get("role") == "assistant"),
                             default=-1)
        for i, m in enumerate(self.messages[:last_assistant]):
            if m.get("role") == "tool":
                content = m.get("content") or ""
                if len(content) > KEEP_CHARS and not content.endswith("chars]"):
                    m["content"] = (content[:KEEP_CHARS] +
                                    f"\n[older result trimmed to save tokens: {len(content)} chars]")
            elif m.get("role") == "assistant":
                for tc in m.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    try:
                        args = json.loads(fn.get("arguments") or "{}")
                    except json.JSONDecodeError:
                        continue
                    if isinstance(args, dict) and len(str(args.get("content", ""))) > KEEP_CHARS:
                        args["content"] = (f"<{len(args['content'])} chars written to "
                                           f"{args.get('path', 'the file')}; use read_file to see it>")
                        fn["arguments"] = json.dumps(args)

    def estimate_tokens(self) -> int:
        return int(len(json.dumps(self.messages) + json.dumps(self.tools)) / CHARS_PER_TOKEN)

    def fit_request(self) -> None:
        """Shrink the history until one request fits under max_request_tokens.

        First halve the biggest tool results (the latest one too), then drop the oldest
        exchanges. The system prompt, the task and the latest exchange always stay.
        """
        limit = int(os.getenv("LLM_MAX_REQUEST_TOKENS") or self.max_request_tokens or 0)
        if not limit:
            return
        budget = limit - int(self.extra_args.get("max_completion_tokens", 0))
        while self.estimate_tokens() > budget:
            tool_msgs = [m for m in self.messages if m.get("role") == "tool"
                         and len(m.get("content") or "") > 600]
            if tool_msgs:
                m = max(tool_msgs, key=lambda m: len(m["content"]))
                keep = len(m["content"]) // 2
                m["content"] = (m["content"][:keep] + "\n[cut to fit the free tier's request size; "
                                "use read_file with start_line/end_line for a smaller part]")
                continue
            rounds = [i for i, m in enumerate(self.messages) if m.get("role") == "assistant"]
            if len(rounds) < 2:
                return  # nothing left to drop; the API will say if it is still too big
            start, end = rounds[0], rounds[1]
            del self.messages[start:end]

    def next_turn(self) -> LLMTurn:
        self.compact_history()
        self.fit_request()
        kwargs = {"tools": self.tools} if self.tools else {}  # tools=[] is rejected by some APIs
        kwargs.update(self.extra_args)
        if self.max_request_tokens and "max_completion_tokens" in kwargs:
            # give the reply whatever room this request leaves (a one-shot test file needs a lot)
            room = GROQ_TOTAL_TOKENS - self.estimate_tokens()
            kwargs["max_completion_tokens"] = max(kwargs["max_completion_tokens"], room)
        for attempt in range(TOOL_CALL_RETRIES + 1):
            try:
                response = self.call_api(self.client.chat.completions.create,
                                         model=self.model, messages=self.messages, **kwargs)
                break
            except Exception as exc:
                if attempt == TOOL_CALL_RETRIES or not is_bad_tool_call(exc):
                    raise
                self.record_tokens(self.estimate_tokens())  # the failed call still used tokens
                print(f"  ... the model made a malformed tool call; asking it to try again "
                      f"({attempt + 1}/{TOOL_CALL_RETRIES})", flush=True)
                self.messages.append({"role": "user", "content": bad_tool_call_feedback(exc)})
        choice = response.choices[0]
        msg = choice.message
        record = msg.model_dump(exclude_none=True)
        # Reasoning models (gpt-oss on Groq, qwen3 on Ollama) return their reasoning here;
        # Groq rejects it if it is sent back, and it would only cost tokens anyway.
        for key in ("reasoning", "reasoning_content"):
            record.pop(key, None)
        self.messages.append(record)

        calls: list[ToolCall] = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"__invalid_json__": tc.function.arguments}
            calls.append(ToolCall(tc.id, tc.function.name, args))
        usage = response.usage
        self.record_tokens(getattr(usage, "total_tokens", 0) or 0)
        self.check_context(getattr(usage, "prompt_tokens", 0) or 0)
        return LLMTurn(
            text=msg.content or "",
            tool_calls=calls,
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            stop_reason=choice.finish_reason or "",
        )

    def check_context(self, prompt_tokens: int) -> None:
        """Ollama silently drops the start of a prompt that doesn't fit its context length:
        the model then never sees its instructions. Stop with a clear fix instead."""
        if self.name != "ollama" or prompt_tokens < 1000:
            return
        sent = len(json.dumps(self.messages[:-1]) + json.dumps(self.tools)) / CHARS_PER_TOKEN
        if sent > 2 * prompt_tokens:
            raise ContextTooSmall(
                f"Ollama read only {prompt_tokens:,} tokens of a prompt of about {int(sent):,}: "
                "its context length is too small, so the model never saw the start of its "
                "instructions.\nFix: Ollama app > Settings > Context length: 16k (or more), "
                "then run the same command again.")

    def describe_error(self, exc: Exception) -> str:
        message = super().describe_error(exc)
        if isinstance(exc, ContextTooSmall):
            return str(exc)
        if self.name == "ollama" and type(exc).__name__ == "APIConnectionError":
            return (message + "\nOllama is not running. Open the Ollama app (or run `ollama serve`) "
                    f"and check `ollama pull {self.model}` has finished.")
        if getattr(exc, "status_code", None) == 413:
            message += ("\nOne request was bigger than the free tier allows per minute. "
                        "Try --batch-size 1, or set LLM_MAX_REQUEST_TOKENS=6000 in .env.")
        if getattr(exc, "status_code", None) == 404:
            message += f"\nModel '{self.model}' was not found for your key."
            try:
                ids = sorted(m.id.removeprefix("models/") for m in self.client.models.list())
                chat = [i for i in ids if any(w in i for w in ("flash", "gpt", "pro", "mini", "qwen", "llama"))]
                message += "\nModels your key can use: " + ", ".join(chat or ids)
            except Exception:  # listing is only a hint
                pass
            if self.name == "ollama":
                message += f"\nDownload it first: ollama pull {self.model}"
            message += "\nPick one with --model <name>."
        return message

    def add_tool_results(self, results: list[ToolResult]) -> None:
        for r in results:
            content = f"ERROR: {r.content}" if r.is_error else r.content
            self.messages.append({"role": "tool", "tool_call_id": r.call_id,
                                  "content": content})
