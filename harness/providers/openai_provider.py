"""OpenAI-compatible adapter (Chat Completions with function tools).

Also used for Gemini, Groq and Ollama, which all offer an OpenAI-compatible endpoint.
"""

from __future__ import annotations

import json
import os

from harness.providers.base import LLMProvider, LLMTurn, ToolCall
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

# Ollama: runs models on your own computer, free and with no limits (but slower).
OLLAMA_BASE_URL = "http://localhost:11434/v1"
DEFAULT_OLLAMA_MODEL = "qwen3:8b"


class OpenAICompatibleProvider(LLMProvider):
    def __init__(self, model: str, api_key: str | None = None,
                 base_url: str | None = None, name: str = "openai") -> None:
        from openai import OpenAI  # imported lazily so it stays optional

        # extra retries: free tiers rate-limit (HTTP 429); the SDK waits and retries for us
        self.client = OpenAI(api_key=api_key, base_url=base_url, max_retries=6)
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
        return provider

    @classmethod
    def ollama(cls, model: str | None = None) -> "OpenAICompatibleProvider":
        # Ollama ignores the key, but the OpenAI SDK refuses to start without one.
        return cls(model or os.getenv("OLLAMA_MODEL") or DEFAULT_OLLAMA_MODEL, api_key="ollama",
                   base_url=os.getenv("OLLAMA_BASE_URL") or OLLAMA_BASE_URL, name="ollama")

    def start(self, system: str, user: str, tools: list[ToolSpec]) -> None:
        self.tools = [
            {"type": "function",
             "function": {"name": t.name, "description": t.description,
                          "parameters": t.parameters}}
            for t in tools
        ]
        self.messages = [{"role": "system", "content": system},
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

    def next_turn(self) -> LLMTurn:
        self.compact_history()
        kwargs = {"tools": self.tools} if self.tools else {}  # tools=[] is rejected by some APIs
        response = self.call_api(self.client.chat.completions.create,
                                 model=self.model, messages=self.messages, **kwargs)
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
        return LLMTurn(
            text=msg.content or "",
            tool_calls=calls,
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            stop_reason=choice.finish_reason or "",
        )

    def describe_error(self, exc: Exception) -> str:
        message = super().describe_error(exc)
        if self.name == "ollama" and type(exc).__name__ == "APIConnectionError":
            return (message + "\nOllama is not running. Open the Ollama app (or run `ollama serve`) "
                    f"and check `ollama pull {self.model}` has finished.")
        if getattr(exc, "status_code", None) == 413:
            message += ("\nOne request was bigger than the free tier allows per minute. "
                        "Try a smaller --batch-size, or another model with --model.")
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
