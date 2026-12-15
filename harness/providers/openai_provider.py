"""OpenAI-compatible adapter (Chat Completions with function tools).

Also used for Gemini through Google's OpenAI-compatible endpoint.
"""

from __future__ import annotations

import json
import os

from harness.providers.base import LLMProvider, LLMTurn, ToolCall
from harness.tools import ToolResult, ToolSpec

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


class OpenAICompatibleProvider(LLMProvider):
    def __init__(self, model: str, api_key: str | None = None,
                 base_url: str | None = None, name: str = "openai") -> None:
        from openai import OpenAI  # imported lazily so it stays optional

        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.name = name
        self.tools: list[dict] = []
        self.messages: list[dict] = []

    @classmethod
    def openai(cls, model: str | None = None) -> "OpenAICompatibleProvider":
        return cls(model or os.getenv("OPENAI_MODEL") or "gpt-4o-mini", name="openai")

    @classmethod
    def gemini(cls, model: str | None = None) -> "OpenAICompatibleProvider":
        # Pass the Gemini key explicitly; otherwise the OpenAI SDK looks for OPENAI_API_KEY.
        return cls(model or os.getenv("GEMINI_MODEL") or "gemini-2.5-flash",
                   api_key=os.getenv("GEMINI_API_KEY"), base_url=GEMINI_BASE_URL,
                   name="gemini")

    def start(self, system: str, user: str, tools: list[ToolSpec]) -> None:
        self.tools = [
            {"type": "function",
             "function": {"name": t.name, "description": t.description,
                          "parameters": t.parameters}}
            for t in tools
        ]
        self.messages = [{"role": "system", "content": system},
                         {"role": "user", "content": user}]

    def next_turn(self) -> LLMTurn:
        response = self.client.chat.completions.create(
            model=self.model, messages=self.messages, tools=self.tools)
        choice = response.choices[0]
        msg = choice.message
        self.messages.append(msg.model_dump(exclude_none=True))

        calls: list[ToolCall] = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"__invalid_json__": tc.function.arguments}
            calls.append(ToolCall(tc.id, tc.function.name, args))
        usage = response.usage
        return LLMTurn(
            text=msg.content or "",
            tool_calls=calls,
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            stop_reason=choice.finish_reason or "",
        )

    def add_tool_results(self, results: list[ToolResult]) -> None:
        for r in results:
            content = f"ERROR: {r.content}" if r.is_error else r.content
            self.messages.append({"role": "tool", "tool_call_id": r.call_id,
                                  "content": content})
