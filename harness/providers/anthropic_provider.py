"""Claude adapter (official `anthropic` SDK, Messages API, manual tool loop)."""

from __future__ import annotations

import anthropic

from harness.providers.base import LLMProvider, LLMTurn, ToolCall
from harness.tools import ToolResult, ToolSpec

DEFAULT_MODEL = "claude-opus-5-5"
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class AnthropicProvider(LLMProvider):
    name = "anthropic"

    def __init__(self, model: str = DEFAULT_MODEL, effort: str | None = "low",
                 max_tokens: int = 16000) -> None:
        # Zero-arg client: picks up ANTHROPIC_API_KEY or an `ant auth login` profile.
        self.client = anthropic.Anthropic(max_retries=6)
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.system = ""
        self.tools: list[dict] = []
        self.messages: list[dict] = []

    def start(self, system: str, user: str, tools: list[ToolSpec]) -> None:
        self.system = system
        self.tools = [
            {"name": t.name, "description": t.description, "input_schema": t.parameters}
            for t in tools
        ]
        self.messages = [{"role": "user", "content": user}]

    def next_turn(self) -> LLMTurn:
        kwargs: dict = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            system=self.system,
            messages=self.messages,
            # If a safety classifier declines, the server retries on a fallback model.
            betas=[FALLBACK_BETA],
            fallbacks="default",
        )
        if self.tools:
            kwargs["tools"] = self.tools
        if self.effort:
            kwargs["output_config"] = {"effort": self.effort}
        response = self.call_api(self.client.beta.messages.create, **kwargs)

        # Keep the assistant content exactly as returned (including thinking blocks).
        self.messages.append({"role": "assistant", "content": response.content})

        text = "".join(b.text for b in response.content if b.type == "text")
        calls = [ToolCall(b.id, b.name, dict(b.input))
                 for b in response.content if b.type == "tool_use"]
        if response.stop_reason in ("refusal", "max_tokens"):
            calls = []  # don't run tools from a cut-off or refused turn
        return LLMTurn(
            text=text,
            tool_calls=calls,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            stop_reason=response.stop_reason or "",
        )

    def add_tool_results(self, results: list[ToolResult]) -> None:
        # All results for one turn go back in a single user message.
        self.messages.append({
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": r.call_id,
                 "content": r.content, "is_error": r.is_error}
                for r in results
            ],
        })
