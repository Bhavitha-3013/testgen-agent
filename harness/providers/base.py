"""Provider-neutral interface between the agent loop and any LLM API.

The loop only ever sees `LLMTurn` and `ToolCall`. Each provider keeps its own
conversation history in its native format, so provider-specific details
(thinking blocks, tool-call ids, message roles) never leak into the loop.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from harness.tools import ToolResult, ToolSpec


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMTurn:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    stop_reason: str = ""


class LLMProvider(ABC):
    name: str = "base"
    model: str = ""

    @abstractmethod
    def start(self, system: str, user: str, tools: list[ToolSpec]) -> None:
        """Begin a new conversation."""

    @abstractmethod
    def next_turn(self) -> LLMTurn:
        """Call the model once and record its reply in the history."""

    def describe_error(self, exc: Exception) -> str:
        """Turn an API exception into a helpful one-line message."""
        body = getattr(exc, "body", None)
        detail = f" {body}" if body else ""
        return f"{type(exc).__name__}: {exc}{detail}"

    @abstractmethod
    def add_tool_results(self, results: list[ToolResult]) -> None:
        """Send the results of the last turn's tool calls back."""
