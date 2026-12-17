"""Provider-neutral interface between the agent loop and any LLM API.

The loop only ever sees `LLMTurn` and `ToolCall`. Each provider keeps its own
conversation history in its native format, so provider-specific details
(thinking blocks, tool-call ids, message roles) never leak into the loop.
"""

from __future__ import annotations

import os
import time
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


# Waits (seconds) after the SDK's own quick retries have given up, for errors that usually pass:
# rate limits (429), server overload (5xx), dropped connections and timeouts.
BACKOFF = (15, 30, 60, 120, 240)
RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}


def is_retryable(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    if status is not None:
        return status in RETRYABLE_STATUS
    name = type(exc).__name__
    return name in {"APIConnectionError", "APITimeoutError", "ConnectionError", "TimeoutError"} \
        or isinstance(exc, (ConnectionError, TimeoutError))


class LLMProvider(ABC):
    name: str = "base"
    model: str = ""
    min_interval: float = 0.0   # seconds between calls (keeps free tiers under their rate limit)
    _last_call: float = 0.0

    def call_api(self, fn, *args, sleep=time.sleep, **kwargs):
        """Call the API, pacing calls and waiting out temporary failures with long backoff."""
        interval = float(os.getenv("LLM_MIN_INTERVAL", self.min_interval))
        for attempt in range(len(BACKOFF) + 1):
            wait = interval - (time.monotonic() - self._last_call)
            if wait > 0:
                sleep(wait)
            self._last_call = time.monotonic()
            try:
                return fn(*args, **kwargs)
            except Exception as exc:
                if attempt == len(BACKOFF) or not is_retryable(exc):
                    raise
                print(f"  ... {type(exc).__name__}: waiting {BACKOFF[attempt]}s before trying again "
                      f"({attempt + 1}/{len(BACKOFF)})", flush=True)
                sleep(BACKOFF[attempt])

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
