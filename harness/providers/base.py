"""Provider-neutral interface between the agent loop and any LLM API.

The loop only ever sees `LLMTurn` and `ToolCall`. Each provider keeps its own
conversation history in its native format, so provider-specific details
(thinking blocks, tool-call ids, message roles) never leak into the loop.
"""

from __future__ import annotations

import os
import re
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


# Longest wait for a "per day" limit before giving up and asking the user to come back later.
MAX_DAILY_WAIT = 15 * 60


class FatalProviderError(Exception):
    """Every further call would fail the same way: stop the whole run, not just one batch."""


class DailyLimitReached(Exception):
    """The free tier's daily allowance is used up; waiting a few minutes will not help."""


def retry_after_seconds(text: str) -> float | None:
    """Parse "Please try again in 1h2m3.5s" (Groq's wording) into seconds."""
    m = re.search(r"try again in\s+((?:[\d.]+h)?(?:[\d.]+m(?!s))?(?:[\d.]+s)?(?:[\d.]+ms)?)", text)
    if not m or not m.group(1):
        return None
    total = 0.0
    for value, unit in re.findall(r"([\d.]+)(ms|h|m|s)", m.group(1)):
        total += float(value) * {"h": 3600, "m": 60, "s": 1, "ms": 0.001}[unit]
    return total


def daily_limit_wait(exc: Exception) -> float | None:
    """Seconds to wait if `exc` is a per-day rate limit, else None."""
    if getattr(exc, "status_code", None) != 429:
        return None
    text = str(exc) + str(getattr(exc, "body", "") or "")
    if not re.search(r"per day|\bTPD\b|\bRPD\b|daily", text, re.IGNORECASE):
        return None
    wait = retry_after_seconds(text)
    return MAX_DAILY_WAIT + 1 if wait is None else wait


class LLMProvider(ABC):
    name: str = "base"
    model: str = ""
    min_interval: float = 0.0   # seconds between calls (keeps free tiers under their rate limit)
    tokens_per_minute: int = 0  # 0 = no token pacing; free tiers cap tokens per minute too
    # Hints for providers with a small per-request limit (Groq's free tier: 8,000 tokens a minute,
    # so one request must fit in that). None = the harness defaults.
    batch_size: int | None = None      # functions per conversation
    max_read_chars: int | None = None  # how much of a file one read_file returns
    max_context_chars: int | None = None  # size of the code context in each task prompt
    backoff_retries: int = len(BACKOFF)  # long waits after errors (a slow local model needs fewer)
    _last_call: float = 0.0
    _token_log: list | None = None  # (time, tokens) for calls in the last minute

    def record_tokens(self, tokens: int, now: float | None = None) -> None:
        """Remember how many tokens a call used, for tokens-per-minute pacing."""
        if self._token_log is None:
            self._token_log = []
        self._token_log.append((time.monotonic() if now is None else now, tokens))

    def _wait_for_token_budget(self, sleep) -> None:
        tpm = int(float(os.getenv("LLM_TOKENS_PER_MINUTE", self.tokens_per_minute) or 0))
        if tpm <= 0 or not self._token_log:
            return
        expected = self._token_log[-1][1]  # the next call is about as big as the last one
        now = time.monotonic()
        self._token_log = [(t, n) for t, n in self._token_log if now - t < 60]
        while self._token_log and sum(n for _, n in self._token_log) + expected > tpm:
            oldest = self._token_log.pop(0)
            wait = 60 - (time.monotonic() - oldest[0])
            if wait > 0:
                print(f"  ... pacing for the free tier's {tpm:,} tokens/minute: waiting {wait:.0f}s",
                      flush=True)
                sleep(wait)

    def call_api(self, fn, *args, sleep=time.sleep, **kwargs):
        """Call the API, pacing calls and waiting out temporary failures with long backoff."""
        interval = float(os.getenv("LLM_MIN_INTERVAL", self.min_interval))
        retries = min(self.backoff_retries, len(BACKOFF))
        for attempt in range(retries + 1):
            self._wait_for_token_budget(sleep)
            wait = interval - (time.monotonic() - self._last_call)
            if wait > 0:
                sleep(wait)
            self._last_call = time.monotonic()
            try:
                return fn(*args, **kwargs)
            except Exception as exc:
                daily = daily_limit_wait(exc)
                if daily is not None:
                    if daily > MAX_DAILY_WAIT or attempt == retries:
                        raise DailyLimitReached(
                            f"The free daily limit for {self.name} model '{self.model}' is used up. "
                            "Results so far are kept; run the same command again tomorrow "
                            "(or after the time in the message below).\n"
                            f"{type(exc).__name__}: {exc}") from exc
                    print(f"  ... daily limit nearly used up: waiting {daily:.0f}s", flush=True)
                    sleep(daily + 1)
                    continue
                if attempt == retries or not is_retryable(exc):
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
