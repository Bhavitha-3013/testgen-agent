"""LLM providers. `make_provider` picks one by name."""

from __future__ import annotations

import logging

from harness.providers.base import LLMProvider, LLMTurn, ToolCall


class _RetryNotice(logging.Handler):
    """Print the SDKs' "Retrying request in N seconds" so waiting doesn't look like a hang."""

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        if "Retrying request" in msg:
            print(f"  ... API busy or rate-limited, waiting: {msg}", flush=True)


def show_retries() -> None:
    for name in ("openai", "anthropic"):
        logger = logging.getLogger(name)
        if not any(isinstance(h, _RetryNotice) for h in logger.handlers):
            logger.addHandler(_RetryNotice())
        logger.setLevel(logging.INFO)
        logger.propagate = False

PROVIDERS = ("anthropic", "openai", "gemini", "groq", "ollama", "scripted", "demo")
# providers that cost nothing (so budgets are counted in tokens, not dollars)
FREE_PROVIDERS = ("groq", "ollama")


def make_provider(name: str, model: str | None = None) -> LLMProvider:
    show_retries()
    if name == "anthropic":
        from harness.providers.anthropic_provider import DEFAULT_MODEL, AnthropicProvider
        return AnthropicProvider(model=model or DEFAULT_MODEL)
    if name == "openai":
        from harness.providers.openai_provider import OpenAICompatibleProvider
        return OpenAICompatibleProvider.openai(model)
    if name in ("gemini", "groq", "ollama"):
        from harness.providers.openai_provider import OpenAICompatibleProvider
        return getattr(OpenAICompatibleProvider, name)(model)
    if name == "scripted":
        from harness.providers.scripted_provider import ScriptedProvider, demo_script
        return ScriptedProvider(demo_script())
    if name == "demo":
        from harness.providers.demo_provider import DemoProvider
        return DemoProvider()
    raise ValueError(f"unknown provider '{name}', choose from {', '.join(PROVIDERS)}")


__all__ = ["LLMProvider", "LLMTurn", "ToolCall", "make_provider", "PROVIDERS", "FREE_PROVIDERS"]
