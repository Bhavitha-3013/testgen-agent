"""LLM providers. `make_provider` picks one by name."""

from __future__ import annotations

from harness.providers.base import LLMProvider, LLMTurn, ToolCall

PROVIDERS = ("anthropic", "openai", "gemini", "scripted")


def make_provider(name: str, model: str | None = None) -> LLMProvider:
    if name == "anthropic":
        from harness.providers.anthropic_provider import DEFAULT_MODEL, AnthropicProvider
        return AnthropicProvider(model=model or DEFAULT_MODEL)
    if name == "openai":
        from harness.providers.openai_provider import OpenAICompatibleProvider
        return OpenAICompatibleProvider.openai(model)
    if name == "gemini":
        from harness.providers.openai_provider import OpenAICompatibleProvider
        return OpenAICompatibleProvider.gemini(model)
    if name == "scripted":
        from harness.providers.scripted_provider import ScriptedProvider, demo_script
        return ScriptedProvider(demo_script())
    raise ValueError(f"unknown provider '{name}', choose from {', '.join(PROVIDERS)}")


__all__ = ["LLMProvider", "LLMTurn", "ToolCall", "make_provider", "PROVIDERS"]
