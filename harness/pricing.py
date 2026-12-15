"""Token prices, in US dollars per 1 million tokens, and dollar -> rupee conversion.

Prices change: check your provider's pricing page and override with
PRICE_INPUT_PER_M / PRICE_OUTPUT_PER_M (dollars per 1M tokens) in .env if needed.
Checked December 2026.
"""

from __future__ import annotations

import os

# model id prefix -> (input $/1M, output $/1M)
PRICES: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "gpt-4o-mini": (0.15, 0.60),
    "scripted": (0.0, 0.0),
}

DEFAULT_USD_TO_INR = 92.0  # approx. rate, Dec 2026; override with USD_TO_INR in .env


def price_for(model: str) -> tuple[float, float] | None:
    """(input, output) dollars per 1M tokens, or None if unknown."""
    env_in, env_out = os.getenv("PRICE_INPUT_PER_M"), os.getenv("PRICE_OUTPUT_PER_M")
    if env_in and env_out:
        return float(env_in), float(env_out)
    for prefix in sorted(PRICES, key=len, reverse=True):  # longest match first
        if model.startswith(prefix):
            return PRICES[prefix]
    return None


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    price = price_for(model)
    if price is None:
        return None
    return (input_tokens * price[0] + output_tokens * price[1]) / 1_000_000


def usd_to_inr() -> float:
    try:
        return float(os.getenv("USD_TO_INR", DEFAULT_USD_TO_INR))
    except ValueError:
        return DEFAULT_USD_TO_INR


def fmt_money(usd: float | None) -> str:
    if usd is None:
        return "unknown price"
    return f"${usd:.4f} (₹{usd * usd_to_inr():.2f})"
