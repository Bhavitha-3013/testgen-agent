"""Small string helpers used as practice code for TestPilot."""

import re


def reverse(text: str) -> str:
    return text[::-1]


def is_palindrome(text: str) -> bool:
    """True if text reads the same backwards, ignoring case, spaces and punctuation."""
    cleaned = re.sub(r"[^a-z0-9]", "", text.lower())
    return cleaned == cleaned[::-1]


def word_count(text: str) -> int:
    return len(text.split())


def slugify(text: str) -> str:
    """'Hello, World!' -> 'hello-world'"""
    text = re.sub(r"[^a-z0-9\s-]", "", text.lower().strip())
    return re.sub(r"[\s-]+", "-", text).strip("-")


def truncate(text: str, max_len: int, suffix: str = "...") -> str:
    """Shorten text to at most max_len characters, ending with suffix if cut."""
    if max_len < len(suffix):
        raise ValueError("max_len must be at least len(suffix)")
    if len(text) <= max_len:
        return text
    return text[: max_len - len(suffix)] + suffix


def capitalize_words(text: str) -> str:
    return " ".join(w[:1].upper() + w[1:] for w in text.split(" "))
