"""Load API keys from a .env file and check that the chosen provider has one.

Works without python-dotenv, so a missing package can't silently skip the .env file.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# provider -> (env var with the key, where to get one)
KEY_VARS = {
    "anthropic": ("ANTHROPIC_API_KEY", "https://console.anthropic.com/settings/keys"),
    "openai": ("OPENAI_API_KEY", "https://platform.openai.com/api-keys"),
    "gemini": ("GEMINI_API_KEY", "https://aistudio.google.com/apikey"),
    "groq": ("GROQ_API_KEY", "https://console.groq.com/keys"),
    "mistral": ("MISTRAL_API_KEY", "https://console.mistral.ai/api-keys"),
}


class MissingKeyError(Exception):
    pass


def load_env_file() -> Path | None:
    """Read KEY=value lines from .env (current folder first, then the project folder).

    Values already set in the environment win. Returns the file used, if any.
    """
    for folder in (Path.cwd(), PROJECT_ROOT):
        path = folder / ".env"
        if path.is_file():
            for raw in path.read_text(encoding="utf-8-sig").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip().removeprefix("export ").strip()
                value = value.split(" #", 1)[0].strip().strip('"').strip("'")
                if value and not os.environ.get(key):
                    os.environ[key] = value
            return path
    return None


def require_key(provider: str, env_file: Path | None) -> None:
    """Raise a clear, beginner-friendly error if the provider's key is missing."""
    if provider not in KEY_VARS:
        return
    var, url = KEY_VARS[provider]
    if os.environ.get(var, "").strip():
        return
    if provider == "anthropic":
        return  # the SDK can also use an `ant auth login` profile; let it try
    where = f"in {env_file}" if env_file else f"in a file named .env in {PROJECT_ROOT}"
    raise MissingKeyError(
        f"No API key for --provider {provider}.\n"
        f"Put this line {where} (no spaces, no quotes):\n\n"
        f"    {var}=your-key-here\n\n"
        f"Get a key at {url}"
    )
