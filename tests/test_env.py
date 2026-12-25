import pytest

from harness import env


@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    for var in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(env, "PROJECT_ROOT", tmp_path)
    return tmp_path


def test_loads_key_from_env_file(clean_env):
    (clean_env / ".env").write_text('# comment\nGEMINI_API_KEY="abc123"\nOPENAI_API_KEY=\n')
    assert env.load_env_file() == clean_env / ".env"
    import os
    assert os.environ["GEMINI_API_KEY"] == "abc123"
    assert not os.environ.get("OPENAI_API_KEY")


def test_handles_windows_bom_and_crlf(clean_env):
    (clean_env / ".env").write_bytes("﻿GEMINI_API_KEY=xyz\r\n".encode("utf-8"))
    env.load_env_file()
    import os
    assert os.environ["GEMINI_API_KEY"] == "xyz"


def test_missing_gemini_key_gives_clear_error(clean_env):
    (clean_env / ".env").write_text("GEMINI_API_KEY=\n")
    with pytest.raises(env.MissingKeyError, match="GEMINI_API_KEY=your-key-here"):
        env.require_key("gemini", env.load_env_file())


def test_scripted_needs_no_key(clean_env):
    env.require_key("scripted", None)


def test_missing_groq_key_points_to_groq_console(clean_env, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(env.MissingKeyError, match="console.groq.com/keys") as err:
        env.require_key("groq", None)
    assert "GROQ_API_KEY=" in str(err.value)


def test_ollama_needs_no_key(clean_env):
    env.require_key("ollama", None)
