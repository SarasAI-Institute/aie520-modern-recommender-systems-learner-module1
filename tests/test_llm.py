"""LLM backends with every external call mocked (no network, no CLI processes)."""
import subprocess
from types import SimpleNamespace

import pytest

from recsys import llm
from recsys.llm import cli


@pytest.fixture(autouse=True)
def no_dotenv(monkeypatch):
    monkeypatch.setattr(llm, "load_env", lambda: None)
    for key in ("LLM_BACKEND", "ANTHROPIC_MODEL", "OPENAI_MODEL", "CLAUDE_CLI_MODEL", "CODEX_CLI_MODEL"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")           # fake keys: every client is mocked
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")


def test_anthropic_backend_sends_expected_request(monkeypatch):
    anthropic = pytest.importorskip("anthropic")      # the optional `llm` extra
    sent = {}

    def create(**kwargs):
        sent.update(kwargs)
        return SimpleNamespace(stop_reason="end_turn", content=[
            SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text='{"mood": ["dark"]}')])

    fake = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    monkeypatch.setattr(anthropic, "Anthropic", lambda: fake)
    complete, label = llm.get_completer("anthropic")
    assert complete("hi") == '{"mood": ["dark"]}'
    assert label == "anthropic:claude-opus-5-5"
    assert sent["model"] == "claude-opus-5-5" and sent["fallbacks"] == [{"model": "claude-opus-4-8"}]
    assert sent["betas"] == ["server-side-fallback-2026-06-01"] and sent["output_config"] == {"effort": "low"}


def test_anthropic_haiku_has_no_fallback_and_refusal_returns_empty(monkeypatch):
    anthropic = pytest.importorskip("anthropic")      # the optional `llm` extra
    sent = {}

    def create(**kwargs):
        sent.update(kwargs)
        return SimpleNamespace(stop_reason="refusal", content=[])

    fake = SimpleNamespace(messages=SimpleNamespace(create=create))   # no .beta: Haiku uses the plain API
    monkeypatch.setattr(anthropic, "Anthropic", lambda: fake)
    complete, _ = llm.get_completer("anthropic", model="claude-haiku-5-5")
    assert complete("hi") == ""
    assert sent["model"] == "claude-haiku-5-5" and "fallbacks" not in sent


def test_openai_backend_requires_a_model():
    pytest.importorskip("openai")                     # the optional `llm` extra
    with pytest.raises(ValueError, match="OPENAI_MODEL"):
        llm.get_completer("openai")


def test_openai_backend(monkeypatch):
    openai = pytest.importorskip("openai")            # the optional `llm` extra
    fake = SimpleNamespace(responses=SimpleNamespace(create=lambda model, input: SimpleNamespace(output_text="ok")))
    monkeypatch.setattr(openai, "OpenAI", lambda: fake)
    complete, label = llm.get_completer("openai", model="some-model")
    assert complete("hi") == "ok" and label == "openai:some-model"


@pytest.mark.parametrize("backend, exe", [("claude-cli", "claude"), ("codex-cli", "codex")])
def test_cli_backends(monkeypatch, backend, exe):
    calls = []
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/usr/bin/" + name)

    def run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout='{"pacing": ["fast"]}', stderr="")

    monkeypatch.setattr(cli.subprocess, "run", run)
    complete, label = llm.get_completer(backend)
    assert complete("PROMPT") == '{"pacing": ["fast"]}'
    assert calls[0][0] == exe and calls[0][-1] == "PROMPT" and label.startswith(backend)


def test_cli_missing_tool_is_explained(monkeypatch):
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)
    with pytest.raises(FileNotFoundError, match="docs/setup.md"):
        llm.get_completer("codex-cli")


def test_unknown_backend():
    with pytest.raises(ValueError, match="unknown LLM backend"):
        llm.get_completer("gemini")


def test_env_placeholders_are_not_treated_as_keys(tmp_path, monkeypatch):
    from recsys import env
    (tmp_path / ".env").write_text("ANTHROPIC_API_KEY=your-anthropic-api-key-here\nLLM_BACKEND=claude-cli\n")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("LLM_BACKEND", raising=False)
    env.load_env(str(tmp_path / ".env"))
    assert "ANTHROPIC_API_KEY" not in env.os.environ
    assert env.os.environ["LLM_BACKEND"] == "claude-cli"
    assert "ANTHROPIC_API_KEY" not in env.describe()["keys_set"]


def test_in_colab_a_key_in_secrets_selects_the_backend(monkeypatch):
    """Colab has no command-line tool, so with LLM_BACKEND unset the key that is present decides."""
    monkeypatch.setattr(llm, "in_colab", lambda: True)
    assert llm.default_backend() == "anthropic"
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    assert llm.default_backend() == "openai"
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(llm.NoLLMAccess, match="Secrets"):
        llm.get_completer()
    monkeypatch.setattr(llm, "in_colab", lambda: False)
    assert llm.default_backend() == "claude-cli"                 # a computer keeps the subscription tool


def test_api_backend_without_its_key_says_what_to_set(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    with pytest.raises(llm.NoLLMAccess, match="ANTHROPIC_API_KEY"):
        llm.get_completer("anthropic")

