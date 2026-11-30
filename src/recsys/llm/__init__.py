"""LLM backends for recsys.enrich: each returns a `complete(prompt) -> str` function.

Learners are assumed to have a Claude or a Codex (ChatGPT) subscription. Pick a
backend in .env (copy .env.example) or pass it explicitly:

    LLM_BACKEND=claude-cli   Claude Code CLI (`claude -p`), uses your subscription login
    LLM_BACKEND=codex-cli    Codex CLI (`codex exec`), uses your subscription login
    LLM_BACKEND=anthropic    Anthropic API (needs ANTHROPIC_API_KEY; billed per token)
    LLM_BACKEND=openai       OpenAI API (needs OPENAI_API_KEY and OPENAI_MODEL; billed per token)

API backends need the optional extra: uv sync --extra llm

With LLM_BACKEND unset, a computer uses claude-cli. Colab has neither command-line tool, so there an API key
in Colab Secrets is enough: ANTHROPIC_API_KEY selects anthropic, otherwise OPENAI_API_KEY selects openai.
"""
import os
from collections.abc import Callable

from recsys.env import in_colab, load_env

BACKENDS = ("claude-cli", "codex-cli", "anthropic", "openai")


class NoLLMAccess(RuntimeError):
    """No usable LLM is set up; the message says what to do."""


def default_backend() -> str:
    """The backend used when LLM_BACKEND is not set (see the module docstring)."""
    if not in_colab():
        return "claude-cli"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    raise NoLLMAccess("No LLM key found. In Colab, add ANTHROPIC_API_KEY (or OPENAI_API_KEY and OPENAI_MODEL) to "
                      "Secrets, the key icon in the sidebar, and give this notebook access (docs/setup.md).")


def get_completer(backend: str | None = None, model: str | None = None) -> tuple[Callable[[str], str], str]:
    """Return (complete, model_label). model_label is recorded with every cached result."""
    load_env()
    backend = backend or os.environ.get("LLM_BACKEND") or default_backend()
    if backend in ("anthropic", "openai"):
        key = backend.upper() + "_API_KEY"
        if not os.environ.get(key):
            raise NoLLMAccess("LLM_BACKEND=%s needs %s, in .env or in Colab Secrets (docs/setup.md)." % (backend, key))
        try:
            __import__(backend)
        except ImportError:
            raise NoLLMAccess("The %s library is not installed. Run `%%pip install -q %s` in Colab, or "
                              "`uv sync --extra llm` on your computer." % (backend, backend)) from None
    if backend == "claude-cli":
        from recsys.llm.cli import claude_cli
        return claude_cli(model or os.environ.get("CLAUDE_CLI_MODEL") or None)
    if backend == "codex-cli":
        from recsys.llm.cli import codex_cli
        return codex_cli(model or os.environ.get("CODEX_CLI_MODEL") or None)
    if backend == "anthropic":
        from recsys.llm.anthropic_backend import anthropic_completer
        return anthropic_completer(model or os.environ.get("ANTHROPIC_MODEL") or None)
    if backend == "openai":
        from recsys.llm.openai_backend import openai_completer
        return openai_completer(model or os.environ.get("OPENAI_MODEL") or None)
    raise ValueError("unknown LLM backend %r; choose one of %s" % (backend, ", ".join(BACKENDS)))
