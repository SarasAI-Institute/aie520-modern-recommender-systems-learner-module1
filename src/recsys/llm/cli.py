"""Subscription backends: call the Claude Code or Codex command-line tool once per prompt.

These use the learner's existing subscription login, so no API key is needed.
They are slower than the APIs (one process per movie), which is fine for the
small sample learners enrich in Module 1 Video 8.
"""
import shutil
import subprocess
from collections.abc import Callable

TIMEOUT = 180  # seconds per prompt


def _runner(cmd: list[str], label: str) -> tuple[Callable[[str], str], str]:
    if shutil.which(cmd[0]) is None:
        raise FileNotFoundError("`%s` is not installed or not on PATH; see docs/setup.md" % cmd[0])

    def complete(prompt: str) -> str:
        result = subprocess.run(cmd + [prompt], capture_output=True, text=True, timeout=TIMEOUT)
        if result.returncode != 0:
            raise RuntimeError("%s failed (exit %d): %s" % (cmd[0], result.returncode, result.stderr.strip()[:500]))
        return result.stdout

    return complete, label


def claude_cli(model: str | None = None) -> tuple[Callable[[str], str], str]:
    cmd = ["claude", "-p"] + (["--model", model] if model else [])
    return _runner(cmd, "claude-cli:%s" % (model or "default"))


def codex_cli(model: str | None = None) -> tuple[Callable[[str], str], str]:
    cmd = ["codex", "exec"] + (["--model", model] if model else [])
    return _runner(cmd, "codex-cli:%s" % (model or "default"))
