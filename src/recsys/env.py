"""Environment helpers shared by every notebook: Colab detection, .env loading, one-call setup.

First cell of every course notebook:

    from recsys.env import setup
    setup("lab")      # or "demo" in the code-along videos

Before closing Colab, save your code back to your GitHub repository:

    from recsys.env import save_work
    save_work("Module 1: popularity recommender")

See docs/setup.md for the Colab cell that clones your repository first.
"""
import json
import os
import platform
import subprocess
import sys
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from recsys.config import active_variant, data_root, load_config, repo_root

KEYS = (
    "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GITHUB_TOKEN",
)
# Settings (not secrets) that Colab Secrets may also hold: which LLM to use for Module 1 Video 8.
SETTINGS = ("LLM_BACKEND", "ANTHROPIC_MODEL", "OPENAI_MODEL")


def in_colab() -> bool:
    return "google.colab" in sys.modules


def load_env(path: str | None = None) -> Path | None:
    """Load KEY=value pairs from .env into the environment (existing variables win).

    Looks in the current directory, then the repository root. In Colab, also
    copies keys stored in Colab Secrets (the key icon in the sidebar), and the LLM settings if you put them there.
    """
    if in_colab():
        try:
            from google.colab import userdata
            for key in KEYS + SETTINGS:
                if not os.environ.get(key):
                    try:
                        os.environ[key] = userdata.get(key)
                    except Exception:
                        pass
        except ImportError:
            pass
    candidates = [Path(path)] if path else [Path.cwd() / ".env"] + ([repo_root() / ".env"] if repo_root() else [])
    for candidate in candidates:
        if candidate.exists():
            try:
                from dotenv import load_dotenv
            except ImportError:
                return None
            load_dotenv(candidate, override=False)
            drop_placeholders()
            return candidate
    return None


def is_placeholder(value: str | None) -> bool:
    """Values copied unchanged from .env.example, e.g. 'your-anthropic-api-key-here'."""
    return bool(value) and value.startswith("your-") and value.endswith("-here")


def drop_placeholders() -> None:
    """Unset variables still holding .env.example placeholders, so no client sends a fake key."""
    for key, value in list(os.environ.items()):
        if is_placeholder(value):
            del os.environ[key]


def describe() -> dict:
    """What the course needs to know about this machine (never prints key values)."""
    cfg = load_config()
    return {
        "python": platform.python_version(),
        "platform": "Colab" if in_colab() else "%s %s" % (platform.system(), platform.machine()),
        "data_root": str(data_root()),
        "dataset": active_variant(),
        "data_version": cfg["data"]["version"],
        "keys_set": [k for k in KEYS if os.environ.get(k)],
    }


def setup(variant: str = "lab", source: str | None = None) -> dict:
    """Load .env, choose the dataset for this session, make sure it is present
    (downloading if needed) and report the environment.

    After setup("demo"), every loader (load_ratings, load_items, load_enriched)
    uses the demo data unless a call asks for another variant.

    In Colab the data is deleted when the session ends, so this downloads it again
    in every new session (about 20 MB for lab, 8 MB for demo).
    """
    from recsys.data import ensure_data

    load_env()
    os.environ["RECSYS_VARIANT"] = variant
    if in_colab():
        print("Colab: files in /content are deleted when the session ends; this cell re-downloads the data.")
    ensure_data(variant, source=source)
    info = describe()
    for key, value in info.items():
        print("%-13s %s" % (key, value))
    return info


# ----------------------------------------------------------------------------- saving work

def _redact(text: str, token: str | None) -> str:
    return text.replace(token, "[token]") if token else text


# What git runs when GitHub asks for a password during the push: it answers with the token from the environment.
# The helper is passed to that one push and only for github.com, so the token is never part of an address, a
# command line or a file, and it is never offered to another host.
TOKEN_HELPER = '!f() { echo "username=x-access-token"; echo "password=$GITHUB_TOKEN"; }; f'


def _on_github(remote: str) -> bool:
    """True for an https address on github.com: the only kind of remote the token is used for."""
    parts = urlsplit(remote)
    return parts.scheme == "https" and (parts.hostname or "").lower() == "github.com"


def _without_credentials(remote: str) -> str:
    """The remote address with any user or token stored in front of the host removed."""
    parts = urlsplit(remote)
    if "://" not in remote or not (parts.username or parts.password):
        return remote
    host = parts.hostname + (":%d" % parts.port if parts.port else "")
    return urlunsplit(parts._replace(netloc=host))


def _push_arguments(remote: str, branch: str, with_token: bool) -> list[str]:
    """The git arguments that push HEAD to `branch`.

    To GitHub over https with a token: push to the address itself (free of stored credentials) and give git the
    token helper for this one command, after clearing any other helper so a saved password cannot win. Anything
    else (ssh, another host, a folder, no token): a plain push to origin, with the user's own git setup.
    """
    if with_token and _on_github(remote):
        return ["-c", "credential.helper=", "-c", "credential.https://github.com.helper=" + TOKEN_HELPER,
                "push", remote, "HEAD:refs/heads/%s" % branch]
    return ["push", "origin", "HEAD:refs/heads/%s" % branch]


def _github_identity(token: str) -> tuple[str, str] | None:
    """(name, noreply email) of the token's GitHub account, used as the commit author."""
    request = urllib.request.Request("https://api.github.com/user",
                                     headers={"Authorization": "Bearer " + token, "Accept": "application/vnd.github+json"})
    try:
        with urllib.request.urlopen(request, timeout=30) as resp:
            user = json.load(resp)
    except Exception:
        return None
    return user.get("name") or user["login"], "%s+%s@users.noreply.github.com" % (user["id"], user["login"])


def save_work(message: str, branch: str | None = None, repo_dir: str | None = None) -> str:
    """Commit everything you changed in your course repository and push it to GitHub.

    Run this before closing Colab: files there are deleted when the session ends.
    That includes the work/ folder, where notebooks save the choices later notebooks
    read (recsys.config.work_dir); it is committed with your code.
    Data, caches and .env are never committed (see .gitignore). The token comes
    from GITHUB_TOKEN and is used for this push only; it is never saved in the
    repository's settings or printed. Returns the commit id.

    Notebooks you opened in Colab are not files in this repository: save those
    with File -> Save a copy in GitHub.
    """
    load_env()
    root = Path(repo_dir) if repo_dir else (repo_root(Path.cwd()) or repo_root())
    if root is None or not (root / ".git").exists():
        raise FileNotFoundError("No course repository found; run the setup cell first (see docs/setup.md).")
    token = os.environ.get("GITHUB_TOKEN")
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}

    def git(*args):
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, env=env)

    if not git("config", "user.email").stdout.strip():
        name, email = os.environ.get("GIT_AUTHOR_NAME"), os.environ.get("GIT_AUTHOR_EMAIL")
        if not (name and email) and token:
            name, email = _github_identity(token) or (name, email)
        git("config", "user.name", name or "AIE520 learner")
        git("config", "user.email", email or "learner@users.noreply.github.com")

    git("add", "-A")
    if git("diff", "--cached", "--quiet").returncode == 0:           # exit code 0: nothing is staged
        print("Nothing new to commit; pushing anything not yet on GitHub.")
    else:
        commit = git("commit", "-m", message)
        if commit.returncode != 0:
            raise RuntimeError("git commit failed: " + _redact(commit.stdout + commit.stderr, token).strip()[-500:])

    branch = branch or git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    remote = _without_credentials(git("remote", "get-url", "origin").stdout.strip())
    push = git(*_push_arguments(remote, branch, with_token=bool(token)))
    if push.returncode != 0:
        raise RuntimeError("git push failed: " + _redact(push.stdout + push.stderr, token).strip()[-500:])
    sha = git("rev-parse", "--short", "HEAD").stdout.strip()
    print("Saved: commit %s pushed to %s (branch %s)" % (sha, remote if _on_github(remote) else "origin", branch))
    return sha


# ----------------------------------------------------------------------------- reloading

def reload_course() -> None:
    """Make the next `from recsys... import ...` load your latest saved code.

    check() does this for you. Use it if you edit files in src/recsys/ and want to try
    them without running a check or restarting (Colab's IPython can't autoreload).
    Objects you already created keep their old code, so create them again afterwards.
    """
    for name in [n for n in sys.modules if n == "recsys" or n.startswith("recsys.")]:
        del sys.modules[name]
