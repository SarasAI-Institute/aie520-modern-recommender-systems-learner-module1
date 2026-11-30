"""Session dataset choice and save_work(), with a local bare repository as the remote (no network)."""
import subprocess

import pytest

from recsys import config, env


def test_active_variant_defaults_to_lab(monkeypatch):
    monkeypatch.delenv("RECSYS_VARIANT", raising=False)
    assert config.active_variant() == "lab"
    assert config.variant_dir().name == "course_subset"


def test_setup_choice_applies_to_every_loader(monkeypatch, tmp_path):
    monkeypatch.setenv("RECSYS_DATA", str(tmp_path))
    monkeypatch.setenv("RECSYS_VARIANT", "lab")   # recorded, so the change setup() makes is undone afterwards
    monkeypatch.setattr(env, "load_env", lambda: None)
    monkeypatch.setattr("recsys.data.ensure_data", lambda variant, source=None: None)
    env.setup("demo")
    assert config.active_variant() == "demo"
    assert config.data_path("ratings").parent.name == "demo_subset"
    assert config.data_path("ratings", variant="lab").parent.name == "course_subset"   # explicit wins
    assert env.describe()["dataset"] == "demo"


def run(*args, cwd):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


@pytest.fixture
def course_repo(tmp_path, monkeypatch):
    """A learner clone of a tiny course repo, with a bare repo standing in for GitHub."""
    remote = tmp_path / "remote.git"
    run("init", "--bare", "-q", "-b", "main", str(remote), cwd=tmp_path)
    clone = tmp_path / "course"
    run("clone", "-q", str(remote), str(clone), cwd=tmp_path)
    (clone / "pyproject.toml").write_text('[project]\nname = "recsys"\n')
    (clone / ".gitignore").write_text("data/\n.env\n")
    run("config", "user.name", "Test Learner", cwd=clone)
    run("config", "user.email", "learner@example.com", cwd=clone)
    run("add", "-A", cwd=clone)
    run("commit", "-q", "-m", "start", cwd=clone)
    run("push", "-q", "origin", "HEAD:main", cwd=clone)
    monkeypatch.setattr(env, "load_env", lambda: None)
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_secret123")
    return clone, remote


def test_save_work_commits_and_pushes(course_repo, capsys):
    clone, remote = course_repo
    (clone / "popularity.py").write_text("def fit(): ...\n")
    (clone / "data").mkdir()
    (clone / "data" / "ratings.csv").write_text("big file\n")
    (clone / ".env").write_text("GITHUB_TOKEN=ghp_secret123\n")
    sha = env.save_work("Module 1: popularity", repo_dir=str(clone))

    pushed = run("log", "-1", "--format=%s", "main", cwd=remote).strip()
    files = run("ls-tree", "-r", "--name-only", "main", cwd=remote).split()
    assert pushed == "Module 1: popularity" and sha
    assert "popularity.py" in files
    assert "data/ratings.csv" not in files and ".env" not in files       # ignored, never pushed
    out = capsys.readouterr().out
    assert "ghp_secret123" not in out
    assert "ghp_secret123" not in (clone / ".git" / "config").read_text()


def test_choices_in_work_come_back_in_a_new_session(course_repo, tmp_path, monkeypatch):
    """Colab: a choice saved in work/ is pushed by save_work() and is there again after a fresh clone, while
    the same file left in the data folder's cache is gone."""
    clone, remote = course_repo
    monkeypatch.delenv("RECSYS_WORK", raising=False)
    monkeypatch.setattr(config, "repo_root", lambda: clone)
    monkeypatch.setenv("RECSYS_DATA", str(clone / "data"))
    (config.work_dir() / "a_choice_lab.json").write_text('{"max_depth": 4}')
    (config.cache_dir() / "a_choice_lab.json").write_text('{"max_depth": 4}')
    env.save_work("Saved a choice", repo_dir=str(clone))

    session_two = tmp_path / "session_two"                        # what the next session's setup cell clones
    run("clone", "-q", "-b", "main", str(remote), str(session_two), cwd=tmp_path)
    assert (session_two / "work" / "a_choice_lab.json").read_text() == '{"max_depth": 4}'
    assert not (session_two / "data").exists()


def test_save_work_with_nothing_new(course_repo, capsys):
    clone, _ = course_repo
    env.save_work("no changes", repo_dir=str(clone))
    assert "Nothing new to commit" in capsys.readouterr().out


def test_save_work_needs_a_repository(tmp_path):
    with pytest.raises(FileNotFoundError, match="setup cell"):
        env.save_work("x", repo_dir=str(tmp_path))


def test_the_repository_is_found_by_its_project_name_however_it_is_written(tmp_path):
    folder, project = tmp_path.resolve(), tmp_path / "pyproject.toml"
    for text in ['[project]\nname = "recsys"\n', '[project]\nname="recsys"\n', "[project]\nname = 'recsys'\n"]:
        project.write_text(text)
        assert config.repo_root(tmp_path) == folder
        assert config.repo_root(tmp_path / "src" / "recsys") == folder              # found from inside it too
    for text in ['[project]\nname = "recsys-tools"\n', '[tool.x]\nnote = "name = \\"recsys\\""\n', "not toml ["]:
        project.write_text(text)
        assert config.repo_root(tmp_path) != folder


def test_stored_credentials_are_removed_from_an_address():
    clean = "https://github.com/someone/my-aie520.git"
    assert env._without_credentials("https://x-access-token:ghp_old@github.com/someone/my-aie520.git") == clean
    assert env._without_credentials("https://someone@github.com/someone/my-aie520.git") == clean
    assert env._without_credentials(clean) == clean
    for untouched in ["git@github.com:someone/my-aie520.git", "/tmp/remote.git"]:
        assert env._without_credentials(untouched) == untouched


def test_the_token_is_never_part_of_the_push_command():
    github = "https://github.com/someone/my-aie520.git"
    args = env._push_arguments(github, "main", with_token=True)
    assert args[-3:] == ["push", github, "HEAD:refs/heads/main"]
    assert "credential.https://github.com.helper=" + env.TOKEN_HELPER in args      # for github.com only
    assert "ghp_" not in " ".join(args) and "$GITHUB_TOKEN" in env.TOKEN_HELPER    # read from the environment
    plain = ["push", "origin", "HEAD:refs/heads/main"]
    assert env._push_arguments(github, "main", with_token=False) == plain
    for other in ["https://gitlab.com/someone/my-aie520.git", "git@github.com:someone/my-aie520.git",
                  "http://github.com/someone/my-aie520.git", "/tmp/remote.git"]:
        assert env._push_arguments(other, "main", with_token=True) == plain         # the token is not offered


def test_git_gets_the_token_from_the_helper_for_github_only(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_secret123")
    monkeypatch.setenv("GIT_TERMINAL_PROMPT", "0")
    helper = env._push_arguments("https://github.com/someone/my-aie520.git", "main", with_token=True)[:4]

    def ask(host):
        return subprocess.run(["git", *helper, "credential", "fill"], input="protocol=https\nhost=%s\n\n" % host,
                              cwd=tmp_path, capture_output=True, text=True)

    answer = ask("github.com").stdout
    assert "username=x-access-token" in answer and "password=ghp_secret123" in answer
    assert "ghp_secret123" not in ask("gitlab.com").stdout


def test_redact_hides_token():
    assert env._redact("fatal: https://x-access-token:ghp_abc@github.com", "ghp_abc") == \
        "fatal: https://x-access-token:[token]@github.com"


def test_reload_course_gives_fresh_modules(tmp_path, monkeypatch):
    import importlib
    import sys

    pkg = tmp_path / "recsys"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "toy.py").write_text("def answer():\n    return 1\n")
    saved = {n: m for n, m in sys.modules.items() if n == "recsys" or n.startswith("recsys.")}
    try:
        for n in saved:
            del sys.modules[n]
        monkeypatch.syspath_prepend(str(tmp_path))
        monkeypatch.setattr(sys, "dont_write_bytecode", True)   # same-second, same-size edit: skip cached bytecode
        importlib.invalidate_caches()
        from recsys.toy import answer
        assert answer() == 1
        (pkg / "toy.py").write_text("def answer():\n    return 2\n")   # the learner edits and saves
        env.reload_course()
        importlib.invalidate_caches()
        from recsys.toy import answer
        assert answer() == 2
    finally:
        for n in [n for n in sys.modules if n == "recsys" or n.startswith("recsys.")]:
            del sys.modules[n]
        sys.modules.update(saved)
