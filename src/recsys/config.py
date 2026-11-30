"""Course-wide settings and where the data lives.

The settings ship inside the package (recsys/course.yaml), so they work the same
whether the course is cloned locally or installed from GitHub in Colab.

Data is looked up in this order:
    1. the RECSYS_DATA environment variable, if set
    2. <repo>/data when running from a clone of the course repository
    3. ./data in the current working directory (e.g. /content/data in Colab)

Which dataset ("lab" or "demo") is used when a call doesn't say: the one chosen
by recsys.env.setup(), stored in the RECSYS_VARIANT environment variable.
"""
import os
import tomllib
from functools import lru_cache
from pathlib import Path

import yaml

PACKAGE_CONFIG = Path(__file__).with_name("course.yaml")
VARIANTS = ("lab", "demo")


def _is_course_project(pyproject: Path) -> bool:
    """True when this pyproject.toml declares the project named "recsys"."""
    try:
        return tomllib.loads(pyproject.read_text()).get("project", {}).get("name") == "recsys"
    except (OSError, tomllib.TOMLDecodeError):
        return False


def repo_root(start: Path | None = None) -> Path | None:
    """The course repository root (a folder whose pyproject.toml names the recsys package), or None."""
    here = (start or Path(__file__)).resolve()
    for folder in [here, *here.parents]:
        pyproject = folder / "pyproject.toml"
        if pyproject.exists() and _is_course_project(pyproject):
            return folder
    return None


@lru_cache(maxsize=None)
def load_config(path: str | None = None) -> dict:
    return yaml.safe_load(Path(path or PACKAGE_CONFIG).read_text())


def data_root() -> Path:
    if os.environ.get("RECSYS_DATA"):
        return Path(os.environ["RECSYS_DATA"]).expanduser().resolve()
    root = repo_root()
    return (root / "data") if root else (Path.cwd() / "data")


def active_variant() -> str:
    """The dataset this session uses: set by recsys.env.setup(variant), or RECSYS_VARIANT; default 'lab'."""
    return os.environ.get("RECSYS_VARIANT") or "lab"


def variant_dir(variant: str | None = None, cfg: dict | None = None) -> Path:
    """Folder holding one data variant: 'lab' (graded work) or 'demo' (code-along videos).
    With no variant given, uses the session's active variant (see active_variant)."""
    cfg = cfg or load_config()
    variant = variant or active_variant()
    if variant not in cfg["data"]["variants"]:
        raise ValueError("variant must be one of %s" % sorted(cfg["data"]["variants"]))
    return data_root() / cfg["data"]["variants"][variant]


def data_path(name: str, cfg: dict | None = None, variant: str | None = None) -> Path:
    """Path of a data file named in the config, e.g. data_path("ratings", variant="demo")."""
    cfg = cfg or load_config()
    return variant_dir(variant, cfg) / cfg["data"][name]


def cache_dir(cfg: dict | None = None) -> Path:
    """Where results that can be computed again are kept (inside the data folder): saved models, candidate
    tables, embeddings and LLM attributes you computed. Created if it does not exist yet.

    In Colab this folder is deleted when the session ends, like the rest of the data folder. Anything a later
    notebook cannot do without belongs in work_dir() instead."""
    cfg = cfg or load_config()
    folder = data_root() / cfg["content"]["cache_dir"]
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def work_dir() -> Path:
    """Where the small files that a notebook saves for later notebooks, and for your grader, are kept: the
    `work/` folder of your course repository. work/README.md lists them.

    The files are small and hold no course data, so `recsys.env.save_work()` commits them with your code. A new
    Colab session clones your repository again and so gets them back; the data folder and its cache do not
    survive a session. Created if it does not exist yet. The RECSYS_WORK environment variable overrides the
    location; outside a clone of the repository it is ./work."""
    if os.environ.get("RECSYS_WORK"):
        folder = Path(os.environ["RECSYS_WORK"]).expanduser().resolve()
    else:
        folder = (repo_root() or Path.cwd()) / "work"
    folder.mkdir(parents=True, exist_ok=True)
    return folder
