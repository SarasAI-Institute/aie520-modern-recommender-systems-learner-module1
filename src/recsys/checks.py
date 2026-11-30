"""Run the course checks from a notebook.

    from recsys.checks import check
    check("splits")        # True when every check passes

Each check runs the tests for the functions you write in one video, against the
code currently saved in src/recsys/, and prints a short pass/fail summary. It then
reloads the course code, so later cells that import from recsys use your latest
version (this works even where IPython's autoreload doesn't, e.g. in Colab).

Two more calls tie passing to moving on:

    from recsys.checks import finish, needs
    finish("splits")                  # last cell of a notebook: run its checks; if all pass, record it and push
    needs("splits")                   # top of a later notebook: read that record (no tests are run)

The record is work/progress.json in your repository (recsys.config.work_dir).
"""
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
from xml.etree import ElementTree

from recsys.config import load_config, repo_root, work_dir

# Some of the course's libraries bring their own OpenMP runtime; a test run that loads more than one of
# them needs both settings to stay stable on macOS (docs/setup.md). The tests are tiny, so one thread is fine.
NATIVE_ENV = {"OMP_NUM_THREADS": "1", "KMP_DUPLICATE_LIB_OK": "TRUE"}

# name -> (test files, pytest -k selection, what you write)
CHECKS = {
    "splits": (["tests/test_splits.py"], None,
               "src/recsys/splits.py: temporal_split, eligible_items"),
    "popularity": (["tests/test_recommenders.py"], "popularity",
                   "src/recsys/recommenders/popularity.py: PopularityRecommender.fit, .recommend"),
    "enrich": (["tests/test_enrich.py", "tests/test_text.py"], None,
               "src/recsys/enrich.py: validate; src/recsys/text.py: item_text"),
    "content": (["tests/test_recommenders.py"], "content or profile",
                "src/recsys/recommenders/content.py: ContentRecommender._profile_items, ._profiles"),
    "evaluate": (["tests/test_evaluate.py"], None,
                 "src/recsys/evaluate.py: positives_by_user, precision_at_k, recall_at_k, ndcg_at_k, catalog_coverage"),
}

# The notebooks with functions you write, in the order each module teaches them, and the checks each one ends with.
NOTEBOOKS = {
    "Module 1": [("05_time_split", ("splits",)), ("06_popularity", ("popularity",)), ("08_enrich_embed", ("enrich",)),
                 ("09_seed_item", ("content",)), ("11_compare", ("evaluate",))],
}


def where(name: str) -> tuple[str, str]:
    """(module, notebook) that teaches a check, e.g. where("splits") == ("Module 1", "05_time_split")."""
    for module, notebooks in NOTEBOOKS.items():
        for notebook, names in notebooks:
            if name in names:
                return module, notebook
    raise ValueError("unknown check %r; choose one of %s" % (name, ", ".join(CHECKS)))


def earlier(module: str, notebook: str) -> tuple[str, ...]:
    """The checks of `module` taught before `notebook` (which need not teach one itself), in order."""
    names = []
    for other, checks in NOTEBOOKS[module]:
        if other >= notebook:                     # notebook names start with their two-digit number
            break
        names.extend(checks)
    return tuple(names)


def check(name: str) -> bool:
    """Run one named check and print the result. Returns True when everything passes."""
    if name not in CHECKS:
        raise ValueError("unknown check %r; choose one of %s" % (name, ", ".join(CHECKS)))
    root = repo_root()
    if root is None:
        raise FileNotFoundError("checks need your course repository; run the setup cell first (docs/setup.md)")
    files, select, you_write = CHECKS[name]
    with tempfile.TemporaryDirectory() as folder:
        report = Path(folder) / "report.xml"         # pytest's own results file (JUnit XML), read below
        cmd = [sys.executable, "-m", "pytest", "-q", "--no-header", "--color=no", "-p", "no:cacheprovider",
               "--junitxml=%s" % report, *files]
        if select:
            cmd += ["-k", select]
        result = subprocess.run(cmd, cwd=root, capture_output=True, text=True, env={**os.environ, **NATIVE_ENV})
        results = read_report(report) if report.exists() else None
    from recsys.env import reload_course
    reload_course()   # later cells re-import and get the code you just checked

    if results is None:                              # pytest could not run at all: show what it said, as it is
        print("FAIL  %s: the tests could not be run" % name)
        print((result.stdout + result.stderr).strip()[-800:])
        return False
    passed = sum(test.outcome == "passed" for test in results.tests)
    broken = [test for test in results.tests if test.outcome in ("failed", "error")]
    summary = "%d passed" % passed + (", %d failed" % len(broken) if broken else "") + " in %.2fs" % results.seconds
    if result.returncode == 0 and not broken:
        print("PASS  %s: %s" % (name, summary))
        return True
    print("FAIL  %s: %s" % (name, summary))
    print("      You write: %s" % you_write)
    if any(test.message.startswith("NotImplementedError") for test in broken):
        print("      Some of these functions are not implemented yet (they still raise NotImplementedError).")
    for test in broken:
        print("      x %s%s" % (test.name, (": " + test.message[:160]) if test.message else ""))
        if test.outcome == "error":                  # the file could not even be loaded: show pytest's own words
            for line in test.details.strip().splitlines()[-6:]:
                print("          " + line)
    return False


@dataclass
class Outcome:
    name: str                                        # the test function's name
    outcome: str                                     # "passed", "failed", "error" or "skipped"
    message: str                                     # the failure's first line, e.g. "AssertionError: ..."; "" if passed
    details: str = ""                                # what pytest wrote about a failure or error, in full


@dataclass
class Report:
    tests: list
    seconds: float


def read_report(path) -> Report:
    """The outcome of every test in a pytest JUnit XML report (written with --junitxml)."""
    suite = ElementTree.parse(path).getroot()
    suite = suite if suite.tag == "testsuite" else suite.find("testsuite")
    tests = []
    for case in suite.iter("testcase"):
        outcome, message, details = "passed", "", ""
        for tag in ("failure", "error", "skipped"):
            found = case.find(tag)
            if found is not None:
                outcome = "failed" if tag == "failure" else tag
                message = " ".join((found.get("message") or "").split())
                details = found.text or ""
                break
        tests.append(Outcome(case.get("name"), outcome, message, details))
    return Report(tests, float(suite.get("time", 0)))


# ----------------------------------------------------------------------------- pass, then push

def progress_path():
    return work_dir() / "progress.json"


def read_progress() -> dict:
    """The record finish() keeps: check name -> {"passed", "checked", "module", "notebook"}."""
    path = progress_path()
    try:
        return json.loads(path.read_text()) if path.exists() else {}
    except ValueError:
        return {}


def remote_repository(url: str) -> str | None:
    """The "owner/name" at the end of a git remote address, or None when the address has fewer than two parts.

    Handles https://host/owner/name(.git), the same with a user or token before the host,
    ssh://git@host/owner/name.git, and the short ssh form git@host:owner/name.git. The host is not looked at: it
    may be an alias from ~/.ssh/config, and the owner and the name are what identify a repository.
    """
    url = url.strip()
    if "://" in url:
        path = urlsplit(url).path
    else:                                               # git@host:owner/name.git, or a plain folder
        path = url.partition(":")[2] or url
    parts = [part for part in path.strip("/").removesuffix(".git").split("/") if part]
    return "/".join(parts[-2:]) if len(parts) >= 2 else None


def is_course_repository(root=None) -> bool:
    """True when this clone's origin is the course's own repository (reference solutions), not a learner's copy.
    The owner and the name must both match exactly (case aside): a copy with a longer name is a learner's."""
    root = root or repo_root()
    if root is None:
        return False
    url = subprocess.run(["git", "-C", str(root), "remote", "get-url", "origin"], capture_output=True, text=True).stdout
    origin = remote_repository(url)
    return origin is not None and origin.lower() == load_config()["course"]["repository"].lower()


def finish(*names: str, message: str | None = None) -> bool:
    """The last cell of a notebook: run its checks and, when every one passes, record it and push your work.
    With no check named (a notebook that has none), it only pushes.

    The result goes to work/progress.json in your repository, and save_work() pushes it with your code, so a
    new Colab session and your grader both see what has passed. If a check fails, nothing is pushed: fix the
    function and run the cell again. (To keep unfinished work before closing Colab, call save_work("...")
    yourself.) Returns True when every check passes.
    """
    places = {name: where(name) for name in names}                     # fails early on an unknown name
    if not names:                                                      # a notebook without a check: push only
        return _push(message or "Saved work")
    results = {name: check(name) for name in names}
    course = is_course_repository()                 # reference code: there is no learner progress to record
    if not course:
        record = read_progress()
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        for name, passed in results.items():
            module, notebook = places[name]
            record[name] = {"passed": passed, "checked": now, "module": module, "notebook": notebook}
        progress_path().write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")

    failing = [name for name, passed in results.items() if not passed]
    if failing:
        print("\nNot finished: %s still %s. Fix the function, save the file and run this cell again."
              % (", ".join(failing), "fails" if len(failing) == 1 else "fail"))
        print("Nothing was pushed. To keep unfinished work before closing Colab, run save_work(\"...\") yourself.")
        return False
    print("\nPassed: %s.%s" % (", ".join(names), "" if course else " Recorded in work/%s." % progress_path().name))
    return _push(message or "Passed %s: %s" % (places[names[0]][1], ", ".join(names)))


def _push(message: str) -> bool:
    """Push the learner's repository, unless this is the course's own. A failed push is reported, not raised."""
    if is_course_repository():
        print("Not pushed: this is the course's own repository, not your copy of it.")
        return True
    from recsys.env import save_work
    try:
        save_work(message)
    except Exception as error:                      # no token, no network: the pass still stands, the push does not
        print("The push did not go through: %s" % str(error)[:300])
        print("Your work is not on GitHub yet. Fix that (docs/setup.md), then run save_work(\"...\").")
    return True


def needs(*names: str) -> bool:
    """The top of a notebook that builds on earlier ones: say which of their checks have passed.

    Reads work/progress.json, which finish() writes; no tests are run. Returns True when every named check has
    a pass on record. It does not stop the notebook: a function that was never written stops it by itself, with
    an error naming the notebook to go back to.
    """
    places = {name: where(name) for name in names}
    if is_course_repository():
        print("This is the course's own repository, not your copy of it: no progress is recorded here.")
        return True
    record = read_progress()
    missing = [name for name in names if not record.get(name, {}).get("passed")]
    for name in names:
        if name not in missing:
            print("passed   %-10s %s, %s" % (name, places[name][1], record[name].get("checked", "")))
    for name in missing:
        print("NOT YET  %-10s finish %s first: its last cell runs check(%r) and records the pass" % (name, places[name][1], name))
    if missing:
        print("Later notebooks build on earlier ones, so finish those before you rely on this notebook's results.")
    return not missing

