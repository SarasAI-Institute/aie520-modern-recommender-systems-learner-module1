"""Load course data, check it against the data contract (docs/data_contract.md),
and download it when it is missing.

Two variants share one catalog and one set of periods:
    lab   graded work (15,000 users)
    demo  code-along videos (a disjoint set of users), so video output never
          matches lab answers
Loaders use the session's active variant unless told otherwise: after
recsys.env.setup("demo"), load_ratings() returns demo ratings.
"""
import hashlib
import json
import os
import shutil
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd
import yaml

from recsys.config import active_variant, data_path, data_root, load_config, variant_dir

LEARNER_FILES = ("ratings", "items", "items_enriched", "item_attributes")
# Shipped beside the tables but not required: without it, Catalog.load() runs the encoder (see recsys.features).
ARRAY_FILES = ("item_embeddings",)
CONTRACT = "DATA_CONTRACT.md"   # copy of docs/data_contract.md shipped with the data
MANIFEST = "manifest.json"
COLUMNS_FILE = Path(__file__).with_name("data_columns.yaml")


def data_dictionary() -> dict[str, list[dict]]:
    """Every column of every learner table, in the order the columns appear in the file, by the table's name in
    course.yaml (one entry per name in LEARNER_FILES). Each column is a dict with its `name`, `type` and `meaning`
    (and `use` for some). Read from data_columns.yaml, the one place they are written; the column tables of
    docs/data_contract.md are made from the same file."""
    return yaml.safe_load(COLUMNS_FILE.read_text())


def data_columns() -> dict[str, list[str]]:
    """The column names of every learner table, in file order: data_dictionary() without the descriptions."""
    return {table: [column["name"] for column in columns] for table, columns in data_dictionary().items()}


ITEMS_COLUMNS = data_columns()["items"]
# The types pandas reads ratings.csv with. Its names are the `ratings` entry of data_columns.yaml (a test checks it).
RATINGS_COLUMNS = {"userId": "int64", "movieId": "int64", "rating": "float64", "timestamp": "int64"}


def load_ratings(cfg: dict | None = None, variant: str | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    ratings = pd.read_csv(data_path("ratings", cfg, variant), dtype=RATINGS_COLUMNS)
    validate_ratings(ratings)
    return ratings


def load_items(cfg: dict | None = None, variant: str | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    items = pd.read_csv(data_path("items", cfg, variant),
                        dtype={"imdbId": str, "tmdbId": "Int64", "title_year": "Int64"}, parse_dates=["first_rated"])
    validate_items(items)
    return items


def validate_ratings(ratings: pd.DataFrame) -> None:
    missing = set(RATINGS_COLUMNS) - set(ratings.columns)
    if missing:
        raise ValueError("ratings is missing columns: %s" % sorted(missing))
    if ratings.duplicated(["userId", "movieId"]).any():
        raise ValueError("ratings has more than one row for a (userId, movieId) pair")
    if not ratings.rating.between(0.5, 5.0).all():
        raise ValueError("ratings outside 0.5-5.0")


def validate_items(items: pd.DataFrame) -> None:
    missing = set(ITEMS_COLUMNS) - set(items.columns)
    if missing:
        raise ValueError("items is missing columns: %s" % sorted(missing))
    if items.movieId.duplicated().any():
        raise ValueError("items has duplicate movieIds")
    if items.first_rated.isna().any():
        raise ValueError("every item needs a first_rated date (used for catalog eligibility)")


# ----------------------------------------------------------------------------- download

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def has_data(variant: str | None = None, cfg: dict | None = None) -> bool:
    cfg = cfg or load_config()
    return all(data_path(name, cfg, variant).exists() for name in LEARNER_FILES)


def _release_asset(url: str) -> tuple[str, str, str, str] | None:
    """(owner, repository, tag, file name) of a GitHub release download address, or None for any other address.

    Such an address is https://github.com/<owner>/<repository>/releases/download/<tag>/<file name>.
    """
    address = urlsplit(url)
    path = address.path.split("/")[1:]                   # the path starts with "/"
    if (address.scheme == "https" and address.hostname == "github.com" and len(path) == 6 and all(path)
            and path[2:4] == ["releases", "download"]):
        return path[0], path[1], path[4], path[5]
    return None


def _github_asset_request(url: str, token: str) -> urllib.request.Request:
    """Private release assets must be fetched through the GitHub API with a token."""
    asset_address = _release_asset(url)
    if asset_address is None:
        return urllib.request.Request(url, headers={"Authorization": "Bearer " + token})
    owner, repo, tag, name = asset_address
    api = "https://api.github.com/repos/%s/%s/releases/tags/%s" % (owner, repo, tag)
    headers = {"Authorization": "Bearer " + token, "Accept": "application/vnd.github+json"}
    with urllib.request.urlopen(urllib.request.Request(api, headers=headers), timeout=60) as resp:
        assets = json.load(resp)["assets"]
    asset = next((a for a in assets if a["name"] == name), None)
    if asset is None:
        raise FileNotFoundError("release %s has no asset named %s" % (tag, name))
    return urllib.request.Request(asset["url"], headers={"Authorization": "Bearer " + token,
                                                          "Accept": "application/octet-stream"})


def _fetch(source: str, dest: Path, token: str | None) -> None:
    if Path(source).expanduser().exists():
        shutil.copyfile(Path(source).expanduser(), dest)
        return
    try:
        request = _github_asset_request(source, token) if token else urllib.request.Request(source)
        with urllib.request.urlopen(request, timeout=300) as resp, open(dest, "wb") as out:
            shutil.copyfileobj(resp, out)
    except urllib.error.HTTPError as e:
        if e.code in (401, 403, 404) and "github.com" in source:
            hint = ("set GITHUB_TOKEN (in .env, or Colab Secrets) to a token that can read the course repository"
                    if not token else
                    "check that your GITHUB_TOKEN can read the course repository and has not expired")
            raise PermissionError("Could not download the course data (HTTP %d): %s. See docs/setup.md."
                                  % (e.code, hint)) from None
        raise


def _safe_extract(archive: Path, target: Path) -> list[str]:
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        for m in members:
            if m.name.startswith("/") or ".." in Path(m.name).parts or not (m.isfile() or m.isdir()):
                raise ValueError("refusing to extract unsafe archive member %r" % m.name)
        tar.extractall(target)
    return [m.name for m in members if m.isfile()]


def download(variant: str | None = None, source: str | None = None, token: str | None = None,
             cfg: dict | None = None) -> Path:
    """Download and unpack one data variant into the data root.

    source: a URL or a local .tar.gz path; defaults to the course release asset in
            course.yaml. For a private repository, pass a GitHub token (or set
            GITHUB_TOKEN).
    Every file is checked against the archive's manifest.json before use.
    """
    cfg = cfg or load_config()
    variant = variant or active_variant()
    version = cfg["data"]["version"]
    source = source or cfg["data"]["release_url"].format(version=version, variant=variant)
    token = token or os.environ.get("GITHUB_TOKEN")
    root = data_root()
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        archive = Path(tmp) / "data.tar.gz"
        print("Downloading %s data from %s ..." % (variant, source))
        _fetch(source, archive, token)
        extracted = Path(tmp) / "x"
        _safe_extract(archive, extracted)
        folder = extracted / cfg["data"]["variants"][variant]
        manifest = json.loads((folder / MANIFEST).read_text())
        for name, expected in manifest["files"].items():
            if sha256(folder / name) != expected:
                raise ValueError("checksum mismatch for %s: the download is corrupt, try again" % name)
        target = variant_dir(variant, cfg)
        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(folder), str(target))
    print("Data ready in %s (version %s)" % (target, manifest.get("version", "?")))
    return target


def ensure_data(variant: str | None = None, source: str | None = None, token: str | None = None,
                cfg: dict | None = None) -> Path:
    """Download a variant only if its files are missing. Safe to call at the top of every notebook."""
    cfg = cfg or load_config()
    if has_data(variant, cfg):
        return variant_dir(variant, cfg)
    return download(variant, source, token, cfg)
