"""Data root resolution and download/verification, using local archives (no network)."""
import hashlib
import io
import json
import tarfile

import pytest

from recsys import config
from recsys.data import download, ensure_data, has_data

CFG = {"data": {"variants": {"lab": "course_subset", "demo": "demo_subset"}, "version": "test",
                "release_url": "unused", "ratings": "ratings.csv", "items": "items.csv",
                "items_enriched": "items_enriched.csv", "item_attributes": "item_attributes.csv"}}
FILES = {"ratings.csv": b"userId,movieId,rating,timestamp\n1,1,4.0,1\n",
         "items.csv": b"movieId,title\n1,Toy Story (1995)\n",
         "items_enriched.csv": b"movieId,overview\n1,Toys.\n",
         "item_attributes.csv": b"movieId,text\n1,Mood: whimsical.\n"}


def make_archive(path, folder="course_subset", files=FILES, manifest_files=None, extra=None):
    manifest = {"version": "test", "files": {k: hashlib.sha256(v).hexdigest() for k, v in (manifest_files or files).items()}}
    with tarfile.open(path, "w:gz") as tar:
        for name, data in {**files, "manifest.json": json.dumps(manifest).encode(), **(extra or {})}.items():
            info = tarfile.TarInfo(name if name.startswith(("/", "..")) else "%s/%s" % (folder, name))
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


@pytest.fixture
def data_home(tmp_path, monkeypatch):
    monkeypatch.setenv("RECSYS_DATA", str(tmp_path / "data"))
    return tmp_path / "data"


def test_data_root_prefers_env_var(data_home):
    assert config.data_root() == data_home.resolve()


def test_data_root_falls_back_to_cwd_outside_repo(tmp_path, monkeypatch):
    monkeypatch.delenv("RECSYS_DATA", raising=False)
    monkeypatch.setattr(config, "repo_root", lambda: None)   # e.g. installed from GitHub in Colab
    monkeypatch.chdir(tmp_path)
    assert config.data_root() == tmp_path / "data"


def test_cache_folder_exists_as_soon_as_it_is_asked_for(data_home):
    """Code writes straight into it (saved models, candidate tables) in a session where nothing else has
    created it: the data ships its embeddings, so no encoder cache makes the folder."""
    assert not data_home.exists()
    folder = config.cache_dir()
    assert folder == data_home.resolve() / "cache" and folder.is_dir()
    (folder / "anything.json").write_text("{}")


def test_work_folder_is_in_the_repository_not_the_data_folder(data_home, tmp_path, monkeypatch):
    """Choices a later notebook needs must survive a Colab session, so they sit beside the code that
    save_work() pushes, never inside the data folder, which is deleted with the session."""
    monkeypatch.delenv("RECSYS_WORK", raising=False)
    monkeypatch.setattr(config, "repo_root", lambda: tmp_path / "course")
    folder = config.work_dir()
    assert folder == tmp_path / "course" / "work" and folder.is_dir()
    assert data_home.resolve() not in folder.parents
    (folder / "m2_tuned_params_lab.json").write_text("{}")


def test_work_folder_outside_a_clone_and_with_an_override(tmp_path, monkeypatch):
    monkeypatch.delenv("RECSYS_WORK", raising=False)
    monkeypatch.setattr(config, "repo_root", lambda: None)
    monkeypatch.chdir(tmp_path)
    assert config.work_dir() == tmp_path / "work"
    monkeypatch.setenv("RECSYS_WORK", str(tmp_path / "elsewhere"))
    assert config.work_dir() == (tmp_path / "elsewhere").resolve() and config.work_dir().is_dir()


def test_download_from_local_archive(tmp_path, data_home):
    archive = make_archive(tmp_path / "lab.tar.gz")
    target = download("lab", source=str(archive), cfg=CFG)
    assert target == data_home / "course_subset"
    assert (target / "ratings.csv").read_bytes() == FILES["ratings.csv"]
    assert has_data("lab", CFG)


def test_ensure_data_skips_download_when_present(tmp_path, data_home):
    download("lab", source=str(make_archive(tmp_path / "lab.tar.gz")), cfg=CFG)
    assert ensure_data("lab", source="/does/not/exist.tar.gz", cfg=CFG) == data_home / "course_subset"


def test_corrupt_file_is_rejected(tmp_path, data_home):
    bad = dict(FILES, **{"ratings.csv": b"tampered\n"})
    archive = make_archive(tmp_path / "bad.tar.gz", files=bad, manifest_files=FILES)
    with pytest.raises(ValueError, match="checksum mismatch"):
        download("lab", source=str(archive), cfg=CFG)
    assert not has_data("lab", CFG)


def test_unsafe_archive_paths_are_rejected(tmp_path, data_home):
    archive = make_archive(tmp_path / "evil.tar.gz", extra={"../escape.txt": b"x"})
    with pytest.raises(ValueError, match="unsafe"):
        download("lab", source=str(archive), cfg=CFG)


@pytest.mark.parametrize("token, expected", [(None, "set GITHUB_TOKEN"), ("expired", "has not expired")])
def test_private_release_errors_explain_the_token(monkeypatch, data_home, token, expected):
    import urllib.error
    import urllib.request

    from recsys import data

    def deny(*args, **kwargs):
        raise urllib.error.HTTPError("https://github.com/x", 404, "Not Found", {}, None)

    monkeypatch.setattr(urllib.request, "urlopen", deny)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    url = "https://github.com/org/repo/releases/download/data-test/aie520-data-test-lab.tar.gz"
    with pytest.raises(PermissionError, match=expected):
        data.download("lab", source=url, token=token, cfg=CFG)


def test_a_release_download_address_is_taken_apart():
    from recsys import data

    url = "https://github.com/org/repo/releases/download/data-2026.11.1/aie520-data-2026.11.1-demo.tar.gz"
    assert data._release_asset(url) == ("org", "repo", "data-2026.11.1", "aie520-data-2026.11.1-demo.tar.gz")
    for other in ["https://gitlab.com/org/repo/releases/download/data-1/file.tar.gz",       # another host
                  "http://github.com/org/repo/releases/download/data-1/file.tar.gz",        # not https
                  "https://github.com/org/repo/releases/tag/data-1",                        # a release page
                  "https://github.com/org/repo/releases/download/data-1",                   # no file name
                  "https://github.com/org/repo/releases/download/data-1/folder/file.gz",    # one part too many
                  "https://example.com/file.tar.gz", "/tmp/local/file.tar.gz"]:
        assert data._release_asset(other) is None
