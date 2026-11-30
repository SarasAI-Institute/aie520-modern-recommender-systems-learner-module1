"""Toy data shared by the tests: a few movies and users around one window of time.

A prediction made on WINDOW_START = 2022-01-01 may use what happened before CUTOFF = 2021-07-01;
the six months between the two dates are the window it is judged on.
"""
import os

# Some of the course's libraries bring their own OpenMP runtime. A test run that loads more than one of
# them needs both settings to stay stable on macOS; they must be set before any of them is imported.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

WINDOW_START = pd.Timestamp("2022-01-01")
CUTOFF = pd.Timestamp("2021-07-01")
LONG = "A story with enough words to count as usable text for the course embedding and the content features."


def ts(day: str) -> int:
    return int(pd.Timestamp(day).timestamp())


@pytest.fixture(autouse=True)
def work_in_a_temporary_folder(tmp_path, monkeypatch):
    """No test may write a choice into the repository's own work/ folder (recsys.config.work_dir)."""
    monkeypatch.setenv("RECSYS_WORK", str(tmp_path / "work"))


@pytest.fixture
def toy_items():
    return pd.DataFrame({
        "movieId": [1, 2, 3, 4, 5, 6, 7],
        "title": ["Heat (1995)", "Up (2009)", "Alien (1979)", "Clue (1985)", "Big (1988)", "Late (2021)", "Future (2022)"],
        "genres": ["Crime|Thriller", "Animation|Comedy", "Horror|Sci-Fi", "Comedy|Crime", "Comedy", "Drama", "Drama"],
        "title_year": [1995, 2009, 1979, 1985, 1988, 2021, 2022],
        # 6 arrives inside the label window; 7 only after it, so it may never be a negative there
        "first_rated": pd.to_datetime(["2000-01-01"] * 5 + ["2021-11-01", "2022-03-01"]),
    })


@pytest.fixture
def toy_enriched():
    return pd.DataFrame({
        "movieId": [1, 2, 3, 4, 5, 6, 7],
        "tmdb_genres": ["Crime|Thriller", "Animation", "Horror", "Comedy", "Comedy", "Drama", "Drama"],
        "overview": [LONG + " Heist.", LONG + " Balloons.", LONG + " Space.", LONG + " Mansion.", "Too short.",
                     LONG + " Late.", LONG + " Future."],
        "runtime": ["170", "96", "", "94", "0", "100", "110"],        # 3 missing, 5 zero: both unknown
        "original_language": ["en", "en", "en", "", "fr", "en", "en"],
    })


def fake_encoder(texts):
    """Deterministic 3-d unit vectors, so tests need no model download."""
    v = np.array([[len(t) % 7 + 1, len(t) % 5 + 1, len(t) % 3 + 1] for t in texts], dtype=float)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


@pytest.fixture
def toy_ratings():
    rows = [
        # before the cutoff: history
        (1, 1, 5.0, "2021-02-01"), (1, 2, 2.0, "2021-03-01"), (2, 1, 4.0, "2021-03-01"), (2, 3, 4.5, "2021-04-01"),
        (3, 2, 4.0, "2021-05-01"), (3, 4, 3.0, "2021-06-15"),
        # inside the label window
        (1, 3, 4.0, "2021-08-01"), (1, 4, 1.5, "2021-09-01"), (2, 2, 5.0, "2021-08-15"), (2, 6, 2.0, "2021-12-01"),
        (3, 1, 4.5, "2021-10-01"), (4, 5, 4.0, "2021-11-01"),
        # after the window: must never be used
        (1, 5, 5.0, "2022-02-01"), (4, 7, 5.0, "2022-04-01"),
    ]
    return pd.DataFrame([(u, m, r, ts(d)) for u, m, r, d in rows], columns=["userId", "movieId", "rating", "timestamp"])
