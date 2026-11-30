"""Self-checks for the practice notebooks (theory videos; not graded).

    from recsys.practice import check_answer
    check_answer("m1.10.precision", my_precision)          # prints whether it matches

Each key names a notebook exercise. Where the answer depends on the data, the
notebook passes what the reference needs (e.g. ratings=ratings); the reference is
computed here, so the check cell doesn't print the answer next to the question.
"""
import math

import numpy as np
import pandas as pd

from recsys.config import load_config

TOLERANCE = 1e-3


def _ndcg(recs, relevant, k):
    dcg = sum(1 / math.log2(i + 2) for i, m in enumerate(recs[:k]) if m in relevant)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal if ideal else 0.0


def _period_of(day, cfg=None):
    cfg = cfg or load_config()
    starts = sorted((pd.Timestamp(v), k) for k, v in cfg["periods"].items())
    current = None
    for start, name in starts:
        if pd.Timestamp(day) >= start:
            current = name
    return current


def _cosine(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))




# key -> (what is checked, reference(**data))
REFERENCE = {
    # Module 1, Video 4
    "m1.04.grid_fill": ("share of the user × movie grid that has a rating",
                        lambda ratings, items: len(ratings) / (ratings.userId.nunique() * len(items))),
    "m1.04.like_share": ("share of ratings that are likes",
                         lambda ratings: float((ratings.rating >= load_config()["positive"]["min_rating"]).mean())),
    "m1.04.period": ("period of 15 March 2022", lambda: _period_of("2022-03-15")),
    "m1.04.never_rated": ("movies rated by the end of P1 that the user never rated in P1",
                          lambda user_p1, catalog_p1: len(set(catalog_p1) - set(user_p1.movieId))),
    # Module 1, Video 7
    "m1.07.cosine": ("cosine between the two genre vectors", lambda a, b: _cosine(a, b)),
    "m1.07.closest": ("the movie closest to Toy Story by genres",
                      lambda matrix, titles, anchor: titles[int(np.argmax(
                          [(_cosine(matrix[anchor], row) if i != anchor else -2) for i, row in enumerate(matrix)]))]),
    "m1.07.tfidf_cosine": ("TF-IDF cosine between the two overviews", lambda a, b: _cosine(a, b)),
    # Module 1, Video 10
    "m1.10.precision": ("Precision@5 for the A-E list", lambda: 2 / 5),
    "m1.10.recall": ("Recall@5 for the A-E list", lambda: 2 / 3),
    "m1.10.ndcg": ("NDCG@5 for the A-E list", lambda: _ndcg(list("ABCDE"), {"A", "C", "F"}, 5)),
    "m1.10.ndcg_swapped": ("NDCG@5 with C moved to position 2", lambda: _ndcg(list("ACBDE"), {"A", "C", "F"}, 5)),
    "m1.10.user_precision": ("Precision@10 of the popularity list for this user",
                             lambda recs, liked: sum(m in liked for m in recs[:10]) / 10),
    "m1.10.user_ndcg": ("NDCG@10 of the popularity list for this user",
                        lambda recs, liked: _ndcg(list(recs), set(liked), 10)),
    # Module 1, Video 12
    "m1.12.coverage": ("catalog coverage of these top-10 lists",
                       lambda recs, catalog_size: len({m for r in recs.values() for m in r[:10]}) / catalog_size),
    "m1.12.head_share": ("share of recommended slots taken by head movies",
                         lambda recs, head: float(np.mean([m in head for r in recs.values() for m in r[:10]]))),
}


def _same(got, expected, tolerance) -> bool:
    if isinstance(expected, (tuple, list)):
        return isinstance(got, (tuple, list)) and len(got) == len(expected) and all(
            _same(g, e, tolerance) for g, e in zip(got, expected))
    if isinstance(expected, (int, float, np.floating, np.integer)) and not isinstance(expected, bool):
        try:
            return abs(float(got) - float(expected)) <= tolerance * max(1.0, abs(float(expected)))
        except (TypeError, ValueError):
            return False
    return str(got).strip().lower() == str(expected).strip().lower()


def check_answer(key: str, got, tolerance: float = TOLERANCE, **data) -> bool:
    """Print whether `got` matches the reference answer for exercise `key`. Returns True on a match."""
    what, reference = REFERENCE[key]
    if got is None or got is Ellipsis:
        print("○  %s: not answered yet. Fill in the cell above, then run this one again." % what)
        return False
    if _same(got, reference(**data), tolerance):
        print("✓  %s: %s. That's right." % (what, got))
        return True
    print("✗  %s: you have %s, which isn't it yet. Re-read the formula above and try again." % (what, got))
    return False
