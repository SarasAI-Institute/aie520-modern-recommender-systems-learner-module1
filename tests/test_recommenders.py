"""Popularity and content recommenders on toy data."""
import numpy as np
import pandas as pd

from recsys.recommenders import ContentRecommender, PopularityRecommender

ITEMS = pd.DataFrame({"movieId": [1, 2, 3, 4, 5]})
TRAIN = pd.DataFrame({
    "userId":    [1, 1, 2, 2, 3, 3, 3],
    "movieId":   [1, 2, 1, 3, 1, 2, 4],
    "rating":    [5, 2, 4, 5, 4, 4, 1.0],
    "timestamp": [1, 2, 1, 2, 1, 2, 3],
})


def test_popularity_counts_positives_and_skips_seen():
    rec = PopularityRecommender(min_rating=4).fit(TRAIN, ITEMS)
    assert rec.ranked[:3] == [1, 2, 3] or rec.ranked[:3] == [1, 3, 2]   # 1 has 3 positives
    recs = rec.recommend([1, 99], k=2)
    assert 1 not in recs[1] and 2 not in recs[1]       # user 1 rated both, liked or not
    assert recs[99][0] == 1                             # a new user gets the most popular item
    assert all(len(r) == 2 for r in recs.values())


def test_popularity_ignores_ineligible_items():
    rec = PopularityRecommender(min_rating=4).fit(TRAIN, ITEMS[ITEMS.movieId != 1])
    assert 1 not in rec.recommend([99], k=5)[99]


def identity_encoder(texts):
    # One-hot on the first word, so similarity is "same first word".
    vocab = {w: i for i, w in enumerate(sorted({t.split()[0] for t in texts}))}
    m = np.zeros((len(texts), len(vocab)))
    for i, t in enumerate(texts):
        m[i, vocab[t.split()[0]]] = 1
    return m


TEXTS = pd.Series({1: "space a", 2: "space b", 3: "love c", 4: "love d", 5: ""})


def test_content_recommends_similar_unseen_items():
    rec = ContentRecommender(TEXTS, identity_encoder, profile_size=5, min_rating=4).fit(TRAIN, ITEMS)
    # user 2 liked 1 (space) and 3 (love): candidates are 2 and 4; 5 has no usable text
    recs = rec.recommend([2], k=2)[2]
    assert set(recs) == {2, 4}


def test_content_never_uses_unusable_text_and_falls_back_for_new_users():
    rec = ContentRecommender(TEXTS, identity_encoder, profile_size=5, min_rating=4).fit(TRAIN, ITEMS)
    assert 5 not in rec.row
    assert rec.recommend([99], k=1)[99] == [1]          # no history -> popularity


def test_profile_uses_most_recent_positives():
    rec = ContentRecommender(TEXTS, identity_encoder, profile_size=1, min_rating=4).fit(TRAIN, ITEMS)
    assert rec.profile_items[3] == [2]                  # user 3's latest positive
