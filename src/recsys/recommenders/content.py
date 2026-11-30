"""Content-based recommender (M1 Videos 7-9).

Items are represented by vectors of their own text (TF-IDF or pretrained
embeddings). A user's profile is the mean vector of their most recent
positives in the training data; candidates are scored by cosine similarity.
Users without a profile, or with too few usable slots, fall back to popularity.
Items without usable text are never content candidates.
"""
from collections.abc import Callable, Iterable

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize

from recsys.config import load_config
from recsys.recommenders.popularity import PopularityRecommender, seen_items, top_k_unseen

BATCH = 512


class ContentRecommender:
    """
    texts:   item text indexed by movieId (see recsys.text.item_text); items with
             no entry or an empty string are treated as having unusable text.
    encoder: callable(list[str]) -> matrix with one row per text. Called once in
             fit() on the eligible items, so a TF-IDF encoder only sees the
             catalog available at the cutoff.
    """

    def __init__(self, texts: pd.Series, encoder: Callable, name: str = "content",
                 profile_size: int | None = None, min_rating: float | None = None, fallback=None):
        cfg = load_config()
        self.texts = texts
        self.encoder = encoder
        self.name = name
        self.profile_size = profile_size or cfg["content"]["profile_size"]
        self.min_rating = min_rating if min_rating is not None else cfg["positive"]["min_rating"]
        self.fallback = fallback or PopularityRecommender(self.min_rating)

    def fit(self, train: pd.DataFrame, items: pd.DataFrame) -> "ContentRecommender":
        self.fallback.fit(train, items)
        usable = [m for m in items["movieId"] if isinstance(self.texts.get(m), str) and self.texts.get(m)]
        self.item_ids = np.array(usable)
        self.row = {m: i for i, m in enumerate(self.item_ids)}
        self.vectors = normalize(self.encoder([self.texts[m] for m in usable]))
        self.seen = seen_items(train)
        self.profile_items = self._profile_items(train)
        return self

    def _profile_items(self, train: pd.DataFrame) -> dict[int, list[int]]:
        """Each user's most recent positives that have a usable item vector."""
        # BEGIN SOLUTION m1
        #
        # WHAT YOU ARE GIVEN
        #   train  A pandas DataFrame of ratings: the training period only. One row per rating:
        #              userId (int), movieId (int), rating (float), timestamp (int, Unix seconds).
        #          The example used below:
        #              userId  movieId  rating  timestamp
        #                   7       10     5.0        100
        #                   7       20     4.0        200
        #                   7       30     4.5        300
        #                   7       40     2.0        400
        #                   8       50     4.0        150
        #   self.min_rating    A float, 4.0 in the course: a rating of at least this is a like.
        #   self.profile_size  An int: how many of a user's most recent likes make their profile.
        #                      20 in the course; 2 in the example.
        #   self.row           A dict that fit() has already filled: it maps every movie that has a
        #                      vector to its row number in self.vectors. A movie without usable text is
        #                      not in it. In the example: {10: 0, 20: 1, 30: 2, 40: 3}. Movie 50 has no
        #                      usable text, so it is missing.
        #
        # WHAT IS ALREADY WRITTEN FOR YOU
        #   fit(), above, calls this function once and stores the result as self.profile_items.
        #   You do not call anything else here.
        #
        # WHAT YOU RETURN
        #   A dict named `profile_items` that maps each user id to a list of movieIds: that user's most
        #   recent likes that have a vector, at most self.profile_size of them, the oldest first.
        #   For the example:
        #       profile_items = {7: [20, 30]}
        #   User 7 liked 10, 20 and 30, and the two most recent are 20 and 30. Movie 40 is more recent
        #   but rated 2.0, so it is not a like. User 8's only like is movie 50, which has no vector, so
        #   user 8 has no profile and is not in the dict.
        #
        # STEPS
        #   Step 1. Keep the rows of `train` that are likes of movies with a vector, in a variable named
        #           `likes`. A row qualifies when both hold:
        #               train["rating"] >= self.min_rating
        #               train["movieId"].isin(self.row)
        #   Step 2. Sort `likes` by time, oldest first: likes = likes.sort_values("timestamp").
        #   Step 3. Keep each user's last self.profile_size rows:
        #           likes = likes.groupby("userId").tail(self.profile_size).
        #   Step 4. Collect each user's movieIds into a list:
        #           likes.groupby("userId")["movieId"].apply(list). The result is a Series indexed by userId.
        #   Step 5. Turn that Series into a dict with .to_dict(), name it `profile_items`, and return it.
        #
        # CHECK YOURSELF
        #   Run check("content") in 09_seed_item. With a profile size of 1, it expects a user's single
        #   most recent like.
        #
        raise NotImplementedError("ContentRecommender._profile_items is yours to write (src/recsys/recommenders/content.py). Module 1, 09_seed_item teaches it; write it there, then run check('content').")
        # END SOLUTION m1

    def _profiles(self, users: list[int]):
        """One mean vector per user, in the same row space as self.vectors."""
        # BEGIN SOLUTION m1
        #
        # WHAT YOU ARE GIVEN
        #   users  A list of user ids. Every one of them has a profile: recommend(), below, only passes
        #          the users that are in self.profile_items. Example: [7, 9].
        #   self.profile_items  The dict that _profile_items() returned: each user's profile movies.
        #                       Example: {7: [20, 30], 9: [10]}.
        #   self.row       A dict that maps a movieId to its row number in self.vectors.
        #                  Example: {10: 0, 20: 1, 30: 2, 40: 3}.
        #   self.item_ids  A NumPy array of the movieIds that have a vector, in row order.
        #                  len(self.item_ids) is the number of rows of self.vectors. Example: 4.
        #   self.vectors   A matrix with one row per movie that has a vector, and one column per
        #                  coordinate. Every row has length 1. With TF-IDF it is a SciPy sparse matrix;
        #                  with embeddings it is a NumPy array. Your code must work for both.
        #
        # WHAT IS ALREADY WRITTEN FOR YOU
        #   Three imports at the top of this file:
        #       np         NumPy
        #       sparse     scipy.sparse; sparse.csr_matrix builds a sparse matrix
        #       normalize  from scikit-learn; normalize(M) scales every row of M to length 1
        #   recommend(), below, calls this function and then scores every movie for every user with
        #   one matrix product: scores = self._profiles(batch) @ self.vectors.T.
        #
        # WHAT YOU RETURN
        #   A matrix named `profiles` with one row per user, in the order of `users`, and the same
        #   number of columns as self.vectors. Row i points in the direction of the average of the
        #   vectors of user i's profile movies.
        #   Only the direction matters, not the length: recommend() ranks movies by cosine, and scaling
        #   a user's row by a positive number does not change that user's ranking.
        #
        #   The trick is to write "average these rows of self.vectors" as one matrix product. Build a
        #   matrix named `weights` with one row per user and one column per movie, holding a 1 where the
        #   movie is in the user's profile. For the example (users 7 and 9, four movies):
        #                  movie row   0  1  2  3
        #       weights =  user 7    [ 0  1  1  0 ]      profile movies 20 and 30 are rows 1 and 2
        #                  user 9    [ 1  0  0  0 ]      profile movie 10 is row 0
        #   Then weights @ self.vectors adds up each user's profile vectors: row 0 of the result is
        #   vectors[1] + vectors[2], and row 1 is vectors[0]. A sum points the same way as the average.
        #
        # STEPS
        #   Step 1. Collect the positions of the 1s in two lists, rows = [] and cols = [].
        #           Loop over the users with their positions: for i, user in enumerate(users).
        #           For every movie in self.profile_items[user], append i to `rows` and
        #           self.row[movie] to `cols`.
        #   Step 2. Build the sparse matrix:
        #           weights = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)),
        #                                       shape=(len(users), len(self.item_ids)))
        #           The first argument holds the values (all 1), then where they go.
        #   Step 3. Scale each user's row of weights to length 1, so that a user with twenty profile
        #           movies does not get larger scores than a user with two: normalize(weights).
        #   Step 4. Multiply by the movie vectors and return the result:
        #           profiles = normalize(weights) @ self.vectors
        #
        # CHECK YOURSELF
        #   Run check("content") in 09_seed_item. It builds five movies whose vectors say "space" or
        #   "love", and a user who liked one of each: that user must be recommended the two movies
        #   they have not seen, one of each kind.
        #
        raise NotImplementedError("ContentRecommender._profiles is yours to write (src/recsys/recommenders/content.py). Module 1, 09_seed_item teaches it; write it there, then run check('content').")
        # END SOLUTION m1

    def recommend(self, users: Iterable[int], k: int) -> dict[int, list[int]]:
        users = list(users)
        with_profile = [u for u in users if self.profile_items.get(u)]
        recs = self.fallback.recommend([u for u in users if not self.profile_items.get(u)], k)
        for start in range(0, len(with_profile), BATCH):
            batch = with_profile[start:start + BATCH]
            scores = self._profiles(batch) @ self.vectors.T
            scores = scores.toarray() if sparse.issparse(scores) else np.asarray(scores)
            # Look a little deeper than k so already-seen items can be skipped.
            depth = min(len(self.item_ids), k + 200)
            top = np.argpartition(-scores, depth - 1, axis=1)[:, :depth]
            for i, u in enumerate(batch):
                order = top[i][np.argsort(-scores[i, top[i]])]
                ranked = list(self.item_ids[order])
                picked = top_k_unseen(ranked, self.seen.get(u, set()), k)
                if len(picked) < k:   # heavy raters can exhaust the window: top up from popularity
                    extra = self.fallback.recommend([u], k)[u]
                    picked += [m for m in extra if m not in picked][: k - len(picked)]
                recs[u] = picked
        return recs
