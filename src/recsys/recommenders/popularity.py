"""Popularity baseline (M1 Video 6) and the fallback for users with no history."""
from collections.abc import Iterable

import pandas as pd

from recsys.config import load_config


def seen_items(train: pd.DataFrame) -> dict[int, set[int]]:
    """Every item each user rated in the training data, liked or not."""
    return train.groupby("userId")["movieId"].apply(set).to_dict()


def top_k_unseen(ranked: list[int], seen: set[int], k: int) -> list[int]:
    """The first k items of a ranked list that the user has not already rated."""
    out = []
    for item in ranked:
        if item not in seen:
            out.append(item)
            if len(out) == k:
                break
    return out


class PopularityRecommender:
    """Rank eligible items by the number of positives they received in training."""

    name = "popularity"

    def __init__(self, min_rating: float | None = None):
        self.min_rating = min_rating if min_rating is not None else load_config()["positive"]["min_rating"]

    def fit(self, train: pd.DataFrame, items: pd.DataFrame) -> "PopularityRecommender":
        # BEGIN SOLUTION m1
        #
        # WHAT YOU ARE GIVEN
        #   train  A pandas DataFrame of ratings: the training period only (for validation, the P1 part
        #          that temporal_split returns). One row per rating, with the columns
        #              userId (int), movieId (int), rating (float), timestamp (int, Unix seconds).
        #          The example used below:
        #              userId  movieId  rating
        #                   1       10     5.0
        #                   1       20     2.0
        #                   2       10     4.0
        #                   2       30     5.0
        #                   3       10     4.0
        #                   3       20     4.0
        #                   3       40     1.0
        #   items  A pandas DataFrame with one row per eligible movie, as eligible_items() returns it.
        #          Only its movieId column is used here. In the example it holds the movies 10, 20, 30,
        #          40 and 50. Movie 50 has no rating in `train`: it is a cold movie.
        #   self.min_rating  A float, 4.0 in the course: a rating of at least this is a like.
        #
        # WHAT IS ALREADY WRITTEN FOR YOU
        #   seen_items(train), defined above in this file. It returns a dict that maps each user to the
        #   set of movies they rated, whatever the rating. For the example:
        #       {1: {10, 20}, 2: {10, 30}, 3: {10, 20, 40}}
        #   The line `return self` below this block is also written: fit() returns the recommender.
        #
        # WHAT YOU SET
        #   fit() does not return a value of its own. It stores two things on `self`, and recommend()
        #   reads them later:
        #       self.ranked  A list of every eligible movieId, the most liked first. Movies with no
        #                    like in `train` come last, in increasing order of movieId.
        #                    For the example: [10, 20, 30, 40, 50] or [10, 30, 20, 40, 50].
        #                    Movie 10 has three likes; 20 and 30 have one each, so either may come
        #                    second; 40 (rated 1.0) and 50 (never rated) have none.
        #       self.seen    The dict that seen_items(train) returns.
        #
        # STEPS
        #   Step 1. Keep the rows of `train` that are likes of eligible movies, in a variable named
        #           `likes`. A row qualifies when both hold:
        #               train["rating"] >= self.min_rating
        #               train["movieId"].isin(items["movieId"])
        #           Combine the two masks with &.
        #   Step 2. Count the likes of each movie: counts = likes["movieId"].value_counts().
        #           `counts` is a Series whose index holds movieIds, the most liked first.
        #   Step 3. Collect the eligible movies that got no like, in a fixed order:
        #           rest = sorted(set(items["movieId"]) - set(counts.index)).
        #   Step 4. Put the two together: self.ranked = list(counts.index) + rest.
        #   Step 5. Store who has seen what: self.seen = seen_items(train).
        #
        # CHECK YOURSELF
        #   Run check("popularity") in 06_popularity. It fits the example above and checks that the
        #   most liked movie comes first, and that a movie left out of `items` is never recommended.
        #
        raise NotImplementedError("PopularityRecommender.fit is yours to write (src/recsys/recommenders/popularity.py). Module 1, 06_popularity teaches it; write it there, then run check('popularity').")
        # END SOLUTION m1
        return self

    def recommend(self, users: Iterable[int], k: int) -> dict[int, list[int]]:
        # BEGIN SOLUTION m1
        #
        # WHAT YOU ARE GIVEN
        #   users  The user ids to make lists for: a list, or anything you can loop over once.
        #          It may contain users who are not in the training data at all (new users).
        #   k      An int: how many movies each list holds. The course uses 10.
        #   self.ranked, self.seen  What fit() stored: every eligible movieId, the most liked first,
        #          and a dict that maps each user to the set of movies they have rated.
        #          In the example of fit(): self.ranked = [10, 20, 30, 40, 50] and
        #          self.seen = {1: {10, 20}, 2: {10, 30}, 3: {10, 20, 40}}.
        #
        # WHAT IS ALREADY WRITTEN FOR YOU
        #   top_k_unseen(ranked, seen, k), defined above in this file. It walks down `ranked`, skips
        #   every movie in the set `seen`, and returns the first k that remain, as a list.
        #       top_k_unseen([10, 20, 30, 40, 50], {10, 20}, 2)  ->  [30, 40]
        #
        # WHAT YOU RETURN
        #   A dict named `recs` that maps each user id to that user's list of k movieIds, best first.
        #   For the example, recommend([1, 99], k=2) returns
        #       recs = {1: [30, 40],     user 1 has rated 10 and 20, so both are skipped
        #               99: [10, 20]}    user 99 is new: nothing to skip, so the top of the order
        #
        # STEPS
        #   Step 1. Start with an empty dict: recs = {}
        #   Step 2. Loop over `users`. For each user, look up what they have seen:
        #           seen = self.seen.get(user, set()). A new user is not in self.seen, and .get
        #           then gives the empty set, so nothing is skipped for them.
        #   Step 3. Still inside the loop, store the list: recs[user] = top_k_unseen(self.ranked, seen, k).
        #   Step 4. After the loop, return recs.
        #
        # CHECK YOURSELF
        #   Run check("popularity") in 06_popularity. It checks that a user never gets a movie they
        #   have rated, liked or not, that a new user gets the most liked movie first, and that every
        #   list has k movies.
        #
        raise NotImplementedError("PopularityRecommender.recommend is yours to write (src/recsys/recommenders/popularity.py). Module 1, 06_popularity teaches it; write it there, then run check('popularity').")
        # END SOLUTION m1
