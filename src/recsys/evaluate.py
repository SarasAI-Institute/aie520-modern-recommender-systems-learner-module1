"""The course evaluator: Precision@K, Recall@K, NDCG@K and catalog coverage.

Relevance is binary: a movie is relevant to a user if the user liked it in the
evaluation window.

You write five functions in Module 1, Video 11 (notebook 11_compare): positives_by_user,
precision_at_k, recall_at_k, ndcg_at_k and catalog_coverage. The last function, evaluate,
is provided: it calls yours for every user and averages the results.
"""
import math
from collections.abc import Mapping, Sequence

import pandas as pd


def positives_by_user(window: pd.DataFrame, min_rating: float) -> dict[int, set[int]]:
    """Relevant items per user: movies rated >= min_rating inside the evaluation window."""
    # BEGIN SOLUTION m1
    #
    # WHAT YOU ARE GIVEN
    #   window      A pandas DataFrame of ratings: only the rows made inside the evaluation window
    #               (for validation, the P2 part that temporal_split returns). One row per rating:
    #                   userId (int), movieId (int), rating (float), timestamp (int).
    #               The example used below:
    #                   userId  movieId  rating
    #                        1       10     4.0
    #                        1       11     3.5
    #                        2       10     5.0
    #   min_rating  A float, 4.0 in the course: a rating of at least this is a like.
    #
    # WHAT IS ALREADY WRITTEN FOR YOU
    #   Nothing you need to call. This function is the first step of the evaluator: its result is
    #   the `relevant` argument of evaluate(), at the bottom of this file.
    #
    # WHAT YOU RETURN
    #   A dict named `relevant` that maps each user id to the set of movies that user liked in the
    #   window. For the example:
    #       relevant = {1: {10}, 2: {10}}
    #   User 1's rating of 3.5 for movie 11 is not a like, so 11 is not in their set. A user with no
    #   like in the window does not appear in the dict at all.
    #
    # STEPS
    #   Step 1. Keep the rows that are likes, in a variable named `likes`:
    #           window[window["rating"] >= min_rating].
    #   Step 2. Group `likes` by user and collect each user's movieIds into a set:
    #           likes.groupby("userId")["movieId"].apply(set). The result is a Series indexed by userId.
    #   Step 3. Turn that Series into a dict with .to_dict(), name it `relevant`, and return it.
    #
    # CHECK YOURSELF
    #   Run check("evaluate") in 11_compare. It calls this function on the three rows above.
    #
    raise NotImplementedError("positives_by_user is yours to write (src/recsys/evaluate.py). Module 1, 11_compare teaches it; write it there, then run check('evaluate').")
    # END SOLUTION m1


def precision_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float:
    # BEGIN SOLUTION m1
    #
    # WHAT YOU ARE GIVEN
    #   recommended  One user's list, best first: a list of movie ids. It may be shorter than k.
    #                The example from Video 10: ["A", "B", "C", "D", "E"].
    #   relevant     The set of movies this user liked in the window. Example: {"A", "C", "F"}.
    #   k            An int: how many places of the list count. Example: 5.
    #
    # WHAT IS ALREADY WRITTEN FOR YOU
    #   Nothing you need to call. evaluate(), at the bottom of this file, calls this function once
    #   per user and averages the results.
    #
    # WHAT YOU RETURN
    #   A float named `precision`: the share of the k places that hold a relevant movie.
    #   For the example, A and C are hits, so precision = 2 / 5 = 0.4.
    #   Always divide by k, even when the list is shorter: the list ["A"] with relevant {"A"} and
    #   k = 10 scores 1 / 10 = 0.1, because nine places were left empty.
    #
    # STEPS
    #   Step 1. Take the first k movies of the list: top = recommended[:k].
    #   Step 2. Count how many of them are in `relevant`, and call the count `hits`.
    #           One way: hits = sum(item in relevant for item in top).
    #   Step 3. Compute precision = hits / k and return it.
    #
    # CHECK YOURSELF
    #   Run check("evaluate") in 11_compare. It expects 0.40 for the A to E list.
    #
    raise NotImplementedError("precision_at_k is yours to write (src/recsys/evaluate.py). Module 1, 11_compare teaches it; write it there, then run check('evaluate').")
    # END SOLUTION m1


def recall_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float:
    # BEGIN SOLUTION m1
    #
    # WHAT YOU ARE GIVEN
    #   recommended  One user's list, best first: a list of movie ids. It may be shorter than k.
    #                The example from Video 10: ["A", "B", "C", "D", "E"].
    #   relevant     The set of movies this user liked in the window. Example: {"A", "C", "F"}.
    #                It can be empty.
    #   k            An int: how many places of the list count. Example: 5.
    #
    # WHAT IS ALREADY WRITTEN FOR YOU
    #   Nothing you need to call. evaluate(), at the bottom of this file, calls this function once
    #   per user and averages the results.
    #
    # WHAT YOU RETURN
    #   A float named `recall`: the share of the user's liked movies that the first k places found.
    #   For the example, the list found A and C and missed F, so recall = 2 / 3 = 0.667.
    #   When `relevant` is empty there is nothing to find: return 0.0, and do not divide by zero.
    #
    # STEPS
    #   Step 1. If `relevant` is empty, return 0.0.
    #   Step 2. Take the first k movies of the list: top = recommended[:k].
    #   Step 3. Count how many of them are in `relevant`, and call the count `hits`.
    #   Step 4. Compute recall = hits / len(relevant) and return it.
    #           The count of hits is the same as in precision_at_k. Only the number you divide by changes.
    #
    # CHECK YOURSELF
    #   Run check("evaluate") in 11_compare. It expects 0.67 for the A to E list, and 0.0 for a user
    #   with no relevant movie.
    #
    raise NotImplementedError("recall_at_k is yours to write (src/recsys/evaluate.py). Module 1, 11_compare teaches it; write it there, then run check('evaluate').")
    # END SOLUTION m1


def ndcg_at_k(recommended: Sequence[int], relevant: set[int], k: int) -> float:
    """Binary NDCG: a hit at position i (0-based) is worth 1 / log2(i + 2)."""
    # BEGIN SOLUTION m1
    #
    # WHAT YOU ARE GIVEN
    #   recommended  One user's list, best first: a list of movie ids. It may be shorter than k.
    #                The example from Video 10: ["A", "B", "C", "D", "E"].
    #   relevant     The set of movies this user liked in the window. Example: {"A", "C", "F"}.
    #                It can be empty.
    #   k            An int: how many places of the list count. Example: 5.
    #
    # WHAT IS ALREADY WRITTEN FOR YOU
    #   `math` is imported at the top of this file: math.log2(x) is the logarithm in base 2.
    #
    # WHAT YOU RETURN
    #   A float named `ndcg`, between 0 and 1: the list's discounted score divided by the best score
    #   any list could have reached for this user.
    #   A hit is worth less the further down it sits. Python counts positions from 0, so a hit at
    #   position i is worth 1 / log2(i + 2):
    #       position i     0      1      2      3      4
    #       worth          1.000  0.631  0.500  0.431  0.387
    #   For the example, the hits are A (position 0) and C (position 2):
    #       dcg   = 1.000 + 0.500         = 1.500
    #       ideal = 1.000 + 0.631 + 0.500 = 2.131     the best list opens with all three liked movies
    #       ndcg  = 1.500 / 2.131         = 0.704
    #   When `relevant` is empty, `ideal` is 0: return 0.0, and do not divide by zero.
    #
    # STEPS
    #   Step 1. Compute `dcg`. Loop over the first k movies with their positions,
    #           for i, item in enumerate(recommended[:k]), and add 1 / math.log2(i + 2) for every
    #           item that is in `relevant`.
    #   Step 2. Compute `ideal`: the same sum for a list whose first places are all hits. Such a list
    #           has min(len(relevant), k) hits, at positions 0, 1, 2 and so on. So add
    #           1 / math.log2(i + 2) for i in range(min(len(relevant), k)).
    #   Step 3. If `ideal` is 0, return 0.0. Otherwise compute ndcg = dcg / ideal and return it.
    #
    # CHECK YOURSELF
    #   Run check("evaluate") in 11_compare. It expects 0.704 for the A to E list, and 0.765 after C
    #   moves up to the second place.
    #
    raise NotImplementedError("ndcg_at_k is yours to write (src/recsys/evaluate.py). Module 1, 11_compare teaches it; write it there, then run check('evaluate').")
    # END SOLUTION m1


def catalog_coverage(recommendations: Mapping[int, Sequence[int]], catalog_size: int, k: int) -> float:
    """Share of the eligible catalog that appears in at least one top-K list."""
    # BEGIN SOLUTION m1
    #
    # WHAT YOU ARE GIVEN
    #   recommendations  A dict that maps each user id to that user's list of movie ids, best first.
    #                    It is what a recommender's recommend() returns. Example:
    #                        {1: ["A", "B", "C"], 2: ["A", "D", "B"]}
    #   catalog_size     An int: the number of movies that could have been recommended (the size of
    #                    the eligible catalog). Example: 10.
    #   k                An int: how many places of each list count. Example: 2.
    #
    # WHAT IS ALREADY WRITTEN FOR YOU
    #   Nothing you need to call. evaluate(), at the bottom of this file, calls this function once,
    #   with every user's list, when it is given a catalog size.
    #
    # WHAT YOU RETURN
    #   A float named `coverage`: the share of the catalog that appears in the first k places of at
    #   least one list. For the example with k = 2, the lists show A and B to user 1, and A and D to
    #   user 2. That is three different movies (A, B, D), so coverage = 3 / 10 = 0.3.
    #   Movie C is in user 1's list at the third place, and k = 2 leaves it out.
    #   When catalog_size is 0, return 0.0, and do not divide by zero.
    #
    # STEPS
    #   Step 1. Start with an empty set named `shown`.
    #   Step 2. Loop over recommendations.values(). For each list, add its first k movies to `shown`:
    #           shown.update(recs[:k]). A set keeps each movie once, however many lists contain it.
    #   Step 3. If catalog_size is 0, return 0.0. Otherwise compute coverage = len(shown) / catalog_size
    #           and return it.
    #
    # CHECK YOURSELF
    #   Run check("evaluate") in 11_compare. It expects 2 / 3 for one list of three movies, a catalog
    #   of three and k = 2.
    #
    raise NotImplementedError("catalog_coverage is yours to write (src/recsys/evaluate.py). Module 1, 11_compare teaches it; write it there, then run check('evaluate').")
    # END SOLUTION m1


def evaluate(recommendations: Mapping[int, Sequence[int]], relevant: Mapping[int, set[int]],
             k: int, catalog_size: int | None = None) -> dict[str, float]:
    """Average the metrics over every user with at least one relevant item.

    A user with relevant items but no recommendations scores zero; users with
    no relevant items are not evaluated.
    """
    users = [u for u, rel in relevant.items() if rel]
    scores = {"precision": 0.0, "recall": 0.0, "ndcg": 0.0}
    for u in users:
        recs = list(recommendations.get(u, []))
        scores["precision"] += precision_at_k(recs, relevant[u], k)
        scores["recall"] += recall_at_k(recs, relevant[u], k)
        scores["ndcg"] += ndcg_at_k(recs, relevant[u], k)
    result = {"%s@%d" % (name, k): total / len(users) if users else 0.0 for name, total in scores.items()}
    result["users"] = len(users)
    if catalog_size is not None:
        result["coverage@%d" % k] = catalog_coverage(recommendations, catalog_size, k)
    return result
