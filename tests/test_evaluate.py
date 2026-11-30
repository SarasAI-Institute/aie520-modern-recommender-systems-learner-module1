"""The evaluator must pass the hand-worked example from M1 Video 10 (learners write it in Video 11)."""
import math

import pandas as pd
import pytest

from recsys.evaluate import (catalog_coverage, evaluate, ndcg_at_k, positives_by_user,
                             precision_at_k, recall_at_k)

# Five recommended items; the user's relevant items are A, C and F (F was never recommended).
RECS = ["A", "B", "C", "D", "E"]
RELEVANT = {"A", "C", "F"}


def test_hand_worked_example():
    assert precision_at_k(RECS, RELEVANT, 5) == pytest.approx(2 / 5)
    assert recall_at_k(RECS, RELEVANT, 5) == pytest.approx(2 / 3)
    dcg = 1 / math.log2(2) + 1 / math.log2(4)                    # hits at positions 1 and 3
    ideal = 1 / math.log2(2) + 1 / math.log2(3) + 1 / math.log2(4)  # 3 relevant items, best order
    assert ndcg_at_k(RECS, RELEVANT, 5) == pytest.approx(dcg / ideal)
    assert ndcg_at_k(RECS, RELEVANT, 5) == pytest.approx(0.7039, abs=1e-4)


def test_revised_list_from_video_10():
    """Video 10's second list: B and C change places, so the same two hits sit at positions 1 and 2."""
    revised = ["A", "C", "B", "D", "E"]
    assert precision_at_k(revised, RELEVANT, 5) == pytest.approx(2 / 5)   # the same five movies
    assert recall_at_k(revised, RELEVANT, 5) == pytest.approx(2 / 3)
    assert ndcg_at_k(revised, RELEVANT, 5) == pytest.approx(0.7654, abs=1e-4)
    assert ndcg_at_k(revised, RELEVANT, 5) > ndcg_at_k(RECS, RELEVANT, 5)


def test_ndcg_rewards_earlier_hits():
    assert ndcg_at_k(["A", "C", "B"], {"A", "C"}, 3) == pytest.approx(1.0)
    assert ndcg_at_k(["B", "A", "C"], {"A", "C"}, 3) < 1.0


def test_short_list_and_no_relevant():
    assert precision_at_k(["A"], {"A"}, 10) == pytest.approx(0.1)  # K is the denominator
    assert recall_at_k(["A"], set(), 10) == 0.0
    assert ndcg_at_k(["A"], set(), 10) == 0.0


def test_evaluate_averages_over_users_with_positives():
    relevant = {1: {"A"}, 2: {"B"}, 3: set()}
    recs = {1: ["A", "X"], 3: ["A"]}             # user 2 got nothing -> scores zero
    result = evaluate(recs, relevant, k=2, catalog_size=4)
    assert result["users"] == 2
    assert result["precision@2"] == pytest.approx((0.5 + 0.0) / 2)
    assert result["recall@2"] == pytest.approx((1.0 + 0.0) / 2)
    assert result["coverage@2"] == pytest.approx(2 / 4)       # A and X shown


def test_positives_by_user():
    window = pd.DataFrame({"userId": [1, 1, 2], "movieId": [10, 11, 10], "rating": [4.0, 3.5, 5.0]})
    assert positives_by_user(window, 4.0) == {1: {10}, 2: {10}}


def test_catalog_coverage_respects_k():
    assert catalog_coverage({1: ["A", "B", "C"]}, catalog_size=3, k=2) == pytest.approx(2 / 3)
