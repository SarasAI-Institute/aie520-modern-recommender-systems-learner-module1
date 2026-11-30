"""Evaluation setups on the course data (skipped when the data is not built)."""
import pandas as pd
import pytest

from recsys.config import data_path, load_config
from recsys.experiment import evaluate_recommender, make_setup
from recsys.recommenders import PopularityRecommender

pytestmark = pytest.mark.skipif(not data_path("ratings", variant="lab").exists(), reason="course data not built")


@pytest.fixture(scope="module")
def data():
    from recsys.data import load_items, load_ratings
    return load_ratings(variant="lab"), load_items(variant="lab")


def test_setups_respect_time(data):
    ratings, items = data
    for stage in ("validation", "test"):
        s = make_setup(ratings, items, stage)
        assert s.train.timestamp.max() < s.window.timestamp.min()
        assert (s.items.first_rated < pd.to_datetime(s.window.timestamp.max(), unit="s") + pd.Timedelta(days=1)).all()


def test_segments_are_reported_and_consistent(data):
    ratings, items = data
    r = evaluate_recommender(PopularityRecommender(), make_setup(ratings, items, "validation"))
    buckets = ["users_history_0", "users_history_1-19", "users_history_20-99", "users_history_100+"]
    assert sum(r[b] for b in buckets) == r["users"]
    assert r["users_history_0"] == r["users_new"]
    shares = [r["share_of_recs_%s" % s] for s in ("head_items", "long_tail_items", "cold_items")]
    assert sum(shares) == pytest.approx(1.0)
    assert r["recall@10_long_tail_items"] == 0.0 and r["share_of_recs_head_items"] > 0.99
