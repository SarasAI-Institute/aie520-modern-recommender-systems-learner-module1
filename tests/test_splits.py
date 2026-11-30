"""Time splits must never let a row cross a period boundary."""
import pandas as pd
import pytest

from recsys.config import data_path, data_root, load_config
from recsys.splits import eligible_items, period_bounds, temporal_split

CFG = {"periods": {"P1": "2019-01-01", "P2": "2022-01-01", "P3": "2022-10-01"}}
ts = lambda day: int(pd.Timestamp(day).timestamp())


def test_period_bounds_are_contiguous():
    b = period_bounds(CFG)
    assert b["P1"][1] == b["P2"][0] and b["P2"][1] == b["P3"][0]


def test_temporal_split_boundaries():
    ratings = pd.DataFrame({
        "userId": [1, 1, 1, 1, 1],
        "movieId": [1, 2, 3, 4, 5],
        "rating": [4.0] * 5,
        "timestamp": [ts("2018-12-31 23:59:59"),   # before P1 -> dropped
                      ts("2019-01-01"),            # first second of P1
                      ts("2021-12-31 23:59:59"),   # last second of P1
                      ts("2022-01-01"),            # first second of P2
                      ts("2023-05-01")],           # P3
    })
    parts = temporal_split(ratings, CFG)
    assert parts["P1"].movieId.tolist() == [2, 3]
    assert parts["P2"].movieId.tolist() == [4]
    assert parts["P3"].movieId.tolist() == [5]
    assert sum(len(p) for p in parts.values()) == 4


def test_eligible_items_admits_cold_items_only_from_arrival():
    items = pd.DataFrame({"movieId": [1, 2, 3],
                          "first_rated": pd.to_datetime(["2015-06-01", "2022-03-01", "2023-02-01"])})
    b = period_bounds(CFG, end=pd.Timestamp("2023-10-14"))
    assert eligible_items(items, b["P1"][1]).movieId.tolist() == [1]          # training catalog
    assert eligible_items(items, b["P2"][1]).movieId.tolist() == [1, 2]       # validation: P2 arrival is cold
    assert eligible_items(items, b["P3"][1]).movieId.tolist() == [1, 2, 3]    # test


