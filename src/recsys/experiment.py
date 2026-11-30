"""Evaluation setups shared by every module.

A setup fixes what a recommender may learn from and what it is judged on:
    validation: fit on P1, evaluate on P2 (tune here)
    test:       refit on P1+P2, evaluate once on P3
The eligible catalog is every item available before the evaluation window
ends, so items arriving during the window are the cold items. Every model is
judged on every evaluated user.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from recsys.config import load_config
from recsys.evaluate import evaluate, positives_by_user
from recsys.splits import eligible_items, period_bounds, temporal_split


@dataclass
class EvalSetup:
    name: str
    train: pd.DataFrame          # ratings the recommender may fit on
    window: pd.DataFrame         # ratings in the evaluation window
    items: pd.DataFrame          # eligible catalog for this evaluation
    window_start: pd.Timestamp


def make_setup(ratings: pd.DataFrame, items: pd.DataFrame, stage: str, cfg: dict | None = None) -> EvalSetup:
    """Build the validation or test setup from the course periods."""
    cfg = cfg or load_config()
    end = pd.to_datetime(ratings["timestamp"].max(), unit="s") + pd.Timedelta(seconds=1)
    bounds = period_bounds(cfg, end=end)
    parts = temporal_split(ratings, cfg)
    if stage == "validation":
        train, window, eval_period = parts["P1"], parts["P2"], "P2"
    elif stage == "test":
        train, window, eval_period = pd.concat([parts["P1"], parts["P2"]]), parts["P3"], "P3"
    else:
        raise ValueError("stage must be 'validation' or 'test'")
    start, stop = bounds[eval_period]
    return EvalSetup(stage, train, window, eligible_items(items, stop), start)


def evaluate_recommender(recommender, setup: EvalSetup, k: int | None = None, cfg: dict | None = None,
                         sample_users: int | None = None, fit: bool = True) -> dict:
    """Fit on the setup's training data and report overall and segment metrics.

    Segments: returning users (rated something in training) vs new users, and
    recall on cold items (positives on items that arrived during the window).
    `sample_users` evaluates a random sample of that many users (seeded, so every
    recommender gets the same users), for models too slow to score everyone.
    `fit=False` judges a recommender that is already fitted on `setup.train`.
    """
    cfg = cfg or load_config()
    k = k or cfg["evaluation"]["k"]
    relevant = positives_by_user(setup.window, cfg["positive"]["min_rating"])
    relevant = {u: rel & set(setup.items.movieId) for u, rel in relevant.items()}
    users = [u for u, rel in relevant.items() if rel]
    if sample_users and sample_users < len(users):
        rng = np.random.default_rng(cfg["seed"])
        users = list(rng.choice(sorted(users), size=sample_users, replace=False))
        relevant = {u: relevant[u] for u in users}

    if fit:
        recommender.fit(setup.train, setup.items)
    recs = recommender.recommend(users, k)

    result = {"model": getattr(recommender, "name", type(recommender).__name__), "stage": setup.name}
    result.update(evaluate(recs, relevant, k, catalog_size=len(setup.items)))

    known = set(setup.train.userId)
    for label, keep in (("returning", lambda u: u in known), ("new", lambda u: u not in known)):
        seg = {u: relevant[u] for u in users if keep(u)}
        scores = evaluate(recs, seg, k)
        result["ndcg@%d_%s" % (k, label)] = scores["ndcg@%d" % k]
        result["users_%s" % label] = scores["users"]

    # Users by how much history they bring (ratings in the training data).
    history = setup.train.groupby("userId").size()
    for label, lo, hi in HISTORY_BUCKETS:
        seg = {u: relevant[u] for u in users if lo <= history.get(u, 0) <= hi}
        scores = evaluate(recs, seg, k)
        result["ndcg@%d_history_%s" % (k, label)] = scores["ndcg@%d" % k]
        result["users_history_%s" % label] = scores["users"]

    # Item segments: recall restricted to positives on cold items and on long-tail items.
    min_rating = cfg["positive"]["min_rating"]
    train_pos = setup.train[setup.train.rating >= min_rating].movieId.value_counts()
    head_size = max(1, int(round(HEAD_SHARE * len(setup.items))))
    head = set(train_pos.reindex(setup.items.movieId).fillna(0).sort_values(ascending=False).index[:head_size])
    cold = set(setup.items.movieId[setup.items.first_rated >= setup.window_start])
    long_tail = set(setup.items.movieId) - head - cold
    for label, segment in (("cold_items", cold), ("long_tail_items", long_tail), ("head_items", head)):
        seg_rel = {u: relevant[u] & segment for u in users if relevant[u] & segment}
        result["recall@%d_%s" % (k, label)] = evaluate(recs, seg_rel, k)["recall@%d" % k]
        result["users_with_%s_positives" % label.replace("_items", "")] = len(seg_rel)
        shown = [m for u in users for m in recs.get(u, [])[:k]]
        result["share_of_recs_%s" % label] = sum(m in segment for m in shown) / len(shown) if shown else 0.0
    return result


# Training ratings per user: 0 = new user (popularity fallback for every model).
HISTORY_BUCKETS = (("0", 0, 0), ("1-19", 1, 19), ("20-99", 20, 99), ("100+", 100, 10**9))
# Head = the most popular 10% of the eligible catalog by training positives; the rest
# (excluding cold items) is the long tail.
HEAD_SHARE = 0.10
