"""Recommenders share one interface so every module can evaluate and combine them:

    rec.fit(train_ratings, eligible_items) -> rec
    rec.recommend(user_ids, k)             -> {userId: [movieId, ...]}

Recommendations never include an item the user has already rated in the
training data, whatever the rating.
"""
from recsys.recommenders.content import ContentRecommender
from recsys.recommenders.popularity import PopularityRecommender

__all__ = ["ContentRecommender", "PopularityRecommender"]
