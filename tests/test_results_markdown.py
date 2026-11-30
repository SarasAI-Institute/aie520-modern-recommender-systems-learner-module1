"""results_markdown: the file a notebook saves next to your report, written from the results themselves."""
import pandas as pd

from recsys.experiment import EvalSetup, results_markdown

ts = lambda day: int(pd.Timestamp(day).timestamp())


def one_result(model: str, ndcg: float, outside_head: float) -> dict:
    row = {"model": model, "users": 5, "precision@10": 0.2, "recall@10": 0.05, "ndcg@10": ndcg, "coverage@10": 0.3,
           "share_of_recs_head_items": 1 - outside_head}
    for key, users in (("0", 3), ("1-19", 0), ("20-99", 1), ("100+", 1)):
        row["users_history_" + key], row["ndcg@10_history_" + key] = users, ndcg
    for key, users in (("head", 4), ("long_tail", 2), ("cold", 1)):
        row["users_with_%s_positives" % key], row["recall@10_%s_items" % key] = users, 0.25
    return row


def test_the_file_says_what_was_fitted_on_what_and_gives_every_number():
    train = pd.DataFrame({"userId": [1, 2], "movieId": [1, 2], "rating": [5.0, 4.0], "timestamp": [ts("2019-01-01"), ts("2021-12-31")]})
    window = pd.DataFrame({"userId": [1], "movieId": [3], "rating": [4.0], "timestamp": [ts("2022-03-05")]})
    items = pd.DataFrame({"movieId": [1, 2, 3]})
    setup = EvalSetup("validation", train, window, items, pd.Timestamp("2022-01-01"))
    results = pd.DataFrame([one_result("popularity", 0.5, 0.0), one_result("tfidf", 0.25, 0.4)])

    for table in (results, results.set_index("model")):                      # the notebook indexes its table by model
        text = results_markdown([(setup, table)], title="My results")
        assert text.startswith("# My results\n") and "## Validation" in text
        assert "- Fitted on 2 ratings made from 2019-01-01 to 2021-12-31." in text
        assert "- Judged on the likes made from 2022-03-05 to 2022-03-05." in text
        assert "- Evaluated users: 5. Eligible movies: 3." in text
        assert "| popularity | 0.200 | 0.050 | 0.500 | 0.300 |" in text and "| tfidf | 0.200 | 0.050 | 0.250 | 0.300 |" in text
        assert "| NDCG@10, new users | 3 | 0.500 | 0.250 |" in text
        assert "| Recall@10 on cold movies, over the users who liked one | 1 | 0.250 | 0.250 |" in text
        assert "| Share of recommendations outside the head |  | 0.000 | 0.400 |" in text
