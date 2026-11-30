"""Practice self-checks: right answers match, wrong and missing ones say so, references are correct."""
import pandas as pd

from recsys.practice import REFERENCE, check_answer


def test_match_miss_and_unanswered(capsys):
    assert check_answer("m1.10.precision", 0.4)
    assert not check_answer("m1.10.precision", 0.5)
    assert not check_answer("m1.10.precision", None)
    out = capsys.readouterr().out
    assert "✓" in out and "✗" in out and "not answered yet" in out
    assert "0.4" not in out.split("✗")[1]                 # a wrong answer doesn't reveal the right one


def test_worked_example_references():
    assert abs(REFERENCE["m1.10.recall"][1]() - 2 / 3) < 1e-9
    assert abs(REFERENCE["m1.10.ndcg"][1]() - 0.7039) < 1e-3          # the Module 1 Video 10 example
    assert REFERENCE["m1.10.ndcg_swapped"][1]() > REFERENCE["m1.10.ndcg"][1]()
    assert REFERENCE["m1.04.period"][1]() == "P2"


def test_answers_that_depend_on_data():
    ratings = pd.DataFrame({"userId": [1, 1, 2], "movieId": [1, 2, 1], "rating": [5.0, 2.0, 4.0]})
    items = pd.DataFrame({"movieId": [1, 2, 3, 4]})
    assert check_answer("m1.04.grid_fill", 3 / 8, ratings=ratings, items=items)
    assert check_answer("m1.12.coverage", 0.5, recs={1: [1, 2], 2: [1]}, catalog_size=4)
    assert check_answer("m1.07.closest", "Up", matrix=[[1, 0], [0, 1], [1, 0.1]], titles=["Toy Story", "Heat", "Up"],
                        anchor=0)


