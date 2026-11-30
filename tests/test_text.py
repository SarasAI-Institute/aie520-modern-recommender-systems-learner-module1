"""item_text: title + genres + overview, empty for movies without usable text."""
import pandas as pd

from recsys.text import item_text

ITEMS = pd.DataFrame({"movieId": [1, 2, 3], "title": ["Heat (1995)", "Up (2009)", "Blank (2021)"]})
ENRICHED = pd.DataFrame({
    "movieId": [1, 2, 3],
    "tmdb_genres": ["Crime|Thriller", "Animation|Family", "Drama"],
    "overview": ["A detective hunts a crew of professional thieves across Los Angeles.",
                 "An old man ties balloons to his house and flies away.",
                 "Short."],
})


def test_text_combines_title_genres_and_overview():
    text = item_text(ITEMS, ENRICHED, min_overview_words=5)
    assert text[1].startswith("Heat (1995)")
    assert "Crime, Thriller" in text[1] and "professional thieves" in text[1]


def test_short_or_missing_overview_is_unusable():
    text = item_text(ITEMS, ENRICHED, min_overview_words=5)
    assert text[3] == ""
    missing = item_text(pd.concat([ITEMS, pd.DataFrame({"movieId": [4], "title": ["Ghost (1990)"]})]), ENRICHED,
                        min_overview_words=5)
    assert missing[4] == ""


def test_attributes_are_appended():
    text = item_text(ITEMS, ENRICHED, attributes=pd.Series({1: "Mood: tense."}), min_overview_words=5)
    assert text[1].endswith("Mood: tense.") and "Mood" not in text[2]
