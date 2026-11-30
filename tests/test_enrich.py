"""LLM attribute validation and caching, with a fake LLM (no network)."""
import json

import pandas as pd

from recsys.enrich import attributes_to_text, build_prompt, enrich, validate


def test_prompt_uses_only_own_text():
    p = build_prompt("Heat (1995)", "Crime", "A thief and a detective.")
    assert "A thief and a detective." in p and "Do not add facts you know" in p


def test_validate_keeps_allowed_values_and_reports_the_rest():
    raw = '```json\n{"mood": ["Dark", "gritty"], "themes": ["crime", "justice", "power", "betrayal"],' \
          ' "audience": "adult", "rating": "R"}\n```'
    attrs, problems = validate(raw)
    assert attrs["mood"] == ["dark"]
    assert attrs["themes"] == ["crime", "justice", "power"]
    assert attrs["audience"] == ["adult"] and attrs["setting"] == []
    assert any("gritty" in p for p in problems) and any("unknown key rating" in p for p in problems)


def test_validate_handles_garbage():
    attrs, problems = validate("sorry, I can't")
    assert problems == ["unparseable reply"] and all(v == [] for v in attrs.values())


def test_enrich_caches_and_never_requeries(tmp_path):
    calls = []

    def fake_llm(prompt):
        calls.append(prompt)
        return json.dumps({"mood": ["tense"], "audience": ["adult"]})

    rows = pd.DataFrame({"movieId": [6, 7], "title": ["Heat", "Up"], "genres": ["Crime", "Family"],
                         "overview": ["A heist.", "A house flies."]})
    cache = tmp_path / "attrs.jsonl"
    out = enrich(rows, fake_llm, model="fake-1", cache_path=cache)
    assert len(out) == 2 and len(calls) == 2
    enrich(rows, fake_llm, model="fake-1", cache_path=cache)
    assert len(calls) == 2                               # served from cache
    enrich(rows, fake_llm, model="fake-2", cache_path=cache)
    assert len(calls) == 4                               # new model, new entries
    assert attributes_to_text(out.attributes[0]) == "Mood: tense. Audience: adult."
