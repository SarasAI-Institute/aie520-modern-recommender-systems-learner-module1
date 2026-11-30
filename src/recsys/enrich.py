"""LLM attribute extraction from an item's own text (M1 Video 8).

The LLM sees only title, genres and overview, never a request for what it
"knows" about the film, so no later popularity or reception leaks in.
Output is validated against a fixed vocabulary and cached by movieId, prompt
version and model, so reruns never re-query.

The LLM call is passed in as `complete(prompt) -> str`, so this module does not
depend on which provider you use.

You write validate in Module 1, Video 8 (notebook 08_enrich_embed). The rest is provided.
"""
import json
from collections.abc import Callable
from pathlib import Path

import pandas as pd

PROMPT_VERSION = "v2"   # v2: labels must be stated or clearly implied; 0-N values; no pacing

# The allowed values of each attribute; see docs/metadata_enrichment_guide.md.
VOCAB = {
    "mood": ["dark", "tense", "uplifting", "whimsical", "melancholic", "romantic", "humorous", "thrilling", "eerie"],
    "themes": ["revenge", "coming of age", "survival", "family", "friendship", "love", "crime", "war", "identity",
               "power", "redemption", "betrayal", "justice", "technology", "supernatural", "adventure"],
    "setting": ["contemporary", "historical", "future", "space", "small town", "big city", "wilderness",
                "fantasy world", "school", "prison", "sea"],
    "audience": ["family", "teen", "adult"],
}
MAX_VALUES = {"mood": 2, "themes": 3, "setting": 2, "audience": 1}

PROMPT = """You label movies using only the description below.

Title: {title}
Genres: {genres}
Description: {overview}

Base every label on what the title, genres and description state or clearly imply. Do not add facts you know
about this film from elsewhere, such as its real location, plot points or reception that the description
doesn't mention.

Return JSON with these keys. Each value is a list of 0 to N allowed values; leave a list empty rather than guess.
{schema}
Return the JSON object only."""


def build_prompt(title: str, genres: str, overview: str) -> str:
    schema = "\n".join('- "%s" (0 to %d): %s' % (k, MAX_VALUES[k], ", ".join(v)) for k, v in VOCAB.items())
    return PROMPT.format(title=title, genres=genres, overview=overview, schema=schema)


def validate(raw: str) -> tuple[dict[str, list[str]], list[str]]:
    """Parse the LLM reply and keep only allowed values.

    Returns (attributes, problems). Unknown keys, values outside the vocabulary
    and values beyond the per-key limit are dropped and reported in problems.
    """
    # BEGIN SOLUTION m1
    #
    # WHAT YOU ARE GIVEN
    #   raw  A str: the LLM's reply, exactly as it came back. It should be a JSON object, and it is
    #        not always clean. Three replies you must handle:
    #            '{"mood": ["tense"], "audience": ["adult"]}'              plain JSON
    #            '```json\n{"mood": ["Dark", "gritty"]}\n```'              JSON inside a code fence
    #            "sorry, I can't"                                          no JSON at all
    #        A value may be a list of strings or a single string ("audience": "adult"), and it may
    #        be written with capitals or spaces around it (" Dark ").
    #
    # WHAT IS ALREADY WRITTEN FOR YOU
    #   Two dicts, defined near the top of this file:
    #       VOCAB       maps each attribute to the list of its allowed values:
    #                   {"mood": ["dark", "tense", ...], "themes": [...], "setting": [...], "audience": [...]}
    #       MAX_VALUES  maps each attribute to how many values it may keep:
    #                   {"mood": 2, "themes": 3, "setting": 2, "audience": 1}
    #   `json` is imported at the top of this file: json.loads(text) turns JSON text into Python
    #   objects, and raises json.JSONDecodeError when the text is not JSON.
    #
    # WHAT YOU RETURN
    #   Two things, as a tuple: return attributes, problems
    #       attributes  A dict with all four keys of VOCAB, in that order. Each value is a list of
    #                   allowed values, in lower case, at most MAX_VALUES[key] of them. A list may be
    #                   empty.
    #       problems    A list of str: one message for everything you dropped. Empty when the reply
    #                   was clean.
    #   For this reply:
    #       {"mood": ["Dark", "gritty"], "themes": ["crime", "justice", "power", "betrayal"],
    #        "audience": "adult", "rating": "R"}
    #   you return
    #       attributes = {"mood": ["dark"], "themes": ["crime", "justice", "power"],
    #                     "setting": [], "audience": ["adult"]}
    #       problems   = ["mood: dropped ['gritty']", "themes: kept first 3 of 4", "unknown key rating"]
    #   And for a reply that cannot be read as JSON, such as "sorry, I can't":
    #       attributes = {"mood": [], "themes": [], "setting": [], "audience": []}
    #       problems   = ["unparseable reply"]
    #   Write the messages exactly in these forms. Your saved sample, which you submit, records them.
    #
    # STEPS
    #   Step 1. Start with problems = [] and attributes = {}.
    #   Step 2. Find the JSON object inside `raw`: it runs from the first "{" to the last "}".
    #           start = raw.find("{") and end = raw.rfind("}") give the two positions, and
    #           raw[start:end + 1] is the text between them. This also drops a code fence around it.
    #   Step 3. Parse that text with json.loads, inside try / except, and name the result `data`.
    #           If it raises json.JSONDecodeError or ValueError, return right away: every key of VOCAB
    #           with an empty list, and the single problem "unparseable reply".
    #   Step 4. Loop over VOCAB.items(). Each turn gives you a `key` and its `allowed` values.
    #           a. Read the reply's values for the key: values = data.get(key, []).
    #              If `values` is a single str, wrap it in a list. If it is None, use an empty list.
    #           b. Clean each value: str(value).strip().lower().
    #           c. Collect the values that are not in `allowed`, in a list named `bad`. If `bad` is
    #              not empty, add the message "%s: dropped %s" % (key, bad) to problems.
    #           d. Collect the values that are in `allowed`, in their original order, in a list
    #              named `kept`. If there are more than MAX_VALUES[key], add the message
    #              "%s: kept first %d of %d" % (key, MAX_VALUES[key], len(kept)) to problems.
    #           e. Store the first MAX_VALUES[key] of them: attributes[key] = kept[:MAX_VALUES[key]].
    #   Step 5. Report the keys of the reply that are not attributes at all: for every key of `data`
    #           that is not in VOCAB, add the message "unknown key %s" % key to problems.
    #   Step 6. Return attributes, problems.
    #
    # CHECK YOURSELF
    #   Run check("enrich") in 08_enrich_embed. It sends the two example replies above through your
    #   function and compares the result with what is shown here.
    #
    raise NotImplementedError("validate is yours to write (src/recsys/enrich.py). Module 1, 08_enrich_embed teaches it; write it there, then run check('enrich').")
    # END SOLUTION m1


def attributes_to_text(attributes: dict[str, list[str]]) -> str:
    """Render attributes for embedding, e.g. 'Mood: dark, tense. Themes: revenge.'"""
    parts = ["%s: %s." % (k.capitalize(), ", ".join(v)) for k, v in attributes.items() if v]
    return " ".join(parts)


def enrich(rows: pd.DataFrame, complete: Callable[[str], str], model: str, cache_path: Path) -> pd.DataFrame:
    """Extract attributes for rows with movieId, title, genres and overview.

    Results are appended to a JSON-lines cache; cached items are never re-queried.
    Returns one row per movieId with the attributes, problems and provenance.
    """
    cache_path = Path(cache_path)
    cached = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            rec = json.loads(line)
            if rec["prompt_version"] == PROMPT_VERSION and rec["model"] == model:
                cached[rec["movieId"]] = rec
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a") as f:
        for r in rows.itertuples(index=False):
            if int(r.movieId) in cached:
                continue
            raw = complete(build_prompt(r.title, r.genres, r.overview))
            attributes, problems = validate(raw)
            rec = {"movieId": int(r.movieId), "attributes": attributes, "problems": problems,
                   "raw": raw, "model": model, "prompt_version": PROMPT_VERSION}
            f.write(json.dumps(rec) + "\n")
            cached[rec["movieId"]] = rec
    wanted = set(rows.movieId.astype(int))
    return pd.DataFrame([cached[m] for m in cached if m in wanted])


def read_saved(rows: pd.DataFrame, cache_path: Path) -> pd.DataFrame | None:
    """The saved replies for every movie in `rows`, checked again with the current validate(); None if any is missing.

    Lets a notebook show a sample that was already sent to the LLM, in an earlier session, without sending it again.
    """
    cache_path = Path(cache_path)
    if not cache_path.exists():
        return None
    saved = {}
    for line in cache_path.read_text().splitlines():
        rec = json.loads(line)
        if rec["prompt_version"] == PROMPT_VERSION:
            saved[rec["movieId"]] = rec
    wanted = [int(m) for m in rows.movieId]
    if any(m not in saved for m in wanted):
        return None
    out = []
    for m in wanted:
        attributes, problems = validate(saved[m]["raw"])
        out.append({**saved[m], "attributes": attributes, "problems": problems})
    return pd.DataFrame(out)

