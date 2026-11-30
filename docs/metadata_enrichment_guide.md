# Metadata Enrichment Guide

> For Module 1, Video 8. The allowed values and the prompt below are what `recsys.enrich` uses (prompt version `v2`).

## Rule

Enrichment may use **only an item's own text**: title, genres and TMDB overview. An LLM's general knowledge
of a film can carry later popularity or reception into the features, so prompts must not ask what the model
"knows" about a movie.

## Source fields (from TMDB)

| Field | Warm coverage | Cold coverage | Use |
|---|---|---|---|
| Overview | 100% (median 41 words) | 99.9% (median 40 words) | **Embed**; input to the LLM |
| TMDB genres | 100% | 99.8% | **Embed**; diversity category; multi-hot features |
| Director, top cast | 100% | 99.6% | Structured features for later modules; not embedded |
| Runtime, language, release date | ~100% | ~100% | Structured features |
| Keywords | 99.5% (median 12) | 64.6% (median 2) | **Do not embed** (see below) |
| Tagline | 91.9% | 46.8% | Do not embed |
| Votes, popularity, revenue, budget | not collected | not collected | Reception fields leak future information |

**Why keywords are excluded.** TMDB keywords are added by the community over time, so older and more popular
movies collect many more of them. A model trained on keyword-rich warm movies would treat keyword-poor
cold movies differently for reasons unrelated to their content, and keyword counts partly reflect how popular a
movie later became. LLM-extracted attributes from the overview take their place, because every movie gets the
same attributes whether it is warm or cold.

## Attributes to extract

Each key takes 0 to N values from a fixed list (`recsys.enrich.VOCAB`, `MAX_VALUES`):

| Key | Up to | Allowed values |
|---|---|---|
| `mood` | 2 | dark, tense, uplifting, whimsical, melancholic, romantic, humorous, thrilling, eerie |
| `themes` | 3 | revenge, coming of age, survival, family, friendship, love, crime, war, identity, power, redemption, betrayal, justice, technology, supernatural, adventure |
| `setting` | 2 | contemporary, historical, future, space, small town, big city, wilderness, fantasy world, school, prison, sea |
| `audience` | 1 | family, teen, adult |

`pacing` was in the first draft and was dropped: a one-paragraph synopsis rarely shows it.

## The prompt

The model sees the title, genres and overview, and is told to base every label on what they **state or clearly
imply**, never on facts it knows about the film from elsewhere, and to leave a list empty rather than guess
(`recsys.enrich.PROMPT`).

How it got there, on the same 40 movies (20 warm, 20 cold):
- **v1** ("pick at most N; don't use what you know") filled every slot (39 of 40 movies got exactly two moods) and
  leaked outside knowledge: *Twilight: Eclipse* was tagged "small town" (Forks) although its overview only mentions
  Seattle.
- **"Stated facts only"** overcorrected: audience was left empty for 30 of 40 movies, and obvious settings such as
  "contemporary" went missing.
- **v2** ("state or clearly imply; 0 to N") keeps fair inferences ("sleepy Santa Rosa" → small town), drops padding,
  and tags *Twilight: Eclipse* "contemporary, big city", which is what its overview says.

## Validation and caching

- `validate()` parses the reply (code fences allowed), keeps only allowed values up to each key's limit, and
  reports everything it dropped.
- `enrich()` caches every reply as one JSON line with the `movieId`, model and prompt version; a cached movie is
  never queried again for the same model and prompt.
- Every record keeps the raw reply, so a later prompt or vocabulary change can be audited.

## The supplied attributes (`item_attributes.csv`)

The course data carries attributes for the whole catalog:
- **Model:** `claude-haiku-5-5` at low effort, through the Batches API. On the 40-movie comparison it agreed with
  `claude-opus-5-5` on mood for 33 of 40 movies and gave mostly overlapping themes and settings; it adds an extra
  theme more often and always fills `audience`, and it did not repeat the *Twilight* leak. It costs about 1/40th
  as much per token, so the full catalog costs well under a dollar.
- **Coverage:** all 10,666 movies with usable text were labeled (10,655 got at least one value); the 230 without
  usable text have empty attributes. The full run cost about $0.50 (4.7M input and 0.9M output tokens at batch
  prices) and took about 10 minutes.
- **Replies:** 1.3% of replies held two JSON objects: Haiku wrote one, noticed a value outside the vocabulary
  ("Wait, 'rivalry' is not an allowed theme"), and wrote a corrected one. The tool uses the last object;
  `validate()` itself is unchanged. Values most often dropped as outside the vocabulary: rivalry, escape, good
  versus evil, community.
- **Effect (demo validation):** about 3 of each movie's top-10 neighbors change, but NDCG@10 barely moves
  (embeddings 0.142 either way; TF-IDF 0.146 → 0.144).
- **Columns:** `movieId`, `mood`, `themes`, `setting`, `audience` (pipe-separated), `text` (as embedded, e.g.
  "Mood: dark, tense. Themes: crime."), `model`, `prompt_version`.
- `recsys.text.load_attributes()` returns the `text` column per movie, ready for `item_text(..., attributes=...)`.

You still run the LLM yourself on a small sample in Video 8, with your own subscription or API key.

## Unusable text

230 movies (2.1%) have no usable text: either TMDB returned nothing or the overview is under 15 words. They are
handled by a fallback: genre and popularity.

