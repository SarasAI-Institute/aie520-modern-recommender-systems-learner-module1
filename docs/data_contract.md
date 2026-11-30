# Data contract

Every module reads the same files, the same columns and the same definitions. The columns are set in
`src/recsys/data_columns.yaml` and every other setting in `src/recsys/course.yaml`. Change them there, never
inside a notebook.

## Files

`setup("lab")` or `setup("demo")` downloads one folder per dataset into the data root (`data/` in your repository,
or `RECSYS_DATA`). Both folders hold the same files with the same columns:

| Folder | Dataset | Users | Used for |
|---|---|---|---|
| `course_subset/` | `lab` | 15,000 | Exercises and graded projects |
| `demo_subset/` | `demo` | 3,000 different users | Code-along videos |

The two datasets share one catalog of 10,896 movies, so `items.csv`, `items_enriched.csv`,
`item_attributes.csv` and `item_embeddings.npz` are identical in both; only `ratings.csv` differs. Load them with
`recsys.data.load_ratings()`, `load_items()`, `recsys.text.load_enriched()`, `load_attributes()` and
`load_item_embeddings()`.

| File | One row per | Join key | What it is |
|---|---|---|---|
| `ratings.csv` | rating | `userId`, `movieId` | Every rating from 2019-01-01 to 2023-10-13 |
| `items.csv` | movie | `movieId` | The catalog, with the date each movie becomes recommendable |
| `items_enriched.csv` | movie | `movieId` | Descriptive metadata from TMDB |
| `item_attributes.csv` | movie | `movieId` | LLM labels made from each movie's own title, genres and overview |
| `item_embeddings.npz` | movie with usable text | `movieId` | The course encoder's vector for each movie's text, so later modules need not run the encoder |
| `manifest.json` | | | Data version and checksums, checked after download |
| `DATA_CONTRACT.md` | | | A copy of this document |

Lists inside a cell are pipe-separated (`Crime|Thriller`); missing values are empty. The files carry no period
labels: you build the split yourself from the dates in `src/recsys/course.yaml` (see Definitions below).

### ratings.csv

| Column | Type | Meaning |
|---|---|---|
| `userId` | int | MovieLens user id |
| `movieId` | int | MovieLens movie id |
| `rating` | float | 0.5 to 5.0 in half stars; 4.0 or more is a **like** |
| `timestamp` | int | When the rating was made, in Unix seconds (UTC) |

### items.csv

| Column | Type | Meaning |
|---|---|---|
| `movieId` | int | MovieLens movie id |
| `title` | str | MovieLens title with the year, e.g. `Heat (1995)` |
| `genres` | list | MovieLens genres (19 values, e.g. `Action|Crime`, or `(no genres listed)`) |
| `title_year` | int | The year in the title |
| `imdbId` | str | IMDb id without the `tt` prefix, e.g. `0113277` |
| `tmdbId` | int | TMDB id; empty for 2 movies |
| `first_rated` | date | The first rating of this movie anywhere in MovieLens. From this date the movie exists and may be recommended; earlier, it must not be |

### items_enriched.csv

Fetched from TMDB. Only fields that exist at release time are kept; reception
fields (votes, popularity, revenue, budget) are left out because they describe how a movie was received later.

| Column | Type | Meaning | Use |
|---|---|---|---|
| `movieId` | int | MovieLens movie id | join key |
| `imdbId` | str | Same as in `items.csv` | |
| `tmdbId` | int | Same as in `items.csv` | |
| `ml_title` | str | Same as `title` in `items.csv` | |
| `ml_genres` | list | Same as `genres` in `items.csv` | |
| `tmdb_title` | str | TMDB title, without the year (may differ from the MovieLens title, e.g. translations) | display |
| `release_date` | date | TMDB release date, `YYYY-MM-DD` | feature |
| `original_language` | str | ISO 639-1 code, e.g. `en`, `fr`, `ja` | feature |
| `runtime` | int | Minutes | feature |
| `tmdb_genres` | list | TMDB genres (19 values, e.g. `Science Fiction`) | **embedded text**, feature |
| `keywords` | list | Community-added TMDB keywords | **avoid**: 99.5% of warm movies have them, 65% of cold ones; they pile up after release |
| `director` | list | Director names | feature (later modules) |
| `top_cast` | list | Up to 5 lead actors, in billing order | feature (later modules) |
| `tagline` | str | Marketing tagline | **avoid**: missing for half of cold movies |
| `overview` | str | Plot summary (median about 40 words) | **embedded text**; input to the LLM |
| `poster_path` | str | Poster image path; prepend `https://image.tmdb.org/t/p/w342` to view it | display |
| `fetch_status` | str | `ok` (10,796), `not_found` (98: id no longer on TMDB) or `no_tmdb_id` (2); other columns are empty unless `ok` | |

A movie has **usable text** when its overview has at least 15 words (`content.min_overview_words`). The 230
movies without it get no content vector and fall back to genre and popularity.

### item_attributes.csv

Made by an LLM that sees only the title, TMDB genres and overview of each movie. Its reply is checked by
`recsys.enrich.validate()`. See `metadata_enrichment_guide.md` for the prompt and vocabulary.

| Column | Type | Meaning |
|---|---|---|
| `movieId` | int | MovieLens movie id |
| `mood` | list | Up to 2 of: dark, tense, uplifting, whimsical, melancholic, romantic, humorous, thrilling, eerie |
| `themes` | list | Up to 3 of: revenge, coming of age, survival, family, friendship, love, crime, war, identity, power, redemption, betrayal, justice, technology, supernatural, adventure |
| `setting` | list | Up to 2 of: contemporary, historical, future, space, small town, big city, wilderness, fantasy world, school, prison, sea |
| `audience` | list | Up to 1 of: family, teen, adult |
| `text` | str | The labels as one sentence for embedding, e.g. `Mood: dark, tense. Themes: crime.`; what `load_attributes()` returns |
| `model` | str | The LLM that made the labels, e.g. `anthropic:claude-haiku-5-5`; empty for movies without usable text |
| `prompt_version` | str | `recsys.enrich.PROMPT_VERSION` at the time, e.g. `v2` |

Any list may be empty: the LLM is told to leave a label out rather than guess.

### item_embeddings.npz

The course encoder (`encoder.name` in `course.yaml`, `sentence-transformers/all-MiniLM-L6-v2`) run once on
`recsys.text.item_text`, which is the title, TMDB genres and overview of each movie with usable text. A NumPy
archive with three arrays:

| Array | Type | Meaning |
|---|---|---|
| `movieId` | int64, 10,666 values | The movies with usable text; the other 230 have no row |
| `vectors` | float32, 10,666 × 384 | One unit-length vector per movie, in the order of `movieId`, exactly as the encoder returns it |
| `encoder` | str | The encoder that made the vectors; the file is ignored if it differs from `encoder.name` |

Module 1 does not use this file: there you run the encoder yourself. The LLM attributes are not part of the
embedded text.

## Definitions

- **Positive event:** `rating >= 4.0` (`positive.min_rating`). Labels are binary. The course calls this a **like**. In a shop the same event would be a purchase.
- **Periods:** start dates in `src/recsys/course.yaml`. Each period runs until the next one starts.

  | Period | Role |
  |---|---|
  | P1 | Train |
  | P2 | Validation (tune here) |
  | P3 | Test (refit on P1+P2, open once) |


- **Relevance:** a user's positives inside the evaluation window (P2 for validation, P3 for test).
- **Eligible catalog:** a movie can be recommended from its `first_rated` date onwards. To evaluate a period, use the movies with `first_rated` before that period ends. Movies that arrive during the window are the cold items.
- **Evaluated users:** users with at least one positive on an eligible movie in the window. A user with no prior
  history is still evaluated and must receive a fallback list. Every evaluated user is graded, for every model,
  ranked over the whole eligible catalog and judged on all their likes; nothing is sampled at the user or movie
  level.
- **User segments:** a **returning user** has at least one rating, of any score, in the training data (P1 for
  validation, P1 and P2 for the test). A **new user** has none. Recommendations are made once, on the prediction
  date, so a new user stays unknown to the model for the whole window, even while rating movies in it. Results also
  split evaluated users by their number of training ratings: 0 (the new users), 1–19, 20–99 and 100 or more.
- **Item segments:** each eligible movie falls in one. **Cold:** first rated during the window. **Head:** the 10%
  of the eligible catalog with the most likes in the training data. **Long tail:** everything else. Results report
  recall on each segment's positives and the share of recommendations from each.
- Segments are computed in `recsys.experiment.evaluate_recommender`.
- **Metrics:** Precision@K, Recall@K and NDCG@K with K = 10 (`evaluation.k`), plus catalog coverage.

## Why the catalog is built this way

The catalog uses nothing after the end of P1 to choose movies:

- **Warm movies** (6,840) have at least 50 ratings in P1.
- **Cold movies** (4,056) are new releases first rated in P2 or P3, judged by the year in their title, which is known when a movie is listed.

Choosing movies by all-time popularity instead would quietly use test-period ratings. About 50 movies released after an early-2021 cutoff would enter a top-5,000 list only because they later became hits, and nearly all new releases would be excluded, which would leave no cold items to test.

Ratings before 2019 and ratings on movies outside the catalog are dropped. Users are sampled at random (seed 520); demo users are sampled from the users not in the lab sample.

