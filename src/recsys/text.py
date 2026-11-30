"""Item text and text encoders (M1 Videos 7-8).

The embedded text is title + TMDB genres + overview, optionally followed by
LLM-extracted attributes. Keywords and taglines are left out on purpose: they
are sparse for new releases and accumulate after release (see
docs/metadata_enrichment_guide.md).
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from recsys.config import cache_dir as default_cache_dir, data_path, load_config


def load_enriched(cfg: dict | None = None, variant: str | None = None) -> pd.DataFrame:
    enriched = pd.read_csv(data_path("items_enriched", cfg, variant), dtype=str).fillna("")
    enriched["movieId"] = enriched["movieId"].astype(int)
    return enriched


def load_attributes(cfg: dict | None = None, variant: str | None = None) -> pd.Series:
    """The supplied LLM attributes as text per movieId, e.g. 'Mood: dark, tense. Themes: crime.'
    Movies without usable text, or with nothing to label, have an empty string."""
    attributes = pd.read_csv(data_path("item_attributes", cfg, variant), dtype=str).fillna("")
    return attributes.set_index(attributes.movieId.astype(int))["text"]


def save_item_embeddings(path, movie_ids, vectors, model_name: str) -> None:
    """Write the shipped embeddings file: `movieId`, `vectors` (float32, as the encoder returns them) and the
    encoder's name."""
    np.savez(path, movieId=np.asarray(movie_ids, dtype=np.int64), vectors=np.asarray(vectors, dtype=np.float32),
             encoder=np.array(model_name))


def load_item_embeddings(cfg: dict | None = None, variant: str | None = None) -> tuple[np.ndarray, np.ndarray] | None:
    """The text embeddings shipped with the data, as (movieIds, vectors): one unit-length float32 row per movie
    with usable text. They are exactly the course encoder's vectors for recsys.text.item_text, so later
    modules need not run the encoder and get the same numbers as if they had. Returns None when the file is
    missing or was made with a different encoder (`encoder.name` in course.yaml); the caller then runs the
    encoder itself."""
    cfg = cfg or load_config()
    path = data_path("item_embeddings", cfg, variant)
    if not path.exists():
        return None
    with np.load(path) as saved:
        if str(saved["encoder"]) != cfg["encoder"]["name"]:
            return None
        return saved["movieId"], saved["vectors"].astype(np.float32)


def item_text(items: pd.DataFrame, enriched: pd.DataFrame, attributes: pd.Series | None = None,
              min_overview_words: int | None = None) -> pd.Series:
    """Text per movieId. Movies whose overview is missing or shorter than
    min_overview_words get an empty string (unusable text)."""
    # BEGIN SOLUTION m1
    #
    # WHAT YOU ARE GIVEN
    #   items     A pandas DataFrame with one row per movie, as recsys.data.load_items() returns it.
    #             You need two of its columns: movieId (int) and title (str, e.g. "Heat (1995)").
    #   enriched  A pandas DataFrame with one row per movie, as load_enriched() (above) returns it.
    #             movieId is an int. Every other column is a str, and a missing value is the empty
    #             string "". You need two of them:
    #                 tmdb_genres  the genres separated by "|", e.g. "Crime|Thriller"
    #                 overview     the plot summary, e.g. "A detective hunts a crew of thieves."
    #             A movie of `items` may have no row in `enriched` at all.
    #   attributes  None, or a pandas Series indexed by movieId that holds the LLM labels as text,
    #               e.g. attributes[1] == "Mood: tense." Not every movie has an entry.
    #   min_overview_words  An int, or None. None means: use the course setting,
    #               load_config()["content"]["min_overview_words"], which is 15.
    #
    #   The example used below, with min_overview_words = 5:
    #       items                       enriched
    #       movieId  title              movieId  tmdb_genres     overview
    #             1  Heat (1995)              1  Crime|Thriller  A detective hunts a crew of thieves.
    #             2  Blank (2021)             2  Drama           Short.
    #             3  Ghost (1990)             (movie 3 has no row in enriched)
    #
    # WHAT IS ALREADY WRITTEN FOR YOU
    #   load_config(), imported at the top of this file, returns the course settings as a dict.
    #   `np` (NumPy) and `pd` (pandas) are imported too.
    #
    # WHAT YOU RETURN
    #   A pandas Series named `text`, indexed by movieId, with one string per movie of `items`:
    #       "<title>. <genres separated by ', '>. <overview>"
    #   followed by a space and the movie's attributes, when `attributes` is given and has an entry.
    #   A movie whose overview is missing, or has fewer than the minimum number of words, gets the
    #   empty string: its text is unusable. For the example:
    #       movieId
    #       1    "Heat (1995). Crime, Thriller. A detective hunts a crew of thieves."
    #       2    ""          <- "Short." has one word
    #       3    ""          <- no overview at all
    #   With attributes = pd.Series({1: "Mood: tense."}), the text of movie 1 ends with
    #   "... a crew of thieves. Mood: tense."
    #
    # STEPS
    #   Step 1. Settle the minimum: min_words = min_overview_words, or the course setting when it is None.
    #   Step 2. Put the columns you need side by side, one row per movie of `items`, in a DataFrame
    #           named `d`. Merge items[["movieId", "title"]] with
    #           enriched[["movieId", "tmdb_genres", "overview"]] on "movieId", with how="left", so that
    #           a movie without a row in `enriched` is kept. Then replace the missing values that the
    #           merge leaves behind with "": d = d.fillna("").
    #   Step 3. Build the text of every movie at once, as a Series named `text`:
    #           the title, then ". ", then the genres with "|" replaced by ", "
    #           (d["tmdb_genres"].str.replace("|", ", ")), then ". ", then the overview.
    #   Step 4. If `attributes` is not None, look up each movie's attributes with
    #           d["movieId"].map(attributes), put "" where a movie has none (.fillna("")), and append
    #           them to `text` after a space.
    #   Step 5. Find the movies with usable text, as a True/False Series named `usable`: the number of
    #           words in the overview, d["overview"].str.split().str.len(), is at least min_words.
    #   Step 6. Return a Series indexed by d["movieId"] that holds text.str.strip() where `usable`
    #           is True and "" elsewhere. np.where(usable, text.str.strip(), "") gives the values.
    #
    # CHECK YOURSELF
    #   Run check("enrich") in 08_enrich_embed. It checks that the text starts with the title, that
    #   "Crime|Thriller" became "Crime, Thriller", that a short or missing overview gives "", and
    #   that attributes are appended only to the movies that have them.
    #
    raise NotImplementedError("item_text is yours to write (src/recsys/text.py). Module 1, 08_enrich_embed teaches it; write it there, then run check('enrich').")
    # END SOLUTION m1


class TfidfEncoder:
    """Fits a TF-IDF vocabulary on the texts it is given (the eligible catalog)."""

    def __init__(self, **kwargs):
        self.kwargs = {"stop_words": "english", "min_df": 2, "sublinear_tf": True, **kwargs}

    def __call__(self, texts: list[str]):
        return TfidfVectorizer(**self.kwargs).fit_transform(texts)


class SentenceEncoder:
    """Pretrained sentence embeddings, cached on disk by model and text.

    With use_prebuilt_embeddings=True, texts that are a movie's course text (item_text) get the vector shipped
    with the data (item_embeddings.npz) and no model is downloaded or run; any other text still runs the
    model. Module 1 leaves it off, because that is where you run the encoder yourself.

    Requires the optional extra: uv sync --extra embed
    """

    def __init__(self, model_name: str | None = None, cache_dir: str | None = None, batch_size: int = 128,
                 use_prebuilt_embeddings: bool = False):
        cfg = load_config()
        self.model_name = model_name or cfg["encoder"]["name"]
        self.cache_dir = (Path(cache_dir) if cache_dir else default_cache_dir(cfg)) / "embeddings"
        self.batch_size = batch_size
        self.use_prebuilt_embeddings = use_prebuilt_embeddings
        self._model = None
        self._prebuilt = None

    def _shipped(self, texts: list[str]) -> np.ndarray | None:
        """The shipped vectors for these texts, or None when any of them has none (then the model runs)."""
        if self._prebuilt is None:
            from recsys.data import load_items

            shipped = load_item_embeddings() if self.model_name == load_config()["encoder"]["name"] else None
            self._prebuilt = {}
            if shipped is not None:
                ids, vectors = shipped
                text = item_text(load_items(), load_enriched())
                self._prebuilt = dict(zip(text.reindex(ids).tolist(), vectors))
        if not texts or any(t not in self._prebuilt for t in texts):
            return None
        return np.vstack([self._prebuilt[t] for t in texts])

    def __call__(self, texts: list[str]) -> np.ndarray:
        if self.use_prebuilt_embeddings:
            vectors = self._shipped(texts)
            if vectors is not None:
                return vectors
        key = hashlib.sha1((self.model_name + "\n" + "\n".join(texts)).encode()).hexdigest()[:16]
        path = self.cache_dir / ("%s_%s.npy" % (self.model_name.replace("/", "__"), key))
        if path.exists():
            return np.load(path)
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        vectors = self._model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                     show_progress_bar=False, convert_to_numpy=True)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.save(path, vectors)
        return vectors
