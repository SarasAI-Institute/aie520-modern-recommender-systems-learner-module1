"""Time-based splits and catalog eligibility.

One set of period boundaries (src/recsys/course.yaml) serves the whole course: P1 is the training
period, P2 the validation period and P3 the test period.

You write temporal_split and eligible_items in Module 1, Video 5 (notebook 05_time_split).
period_bounds is provided.
"""
import pandas as pd

from recsys.config import load_config


def period_bounds(cfg: dict | None = None, end: pd.Timestamp | None = None) -> dict[str, tuple[pd.Timestamp, pd.Timestamp]]:
    """Map each period name to its [start, end) timestamps.

    Each period ends where the next one starts. The last period ends at `end`
    (default: open-ended).
    """
    cfg = cfg or load_config()
    starts = [(name, pd.Timestamp(day)) for name, day in cfg["periods"].items()]
    starts.sort(key=lambda kv: kv[1])
    last_end = end if end is not None else pd.Timestamp.max
    return {name: (start, starts[i + 1][1] if i + 1 < len(starts) else last_end)
            for i, (name, start) in enumerate(starts)}


def temporal_split(ratings: pd.DataFrame, cfg: dict | None = None) -> dict[str, pd.DataFrame]:
    """Split ratings into one DataFrame per period using the `timestamp` column (Unix seconds).

    Rows before the first period start are dropped. No row may appear in two periods.
    """
    # BEGIN SOLUTION m1
    #
    # WHAT YOU ARE GIVEN
    #   ratings  A pandas DataFrame with one row per rating, as recsys.data.load_ratings() returns it.
    #            Its columns:
    #                userId     int    who rated
    #                movieId    int    which movie
    #                rating     float  0.5 to 5.0, in half stars
    #                timestamp  int    when, in Unix seconds (seconds since 1970-01-01, UTC)
    #            Two example rows:
    #                userId  movieId  rating   timestamp
    #                    12      858     5.0  1546300800     <- 2019-01-01 00:00:00
    #                    12     2571     3.5  1641081600     <- 2022-01-02 00:00:00
    #   cfg      The course settings as a dict, or None. You do not read it in this function.
    #            You pass it on to period_bounds, described next.
    #
    # WHAT IS ALREADY WRITTEN FOR YOU
    #   period_bounds(cfg) is defined just above, in this file. You call it; you do not write it.
    #   It returns a dict that maps each period's name to its (start, end), as pandas Timestamps:
    #       {"P1": (Timestamp("2019-01-01"), Timestamp("2022-01-01")),
    #        "P2": (Timestamp("2022-01-01"), Timestamp("2022-10-01")),
    #        "P3": (Timestamp("2022-10-01"), Timestamp.max)}
    #   A period owns its start and not its end: a rating made at 2022-01-01 00:00:00 belongs to P2.
    #
    # WHAT YOU RETURN
    #   A dict named `parts`, with one entry per period, in the order period_bounds gives them:
    #       parts = {"P1": <the P1 rows>, "P2": <the P2 rows>, "P3": <the P3 rows>}
    #   Each value is a DataFrame with the same four columns as `ratings` and only that period's rows.
    #   A rating made before P1 starts is in none of them.
    #
    # STEPS
    #   Step 1. Convert the `timestamp` column from Unix seconds to dates, and keep the result in a
    #           variable named `when`: pd.to_datetime(ratings["timestamp"], unit="s").
    #           `when` is a Series with one Timestamp per row of `ratings`, in the same order.
    #   Step 2. Call period_bounds(cfg) and keep the result in a variable named `bounds`.
    #   Step 3. Start with an empty dict: parts = {}
    #   Step 4. Loop over bounds.items(). Each turn gives you a period's `name` and its `(start, end)`.
    #           Build a mask that is True for the rows with start <= when < end. In pandas that is
    #           (when >= start) & (when < end). Store ratings[mask] under parts[name].
    #   Step 5. Return parts.
    #
    # CHECK YOURSELF
    #   Run check("splits") in 05_time_split. It tests the boundaries: the last second of 2021 must
    #   land in P1, the first second of 2022 in P2, and a rating from 2018 in no period.
    #
    raise NotImplementedError("temporal_split is yours to write (src/recsys/splits.py). Module 1, 05_time_split teaches it; write it there, then run check('splits').")
    # END SOLUTION m1


def eligible_items(items: pd.DataFrame, until: pd.Timestamp) -> pd.DataFrame:
    """Items available for recommendation before `until`.

    An item becomes available on its `first_rated` date. To evaluate a period,
    pass that period's end: items that arrive during the window are eligible
    (they are the cold-start items), items that arrive later are not.
    """
    # BEGIN SOLUTION m1
    #
    # WHAT YOU ARE GIVEN
    #   items  A pandas DataFrame with one row per movie, as recsys.data.load_items() returns it.
    #          The columns that matter here:
    #              movieId      int       the movie's id
    #              title        str       e.g. "Heat (1995)"
    #              first_rated  datetime  the day the movie was first rated by anyone. From that day on
    #                                     the movie exists and may be recommended; before it, it may not.
    #          Three example rows (the ids and dates are made up):
    #              movieId  title        first_rated
    #                  101  Heat (1995)  2019-04-10
    #                  102  Dune (2021)  2022-03-12
    #                  103  Nope (2022)  2022-11-05
    #   until  A pandas Timestamp: the end of the window you are about to judge.
    #          To judge the validation period P2 it is the end of P2, Timestamp("2022-10-01").
    #          A notebook gets it from period_bounds: period_bounds(cfg)["P2"][1].
    #
    # WHAT IS ALREADY WRITTEN FOR YOU
    #   Nothing you need to call. `first_rated` is already a datetime column, because load_items()
    #   parsed it, so you can compare it with `until` directly.
    #
    # WHAT YOU RETURN
    #   A DataFrame named `eligible`: the rows of `items` whose first_rated is before `until`, with
    #   all their columns and in their original order. With until = Timestamp("2022-10-01") and the
    #   three rows above:
    #       movieId  title        first_rated
    #           101  Heat (1995)  2019-04-10
    #           102  Dune (2021)  2022-03-12     <- first rated inside the window: eligible, and cold
    #   Nope is left out: on the day the window ends, it does not exist yet.
    #
    # STEPS
    #   Step 1. Build a mask that is True for the movies first rated before `until`:
    #           items["first_rated"] < until. Use <, not <=, because a window does not include its end.
    #   Step 2. Keep those rows: eligible = items[mask].
    #   Step 3. Return eligible.
    #
    # CHECK YOURSELF
    #   Run check("splits") in 05_time_split. It builds three movies, first rated in 2015, in March
    #   2022 and in February 2023, and asks for the catalog at the end of each period: one movie,
    #   then two, then three.
    #
    raise NotImplementedError("eligible_items is yours to write (src/recsys/splits.py). Module 1, 05_time_split teaches it; write it there, then run check('splits').")
    # END SOLUTION m1
