# AIE520 Modern Recommender Systems · Module 1

**Recommendation Foundations and a First Working System.** This is the starter repository for Module 1. You
work in your own copy of it: you run its notebooks, you write the functions they ask for, and your work is pushed
back to your copy.

By the end of the module you have built **Discovery Baseline v1**: a split of the data by date, a popularity
recommender, a recommender that works from each movie's text, and an evaluator you wrote yourself, which you use
to compare them.

## Start here

1. Read [`docs/setup.md`](docs/setup.md) and set up Google Colab or your own machine.
2. Open `modules/m1_foundations/notebooks/03_starter.ipynb` and run it. Nothing in it is graded.
3. Work through the notebooks in order, next to the videos. The number of a notebook is the number of its video.

## What is in this repository

| Path | What it is |
|---|---|
| `modules/m1_foundations/notebooks/` | One notebook per demo or practice video |
| `modules/m1_foundations/project/brief.md` | The module project: what you submit, and when it is Met |
| `src/recsys/` | The course package. Most of it is provided; the functions listed below are yours to write |
| `src/recsys/course.yaml` | The course settings: period dates, what counts as a like, K. Notebooks read them from here |
| `tests/` | The tests behind the checks you run from the notebooks |
| `docs/setup.md` | Setup, saving your work, and LLM access |
| `docs/data_contract.md` | Every data file and every column |
| `docs/metadata_enrichment_guide.md` | The LLM labels of Video 8: allowed values, the prompt and how it was arrived at |
| `work/` | What you keep from one notebook to the next, and the files you submit |
| `data/` | The course data. It is downloaded by the setup cell and never committed |

## What you write

| Notebook | You write | In | Check |
|---|---|---|---|
| `05_time_split` | `temporal_split`, `eligible_items` | `src/recsys/splits.py` | `check("splits")` |
| `06_popularity` | `PopularityRecommender.fit`, `.recommend` | `src/recsys/recommenders/popularity.py` | `check("popularity")` |
| `08_enrich_embed` | `validate` and `item_text` | `src/recsys/enrich.py` and `src/recsys/text.py` | `check("enrich")` |
| `09_seed_item` | `ContentRecommender._profile_items`, `._profiles` | `src/recsys/recommenders/content.py` | `check("content")` |
| `11_compare` | `positives_by_user`, `precision_at_k`, `recall_at_k`, `ndcg_at_k`, `catalog_coverage` | `src/recsys/evaluate.py` | `check("evaluate")` |

`04_practice_feedback`, `07_practice_similarity`, `10_practice_metrics` and `12_practice_errors` are practice
notebooks. They are not graded, and each exercise in them has a self-check and a solution you can open.

### How an exercise is laid out

Every function you write sits between two marker lines, `# BEGIN SOLUTION m1` and `# END SOLUTION m1`. Between
them you find a guide, written as comments, and one line that raises an error until you replace it:

- **What you are given:** the type of each argument, its columns, and a small example.
- **What is already written for you:** the helpers you may call, and where they are defined.
- **What you return:** the result, with its name and its layout on the same example.
- **Steps:** the order in which to build it.
- **Check yourself:** the check to run, and what it tests.

Write your code in place of the `raise NotImplementedError(...)` line, and keep the two marker lines.

### How a notebook checks your work

A notebook in which you write functions has three cells that work together:

1. **Your turn** names the functions and the file.
2. **The check cell**, `check("splits")`, runs the tests of those functions and reloads your code, so the cells
   after it use what you just wrote.
3. **The last cell**, `finish("splits")`, runs the check again. When it passes, it records the pass in
   `work/progress.json` and pushes your work to your repository.

A function you have not written yet raises an error that names the notebook to go back to.

## Two datasets

- `lab`: 15,000 users. Your exercises and your project use this one.
- `demo`: 3,000 different users and the same movies. The videos show this one, so a number in a video never
  matches a number in your lab.

`setup("lab")` or `setup("demo")` in a notebook's first cell chooses the dataset for the session.
