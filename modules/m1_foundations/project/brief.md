# Discovery Baseline v1: project brief

You build a first working recommender for the course's movie data and measure it without any information from the
future. The project is done when your code passes its checks on the **lab** data and your report shows that you
can read your own results.

## What you submit

Everything is in your repository. Nothing is uploaded anywhere else.

| # | What | Where | How it gets there |
|---|---|---|---|
| 1 | **Your code:** the functions you wrote in notebooks 05, 06, 08, 09 and 11 | `src/recsys/` | The last cell of each of those notebooks, `finish(...)`, runs the check and pushes |
| 2 | **Your checks on record** | `work/progress.json` | Written by the same cell when a check passes |
| 3 | **Your LLM sample:** five movies with the raw replies, your validated attributes and the problems you reported | `work/m1_attributes_sample_lab.jsonl` | `08_enrich_embed`, with `RUN_LLM = True`, run once |
| 4 | **Your results:** what each stage was fitted on, every recommender's metrics, and where each one works best | `work/m1_results_lab.md` | The "For your project" cell at the end of `11_compare`. You copy no number by hand |
| 5 | **Your report** | `work/m1_report.md` | You fill in the template that is already there |

Run every notebook with `setup("lab")`. The videos use the demo dataset, so your numbers will differ from theirs.

## How it is assessed

The project is assessed **Met** or **Not Yet**. It is Met when every row below is satisfied. A project that is
Not Yet comes back with the rows to revise, and you resubmit.

| | Criterion | Evidence | Checked by |
|---|---|---|---|
| 1 | The split never lets a rating cross a period boundary, and a movie is eligible only once it exists | `check("splits")` passed | the tests |
| 2 | Popularity counts training likes only and never recommends a movie the user has rated | `check("popularity")` passed | the tests |
| 3 | An LLM reply is checked against the allowed values, and a movie's text is built from its own fields | `check("enrich")` passed | the tests |
| 4 | A user's profile is built from their most recent likes | `check("content")` passed | the tests |
| 5 | Your evaluator reproduces the hand-worked example of Video 10: 0.40, 0.67 and 0.70 | `check("evaluate")` passed | the tests |
| 6 | All three recommenders run on the lab data | The results file: popularity, TF-IDF and embeddings, on validation and on test | your grader |
| 7 | Nothing from the test period was used to fit or to choose | The results file shows what each stage was fitted on and judged on. Report, section 1: when you opened the test period, and what you had decided before | your grader |
| 8 | Enrichment used only each movie's own text | The LLM sample, and report section 3, answer 3: what the LLM was given and what it was not | your grader |
| 9 | You can read your results | Report, sections 2 to 4: three users' lists with a comment each, the decision note, and one limitation that names a group of users or movies and a number from your results file | your grader |

## What is not required

**Beating popularity is not required.** What counts is that your numbers are measured correctly and that you can say
where each recommender works and where it does not.

Your report needs no more than about one page of your own writing.
