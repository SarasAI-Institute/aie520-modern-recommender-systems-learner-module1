# What you keep from one notebook to the next

This folder is part of your repository. Notebooks save here what a later notebook, or your grader, needs.
`<dataset>` in a file name is `lab` or `demo`.

| File | Written by | Read by |
|---|---|---|
| `progress.json` | the last cell of every notebook with a check (`finish(...)`) | the first cell of later notebooks (`needs(...)`), and your grader |
| `m1_attributes_sample_<dataset>.jsonl` | Module 1, `08_enrich_embed` | your grader (the LLM sample you submit); the notebook shows it again without calling the LLM |
| `m1_results_<dataset>.md` | Module 1, `11_compare`: the result tables of your project, written from your run | your grader, and you when you write the report |
| `m1_report.md` | you: the Module 1 project report, filled in from the template that is already there | your grader (`modules/m1_foundations/project/brief.md`) |

**Pass, then push.** Colab deletes everything when a session ends. The last cell of a notebook, "Before you move
on", runs that notebook's checks. When they pass, it records the pass in `progress.json` and pushes this folder
together with your code to your repository. The next session's setup cell clones the repository again, so
everything here is back. If a check fails, nothing is pushed; to keep unfinished work, run `save_work("...")`
yourself (`docs/setup.md`).

What was not pushed is gone. A later notebook then says so: it lists the checks without a pass on record.

Only what fits in a repository is kept here: small files with no course data.
