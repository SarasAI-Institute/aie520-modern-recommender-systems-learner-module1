# Setup: Colab or your own machine

The course runs in **Google Colab** (recommended; nothing to install) or **on your own machine**, on macOS, Linux or
Windows (WSL). Every notebook starts with the same setup cell, so the same notebook works in both.

## What you need

| | Colab | Your own machine |
|---|---|---|
| A GitHub account with access to the course's starter repository | yes | yes |
| A GitHub personal access token | yes; stored in Colab Secrets as `GITHUB_TOKEN` | yes; in `.env` as `GITHUB_TOKEN` |
| Python | provided (3.13) | 3.13, installed by `uv` |
| A Claude or ChatGPT subscription, or an API key | for Module 1, Video 8 (LLM enrichment) | same |

**Creating a GitHub token:**
- **Simplest:** GitHub → Settings → Developer settings → Personal access tokens → **Tokens (classic)** → Generate
  new token, with the **`repo`** scope and an expiry date.
- **Fine-grained token:** works too. It needs Contents: read on the course's starter repository, and Contents: read
  and write on your own repository. The organization may have to approve it before it works.

The same token downloads the course data and pushes your work to your repository. If it is missing or cannot read
the repository, `setup()` stops with a message that says so.

## Your course repository

You work in **your own copy** of the course's starter repository. Its name has the form
`your-username/your-repository`, and you need it in the steps below. The notebooks clone it, you edit the course
code in it (`src/recsys/…`), and your work is pushed back to it.

## Option A: Google Colab

In Colab the first cell of every notebook clones your repository into `/content/course`, installs it, and downloads
the data.

1. **Open the notebook.** In Colab: **File → Open notebook → GitHub**, tick **Include private repos**, and
   authorize Colab when asked. Choose your repository and `modules/m1_foundations/notebooks/03_starter.ipynb`.
2. **Add secrets.** Click the **key icon** in the left sidebar, add each secret, and turn on **Notebook access**:

   | Secret | Value |
   |---|---|
   | `GITHUB_TOKEN` | your token |
   | `COURSE_REPO` | your repository, e.g. `your-username/my-aie520` |
   | `COURSE_BRANCH` | optional; the branch to work on (defaults to the repository's default branch) |

3. **Run all.** The first cell clones, installs (1–2 minutes) and downloads the data (about 35 MB). In a new
   session it runs again from scratch, because Colab starts empty each time.

```python
from recsys.env import setup
setup("lab")    # or setup("demo"): every loader then uses that dataset for the rest of the session
```

**Two datasets.** `lab` is the dataset you do your graded work on. `demo` has different users and the same movies:
it is the one the videos show, so a number in a video never matches a number in your lab.

**What's in the data:** [`docs/data_contract.md`](data_contract.md) describes every file and column; a copy,
`DATA_CONTRACT.md`, comes with the data.

**Editing course code.** After you change a file in `src/recsys/`, run the notebook's check cell: it tests your
code and reloads it, so later cells use the new version. To reload without a check, run
`from recsys.env import reload_course; reload_course()`, then re-run the cells that create your objects.

### Before you close Colab: save your work

Colab deletes everything when the session ends, so save three things:

| What | How |
|---|---|
| **Notebooks** (the one you have open) | **File → Save a copy in GitHub** → your repository, your branch, the same path (e.g. `modules/m1_foundations/notebooks/03_starter.ipynb`), with a short message |
| **Code** you changed in `src/recsys/…` | Run the notebook's last cell, "Before you move on". It runs the notebook's checks and, when they pass, pushes |
| **What a notebook saved** for later (the `work/` folder) | The same cell |

**Pass, then push.** Every notebook in which you write functions ends with `finish(...)`. It runs that notebook's
checks. When they all pass, it records the pass in `work/progress.json` and calls `save_work()`, which commits
everything you changed in `/content/course` and pushes it to your repository. That includes the `work/` folder:
your progress and the files you submit ([`work/README.md`](../work/README.md)). A later notebook, opened in a new
session, starts from what you pushed, and its first cell after the setup lists which earlier checks have passed.

If a check fails, nothing is pushed. To keep unfinished work before you close Colab, run
`from recsys.env import save_work; save_work("Module 1: popularity, not finished")` yourself. If you close a session
without either, that session's code is gone. Data, caches and `.env` are never included. Your token is used for
that push only, and it is never printed or stored in the repository.

Notebooks you open in Colab live in Colab, not in `/content/course`, so `save_work()` doesn't include them. Always
use **Save a copy in GitHub** for notebooks.

## Option B: your own machine

### 1. Install `uv`

- **macOS / Linux:** `curl -LsSf https://astral.sh/uv/install.sh | sh`
- **Windows:** use WSL (Windows Subsystem for Linux). In PowerShell as administrator: `wsl --install`, restart, open
  the Ubuntu app, then run the Linux command above inside it. Do everything else inside WSL too.

### 2. Get the code and the environment

```bash
git clone https://github.com/your-username/your-repository.git
cd your-repository
uv sync --extra embed            # creates .venv with Python and all course packages
cp .env.example .env             # then fill in what you use (see below)
```

### 3. Get the data and check everything works

Put your token in `.env` (`GITHUB_TOKEN=...`), then:

```bash
uv run python -c "from recsys.env import setup; setup('lab'); setup('demo')"   # about 57 MB, verified
uv run pytest                    # see the next paragraph for what to expect
uv run jupyter lab               # open modules/m1_foundations/notebooks/
```

**What `uv run pytest` shows at the start.** The tests of the functions you have not written yet fail, and each
failure names the function and the notebook that teaches it:
`NotImplementedError: temporal_split is yours to write (src/recsys/splits.py) …`. Every other test passes. As you
work through the module, the failures go away one notebook at a time.

## LLM access for metadata enrichment (Module 1, Video 8)

Set `LLM_BACKEND` in `.env`, or in Colab Secrets:

| `LLM_BACKEND` | Uses | Needs |
|---|---|---|
| `claude-cli` | Claude subscription | Claude Code installed and logged in (`claude` on your PATH) |
| `codex-cli` | ChatGPT subscription | Codex CLI installed and logged in (`codex` on your PATH) |
| `anthropic` | Anthropic API, billed per token | `ANTHROPIC_API_KEY`, `uv sync --extra llm` |
| `openai` | OpenAI API, billed per token | `OPENAI_API_KEY` and `OPENAI_MODEL`, `uv sync --extra llm` |

A subscription usually does **not** include API keys; the API is billed separately. The two command-line options use
your subscription directly. In the course you only enrich a small sample yourself (five movies, once, for the
Module 1 project); the full catalog comes pre-enriched with the data.

**In Colab** the two command-line tools are not available, so use an API key: add `ANTHROPIC_API_KEY` (or
`OPENAI_API_KEY` and `OPENAI_MODEL`) to Colab Secrets and give the notebook access. That is enough; you do not
need to set `LLM_BACKEND`. `08_enrich_embed` installs the API libraries in its setup cell. The sample is saved in
`work/` and pushed with your code, so you run it once.
