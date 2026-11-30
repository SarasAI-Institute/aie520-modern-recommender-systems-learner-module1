# Course data

Nothing in this folder is committed: `setup()` downloads the data, and it stays on the machine it was downloaded to.

## Layout (inside the data root)

The data root is `RECSYS_DATA` if set, otherwise `data/` in a clone of this repository, otherwise `./data` in the
working directory (Colab).

| Folder | Variant | Contents |
|---|---|---|
| `course_subset/` | `lab` | 15,000 users, 2.3M ratings: graded work |
| `demo_subset/` | `demo` | 3,000 different users, 446k ratings: code-along videos |
| `cache/` | | Results that can be computed again, such as the embeddings you compute yourself. Deleted with the session in Colab, so no notebook relies on it from an earlier session. What a later notebook or your grader needs is kept in the repository's `work/` folder |

Each variant folder has the same files: `ratings.csv`, `items.csv`, `items_enriched.csv`,
`item_attributes.csv` and `item_embeddings.npz`, plus `manifest.json` and `DATA_CONTRACT.md`. **Every file and column is described in
`docs/data_contract.md`**, the single reference.

You build the time split and the eligible catalog yourself from the dates in `src/recsys/course.yaml`; the
files deliberately carry no period labels. See `docs/data_contract.md`.

## Getting the data

```python
from recsys.env import setup
setup("lab")                      # downloads if missing, verifies checksums
setup("demo", source="/path/to/aie520-data-2026.11.1-demo.tar.gz")   # or from a local archive
```

