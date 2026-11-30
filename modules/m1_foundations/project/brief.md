# Discovery Baseline v1: project brief (draft)


## You will submit

1. A runnable notebook or script that loads the course data through `recsys.data` (files and columns: `docs/data_contract.md`).
2. Your own `temporal_split` and `eligible_items`, passing `tests/test_splits.py`.
3. Three recommenders: popularity, TF-IDF content and embedding content.
4. Enriched metadata for a sample of movies (`08_enrich_embed`): the saved sample `work/m1_attributes_sample_lab.jsonl`, which holds the raw replies, your validated attributes and their problems, the LLM and the prompt version; and the encoder version.
5. One evaluation report: Precision@10, Recall@10, NDCG@10, catalog coverage, segment counts (returning vs new users, warm vs cold movies) and three inspected lists.
6. A decision note covering the feedback definition, catalog eligibility, enrichment scope and the fallback for an unknown user.

## Met when

- [ ] All three recommenders run.
- [ ] The evaluator passes the hand-worked example (`tests/test_evaluate.py`).
- [ ] The time split passes the boundary tests.
- [ ] Test-period information is not used for fitting.
- [ ] Enrichment uses only each movie's own text.
- [ ] You explain one limitation of your results.

Beating popularity is not required.
