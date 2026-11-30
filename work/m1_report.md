# Discovery Baseline v1: report

Fill in every table and answer every question, on the **lab** data. Replace each `…` and each line in
*italics*. The project brief (`modules/m1_foundations/project/brief.md`) says how this report is assessed.
Keep your own writing to about one page beyond the tables.

- **Name:** …
- **Repository:** …
- **Date:** …

## 1. What was fitted on what

| Stage | Fitted on (period, dates) | Judged on (period, dates) | Evaluated users | Eligible movies |
|---|---|---|---|---|
| Validation | … | … | … | … |
| Test | … | … | … | … |

- **Text encoder** (`encoder.name` in `src/recsys/course.yaml`): …
- **When did you open the test period, and what had you decided before you did?**
  *One or two sentences.*

## 2. Results

Copy the two tables that `11_compare` prints, to three decimals.

**Validation**

| Recommender | Precision@10 | Recall@10 | NDCG@10 | Coverage@10 |
|---|---|---|---|---|
| Popularity | … | … | … | … |
| TF-IDF | … | … | … | … |
| Embeddings | … | … | … | … |

**Test (opened once)**

| Recommender | Precision@10 | Recall@10 | NDCG@10 | Coverage@10 |
|---|---|---|---|---|
| Popularity | … | … | … | … |
| TF-IDF | … | … | … | … |
| Embeddings | … | … | … | … |

## 3. Who each recommender serves

From the table under "Where does each one work best?" in `11_compare`, on validation. The line printed above that
table gives the two group sizes.

| | Size of the group | Popularity | TF-IDF | Embeddings |
|---|---|---|---|---|
| NDCG@10, new users | … users | … | … | … |
| NDCG@10, users with 100 or more ratings | … users | … | … | … |
| Recall@10 on head movies | | … | … | … |
| Recall@10 on long-tail movies | | … | … | … |
| Recall@10 on cold movies | | … | … | … |
| Share of recommendations outside the head | | … | … | … |

## 4. Three users, read

Choose three evaluated users: one new user, one with 100 or more ratings, and one of your choice. For each, run
the cell under "Inspect individual lists" in `11_compare` and copy the table it prints (three lists side by side,
with `*` marking a hit). That cell picks one user in the line that sets `user`; change that line to pick another.
Then say what you see.

**User 1 (new user), id …**

*The table.*

*Two sentences: what did each recommender get right or wrong for this user, and why?*

**User 2 (100 or more ratings), id …**

*The table.*

*Two sentences.*

**User 3 (your choice), id …**

*The table.*

*Two sentences, and why you chose this user.*

## 5. Decision note

Two to four sentences each.

1. **What counts as a positive.** *What is a like, and why is a movie a user never rated not a negative?*
2. **What may be recommended.** *Which movies are eligible when you judge a window, and what would go wrong if you
   used the whole catalog?*
3. **Enrichment.** *What was the LLM given, and what was it not given? What did your five-movie sample show: which
   values did your check drop, if any?*
4. **Fallbacks.** *What does a user with no history get? What happens to a movie whose text is unusable?*
5. **Where each recommender works best.** *One sentence per recommender, each with a number from section 3.*

## 6. One limitation

*One paragraph. Name a group of users or movies, quote a number for it from your own tables, and say what that
number cannot tell you.*
