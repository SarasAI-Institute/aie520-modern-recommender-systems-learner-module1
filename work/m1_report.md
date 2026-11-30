# Discovery Baseline v1: report

Your numbers are not in this file. The last part of `11_compare` saves them in `work/m1_results_lab.md`, straight
from your run, so you copy nothing by hand. This report is the part only you can write: what you see in those
numbers. Replace each `…` and each line in *italics*.

The project brief (`modules/m1_foundations/project/brief.md`) says how this report is assessed. Keep your own
writing to about one page.

- **Name:** …
- **Repository:** …
- **Date:** …

## 1. Your results file

Before you write, check that `work/m1_results_lab.md` is there and comes from your final run on the **lab** data.
If you changed any code since, run `11_compare` again through its "For your project" cell.

- **Text encoder** (`encoder.name` in `src/recsys/course.yaml`): …
- **When did you open the test period, and what had you decided before you did?**
  *One or two sentences.*

## 2. Three users, read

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

## 3. Decision note

Two to four sentences each.

1. **What counts as a positive.** *What is a like, and why is a movie a user never rated not a negative?*
2. **What may be recommended.** *Which movies are eligible when you judge a window, and what would go wrong if you
   used the whole catalog?*
3. **Enrichment.** *What was the LLM given, and what was it not given? What did your five-movie sample show: which
   values did your check drop, if any?*
4. **Fallbacks.** *What does a user with no history get? What happens to a movie whose text is unusable?*
5. **Where each recommender works best.** *One sentence per recommender, each with a number from your results
   file.*

## 4. One limitation

*One paragraph. Name a group of users or movies, quote a number for it from your results file, and say what that
number cannot tell you.*
