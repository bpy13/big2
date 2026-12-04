
- 2026-12-05 (slot 1, Task 69): test job 806 fails `python/tests/test_differential.py` (`four_card_plays[*]`, `liability[*]`) in the big2-workers checkout; Task 69 touched only `experiments/selfplay_luck.py` (table hours), so likely the checkout's `_core` build is older than the 2026-12-01 rules (the 包 jobs use `runs/p6_bao/site2` instead). Not rebuilt here: queue jobs load this checkout.
