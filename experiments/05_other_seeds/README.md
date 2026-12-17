# 05. Is the answer the same for models trained from other seeds?

**Tests:** H2 in [docs/hypotheses.md](../../docs/hypotheses.md)

**Method.** Compare the verdict of 04 across five independently trained models.

**Pass mark (set before running).** The same answer in at least 4 of 5.

**Run.** `python experiments/05_other_seeds/run.py` writes `results/05_other_seeds.json`.

## Outcome

<!-- outcome -->
**Passed.** All five models give the same answer: no cadence head.
<!-- /outcome -->
