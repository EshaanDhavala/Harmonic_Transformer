# 08. Does it all hold on songs nobody has looked at?

**Tests:** H6 in [docs/hypotheses.md](../../docs/hypotheses.md)

**Method.** Run 01 to 07 and 09 unchanged, once, on the locked test songs and compare every verdict with validation. The script refuses to run again without `--again`.

**Pass mark (set before running).** Every claim gets the same verdict as on validation. Any that does not is reported as not confirmed.

**Run.** `python experiments/08_locked_test/run.py` writes `results/test/08_locked_test.json`.

## Outcome

<!-- outcome -->
**All verdicts were the same as on validation.** Changed: none. Run once, on 2026-12-16.
<!-- /outcome -->
