# 02. Which heads does the model need at cadences?

**Tests:** H1 A, B (and the numbers for C, D, F) in [docs/hypotheses.md](../../docs/hypotheses.md)

**Method.** Replace one head's output everywhere with its training-set average (and, separately, with zeros) and measure the drop in logit difference at V to I moves that are new to the song. The same drop is measured at matched non-cadence moves, at IV to I, and against a random push of equal size.

**Pass mark (set before running).** Drop at least 10% of the unablated logit difference, Holm-adjusted p < 0.05 over all heads, and zero ablation agrees.

**Run.** `python experiments/02_head_ablation/run.py` writes `results/02_head_ablation.json`.

## Outcome

<!-- outcome -->
Not run yet.
<!-- /outcome -->
