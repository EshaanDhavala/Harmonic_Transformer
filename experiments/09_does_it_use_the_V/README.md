# 09. How much of the prediction is due to V itself?

**Tests:** H7 in [docs/hypotheses.md](../../docs/hypotheses.md)

**Added after** the validation results of 01 to 07, before the test songs were opened. Experiment 03 could not
answer its question: swapping V barely moved the measure used there, which mostly reflects how common I is.

**Method.** Same pairs as 03 (V against a chord that rarely leads to I). The measure is now the log-odds of I against all
other chords, leaving out V and the swapped-in chord. Patch and ablate every head, all heads and all MLPs. The
planted head from 04 is used as a positive control.

**Pass mark (set before running).** H7a: the V effect is at least 0.5. H7b: one head restores at least 20% of it, is
needed for at least 10%, and beats the same patch at other new moves. H7c: at least 50% is left with no attention at all.
Each in at least 4 of 5 seeds.

**Run.** `python experiments/09_does_it_use_the_V/run.py` writes `results/09_does_it_use_the_V.json`.

## Outcome

<!-- outcome -->
**The model uses V, no head carries it, and it does not need attention.** V effect 1.13 to 1.64 on validation and 0.95 to 1.68 on test. Best
single head 19% [12%, 28%]; all MLPs 71% to 108%; left without attention 181% to 265%. The planted head was found.
<!-- /outcome -->
