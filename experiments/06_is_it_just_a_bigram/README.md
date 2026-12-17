# 06. Does V to I need attention, and does the model know more than a lookup table?

**Tests:** H3, H4a, H4b in [docs/hypotheses.md](../../docs/hypotheses.md)

**Method.** Remove all attention heads at once, or all MLPs. Test whether the model can tell which V chords will resolve better than a trigram can. Swap the chord before V and see if the model cares.

**Pass mark (set before running).** H3: at least 50% of the logit difference survives without attention, lower end above 50%. H4a: AUC difference above zero. H4b: the shift is above zero and at least 10% of the effect of swapping V. Each in at least 4 of 5 seeds.

**Run.** `python experiments/06_is_it_just_a_bigram/run.py` writes `results/06_is_it_just_a_bigram.json`.

## Outcome

<!-- outcome -->
**H3 passed, H4a passed, H4b failed, and both passes need care.** The logit difference that survives without attention is mostly "I is common".
The edge in H4a (0.80 to 0.84 against 0.69) disappears on the first V of a song (0.69 to 0.78 against 0.74), so it is
probably copying. That check is `first_V_check.py`, added afterwards.
<!-- /outcome -->
