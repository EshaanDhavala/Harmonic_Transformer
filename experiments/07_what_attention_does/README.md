# 07. If not cadences, what is attention for?

**Tests:** H5a, H5b, H5c in [docs/hypotheses.md](../../docs/hypotheses.md)

**Method.** Find induction heads on random chords played twice. Remove them and compare the cost on moves heard before and on new moves. Then edit what followed earlier V chords, leaving the recent chords alone, and patch only those heads back.

**Pass mark (set before running).** H5a: an induction head in every seed (score 0.3 or more). H5b: at least 3 times the cost on repeated moves. H5c: the edit lowers the logit difference and the induction heads restore at least 50%. H5b and H5c in at least 4 of 5 seeds.

**Run.** `python experiments/07_what_attention_does/run.py` writes `results/07_what_attention_does.json`.

## Outcome

<!-- outcome -->
**All three passed in all five seeds.** The four middle-layer heads copy. They restore 88% to 93% of a repeated V to I on validation and
89% to 94% on test.
<!-- /outcome -->
