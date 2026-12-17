# 01. Is the model worth interpreting?

**Tests:** H0 in [docs/hypotheses.md](../../docs/hypotheses.md)

**Method.** Score the transformer (5 seeds) and five count-based baselines on every chord, then split the score by whether the chord move was already heard in the song.

**Pass mark (set before running).** Loss difference against the bigram and the trigram below zero with the whole interval below zero, and perplexity at least 10% lower than the trigram's, for every seed. The trigram + copy baseline is reported beside it either way.

**Run.** `python experiments/01_model_vs_baselines/run.py` writes `results/01_model_vs_baselines.json`.

## Outcome

<!-- outcome -->
**Passed.** Perplexity 2.94 on validation and 2.67 on test, against 13.33 and 11.94 for the trigram and 3.55 and
3.04 for trigram + copy. It loses to the bigram on moves new to the song, and to trigram + copy on top guesses right.
<!-- /outcome -->
