# 03. Which parts carry the fact that the current chord is V?

**Tests:** H1 E in [docs/hypotheses.md](../../docs/hypotheses.md)

**Method.** Take each new V to I and make a copy that differs only in the last chord: V becomes another chord of the same family that rarely leads to I and has not been heard in the song. Copy one part's clean output at that position into the corrupted run and see how much of the answer comes back. Also run in reverse.

**Pass mark (set before running).** One head restores at least 20% of the gap, lower end of the interval above 10%.

**Run.** `python experiments/03_patching/run.py` writes `results/03_patching.json`.

## Outcome

<!-- outcome -->
**Not informative, and that was a flaw in the measure.** Swapping V moves the logit difference only from 2.52 to 2.84 to
1.80 to 2.80, so there is almost nothing to restore and the shares are unstable. [Experiment 09](../09_does_it_use_the_V/README.md)
repeats the question with a measure that does react to V.
<!-- /outcome -->
