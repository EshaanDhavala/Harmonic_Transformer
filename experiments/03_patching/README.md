# 03. Which parts carry the fact that the current chord is V?

**Tests:** H1 E in [docs/hypotheses.md](../../docs/hypotheses.md)

**Method.** Take each new V to I and make a copy that differs only in the last chord: V becomes another chord of the same family that rarely leads to I and has not been heard in the song. Copy one part's clean output at that position into the corrupted run and see how much of the answer comes back. Also run in reverse.

**Pass mark (set before running).** One head restores at least 20% of the gap, lower end of the interval above 10%.

**Run.** `python experiments/03_patching/run.py` writes `results/03_patching.json`.

## Outcome

<!-- outcome -->
Not run yet.
<!-- /outcome -->
