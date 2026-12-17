# 04. Does any head pass every test?

**Tests:** H1, plus its positive control in [docs/hypotheses.md](../../docs/hypotheses.md)

**Method.** Combine the saved results of 02 and 03 into six yes/no checks per head. `positive_control.py` plants an artificial cadence head of known strength and checks that the same code finds it.

**Pass mark (set before running).** A cadence head passes all six. The positive control passes if a planted push of 1 or 2 logits is found, and nothing else is.

**Run.** `python experiments/04_is_it_a_cadence_head/run.py` writes `results/04_is_it_a_cadence_head.json`.

## Outcome

<!-- outcome -->
**None.** 0 of 60 heads on validation and 0 of 60 on test. The planted head is found from
0.5 logits up, and nothing else is.
<!-- /outcome -->
