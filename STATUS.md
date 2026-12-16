# Status

Last updated: 2026-12-16

## Done
- Parser, tokenizer, cadence labels, splits, baselines, model, hooks, patching, statistics, all tested.
- Hypotheses and pass marks committed before any model was trained.
- Experiment code 01 to 08 written and smoke-tested on throwaway models.

## Running
- `logs/wait_then_sweep.sh` waits for `~/Desktop/Projects/Play_Prediction/logs/holdout/DONE`, then runs
  `python -m src.train.sweep` under caffeinate (log: `logs/sweep.log`, resumable, checkpoints in `checkpoints/`).
  Check with `pgrep -fl wait_then_sweep` and `pgrep -fl src.train.sweep`.

## Next
1. `make experiments` (validation), fill in outcomes in `docs/hypotheses.md` and the READMEs.
2. `experiments/08_locked_test/run.py`, once, after choices are frozen.
3. `writeup/build.py`, dashboard page, `learn/` guide, README, fresh-clone check.
