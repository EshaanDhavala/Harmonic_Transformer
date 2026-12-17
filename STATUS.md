# Status

Last updated: 2026-12-16

## Done
- Parser, tokenizer, cadence labels, splits, baselines, model, hooks, patching, statistics, all tested.
- Hypotheses and pass marks committed before any model was trained.
- Experiment code 01 to 08 written and smoke-tested on throwaway models.

## Running
- `python -m src.train.sweep` under caffeinate (log: `logs/sweep.log`, resumable, checkpoints in `checkpoints/`).
  This is the second recipe. The first never learned to copy; see decision 12. Check with `pgrep -fl src.train.sweep`.

## Next
1. `make experiments` (validation). Put the outcomes in `writeup/templates/outcomes.md`.
2. `experiments/08_locked_test/run.py`, once, after choices are frozen.
3. Templates for the paper and README, then `make report`. Claims text in `dashboard/app.js`, then `make dashboard`.
4. Finish `learn/` (results, interview questions, exercises), fresh-clone check, skeptical reread.
