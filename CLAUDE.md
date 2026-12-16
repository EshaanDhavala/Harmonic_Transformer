# Harmonic Transformer: working notes for Claude

## Goal
Train a small from-scratch transformer to predict the next chord in pop songs, then find out
with causal tests (ablation, activation patching) whether any attention head implements
authentic-cadence (V to I) detection. If there is no such head, that is the result.

## Read first when resuming
1. `STATUS.md` (done, next, how to continue)
2. `docs/decisions.md` (every choice and why)
3. `docs/hypotheses.md` (every test, written before it was run, failures kept)

## Rules
- No `nn.Transformer`, `nn.MultiheadAttention` or `F.scaled_dot_product_attention`.
- Split by song group, never by window. Duplicates and covers share a split.
- The test songs are locked. `load_split("test")` needs `unlock_test=...` and logs each use in
  `results/test_access_log.json`. They are opened once, for the final confirmation.
- Settings are chosen on validation only.
- Hypothesis and pass mark go into `docs/hypotheses.md` and get committed before the run.
- Every number in the paper, README and dashboard comes from a file in `results/`.
  Edit the template or the code, not the generated file.
- Never commit `learn/`, `checkpoints/`, `data/processed/`, `logs/`, or secrets. Never force-push.
- Don't touch other projects. Another project may be training on this Mac: never stop it.
- Small commits to main, plain human messages.

## Layout
- `src/data/` parser, tokenizer, cadence labels, splits, batches
- `src/model/` attention, positions, block, model (with hook points)
- `src/train/` training loop and count-based baselines
- `src/interp/` hooks, ablation, patching, statistics
- `experiments/NN_name/` one question each: README (hypothesis, pass mark, outcome) and `run.py`
- `results/` saved outputs (committed); `writeup/` paper; `dashboard/` static page
- `tests/` run with `make test`

## Commands
See the `Makefile`: `make test`, `make data`, `make train`, `make experiments`, `make report`,
`make all`.
