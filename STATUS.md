# Status

Last updated: 2026-12-16

## Done
- Everything in the build plan: data, baselines, model, five trained seeds, experiments 01 to 09, locked test (opened once),
  paper, dashboard, README and the private `learn/` guide.
- Main result: no attention head detects V to I. It is a lookup that works without attention, and attention copies.

## Running
- A full rerun from a fresh clone (`make all`), to check that the results reproduce.

## If you come back to this
- Numbers: edit `writeup/templates/` and run `make report`. Never edit `README.md` or `writeup/paper.md` directly.
- `checkpoints/` is not in git. `make train` rebuilds it in about 3 hours.
- Possible next step: hide the key from the model and repeat experiments 02 to 09 with new hypotheses and fresh test songs.
