# Status

Last updated: 2026-12-17

## Done
- Everything in the build plan: data, baselines, model, five trained seeds, experiments 01 to 09, locked test (opened once),
  paper, dashboard, README and the private `learn/` guide.
- Main result: no attention head detects V to I. It is a lookup that works without attention, and attention copies.

## Checked
- Full rerun from a fresh GitHub clone with a new environment (`make all`, about 3 hours, same Mac): every saved result
  came out identical, and so did every pixel of the figures. Not tried on another machine, where small differences are possible.
- The rerun opened the test songs again in its own copy, only to reproduce. Nothing was changed because of it.

## If you come back to this
- Numbers: edit `writeup/templates/` and run `make report`. Never edit `README.md` or `writeup/paper.md` directly.
- `checkpoints/` is not in git. `make train` rebuilds it in about 3 hours.
- Possible next step: hide the key from the model and repeat experiments 02 to 09 with new hypotheses and fresh test songs.
