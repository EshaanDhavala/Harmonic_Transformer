# Harmonic Transformer

I trained a small transformer from scratch to predict the next chord in pop songs, then tested whether any of its attention
heads detects the V to I cadence.

**No head does.** {{n_cadence_heads}} of {{n_heads_all}} heads passed, across five trained models, and the same held on songs kept
locked until the end.

- The model does learn V to I, but as a lookup from the current chord to the next. With all attention removed, V's effect is
  still there ({{t_V_kept_no_heads_range}} of its normal size).
- Attention copies. In all five models the four middle-layer heads look up what followed this chord last time. They account
  for {{t_history_restored_range}} of what the model gains from having already heard a song's V to I.

**Perplexity {{t_ppl_model}}** on the test songs, against {{t_ppl_tri}} for a trigram and {{t_ppl_tricopy}} for a trigram that also copies.

![Who carries the effect of V](writeup/figures/3_effect_of_V.png)

## How it works

```
890 chord files  ->  key-relative chords  ->  transformer (my own attention)  ->  remove or swap parts  ->  evidence
 McGill Billboard     V, I, vi, ...            {{layers}} layers, {{n_heads}} heads, 5 seeds     ablation, patching       per claim
```

| Where | What |
|---|---|
| [writeup/paper.md](writeup/paper.md) | The full write-up, with limits |
| [docs/hypotheses.md](docs/hypotheses.md) | Every test and its pass mark, written before it was run, with outcomes |
| [docs/decisions.md](docs/decisions.md) | Every choice and why, including what went wrong |
| `src/` | Parser, tokenizer, model, training, hooks and statistics |
| `experiments/` | One folder per question |
| `dashboard/index.html` | Step through a song and see the predictions, attention and evidence |
| `results/` | Saved outputs that every number here comes from |

## Run it

```bash
pip install -r requirements.txt       # Python 3.12
make test                             # a few seconds
make data report                      # redraw figures and refill every number from results/
make all                              # everything from the raw files, about 3 hours on an M3 laptop
open dashboard/index.html
```

## Status

Finished. The main limits:

- The model is told the key, so it never has to work out which chord is V.
- It is small and saw {{train_songs}} songs. The result is about these models, not all transformers.
- My first measure turned out to be mostly about how common I is. I added a better test before opening the test songs, and
  the paper says which is which.
- On moves a song has not made before, a plain bigram still predicts better.

Next: take the key away from the model and see whether a cadence head appears when it has to find V itself.

Data: the McGill Billboard corpus by Burgoyne, Wild and Fujinaga (CC0), included in `data/raw/`.
