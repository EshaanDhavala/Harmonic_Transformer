"""Choose the settings on validation, then train the five seeds used everywhere else.

    python -m src.train.sweep           # resumable; skips anything already finished

Stage 1 tries layers x width (2 seeds each, kept apart from the final seeds). Stage 2 changes one thing
at a time on the winner: dropout, share of transposed songs, sinusoidal positions. The lowest mean
validation loss wins, except that a smaller model is preferred if it is within 0.01 of the best, because
every head gets examined later. Stage 3 trains seeds 0-4 with the chosen settings. Stage 4 takes the two
parts of the training recipe away again, to see which one matters.
"""

from __future__ import annotations

import json
import multiprocessing as mp

import torch

from src.data.dataset import ROOT
from src.model.transformer import Config
from src.train.train import train

SWEEP_SEEDS = (100, 101)
FINAL_SEEDS = (0, 1, 2, 3, 4)
EPOCHS = 300
TOLERANCE = 0.01
WORKERS, THREADS = 3, 2                  # threads are fixed so a rerun on the same machine matches

START = dict(n_layers=2, d_model=128, dropout=0.1, position="rotary", embed_std=0.2, share_transposed=0.9)


def job(args) -> dict:
    name, s, seed = args
    torch.set_num_threads(THREADS)
    cfg = Config(n_layers=s["n_layers"], n_heads=4, d_model=s["d_model"], d_mlp=2 * s["d_model"],
                 dropout=s["dropout"], position=s["position"], embed_std=s["embed_std"])
    r = train(name, cfg, seed, epochs=EPOCHS, share_transposed=s["share_transposed"], verbose=False)
    print(f"{name:52s} {r['n_parameters']:>7d} params  val {r['val_loss']:.4f}  acc {r['val_accuracy']:.3f}"
          f"  best epoch {r['best_epoch']}", flush=True)
    return r


def tag(s: dict) -> str:
    return "sweep_L{n_layers}_D{d_model}_p{dropout}_{position}_e{embed_std}_t{share_transposed}".format(**s)


def score_all(pool, options: list[dict]) -> list[dict]:
    """Train every option with both sweep seeds; one summary row per option."""
    jobs = [(f"{tag(s)}_s{seed}", s, seed) for s in options for seed in SWEEP_SEEDS]
    results = iter(pool.map(job, jobs, chunksize=1))
    rows = []
    for s in options:
        runs = [next(results) for _ in SWEEP_SEEDS]
        rows.append({"settings": s, "parameters": runs[0]["n_parameters"],
                     "val_loss": [r["val_loss"] for r in runs], "val_accuracy": [r["val_accuracy"] for r in runs],
                     "best_epoch": [r["best_epoch"] for r in runs],
                     "mean_val_loss": sum(r["val_loss"] for r in runs) / len(runs)})
    return rows


def choose(rows: list[dict]) -> dict:
    best = min(r["mean_val_loss"] for r in rows)
    return min((r for r in rows if r["mean_val_loss"] <= best + TOLERANCE), key=lambda r: r["parameters"])


def brief(r: dict) -> dict:
    return {k: r[k] for k in ("seed", "n_parameters", "best_epoch", "val_loss", "val_accuracy", "hyper", "history")}


def main():
    with mp.get_context("spawn").Pool(WORKERS) as pool:
        rows = score_all(pool, [{**START, "n_layers": l, "d_model": w} for l in (2, 3, 4) for w in (64, 128)])
        first = choose(rows)["settings"]
        rows += score_all(pool, [{**first, "dropout": 0.0}, {**first, "dropout": 0.2},
                                 {**first, "share_transposed": 0.7}, {**first, "position": "sinusoidal"}])
        chosen = choose(rows)["settings"]
        print("chosen:", chosen, flush=True)
        finals = pool.map(job, [(f"seed{seed}", chosen, seed) for seed in FINAL_SEEDS], chunksize=1)

        seed = SWEEP_SEEDS[0]
        cases = {"small embeddings, no transposed songs": {"embed_std": 0.02, "share_transposed": 0.0},
                 "small embeddings": {"embed_std": 0.02}, "no transposed songs": {"share_transposed": 0.0}}
        # the first epoch below 1.5 is when copying has formed; no model without it has got there
        onset = lambda r: next((h["epoch"] for h in r["history"] if h["val_loss"] < 1.5), None)
        without = pool.map(job, [(f"recipe_{i}", {**chosen, **change}, seed)
                                 for i, change in enumerate(cases.values())], chunksize=1)
    (ROOT / "results/training.json").write_text(json.dumps({
        "chosen": chosen, "sweep": rows, "tolerance": TOLERANCE, "final": [brief(r) for r in finals],
        "recipe": {"full recipe": next(r["val_loss"][0] for r in rows if r["settings"] == chosen),
                   **{name: r["val_loss"] for name, r in zip(cases, without)}},
        "recipe_epoch_below_1.5": {"full recipe": onset(train(f"{tag(chosen)}_s{seed}", None, seed)),
                                   **{name: onset(r) for name, r in zip(cases, without)}}}, indent=1))


if __name__ == "__main__":
    main()
