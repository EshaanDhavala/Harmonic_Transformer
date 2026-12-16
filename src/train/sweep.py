"""Choose the settings on validation, then train the five seeds used everywhere else.

    python -m src.train.sweep           # resumable; skips anything already finished

Stage 1 tries layers x width x dropout with rotary positions (2 seeds each, kept apart from the
final seeds). Stage 2 tries sinusoidal positions and a higher dropout on the winner. The lowest mean
validation loss wins, except that a smaller model is preferred if it is within 0.01 of the best,
because every head gets examined later. Stage 3 trains seeds 0-4 with the chosen settings.
"""

from __future__ import annotations

import json

import torch

from src.data.dataset import ROOT
from src.model.transformer import Config
from src.train.train import train

SWEEP_SEEDS = (100, 101)
FINAL_SEEDS = (0, 1, 2, 3, 4)
EPOCHS = 60
TOLERANCE = 0.01


def settings(layers, width, dropout, position="rotary") -> dict:
    return dict(n_layers=layers, n_heads=4, d_model=width, d_mlp=2 * width, dropout=dropout, position=position)


def score(s: dict) -> dict:
    tag = f"sweep_L{s['n_layers']}_D{s['d_model']}_p{s['dropout']}_{s['position']}"
    runs = [train(f"{tag}_s{seed}", Config(**s), seed, epochs=EPOCHS, verbose=False) for seed in SWEEP_SEEDS]
    row = {"settings": s, "parameters": runs[0]["n_parameters"],
           "val_loss": [r["val_loss"] for r in runs], "val_accuracy": [r["val_accuracy"] for r in runs],
           "best_epoch": [r["best_epoch"] for r in runs], "mean_val_loss": sum(r["val_loss"] for r in runs) / len(runs)}
    print(f"{tag:40s} {row['parameters']:>7d} params  val {row['mean_val_loss']:.4f}  epochs {row['best_epoch']}", flush=True)
    return row


def choose(rows: list[dict]) -> dict:
    best = min(r["mean_val_loss"] for r in rows)
    return min((r for r in rows if r["mean_val_loss"] <= best + TOLERANCE), key=lambda r: r["parameters"])


def main():
    torch.set_num_threads(4)                 # fixed, so a rerun on the same machine gives the same numbers
    rows = [score(settings(l, w, p)) for l in (2, 3, 4) for w in (64, 128) for p in (0.1, 0.3)]
    first = choose(rows)["settings"]
    rows.append(score({**first, "position": "sinusoidal"}))
    rows.append(score({**first, "dropout": 0.5 if first["dropout"] == 0.3 else 0.2}))
    chosen = choose(rows)["settings"]
    finals = [train(f"seed{seed}", Config(**chosen), seed, epochs=EPOCHS) for seed in FINAL_SEEDS]
    (ROOT / "results/training.json").write_text(json.dumps({
        "chosen": chosen, "sweep": rows, "tolerance": TOLERANCE,
        "final": [{k: r[k] for k in ("seed", "n_parameters", "best_epoch", "val_loss", "val_accuracy", "hyper", "history")}
                  for r in finals]}, indent=1))
    print("chosen:", chosen)


if __name__ == "__main__":
    main()
