"""Train one model. Resumable: rerunning the same command continues from the last saved epoch.

    python -m src.train.train --name demo --seed 0 --layers 3
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from src.data.dataset import ROOT, collate, load_split, train_batches
from src.data.tokenizer import PAD
from src.model.transformer import ChordTransformer, Config

CHECKPOINTS = ROOT / "checkpoints"


def token_loss(logits: torch.Tensor, targets: torch.Tensor, reduction="mean") -> torch.Tensor:
    return F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=PAD, reduction=reduction)


@torch.no_grad()
def evaluate(model: ChordTransformer, songs: list[dict], batch_size: int = 32) -> dict:
    """Loss and accuracy over every chord of every song, always with the whole song as context."""
    model.eval()
    ordered = sorted(songs, key=lambda s: len(s["ids"]))
    loss = hits = n = 0
    for i in range(0, len(ordered), batch_size):
        x, y = collate([s["ids"] for s in ordered[i:i + batch_size]])
        logits = model(x)
        real = y != PAD
        loss += token_loss(logits, y, "sum").item()
        hits += (logits.argmax(-1)[real] == y[real]).sum().item()
        n += real.sum().item()
    return {"loss": loss / n, "accuracy": hits / n}


def learning_rate(step: int, peak: float, warmup: int, total: int) -> float:
    """Linear warm-up, then cosine decay to 5% of the peak."""
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return peak * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress)))


def save_atomic(obj, path: Path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train(name: str, cfg: Config, seed: int, epochs: int = 300, lr: float = 1e-3, weight_decay: float = 0.05,
          batch_size: int = 16, window: int = 256, warmup: int = 200, share_transposed: float = 0.9, verbose: bool = True) -> dict:
    """Train on the train split, keep the epoch with the lowest validation loss."""
    folder = CHECKPOINTS / name
    folder.mkdir(parents=True, exist_ok=True)
    done, last = folder / "result.json", folder / "last.pt"
    if done.exists():
        return json.loads(done.read_text())

    train_songs, val_songs = load_split("train"), load_split("val")
    torch.manual_seed(seed)
    model = ChordTransformer(cfg)
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98))
    steps_per_epoch = math.ceil(len(train_songs) / batch_size)
    history, best, start = [], float("inf"), 0
    if last.exists():
        state = torch.load(last, weights_only=False)
        model.load_state_dict(state["model"])
        optimiser.load_state_dict(state["optimiser"])
        torch.set_rng_state(state["rng"])
        history, best, start = state["history"], state["best"], state["epoch"] + 1

    for epoch in range(start, epochs):
        t0 = time.time()
        model.train()
        order = random.Random(f"{seed}-{epoch}")             # same batches again after a resume
        total = 0.0
        for i, (x, y, moved) in enumerate(train_batches(train_songs, batch_size, window, order, share_transposed)):
            for group in optimiser.param_groups:
                group["lr"] = learning_rate(epoch * steps_per_epoch + i, lr, warmup, epochs * steps_per_epoch)
            loss = token_loss(model(x, moved), y)
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            total += loss.item()
        val = evaluate(model, val_songs)
        history.append({"epoch": epoch, "train_loss": total / steps_per_epoch,
                        "val_loss": val["loss"], "val_accuracy": val["accuracy"]})
        if val["loss"] < best:
            best = val["loss"]
            save_atomic({"model": model.state_dict(), "config": cfg.to_dict(), "seed": seed, "epoch": epoch},
                        folder / "best.pt")
        save_atomic({"model": model.state_dict(), "optimiser": optimiser.state_dict(),
                     "rng": torch.get_rng_state(), "history": history, "best": best, "epoch": epoch}, last)
        if verbose:
            print(f"{name} epoch {epoch:3d}  train {history[-1]['train_loss']:.4f}  val {val['loss']:.4f}  "
                  f"acc {val['accuracy']:.3f}  {time.time() - t0:.1f}s", flush=True)

    top = min(history, key=lambda h: h["val_loss"])
    result = {"name": name, "seed": seed, "config": cfg.to_dict(), "n_parameters": model.n_parameters(),
              "hyper": {"epochs": epochs, "lr": lr, "weight_decay": weight_decay, "batch_size": batch_size,
                        "window": window, "warmup": warmup, "share_transposed": share_transposed},
              "best_epoch": top["epoch"], "val_loss": top["val_loss"], "val_accuracy": top["val_accuracy"],
              "history": history}
    done.write_text(json.dumps(result, indent=1))
    last.unlink()
    return result


def load_model(name: str) -> ChordTransformer:
    """Load a trained model, ready for analysis (no dropout, no gradients)."""
    state = torch.load(CHECKPOINTS / name / "best.pt", weights_only=True)
    model = ChordTransformer(Config(**state["config"]))
    model.load_state_dict(state["model"])
    return model.eval().requires_grad_(False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--position", default="rotary")
    p.add_argument("--epochs", type=int, default=300)
    a = p.parse_args()
    train(a.name, Config(n_layers=a.layers, n_heads=a.heads, d_model=a.width, d_mlp=2 * a.width,
                         dropout=a.dropout, position=a.position), a.seed, epochs=a.epochs)
