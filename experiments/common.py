"""Shared plumbing for the numbered experiments."""

from __future__ import annotations

import functools
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import load_split                          # noqa: E402
from src.interp.components import heads, mean_outputs, mlps      # noqa: E402
from src.interp.events import Events, Followers                  # noqa: E402
from src.train.train import load_model                           # noqa: E402

SEEDS = (0, 1, 2, 3, 4)
torch.set_num_threads(4)


@functools.lru_cache(maxsize=None)
def songs(split: str):
    return load_split(split, unlock_test="experiment 08: final confirmation" if split == "test" else None)


@functools.lru_cache(maxsize=None)
def followers() -> Followers:
    return Followers(songs("train"))


@functools.lru_cache(maxsize=None)
def events(split: str) -> Events:
    return Events(songs(split), followers())


@functools.lru_cache(maxsize=None)
def model(seed: int):
    return load_model(f"seed{seed}")


@functools.lru_cache(maxsize=None)
def means(seed: int) -> dict:
    """Average component outputs over the training songs, used for mean ablation."""
    return mean_outputs(model(seed), songs("train"))


def result_path(name: str, split: str) -> Path:
    folder = ROOT / "results" / ("test" if split == "test" else "")
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{name}.json"


def save(name: str, split: str, data: dict):
    def plain(x):
        if isinstance(x, (np.floating, np.integer, np.bool_)):
            return x.item()
        if isinstance(x, np.ndarray):
            return x.tolist()
        raise TypeError(type(x))
    result_path(name, split).write_text(json.dumps(data, indent=1, default=plain))
    print(f"saved {result_path(name, split).relative_to(ROOT)}")


def load(name: str, split: str = "val") -> dict:
    return json.loads(result_path(name, split).read_text())


def experiment(path: str):
    """Import experiments/<path> (folder names start with a digit, so no normal import). Default file: run.py."""
    file = ROOT / "experiments" / path
    file = file if file.suffix == ".py" else file / "run.py"
    spec = importlib.util.spec_from_file_location(f"exp_{file.parent.name}_{file.stem}", file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


__all__ = ["SEEDS", "ROOT", "songs", "followers", "events", "model", "means", "save", "load",
           "experiment", "heads", "mlps"]
