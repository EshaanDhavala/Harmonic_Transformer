"""The parts of the model we test, and hooks that replace a part's output.

A component is a tuple: ("head", layer, head) or ("mlp", layer).
"""

from __future__ import annotations

from collections import defaultdict

import torch

from src.data.dataset import collate
from src.data.tokenizer import PAD
from src.interp.hooks import run_with_cache


def heads(model) -> list[tuple]:
    return [("head", l, h) for l in range(model.cfg.n_layers) for h in range(model.cfg.n_heads)]


def mlps(model) -> list[tuple]:
    return [("mlp", l) for l in range(model.cfg.n_layers)]


def label(component: tuple) -> str:
    return f"L{component[1]}H{component[2]}" if component[0] == "head" else f"MLP{component[1]}"


def hook_name(component: tuple) -> str:
    return (f"blocks.{component[1]}.attn.head_out" if component[0] == "head"
            else f"blocks.{component[1]}.mlp_out")


def replace(components, value_of, where=None) -> dict:
    """Hooks that overwrite the output of each component.

    value_of(component, current) returns the new output, broadcastable to (B, T, D).
    where: optional (B, T) bool mask of positions to overwrite; default all positions.
    """
    by_hook = defaultdict(list)
    for c in components:
        by_hook[hook_name(c)].append(c)

    def make(parts):
        def fn(x):
            x = x.clone()
            for c in parts:
                current = x[:, :, c[2]] if c[0] == "head" else x
                new = value_of(c, current).expand_as(current)
                if where is not None:
                    new = torch.where(where[:, :, None], new, current)
                if c[0] == "head":
                    x[:, :, c[2]] = new
                else:
                    x = new
            return x
        return fn

    return {name: make(parts) for name, parts in by_hook.items()}


def zero_ablate(components, where=None) -> dict:
    return replace(components, lambda c, x: torch.zeros_like(x), where)


def mean_ablate(components, means, where=None) -> dict:
    return replace(components, lambda c, x: means[c], where)


def patch_from(components, cache, where=None) -> dict:
    """Overwrite with the same component's output from another run (activation patching)."""
    def value(c, x):
        source = cache[hook_name(c)]
        return source[:, :, c[2]] if c[0] == "head" else source
    return replace(components, value, where)


def random_shift(components, means, seed: int, where=None) -> dict:
    """Control for ablation: move the output as far as mean ablation would, in a random direction."""
    generator = torch.Generator().manual_seed(seed)

    def value(c, x):
        direction = torch.randn(x.shape, generator=generator)
        direction = direction / direction.norm(dim=-1, keepdim=True)
        return x + direction * (x - means[c]).norm(dim=-1, keepdim=True)
    return replace(components, value, where)


def mean_outputs(model, songs, batch_size: int = 32) -> dict:
    """Average output of every component over all chord positions of the given songs."""
    parts = heads(model) + mlps(model)
    names = {hook_name(c) for c in parts}
    totals, n = {}, 0
    ordered = sorted(songs, key=lambda s: len(s["ids"]))
    for i in range(0, len(ordered), batch_size):
        x, _ = collate([s["ids"] for s in ordered[i:i + batch_size]])
        real = x != PAD
        _, cache = run_with_cache(model, x, names)
        for name, value in cache.items():
            totals[name] = totals.get(name, 0) + value[real].double().sum(0)
        n += int(real.sum())
    means = {}
    for c in parts:
        total = totals[hook_name(c)] / n
        means[c] = (total[c[2]] if c[0] == "head" else total).float()
    return means
