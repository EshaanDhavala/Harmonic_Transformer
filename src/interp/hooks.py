"""Attach functions to a model's HookPoints, and always take them off again."""

from __future__ import annotations

from contextlib import contextmanager

import torch


@contextmanager
def hooked(model, fns: dict):
    """Run with {hook name: function}. A function gets the tensor and may return a replacement."""
    points = model.hook_points()
    unknown = set(fns) - set(points)
    if unknown:
        raise KeyError(f"no such hook point: {sorted(unknown)}")
    attached = []
    try:
        for name, fn in fns.items():
            points[name].fns.append(fn)
            attached.append((points[name], fn))
        yield model
    finally:
        for point, fn in attached:
            point.fns.remove(fn)


@torch.no_grad()
def run(model, tokens, fns: dict | None = None):
    with hooked(model, fns or {}):
        return model(tokens)


@torch.no_grad()
def run_with_cache(model, tokens, names=None, fns: dict | None = None):
    """Returns (logits, {hook name: activation}). Caches what left each hook point, after any edit."""
    cache: dict[str, torch.Tensor] = {}
    names = list(names or model.hook_points())

    def keep(name):
        def fn(x):
            cache[name] = x.detach().clone()
        return fn

    with hooked(model, fns or {}), hooked(model, {n: keep(n) for n in names}):
        return model(tokens), cache
