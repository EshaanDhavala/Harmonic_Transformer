"""Clean / corrupted inputs that differ in exactly one chord."""

from __future__ import annotations

import numpy as np
import torch

from src.data.dataset import collate
from src.data.tokenizer import BOS, VOCAB_SIZE, split_token
from src.interp.components import patch_from
from src.interp.events import Events, Followers
from src.interp.hooks import run, run_with_cache


def unlikely_source(followers: Followers, current: int, target: int, history: list[int]) -> int | None:
    """A chord of the same family as `current` that rarely leads to `target`.

    It must be a reasonably common chord, must not be in the song so far (otherwise the model could
    copy from its earlier occurrence), and must not sit on the target's own scale degree.
    """
    degree, family = split_token(current)
    options = []
    for token, count in followers.total.items():
        parts = split_token(token)
        if (parts and parts[1] == family and parts[0] not in (degree, split_token(target)[0])
                and count >= 100 and token not in history):
            options.append((followers.prob(token, target), -count, token))
    return min(options)[2] if options else None


class Pairs:
    """For chosen events: the song up to the current chord, and a copy with one chord changed.

    edit(history, event) returns the corrupted history (same length) or None to skip the event.
    """

    def __init__(self, ev: Events, chosen: np.ndarray, edit, batch_size: int = 64):
        clean, corrupt, kept = [], [], []
        for e in np.flatnonzero(chosen):
            history = ev.songs[ev.song[e]]["ids"][:ev.position[e] + 1]
            changed = edit(history, e)
            if changed is not None:
                assert len(changed) == len(history)
                clean.append(history)
                corrupt.append(changed)
                kept.append(e)
        self.events = np.array(kept, dtype=int)
        self.song = ev.song[self.events]
        self.target = torch.as_tensor(ev.target[self.events])
        self.rivals = torch.as_tensor(ev.rivals[self.events])
        self.batches = []
        for i in range(0, len(clean), batch_size):
            part = slice(i, i + batch_size)
            last = torch.tensor([len(h) - 1 for h in clean[part]])
            # collate() drops the last token as "target only", so add a dummy one
            x, _ = collate([h + [0] for h in clean[part]])
            z, _ = collate([h + [0] for h in corrupt[part]])
            self.batches.append((x, z, last, self.target[part], self.rivals[part]))

    def __len__(self):
        return len(self.events)

    @staticmethod
    def measure(logits, last, target, rivals) -> np.ndarray:
        rows = torch.arange(len(last))
        final = logits[rows, last]
        return (final[rows, target] - final[rows[:, None], rivals].mean(1)).numpy()

    def gap(self, model, fns: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
        """The measure on the clean and on the corrupted inputs, optionally with parts ablated in both."""
        a, b = [], []
        for x, z, *rest in self.batches:
            a.append(self.measure(run(model, x, fns), *rest))
            b.append(self.measure(run(model, z, fns), *rest))
        return np.concatenate(a), np.concatenate(b)

    def patched(self, model, components, direction: str = "denoise") -> np.ndarray:
        """LD after copying `components` at the last chord between the two runs.

        denoise: clean activations into the corrupted run (is it enough to bring the answer back?)
        noise:   corrupted activations into the clean run (is it needed?)
        """
        out = []
        for x, z, last, target, rivals in self.batches:
            source, into = (x, z) if direction == "denoise" else (z, x)
            _, cache = run_with_cache(model, source)
            where = torch.zeros_like(into, dtype=torch.bool)
            where[torch.arange(len(last)), last] = True
            out.append(self.measure(run(model, into, patch_from(components, cache, where)), last, target, rivals))
        return np.concatenate(out)


class DegreePairs(Pairs):
    """Same pairs, but measured by the log-odds of the target's scale degree.

    The comparison is with every other chord except those on the degrees of the original and the
    swapped-in chord: no chord follows itself in this data, which alone would create a gap.
    """

    DEGREE = torch.tensor([(split_token(t) or (-1,))[0] for t in range(VOCAB_SIZE)])

    def __init__(self, ev: Events, chosen: np.ndarray, edit, batch_size: int = 64):
        super().__init__(ev, chosen, edit, batch_size)
        for k, (x, z, last, target, _) in enumerate(self.batches):
            rows = torch.arange(len(last))
            self.batches[k] = (x, z, last, target, torch.stack([x[rows, last], z[rows, last]], 1))

    @staticmethod
    def measure(logits, last, target, swapped) -> np.ndarray:
        """swapped: (pairs, 2) the original and the swapped-in chord."""
        final, degree = logits[torch.arange(len(last)), last], DegreePairs.DEGREE
        wanted = degree[None] == degree[target][:, None]
        ignored = (degree[None, None] == degree[swapped][:, :, None]).any(1)
        ignored |= torch.arange(VOCAB_SIZE)[None] <= BOS                   # never a real next chord
        total = lambda mask: final.masked_fill(~mask, float("-inf")).logsumexp(1)
        return (total(wanted) - total(~wanted & ~ignored)).numpy()


def swap_current(ev: Events, followers: Followers):
    """Edit: change the final chord itself."""
    def edit(history, e):
        new = unlikely_source(followers, ev.current[e], ev.target[e], history)
        return None if new is None else history[:-1] + [new]
    return edit
