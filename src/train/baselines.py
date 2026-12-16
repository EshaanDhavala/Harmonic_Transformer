"""Count-based baselines. Counts come from train; smoothing settings are tuned on validation.

    python -m src.train.baselines

unigram / bigram / trigram   back-off n-grams. Each order is mixed with the one below it using
                             weight n / (n + k), where n is how often the context was seen.
copy                         "what followed this chord last time in this song", else the bigram.
trigram + copy               the trigram mixed with a copy of what followed the longest matching
                             recent run of chords. The strongest model here without learning.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict

import numpy as np

from src.data.dataset import ROOT, load_split
from src.data.tokenizer import VOCAB_SIZE

MAX_MATCH = 8


class NGram:
    """Back-off n-gram. prob(history) returns the distribution over the next token."""

    def __init__(self, order: int, songs: list[dict], ks=(1.0, 1.0, 1.0)):
        self.order, self.ks = order, ks
        self.counts = [defaultdict(Counter) for _ in range(order)]
        for s in songs:
            ids = s["ids"]
            for i in range(1, len(ids)):
                for n in range(order):
                    if i >= n:
                        self.counts[n][tuple(ids[i - n:i])][ids[i]] += 1
        self._dense: dict[tuple, np.ndarray] = {}

    def _row(self, context: tuple) -> np.ndarray:
        if context not in self._dense:
            row = np.zeros(VOCAB_SIZE)
            for token, c in self.counts[len(context)].get(context, {}).items():
                row[token] = c
            self._dense[context] = row
        return self._dense[context]

    def prob(self, history: list[int]) -> np.ndarray:
        p = np.full(VOCAB_SIZE, 1.0 / VOCAB_SIZE)
        for n in range(self.order):
            if len(history) < n:
                break
            row = self._row(tuple(history[len(history) - n:]))
            total = row.sum()
            p = (row + self.ks[n] * p) / (total + self.ks[n])
        return p


def last_follower(history: list[int]) -> int | None:
    """The token that followed the most recent earlier occurrence of the current token."""
    for j in range(len(history) - 2, -1, -1):
        if history[j] == history[-1]:
            return history[j + 1]
    return None


def longest_match(history: list[int]) -> tuple[int, int] | None:
    """(follower, match length) for the longest earlier run equal to the end of the history.

    Ties go to the most recent one."""
    best = None
    t = len(history) - 1
    for j in range(t - 1, -1, -1):
        length = 0
        while length < MAX_MATCH and j - length >= 0 and history[j - length] == history[t - length]:
            length += 1
        if length and (best is None or length > best[1]):
            best = (history[j + 1], length)
            if length == MAX_MATCH:
                break
    return best


class Copy:
    """Put weight alpha on what followed the current chord last time; the rest on a base model."""

    def __init__(self, base: NGram, alpha: float):
        self.base, self.alpha = base, alpha

    def prob(self, history):
        p = self.base.prob(history)
        follower = last_follower(history)
        if follower is None:
            return p
        p = (1 - self.alpha) * p
        p[follower] += self.alpha
        return p


class LongestMatchCopy:
    """Like Copy, but copies after the longest matching run, trusting longer runs more."""

    def __init__(self, base: NGram, alphas: list[float]):
        self.base, self.alphas = base, alphas          # alphas[L-1] is the weight at match length L

    def prob(self, history):
        p = self.base.prob(history)
        match = longest_match(history)
        if match is None:
            return p
        follower, length = match
        a = self.alphas[length - 1]
        p = (1 - a) * p
        p[follower] += a
        return p


def song_scores(model, song: dict) -> dict[str, np.ndarray]:
    """Per-position loss and whether the top guess was right, for every chord in the song."""
    ids = song["ids"]
    loss, hit = [], []
    for i in range(1, len(ids)):
        p = model.prob(ids[:i])
        loss.append(-np.log(p[ids[i]]))
        hit.append(int(p.argmax() == ids[i]))
    return {"loss": np.array(loss), "hit": np.array(hit)}


def mean_loss(model, songs) -> float:
    return float(np.concatenate([song_scores(model, s)["loss"] for s in songs]).mean())


def tune_ngram(order: int, train, val) -> NGram:
    grid = [0.5, 1, 2, 5, 10, 20, 50]
    ks: list[float] = []
    for n in range(order):                              # tune one order at a time, low to high
        options = []
        for k in grid:
            m = NGram(n + 1, train, tuple(ks + [k]))
            options.append((mean_loss(m, val), k))
        ks.append(min(options)[1])
    return NGram(order, train, tuple(ks))


def tune_copy(base: NGram, val) -> Copy:
    grid = np.arange(0.05, 0.96, 0.05)
    return min((Copy(base, float(a)) for a in grid), key=lambda m: mean_loss(m, val))


def tune_longest(base: NGram, val) -> LongestMatchCopy:
    """Best weight for each match length separately (they do not interact)."""
    by_length = defaultdict(list)                       # length -> [(base prob of truth, copied right)]
    for s in val:
        ids = s["ids"]
        for i in range(1, len(ids)):
            match = longest_match(ids[:i])
            if match:
                by_length[match[1]].append((base.prob(ids[:i])[ids[i]], float(match[0] == ids[i])))
    alphas = []
    for length in range(1, MAX_MATCH + 1):
        p, right = np.array(by_length[length]).T
        grid = np.arange(0.0, 0.99, 0.01)
        losses = [-np.log((1 - a) * p + a * right).mean() for a in grid]
        alphas.append(float(grid[int(np.argmin(losses))]))
    return LongestMatchCopy(base, alphas)


def fit_all(train, val) -> dict:
    uni, bi, tri = (tune_ngram(n, train, val) for n in (1, 2, 3))
    return {"unigram": uni, "bigram": bi, "trigram": tri,
            "copy": tune_copy(bi, val), "trigram + copy": tune_longest(tri, val)}


def describe(model) -> dict:
    if isinstance(model, NGram):
        return {"k": list(model.ks)}
    if isinstance(model, Copy):
        return {"alpha": model.alpha}
    return {"alphas_by_match_length": model.alphas}


def main():
    train, val = load_split("train"), load_split("val")
    out = {}
    for name, model in fit_all(train, val).items():
        scores = [song_scores(model, s) for s in val]
        loss = np.concatenate([s["loss"] for s in scores])
        hit = np.concatenate([s["hit"] for s in scores])
        out[name] = {"val_loss": float(loss.mean()), "val_perplexity": float(np.exp(loss.mean())),
                     "val_accuracy": float(hit.mean()), "settings": describe(model)}
        print(f"{name:16s} loss {loss.mean():.4f}  ppl {np.exp(loss.mean()):.2f}  acc {hit.mean():.3f}")
    (ROOT / "results/baselines_val.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
