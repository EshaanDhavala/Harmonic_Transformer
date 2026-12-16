"""Every next-chord prediction in a set of songs, as flat arrays, plus the measure we use on them.

Logit difference at a position = logit(the chord that came) - mean logit(its 3 usual rivals),
where the rivals are the 3 chords that most often follow the current chord in the training songs,
leaving out any on the same scale degree as the one that came. At V -> I that is "I against IV, vi
and ii". The same definition works
at any other position, which is what makes cadence and control positions comparable.
"""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np
import torch

from src.data.dataset import collate
from src.data.tokenizer import NAME_TO_ID, VOCAB_SIZE, split_token
from src.interp.hooks import run

N_RIVALS = 3


class Followers:
    """Bigram counts from the training songs: what usually follows each chord."""

    def __init__(self, train_songs):
        self.counts = defaultdict(Counter)
        self.total = Counter()
        for s in train_songs:
            for a, b in zip(s["ids"], s["ids"][1:]):
                self.counts[a][b] += 1
                self.total[b] += 1
        self.common = [t for t, _ in self.total.most_common()]

    def prob(self, current: int, nxt: int) -> float:
        row = self.counts[current]
        return row[nxt] / max(1, sum(row.values()))

    def rivals(self, current: int, target: int) -> list[int]:
        ranked = [t for t, _ in self.counts[current].most_common()] + self.common
        degree = lambda t: (split_token(t) or (-1,))[0]
        out: list[int] = []
        for t in ranked:
            if degree(t) != degree(target) and t not in out and t != current:
                out.append(t)
            if len(out) == N_RIVALS:
                break
        return out


class Events:
    """All transitions chord i -> chord i+1 (the first chord of each song is not a transition)."""

    def __init__(self, songs, followers: Followers, batch_size: int = 32):
        self.songs = sorted(songs, key=lambda s: (len(s["ids"]), s["song_id"]))
        self.batches = [collate([s["ids"] for s in self.songs[i:i + batch_size]])[0]
                        for i in range(0, len(self.songs), batch_size)]
        rows = []
        for n, s in enumerate(self.songs):
            for i, t in enumerate(s["transitions"]):
                current, target = s["ids"][i + 1], s["ids"][i + 2]
                rows.append((n, n // batch_size, n % batch_size, i + 1, current, target,
                             followers.prob(current, target), followers.rivals(current, target), t))
        col = lambda k: np.array([r[k] for r in rows])
        self.song, self.batch, self.row, self.position = col(0), col(1), col(2), col(3)
        self.current, self.target, self.bigram = col(4), col(5), col(6)
        self.rivals = np.array([r[7] for r in rows])
        self.label = np.array([r[8]["label"] for r in rows])
        for flag in ("earlier_source", "earlier_same", "closes_phrase", "crosses_phrase", "same_key"):
            setattr(self, flag, np.array([r[8][flag] for r in rows]))
        self.target_degree = np.array([(split_token(t) or (-1,))[0] for t in self.target])

    def __len__(self):
        return len(self.song)

    def logits(self, model, fns_for_batch=None) -> torch.Tensor:
        """(events, V) logits at each event's position. fns_for_batch(tokens) -> hooks, or a fixed dict."""
        out = torch.empty(len(self), VOCAB_SIZE)
        for b, tokens in enumerate(self.batches):
            fns = fns_for_batch(tokens) if callable(fns_for_batch) else fns_for_batch
            logits = run(model, tokens, fns)
            index = np.flatnonzero(self.batch == b)
            out[index] = logits[self.row[index], self.position[index]]
        return out

    def logit_difference(self, logits: torch.Tensor) -> np.ndarray:
        rows = torch.arange(len(self))
        target = logits[rows, torch.as_tensor(self.target)]
        rivals = logits[rows[:, None], torch.as_tensor(self.rivals)].mean(1)
        return (target - rivals).numpy()

    def log_prob(self, logits: torch.Tensor) -> np.ndarray:
        rows = torch.arange(len(self))
        return logits.log_softmax(-1)[rows, torch.as_tensor(self.target)].numpy()

    # ----- the position sets used across experiments -----

    def sets(self) -> dict[str, np.ndarray]:
        cadence = self.label == "authentic"
        predictable = (self.bigram >= 0.25) & (self.bigram <= 0.75)
        return {
            "cadence_new": cadence & ~self.earlier_same,        # no earlier V -> I to copy
            "cadence_first_V": cadence & ~self.earlier_source,  # stricter: V itself is new
            "cadence_repeated": cadence & self.earlier_same,
            "control_new": ~cadence & ~self.earlier_same & predictable,
            "control_repeated": ~cadence & self.earlier_same & predictable,
            "plagal_new": (self.label == "plagal") & ~self.earlier_same,
            "cadence_new_phrase": cadence & ~self.earlier_same & (self.closes_phrase | self.crosses_phrase),
        }


def name_ids(*names):
    return [NAME_TO_ID[n] for n in names]
