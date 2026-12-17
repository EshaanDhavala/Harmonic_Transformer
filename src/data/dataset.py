"""Build the processed dataset, split it by song, and serve batches.

    python -m src.data.dataset      # writes data/processed/ and data/splits.json
"""

from __future__ import annotations

import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import torch

from src.data.cadence import label_song
from src.data.parser import load_corpus
from src.data.tokenizer import BOS, PAD, VOCAB_SIZE, song_record, split_token, token_id

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/McGill-Billboard"
PROCESSED = ROOT / "data/processed"
SPLITS_FILE = ROOT / "data/splits.json"
TEST_LOG = ROOT / "results/test_access_log.json"

SPLIT_SEED = 20261216
FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return re.sub(r"[^a-z0-9]+", " ", re.sub(r"['’`]", "", text)).strip()


def unique_songs(records: list[dict]) -> list[dict]:
    """Keep one entry per (title, artist). The repeats are chart slots with identical files."""
    first: dict[tuple[str, str], dict] = {}
    for r in records:
        first.setdefault((normalise(r["title"]), normalise(r["artist"])), r)
    return list(first.values())


def assign_splits(records: list[dict], seed: int = SPLIT_SEED) -> dict[str, list[str]]:
    """Assign whole title groups (a song plus its covers) to train, val or test."""
    groups: dict[str, list[str]] = defaultdict(list)
    for r in records:
        groups[normalise(r["title"])].append(r["song_id"])
    titles = sorted(groups)
    random.Random(seed).shuffle(titles)
    splits: dict[str, list[str]] = {name: [] for name in FRACTIONS}
    n, cut_train = len(records), FRACTIONS["train"]
    for title in titles:
        done = sum(map(len, splits.values())) / n
        name = "train" if done < cut_train else "val" if done < cut_train + FRACTIONS["val"] else "test"
        splits[name].extend(groups[title])
    return {name: sorted(ids) for name, ids in splits.items()}


def build() -> dict:
    records = [song_record(s) for s in load_corpus(RAW)]
    songs = unique_songs(records)
    splits = assign_splits(songs)
    by_id = {r["song_id"]: r for r in songs}
    PROCESSED.mkdir(parents=True, exist_ok=True)
    for name, ids in splits.items():
        with open(PROCESSED / f"{name}.json", "w") as f:
            json.dump([by_id[i] for i in ids], f)
    SPLITS_FILE.write_text(json.dumps({"seed": SPLIT_SEED, **splits}, indent=0))
    summary = {
        "entries": len(records), "distinct_songs": len(songs),
        "title_groups": len({normalise(r["title"]) for r in songs}),
        "vocab_size": VOCAB_SIZE,
        "chord_changes": sum(len(r["tokens"]) for r in songs),
        "songs_with_key_change": sum(len(set(r["tonics"])) > 1 for r in songs),
        "splits": {k: {"songs": len(v), "chord_changes": sum(len(by_id[i]["tokens"]) for i in v)}
                   for k, v in splits.items()},
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/dataset.json").write_text(json.dumps(summary, indent=1))
    return summary


def load_split(name: str, unlock_test: str | None = None) -> list[dict]:
    """Load a split. The test split needs a reason, and every use is written to a log."""
    if name == "test":
        if not unlock_test:
            raise PermissionError("the test songs are locked; pass unlock_test='<reason>'")
        log = json.loads(TEST_LOG.read_text()) if TEST_LOG.exists() else []
        log.append({"when": datetime.now().isoformat(timespec="seconds"), "reason": unlock_test})
        TEST_LOG.write_text(json.dumps(log, indent=1))
    path = PROCESSED / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run `make data` first")
    songs = json.loads(path.read_text())
    for s in songs:
        s["ids"] = [BOS] + [t["id"] for t in s["tokens"]]
        s["transitions"] = label_song(s["tokens"])
    return songs


def collate(sequences: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad and shift: returns inputs x and targets y, both (B, T), PAD where there is nothing."""
    length = max(len(s) for s in sequences) - 1
    x = torch.full((len(sequences), length), PAD)
    y = torch.full((len(sequences), length), PAD)
    for row, s in enumerate(sequences):
        ids = torch.tensor(s)
        x[row, :len(s) - 1] = ids[:-1]
        y[row, :len(s) - 1] = ids[1:]
    return x, y


def transpose(ids: list[int], steps: int) -> list[int]:
    """Move every chord up by `steps` semitones against the tonic. Special tokens stay."""
    out = []
    for t in ids:
        parts = split_token(t)
        out.append(t if parts is None else token_id(parts[0] + steps, parts[1]))
    return out


def train_batches(songs: list[dict], batch_size: int, max_len: int, rng: random.Random, share_transposed: float = 0.0):
    """One epoch: every song once, as a random window if it is longer than max_len.

    A share of the songs is transposed by a random interval. Yields (x, y, transposed flags).
    Songs of similar length share a batch, so little time goes into padding.
    """
    windows = []
    for s in songs:
        ids = s["ids"]
        start = rng.randrange(max(1, len(ids) - max_len))
        ids = ids[start:start + max_len + 1]
        moved = rng.random() < share_transposed
        windows.append((transpose(ids, rng.randrange(1, 12)) if moved else ids, moved))
    windows.sort(key=lambda w: len(w[0]) + 20 * rng.random())
    batches = [windows[i:i + batch_size] for i in range(0, len(windows), batch_size)]
    rng.shuffle(batches)
    for batch in batches:
        x, y = collate([ids for ids, _ in batch])
        yield x, y, torch.tensor([moved for _, moved in batch])


if __name__ == "__main__":
    print(json.dumps(build(), indent=1))
    lengths = Counter(len(s["ids"]) // 50 * 50 for s in load_split("train"))
    print("train song lengths:", sorted(lengths.items()))
