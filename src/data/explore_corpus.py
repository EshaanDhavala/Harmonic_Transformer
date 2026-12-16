"""One-off exploration pass over the McGill Billboard annotations.

This is deliberately *not* the real tokenizer/parser (that's designed and built
together in the tokenization milestone) — it's a rough, regex-based extraction
just to answer the questions that should drive tokenizer design: how big is the
chord vocabulary, how long are progressions, how many songs actually modulate.
"""

import re
from collections import Counter
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw" / "McGill-Billboard"

TONIC_RE = re.compile(r"^#\s*tonic:\s*(\S+)")
# Harte-syntax chord label: root (A-G, optional # or b) then optional
# :quality, (additions), and /bass — or the literal no-chord marker "N".
CHORD_RE = re.compile(r"^(N|[A-G][b#]*)(:[^\s]+)?(/[^\s]+)?$")
NON_CHORD_TOKENS = {".", "silence", "end", "&pause", "|"}


def extract_song(path: Path):
    tonics = []
    chords = []
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = TONIC_RE.match(raw_line.strip())
        if m:
            tonics.append(m.group(1))
            continue
        # timestamped content line: "<float>\t<section label,> | chords | ..."
        parts = raw_line.split("\t", 1)
        if len(parts) != 2:
            continue
        body = parts[1]
        # Chords only live between the first and last "|". Text before it is a
        # section label ("A, intro,") and text after is an instrument note
        # ("(voice"); both can look chord-shaped to the regex ("A" is a valid root).
        first, last = body.find("|"), body.rfind("|")
        if first == -1 or first == last:
            continue
        body = body[first:last + 1]
        for tok in body.replace("|", " ").split():
            tok = tok.strip(",()")
            if not tok or tok in NON_CHORD_TOKENS:
                continue
            if CHORD_RE.match(tok):
                chords.append(tok)
    return tonics, chords


def main():
    song_files = sorted(RAW_DIR.glob("*/salami_chords.txt"))
    vocab = Counter()
    lengths = []
    n_modulating = 0
    tonic_pc_counter = Counter()
    modulation_counts = []

    for f in song_files:
        tonics, chords = extract_song(f)
        vocab.update(chords)
        lengths.append(len(chords))
        modulation_counts.append(len(tonics) - 1)  # extra tonic lines beyond the initial one
        if len(tonics) > 1:
            n_modulating += 1
        if tonics:
            tonic_pc_counter[tonics[0]] += 1

    n = len(song_files)
    print(f"songs parsed: {n}")
    print(f"total chord tokens: {sum(lengths)}")
    print(f"unique chord labels (raw, unfactored): {len(vocab)}")
    print(f"progression length per song: min={min(lengths)} "
          f"median={sorted(lengths)[n // 2]} max={max(lengths)}")
    print(f"songs with >=1 mid-song key change: {n_modulating} / {n} "
          f"({100 * n_modulating / n:.1f}%)")
    print(f"key changes per song: max={max(modulation_counts)}, "
          f"mean={sum(modulation_counts) / n:.2f}")
    print(f"initial-tonic pitch-class distribution (top 12): {tonic_pc_counter.most_common(12)}")
    print(f"20 most common chord labels: {vocab.most_common(20)}")
    print(f"20 rarest chord labels (of {len(vocab)}): {vocab.most_common()[-20:]}")


if __name__ == "__main__":
    main()
