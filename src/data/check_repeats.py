"""Check the "xN" reading against the audio timestamps.

Each phrase line starts with its time in seconds, so seconds per beat should match the rest
of the song. If "x4" really means four passes, expanding it keeps the tempo steady and
ignoring it makes the phrase look about four times too slow.
"""

import json
import re
import statistics
from pathlib import Path

from src.data.parser import parse_phrase

ROOT = Path(__file__).resolve().parents[2]


def phrase_tempos(path: Path):
    """(seconds per beat with repeats ignored, repeat count) for each phrase line."""
    metre, rows, stamps = "", [], []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if raw.startswith("# metre:"):
            metre = raw.split(":", 1)[1].strip()
        if not re.match(r"^[\d.]", raw) or "\t" not in raw:
            continue
        stamp, body = raw.split("\t", 1)
        parsed = parse_phrase(body, metre)
        beats, repeats = 0.0, 1
        if parsed:
            beats, repeats = sum(b for bar in parsed[2] for _, b in bar), parsed[3]
        stamps.append(float(stamp))
        rows.append((beats, repeats))
    return [((stamps[i + 1] - stamps[i]) / beats, repeats)
            for i, (beats, repeats) in enumerate(rows[:-1]) if beats]


def main():
    expanded, ignored, songs = [], [], 0
    for path in sorted((ROOT / "data/raw/McGill-Billboard").glob("*/salami_chords.txt")):
        rows = phrase_tempos(path)
        plain = [s for s, r in rows if r == 1]
        if len(plain) < 3 or len(plain) == len(rows):
            continue
        songs += 1
        typical = statistics.median(plain)
        for seconds, repeats in rows:
            if repeats > 1:
                ignored.append(seconds / typical)
                expanded.append(seconds / repeats / typical)
    within = lambda xs: sum(0.8 < x < 1.25 for x in xs) / len(xs)
    out = {"songs": songs, "repeated_phrases": len(expanded),
           "share_on_tempo_expanded": within(expanded), "share_on_tempo_ignored": within(ignored),
           "median_ratio_expanded": statistics.median(expanded),
           "median_ratio_ignored": statistics.median(ignored)}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/repeat_check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
