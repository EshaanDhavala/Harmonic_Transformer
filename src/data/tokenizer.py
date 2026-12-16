"""Key-relative chord tokens.

A token is (scale degree of the root above the current tonic) x (one of 9 chord families),
so G7 in C and D7 in G are both "V7". Bass notes and extensions are dropped. One token is
emitted per chord *change*: a chord held or restruck over several bars is one token.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from functools import lru_cache

from src.data.parser import CHORD_RE, Song, pitch_class

# Chord tones in semitones above the root (Harte syntax plus Table 1 of the Billboard report).
SHORTHAND = {
    "maj": (4, 7), "min": (3, 7), "dim": (3, 6), "aug": (4, 8),
    "maj7": (4, 7, 11), "min7": (3, 7, 10), "7": (4, 7, 10), "dim7": (3, 6, 9),
    "hdim7": (3, 6, 10), "minmaj7": (3, 7, 11), "maj6": (4, 7, 9), "min6": (3, 7, 9),
    "9": (4, 7, 10, 2), "maj9": (4, 7, 11, 2), "min9": (3, 7, 10, 2),
    "11": (4, 7, 10, 2, 5), "maj11": (4, 7, 11, 2, 5), "min11": (3, 7, 10, 2, 5),
    "13": (4, 7, 10, 2, 5, 9), "maj13": (4, 7, 11, 2, 5, 9), "min13": (3, 7, 10, 2, 5, 9),
    "sus2": (2, 7), "sus4": (5, 7), "5": (7,), "1": (),
}
MAJOR_STEPS = {1: 0, 2: 2, 3: 4, 4: 5, 5: 7, 6: 9, 7: 11, 8: 0, 9: 2, 10: 4, 11: 5, 12: 7, 13: 9}
QUALITY_RE = re.compile(r"^([a-z0-9]+)(?:\(([^)]*)\))?$")

FAMILIES = ("maj", "7", "maj7", "min", "min7", "dim", "aug", "sus", "pow")
DEGREES = ("I", "bII", "II", "bIII", "III", "IV", "#IV", "V", "bVI", "VI", "bVII", "VII")
MINOR_FAMILIES = {"min", "min7", "dim"}
SUFFIX = {"maj": "", "7": "7", "maj7": "maj7", "min": "", "min7": "7", "dim": "°",
          "aug": "+", "sus": "sus", "pow": "5"}

PAD, BOS, N = 0, 1, 2
SPECIALS = ("<pad>", "<bos>", "N")
VOCAB_SIZE = len(SPECIALS) + len(DEGREES) * len(FAMILIES)


def degree_to_semitones(degree: str) -> int:
    """"b7" -> 10, "#11" -> 6."""
    steps = MAJOR_STEPS[int(degree.lstrip("b#"))]
    return (steps + degree.count("#") - degree.count("b")) % 12


@lru_cache(maxsize=None)
def chord_family(quality: str) -> str:
    """Put a Harte quality such as "sus4(b7,9)" into one of the 9 families by its notes."""
    m = QUALITY_RE.match(quality)
    if not m or m.group(1) not in SHORTHAND:
        raise ValueError(f"unknown chord quality {quality!r}")
    notes = set(SHORTHAND[m.group(1)])
    notes |= {degree_to_semitones(d.strip()) for d in (m.group(2) or "").split(",") if d.strip()}
    if 4 in notes:                                   # major third (7(#9) has both: major wins)
        if 8 in notes and 7 not in notes:
            return "aug"
        return "7" if 10 in notes else "maj7" if 11 in notes else "maj"
    if 3 in notes:                                   # minor third
        if 6 in notes and 7 not in notes:
            return "dim"
        return "min7" if 10 in notes else "min"
    return "sus" if notes & {2, 5} else "pow"        # no third


def token_id(degree: int, family: str) -> int:
    return len(SPECIALS) + (degree % 12) * len(FAMILIES) + FAMILIES.index(family)


def split_token(token: int) -> tuple[int, str] | None:
    """Inverse of token_id; None for special tokens."""
    if token < len(SPECIALS):
        return None
    degree, family = divmod(token - len(SPECIALS), len(FAMILIES))
    return degree, FAMILIES[family]


def token_name(token: int) -> str:
    """Roman-numeral name: lower case for minor and diminished, e.g. "V7", "vi", "bVII"."""
    parts = split_token(token)
    if parts is None:
        return SPECIALS[token]
    degree, family = parts
    numeral = DEGREES[degree]
    if family in MINOR_FAMILIES:
        numeral = numeral.lower()
    return numeral + SUFFIX[family]


NAME_TO_ID = {token_name(t): t for t in range(VOCAB_SIZE)}


@dataclass
class Token:
    id: int
    label: str          # raw label of the first chord symbol merged into this token
    tonic: int
    beats: float
    bar: int
    phrase: int         # phrase in which the chord first sounds
    section: str


def encode_song(song: Song) -> list[Token]:
    """Song -> one Token per chord change.

    Chords are merged on their *sounding* identity (absolute root and family), so a chord held
    across a key change stays one token, read in the key where it began. "&pause" is skipped
    and an untranscribed "*" bar becomes N.
    """
    tokens: list[Token] = []
    sounding = None
    for e in song.events:
        if e.label == "&pause":
            continue
        if e.label in ("N", "*"):
            identity, tid = "N", N
        else:
            root_name, quality, _bass = CHORD_RE.match(e.label).groups()
            root, family = pitch_class(root_name), chord_family(quality)
            identity, tid = (root, family), token_id(root - e.tonic, family)
        if identity == sounding:
            tokens[-1].beats += e.beats
            continue
        sounding = identity
        tokens.append(Token(tid, e.label, e.tonic, e.beats, e.bar, e.phrase, e.section))
    return tokens


def song_record(song: Song) -> dict:
    return {"song_id": song.song_id, "title": song.title, "artist": song.artist,
            "tonics": song.tonics, "tokens": [asdict(t) for t in encode_song(song)]}
