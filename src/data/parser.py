"""Parser for the McGill Billboard `salami_chords.txt` format.

Follows the format description in de Haas & Burgoyne (2012), "Parsing the Billboard
Chord Transcriptions", tech report UU-CS-2012-018:

* one line per phrase: ``<seconds>\\t[section, ]| bar | bar |[ xN][ ->][, notes]``
* a bar with one chord holds it for the whole bar; in 4/4 and 12/8 two chords are half
  a bar each; otherwise there is one symbol per beat and ``.`` repeats the chord before it
* ``(3/4)`` at the start of a bar changes the metre for that bar only
* ``xN`` after the last bar line means the phrase is played N times
* ``*`` fills a bar that was too elaborate to transcribe; ``&pause`` is a short pause
* ``# tonic:`` / ``# metre:`` lines inside the body change key / metre from there on
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

LETTER_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

# Beats in a bar, as the annotators count them. Compound metres are counted in dotted
# quarters, which is why two chords in 12/8 split the bar in half just like 4/4.
BEATS_PER_BAR = {
    "4/4": 4, "12/8": 4, "3/4": 3, "6/8": 2, "2/4": 2, "5/4": 5, "7/4": 7, "6/4": 6,
    "9/4": 9, "1/4": 1, "9/8": 3, "3/8": 1, "5/8": 2.5,
}

CHORD_RE = re.compile(r"^([A-G][b#]*):([^/\s]+)(?:/([b#]*\d+))?$")
BAR_METRE_RE = re.compile(r"^\((\d+/\d+)\)$")
REPEAT_RE = re.compile(r"^\s*x(\d+)\b")
SECTION_RE = re.compile(r"^([A-Z]'*)$")


class FormatError(ValueError):
    """The file contains something the format description does not allow."""


@dataclass
class ChordEvent:
    """One chord symbol as it sounds: a chord held for some beats within one bar."""

    label: str            # raw label, e.g. "Eb:maj6/5"; "N" for no chord; "*" for untranscribed
    beats: float
    bar: int              # bar counter over the whole song, repeats expanded
    phrase: int           # phrase (line) counter, each pass of an "xN" repeat counted
    tonic: int            # pitch class of the tonic in force
    section: str = ""     # e.g. "verse", carried forward until the next section name
    letter: str = ""      # e.g. "B" or "C'"


@dataclass
class Song:
    song_id: str
    title: str
    artist: str
    events: list[ChordEvent] = field(default_factory=list)
    tonics: list[int] = field(default_factory=list)   # opening tonic, then each change


def pitch_class(name: str) -> int:
    """"Eb" -> 3. Enharmonic spellings give the same number."""
    pc = LETTER_PC[name[0]]
    for accidental in name[1:]:
        pc += 1 if accidental == "#" else -1
    return pc % 12


def parse_bar(text: str, metre: str) -> list[tuple[str, float]]:
    """Turn the inside of one bar into (label, beats) pairs, with "." folded in."""
    symbols = text.split()
    if symbols and (m := BAR_METRE_RE.match(symbols[0])):
        metre, symbols = m.group(1), symbols[1:]
    if not symbols:
        raise FormatError("empty bar")
    if metre not in BEATS_PER_BAR:
        raise FormatError(f"unknown metre {metre}")
    beats = BEATS_PER_BAR[metre]

    if len(symbols) == 1:
        lengths = [beats]
    elif len(symbols) == 2 and beats == 4:
        lengths = [2, 2]
    elif len(symbols) == beats:
        lengths = [1] * len(symbols)
    else:
        raise FormatError(f"{len(symbols)} symbols in a {metre} bar: {text!r}")

    out: list[tuple[str, float]] = []
    for symbol, length in zip(symbols, lengths):
        if symbol == ".":
            if not out:
                raise FormatError(f"bar starts with '.': {text!r}")
            out[-1] = (out[-1][0], out[-1][1] + length)
        elif symbol in ("N", "*", "&pause") or CHORD_RE.match(symbol):
            out.append((symbol, length))
        else:
            raise FormatError(f"unknown symbol {symbol!r}")
    return out


def parse_phrase(body: str, metre: str):
    """Parse one phrase line. Returns (letter, section, bars, repeats), or None if it has no bars."""
    first, last = body.find("|"), body.rfind("|")
    if first == -1:
        return None
    if first == last:
        raise FormatError(f"only one bar line: {body!r}")
    letter = section = ""
    for part in (p.strip() for p in body[:first].split(",")):
        if SECTION_RE.match(part):
            letter = part
        elif part:
            section = part
    bars = [parse_bar(bar, metre) for bar in body[first + 1:last].split("|")]
    repeat = REPEAT_RE.match(body[last + 1:])
    return letter, section, bars, int(repeat.group(1)) if repeat else 1


def parse_song(path: Path) -> Song:
    song = Song(song_id=path.parent.name, title="", artist="")
    metre, tonic = "", None
    section = letter = ""
    bar_no = phrase_no = 0

    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith("#"):
            key, _, value = line[1:].partition(":")
            key, value = key.strip(), value.strip()
            if key == "title":
                song.title = value
            elif key == "artist":
                song.artist = value
            elif key == "metre":
                metre = value
            elif key == "tonic":
                tonic = pitch_class(value)
                song.tonics.append(tonic)
            continue
        if "\t" not in raw:
            continue
        parsed = parse_phrase(raw.split("\t", 1)[1], metre)
        if parsed is None:          # silence, end, or a noise passage
            continue
        new_letter, new_section, bars, repeats = parsed
        if new_letter or new_section:
            letter, section = new_letter or letter, new_section
        for _ in range(repeats):
            for bar in bars:
                for label, beats in bar:
                    song.events.append(
                        ChordEvent(label, beats, bar_no, phrase_no, tonic, section, letter))
                bar_no += 1
            phrase_no += 1
    return song


def load_corpus(raw_dir: Path) -> list[Song]:
    return [parse_song(p) for p in sorted(raw_dir.glob("*/salami_chords.txt"))]
