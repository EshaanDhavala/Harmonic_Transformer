"""Parser, tokenizer, cadence labels, splits. Song expectations were read off the raw files by hand."""

from pathlib import Path

import pytest

from src.data.cadence import label_song, transition_label
from src.data.dataset import RAW, assign_splits, collate, normalise, unique_songs
from src.data.parser import FormatError, load_corpus, parse_bar, parse_phrase, parse_song, pitch_class
from src.data.tokenizer import (BOS, N, NAME_TO_ID, PAD, VOCAB_SIZE, chord_family, encode_song,
                                song_record, split_token, token_id, token_name)


@pytest.fixture(scope="module")
def corpus():
    return load_corpus(RAW)


def song(song_id):
    return parse_song(RAW / song_id / "salami_chords.txt")


def names_and_beats(song_id, phrases=None):
    return [(token_name(t.id), t.beats) for t in encode_song(song(song_id))
            if phrases is None or t.phrase in phrases]


# ---------- parser ----------

def test_enharmonic_spellings_agree():
    assert pitch_class("F#") == pitch_class("Gb") == 6
    assert pitch_class("Cb") == pitch_class("B") == 11


def test_bar_timing_rules():
    assert parse_bar(" C:maj ", "4/4") == [("C:maj", 4)]
    assert parse_bar(" C:maj G:7 ", "4/4") == [("C:maj", 2), ("G:7", 2)]
    assert parse_bar(" C:maj G:7 ", "12/8") == [("C:maj", 2), ("G:7", 2)]
    assert parse_bar(" F:maj/3 . . G:maj ", "4/4") == [("F:maj/3", 3), ("G:maj", 1)]
    assert parse_bar(" (3/4) C:maj . G:7 ", "4/4") == [("C:maj", 2), ("G:7", 1)]
    assert parse_bar(" (2/4) C:maj ", "4/4") == [("C:maj", 2)]


def test_bad_bars_are_rejected():
    for text in (" . C:maj ", " C:maj G:7 F:maj ", " H:maj ", " "):
        with pytest.raises(FormatError):
            parse_bar(text, "4/4")


def test_phrase_label_and_repeat():
    letter, section, bars, repeats = parse_phrase("A', verse, | C:maj | G:maj | x3, (voice", "4/4")
    assert (letter, section, len(bars), repeats) == ("A'", "verse", 2, 3)
    assert parse_phrase("silence", "4/4") is None
    assert parse_phrase("| C:maj | ->, voice)", "4/4")[3] == 1


def test_whole_corpus_parses(corpus):
    assert len(corpus) == 890
    assert all(s.title and s.artist and s.events and s.tonics for s in corpus)
    assert sum(len(s.tonics) > 1 for s in corpus) == 83


def test_repeats_are_expanded():
    # 0006 opens with "| C:5 | x4": 4 bars of 4 beats
    assert names_and_beats("0006")[0] == ("I5", 16)


# ---------- tokenizer ----------

@pytest.mark.parametrize("quality,family", [
    ("maj", "maj"), ("maj6(9)", "maj"), ("7(#9)", "7"), ("maj6(b7)", "7"), ("13", "7"),
    ("maj9(13,#11)", "maj7"), ("min6", "min"), ("min11", "min7"), ("hdim7", "dim"), ("dim7", "dim"),
    ("aug(b7)", "aug"), ("sus4(b7,9)", "sus"), ("5(b7)", "pow"), ("1", "pow"),
    ("1(b3,b7,11,9)", "min7"), ("1(3)", "maj")])
def test_chord_family(quality, family):
    assert chord_family(quality) == family


def test_every_quality_in_the_corpus_has_a_family(corpus):
    for s in corpus:
        encode_song(s)


def test_tokens_round_trip():
    assert len({token_name(t) for t in range(VOCAB_SIZE)}) == VOCAB_SIZE
    for t in range(3, VOCAB_SIZE):
        assert token_id(*split_token(t)) == t
    assert token_name(token_id(7, "7")) == "V7" and token_name(token_id(9, "min")) == "vi"


def test_transposing_a_song_does_not_change_its_tokens():
    import copy
    s = song("0006")
    up = copy.deepcopy(s)
    sharp = {"C": "C#", "F": "F#", "G": "G#", "E": "F", "A": "A#"}
    for e in up.events:
        e.tonic = (e.tonic + 1) % 12
        if ":" in e.label:
            root, rest = e.label.split(":", 1)
            e.label = f"{sharp[root]}:{rest}"
    assert [t.id for t in encode_song(s)] == [t.id for t in encode_song(up)]


def test_hand_checked_0003():
    got = names_and_beats("0003", phrases=range(0, 8))
    assert got == [("vi", 4), ("I", 4)] * 5 + [("IV", 4), ("II", 4), ("V", 4), ("I", 4), ("VI", 4), ("I", 4)]


def test_hand_checked_0006_dots_and_two_chord_bars():
    assert names_and_beats("0006", phrases=range(4, 8)) == [
        ("I", 4), ("V", 4), ("IV", 3), ("V", 1), ("I", 8),
        ("V", 4), ("IV", 3), ("V", 1), ("I", 8),
        ("IVsus", 4), ("IV", 6), ("V7", 2),
        ("I", 4), ("V", 4), ("IV", 3), ("V", 1), ("I", 12)]


def test_hand_checked_0022_key_change():
    # G major until the 3rd chorus; "# tonic: A" arrives while A:maj is still sounding,
    # so that A stays one token (II of G) and the next chord, E, is V of A.
    toks = encode_song(song("0022"))
    i = next(k for k, t in enumerate(toks) if t.tonic == pitch_class("A"))
    assert [(token_name(t.id), t.beats) for t in toks[i - 3:i + 4]] == [
        ("I", 4), ("Vmaj7", 4), ("II", 8), ("V", 4), ("bVII", 4), ("IV", 2), ("I", 2)]
    # outro "| A | A/b7 | F#m | F G | x4"
    tail = [(token_name(t.id), t.beats) for t in toks[-17:]]
    assert tail == [("I", 8), ("vi", 4), ("bVI", 2), ("bVII", 2)] * 4 + [("I", 4)]


def test_pause_and_star(tmp_path):
    d = tmp_path / "x"
    d.mkdir()
    (d / "salami_chords.txt").write_text(
        "# title: t\n# artist: a\n# metre: 4/4\n# tonic: C\n\n0.0\tsilence\n"
        "1.0\tA, intro, | * | G:7 | &pause | G:7 | C:maj N |\n9.0\tend\n")
    got = [(t.id, t.beats) for t in encode_song(parse_song(d / "salami_chords.txt"))]
    assert got == [(N, 4), (NAME_TO_ID["V7"], 8), (NAME_TO_ID["I"], 2), (N, 2)]


def test_no_chord_repeats_itself(corpus):
    for s in corpus:
        toks = encode_song(s)
        for a, b in zip(toks, toks[1:]):
            assert a.id != b.id or a.tonic != b.tonic


# ---------- cadence labels ----------

@pytest.mark.parametrize("a,b,label", [
    ("V", "I", "authentic"), ("V7", "i", "authentic"), ("V7", "Imaj7", "authentic"),
    ("V", "vi", "deceptive"), ("V7", "bVI", "deceptive"), ("IV", "I", "plagal"),
    ("v", "I", "other"), ("Vsus", "I", "other"), ("V", "IV", "other"), ("I", "V", "other")])
def test_transition_labels(a, b, label):
    assert transition_label(NAME_TO_ID[a], NAME_TO_ID[b]) == label


def test_no_cadence_across_a_key_change():
    assert transition_label(NAME_TO_ID["V"], NAME_TO_ID["I"], same_key=False) == "other"


def test_repeat_controls_on_0003():
    toks = song_record(song("0003"))["tokens"]
    labels = label_song(toks)
    hits = [i for i, t in enumerate(labels) if t["label"] == "authentic"]
    assert len(hits) == 4                                  # G -> C closes 4 phrases
    assert [labels[i]["earlier_source"] for i in hits] == [False, True, True, True]
    assert [labels[i]["earlier_same"] for i in hits] == [False, True, True, True]
    assert all(labels[i]["closes_phrase"] for i in hits)


# ---------- splits and batches ----------

def test_splits_keep_songs_and_covers_together(corpus):
    records = [song_record(s) for s in corpus]
    songs = unique_songs(records)
    assert len(songs) == 739
    splits = assign_splits(songs)
    where = {i: name for name, ids in splits.items() for i in ids}
    assert len(where) == 739 == sum(map(len, splits.values()))
    title_split = {}
    for r in songs:
        assert title_split.setdefault(normalise(r["title"]), where[r["song_id"]]) == where[r["song_id"]]
    sequences = {}
    for r in songs:
        key = tuple(t["id"] for t in r["tokens"])
        assert sequences.setdefault(key, where[r["song_id"]]) == where[r["song_id"]]


def test_test_split_is_locked():
    from src.data.dataset import load_split
    with pytest.raises(PermissionError):
        load_split("test")


def test_collate_shifts_and_pads():
    x, y = collate([[BOS, 5, 6, 7], [BOS, 8]])
    assert x.tolist() == [[BOS, 5, 6], [BOS, PAD, PAD]]
    assert y.tolist() == [[5, 6, 7], [8, PAD, PAD]]


def test_transposed_copies_keep_the_chord_types_and_the_steps_between_roots():
    from src.data.dataset import transpose
    from src.data.tokenizer import BOS, NAME_TO_ID
    ids = [BOS, NAME_TO_ID["I"], NAME_TO_ID["V7"], NAME_TO_ID["N"]]
    assert transpose(ids, 5) == [BOS, NAME_TO_ID["IV"], NAME_TO_ID["I7"], NAME_TO_ID["N"]]
    assert transpose(transpose(ids, 5), 7) == ids
