"""Cadence labels on chord transitions (token i -> token i+1).

authentic : dominant on V (major or seventh) -> any chord on I, both read in the same key
deceptive : the same dominant -> vi or bVI
plagal    : IV or iv -> any chord on I
Every label is about the *target* chord, i.e. what the model predicts at position i.
"""

from __future__ import annotations

from src.data.tokenizer import split_token

DOMINANT_FAMILIES = {"maj", "7"}


def is_dominant(token: int) -> bool:
    parts = split_token(token)
    return parts is not None and parts[0] == 7 and parts[1] in DOMINANT_FAMILIES


def is_tonic(token: int) -> bool:
    parts = split_token(token)
    return parts is not None and parts[0] == 0


def transition_label(a: int, b: int, same_key: bool = True) -> str:
    pa, pb = split_token(a), split_token(b)
    if pa is None or pb is None or not same_key:
        return "other"
    if is_dominant(a):
        if pb[0] == 0:
            return "authentic"
        if (pb[0] == 9 and pb[1] in ("min", "min7")) or (pb[0] == 8 and pb[1] in ("maj", "maj7")):
            return "deceptive"
    if pa[0] == 5 and pa[1] in ("maj", "maj7", "7", "min", "min7") and pb[0] == 0:
        return "plagal"
    return "other"


def label_song(tokens: list[dict]) -> list[dict]:
    """One dict per transition i -> i+1 with the label and the controls the experiments need.

    earlier_source   the current chord's scale degree was heard before in the song, so there is
                     an earlier "what came next" that a copying model could use
    earlier_same     this exact degree -> degree move was heard before
    closes_phrase    the target is the last chord to start in its phrase, same phrase as i
    crosses_phrase   the target opens a new phrase
    """
    ids = [t["id"] for t in tokens]
    degrees = [(split_token(t) or (-1, ""))[0] for t in ids]
    seen_degrees: set[int] = set()
    seen_moves: set[tuple[int, int]] = set()
    out = []
    for i in range(len(ids) - 1):
        a, b = tokens[i], tokens[i + 1]
        last_in_phrase = i + 2 >= len(tokens) or tokens[i + 2]["phrase"] > b["phrase"]
        move = (degrees[i], degrees[i + 1])
        out.append({
            "label": transition_label(a["id"], b["id"], a["tonic"] == b["tonic"]),
            "same_key": a["tonic"] == b["tonic"],
            "earlier_source": degrees[i] in seen_degrees,
            "earlier_same": move in seen_moves,
            "closes_phrase": last_in_phrase and a["phrase"] == b["phrase"],
            "crosses_phrase": b["phrase"] > a["phrase"],
        })
        seen_degrees.add(degrees[i])
        seen_moves.add(move)
    return out
