"""Export real model outputs for the static dashboard: writes dashboard/data.js.

Uses validation songs only, so the page shows songs the model never trained on and the locked test
songs stay out of it. Songs are picked by rule: the six with the most weeks on the Hot 100 whose first
40 chords contain both a first and a repeated authentic cadence and no key change.
"""

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np                                                            # noqa: E402
import torch                                                                  # noqa: E402

from experiments import common                                                # noqa: E402
from src.data.cadence import label_song                                       # noqa: E402
from src.data.tokenizer import split_token, token_name                        # noqa: E402
from src.interp.components import heads, label, mean_ablate, mlps             # noqa: E402
from src.interp.events import Events                                          # noqa: E402
from src.interp.hooks import run_with_cache                                   # noqa: E402
from src.interp.pairs import Pairs, swap_current                              # noqa: E402

WINDOW, N_SONGS, SEED = 40, 6, 0
NOTES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]


def chart_index() -> dict:
    with open(common.ROOT / "data/raw/billboard-2.0-index.csv") as f:
        return {int(r["id"]): r for r in csv.DictReader(f)}


def pick_songs(index) -> list[dict]:
    options = []
    for s in common.songs("val"):
        tokens = s["tokens"][:WINDOW]
        marks = [t for t in label_song(tokens) if t["label"] == "authentic"]
        if (len(tokens) == WINDOW and len({t["tonic"] for t in tokens}) == 1
                and any(not m["earlier_same"] for m in marks) and any(m["earlier_same"] for m in marks)):
            weeks = int(index[int(s["song_id"])]["weeks_on_chart"] or 0)
            options.append((-weeks, s["song_id"], s))
    return [s for _, _, s in sorted(options, key=lambda o: o[:2])[:N_SONGS]]


def r(x, digits=2):
    return np.round(np.asarray(x, float), digits).tolist()


def export_song(song, index) -> dict:
    model, means, followers = common.model(SEED), common.means(SEED), common.followers()
    tokens = song["tokens"][:WINDOW]
    short = {**song, "tokens": tokens, "ids": song["ids"][:WINDOW + 1], "transitions": label_song(tokens)}
    ev = Events([short], followers)
    x = torch.tensor([short["ids"][:-1]])
    logits, cache = run_with_cache(model, x)
    probs = logits[0].softmax(-1)

    base = ev.logits(model)
    ld = ev.logit_difference(base)
    groups = {label(c): [c] for c in heads(model) + mlps(model)}
    groups["all heads"], groups["all MLPs"] = heads(model), mlps(model)
    ablated = {n: r(ev.logit_difference(ev.logits(model, mean_ablate(c, means)))) for n, c in groups.items()}

    chord = np.array([split_token(a) is not None and split_token(b) is not None
                      for a, b in zip(ev.current, ev.target)])
    pairs = Pairs(ev, chord, swap_current(ev, followers))
    clean, corrupt = pairs.gap(model)
    patched = {n: pairs.patched(model, c) for n, c in groups.items()}
    swaps = {}
    for k, e in enumerate(pairs.events):
        x_row = k
        for batch in pairs.batches:
            if x_row < len(batch[2]):
                new = int(batch[1][x_row, batch[2][x_row]])
                break
            x_row -= len(batch[2])
        swaps[int(e)] = {"chord": token_name(new), "clean": r(clean[k]), "corrupt": r(corrupt[k]),
                         "patched": {n: r(v[k]) for n, v in patched.items()}}

    steps = []
    for e in range(len(ev)):
        p = probs[ev.position[e]]
        top = p.topk(5)
        current = int(ev.current[e])
        steps.append({
            "top": [[token_name(int(t)), r(v, 3), r(followers.prob(current, int(t)), 3)]
                    for v, t in zip(top.values, top.indices)],
            "truth": r(p[int(ev.target[e])], 3), "truth_bigram": r(ev.bigram[e], 3),
            "rivals": [token_name(t) for t in ev.rivals[e]], "label": str(ev.label[e]),
            "new": bool(not ev.earlier_same[e]), "ld": r(ld[e]),
            "ablated": {n: v[e] for n, v in ablated.items()}, "swap": swaps.get(e)})
    info = index[int(song["song_id"])]
    return {
        "id": song["song_id"], "title": song["title"], "artist": song["artist"], "year": info["chart_date"][:4],
        "tonic": NOTES[tokens[0]["tonic"]], "tonic_pc": tokens[0]["tonic"],
        # degree and family let the page play the chord
        "chords": [{"name": token_name(t["id"]), "degree": (split_token(t["id"]) or (None, None))[0],
                    "family": (split_token(t["id"]) or (None, None))[1], "raw": t["label"], "section": t["section"], "beats": t["beats"],
                    "phrase": t["phrase"]} for t in tokens],
        # attention[layer][head][i] = weights of position i over 0..i, position 0 being the start marker
        "attention": [[[r(cache[f"blocks.{l}.attn.pattern"][0, h, i, :i + 1]) for i in range(x.shape[1])]
                       for h in range(model.cfg.n_heads)] for l in range(model.cfg.n_layers)],
        "steps": steps}


def slim(d, keys=("mean", "low", "high")):
    return {k: round(d[k], 4) for k in keys}


def evidence() -> dict:
    """The summary numbers behind each claim, straight from results/."""
    out = {}
    for split in ("val", "test"):
        ab, pa = common.load("02_head_ablation", split)["seeds"], common.load("03_patching", split)["seeds"]
        verdict, big = common.load("04_is_it_a_cadence_head", split)["seeds"], common.load("06_is_it_just_a_bigram", split)
        att, base = common.load("07_what_attention_does", split), common.load("01_model_vs_baselines", split)
        out[split] = {
            "baseline_ld": {s: round(v["baseline"]["cadence_new"]["mean"], 3) for s, v in ab.items()},
            "drop": {s: {n: {k: slim(c["drop"]["mean"][k]) for k in ("cadence_new", "control_new")}
                         for n, c in v["components"].items() if n.startswith("L")} for s, v in ab.items()},
            "cadence_heads": {s: v["cadence_heads"] for s, v in verdict.items()},
            "checks_passed": {s: {n: h["checks"] for n, h in v["heads"].items()} for s, v in verdict.items()},
            "patch": {s: {n: slim(d) for n, d in v["cadence_new"]["denoise"].items()} for s, v in pa.items()},
            "kept": {s: {p: {k: slim(v["without"][p][k]["share_kept"]) for k in ("cadence_new", "cadence_repeated")}
                         for p in v["without"]} for s, v in big["seeds"].items()},
            "induction": {s: v["induction_heads"] for s, v in att["seeds"].items()},
            "induction_score": {s: {n: round(a["induction"], 3) for n, a in v["attention"].items()}
                                for s, v in att["seeds"].items()},
            "copy_cost": {s: {k: slim(v["cost_of_removing_induction_heads"][k]) for k in ("repeated", "new")}
                          for s, v in att["seeds"].items() if v["induction_heads"]},
            "history": {s: {"clean": slim(v["edit_history"]["clean"]), "corrupt": slim(v["edit_history"]["corrupt"]),
                            "restored": {n: slim(d) for n, d in v["edit_history"]["restored"].items()}}
                        for s, v in att["seeds"].items() if v["induction_heads"]},
            "models": {n: {k: {"perplexity": round(t["perplexity"], 2), "accuracy": round(t["accuracy"], 3),
                               "chords": t["chords"]} for k, t in row.items()}
                       for n, row in base["table"].items() if "seed " not in n},
        }
    return out


def main():
    index = chart_index()
    songs = [export_song(s, index) for s in pick_songs(index)]
    cfg = common.model(SEED).cfg
    data = {"songs": songs, "evidence": evidence(),
            "model": {"layers": cfg.n_layers, "heads": cfg.n_heads, "width": cfg.d_model,
                      "parameters": common.model(SEED).n_parameters(), "seed": SEED}}
    path = Path(__file__).with_name("data.js")
    path.write_text("window.DATA = " + json.dumps(data, separators=(",", ":")) + ";\n")
    print(f"wrote {path.name}: {path.stat().st_size / 1e6:.1f} MB, songs:", [s["title"] for s in songs])


if __name__ == "__main__":
    main()
