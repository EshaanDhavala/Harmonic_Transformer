"""H0: does the transformer beat the count-based baselines, and where?"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np                                                            # noqa: E402
import torch                                                                  # noqa: E402

from experiments import common                                                # noqa: E402
from src.interp import stats                                                  # noqa: E402
from src.interp.hooks import run as forward                                   # noqa: E402
from src.train.baselines import fit_all, song_scores                          # noqa: E402

SUBSETS = {
    "all": lambda t: True,
    "current chord is new to the song": lambda t: t is not None and not t["earlier_source"],
    "move is new to the song": lambda t: t is not None and not t["earlier_same"],
    "move heard earlier": lambda t: t is not None and t["earlier_same"],
}


def transformer_scores(model, song):
    x = torch.tensor([song["ids"][:-1]])
    y = torch.tensor(song["ids"][1:])
    logp = forward(model, x)[0].log_softmax(-1)
    return {"loss": -logp[torch.arange(len(y)), y].double().numpy(),
            "hit": (logp.argmax(-1) == y).int().numpy()}


def main(split="val"):
    songs = common.songs(split)
    baselines = fit_all(common.songs("train"), common.songs("val"))          # tuned on validation only
    scores = {name: [song_scores(m, s) for s in songs] for name, m in baselines.items()}
    for seed in common.SEEDS:
        scores[f"transformer seed {seed}"] = [transformer_scores(common.model(seed), s) for s in songs]

    owner = np.concatenate([np.full(len(s["ids"]) - 1, i) for i, s in enumerate(songs)])
    # the first chord of a song is predicted from the start marker and is not a transition
    flags = [t for s in songs for t in [None] + s["transitions"]]
    masks = {name: np.array([bool(f(t)) for t in flags]) for name, f in SUBSETS.items()}
    flat = {name: {k: np.concatenate([r[k] for r in rows]) for k in ("loss", "hit")}
            for name, rows in scores.items()}

    table = {}
    for name, s in flat.items():
        table[name] = {}
        for subset, mask in masks.items():
            loss = stats.summarise(s["loss"][mask], owner[mask])
            table[name][subset] = {"loss": loss, "perplexity": float(np.exp(loss["mean"])),
                                   "accuracy": float(s["hit"][mask].mean()), "chords": int(mask.sum())}

    versus = {}
    for seed in common.SEEDS:
        ours = flat[f"transformer seed {seed}"]["loss"]
        versus[seed] = {b: {subset: stats.summarise((ours - flat[b]["loss"])[m], owner[m])
                            for subset, m in masks.items()} for b in baselines}
    ours = np.mean([flat[f"transformer seed {s}"]["loss"] for s in common.SEEDS], axis=0)
    acc = np.mean([flat[f"transformer seed {s}"]["hit"] for s in common.SEEDS], axis=0)
    table["transformer (5 seeds)"] = {
        subset: {"loss": stats.summarise(ours[m], owner[m]), "perplexity": float(np.exp(ours[m].mean())),
                 "accuracy": float(acc[m].mean()), "chords": int(m.sum())} for subset, m in masks.items()}
    versus["mean"] = {b: {subset: stats.summarise((ours - flat[b]["loss"])[m], owner[m])
                          for subset, m in masks.items()} for b in baselines}

    tri = table["trigram"]["all"]["perplexity"]
    passed = {seed: bool(all(versus[seed][b]["all"]["high"] < 0 for b in ("bigram", "trigram"))
                         and table[f"transformer seed {seed}"]["all"]["perplexity"] < 0.9 * tri)
              for seed in common.SEEDS}
    common.save("01_model_vs_baselines", split, {
        "split": split, "table": table, "difference": versus,
        "H0": {"per_seed": passed, "passed": all(passed.values())}})
    for name, row in table.items():
        print(f"{name:24s}" + "".join(f"  {row[s]['loss']['mean']:.3f} ({row[s]['accuracy']:.2f})" for s in SUBSETS))
    print("H0 passed:", passed)


if __name__ == "__main__":
    main()
