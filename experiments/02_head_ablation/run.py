"""H1 A, B: remove one head (or MLP) at a time and see what happens at cadences."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np                                                            # noqa: E402

from experiments import common                                                # noqa: E402
from src.interp import stats                                                  # noqa: E402
from src.interp.components import (heads, label, mean_ablate, mlps, random_shift,   # noqa: E402
                                   zero_ablate)

RANDOM_DRAWS = 5


def ablate_everything(model, means, ev) -> dict:
    sets = ev.sets()
    base_logits = ev.logits(model)
    base = ev.logit_difference(base_logits)
    out = {"baseline": {k: stats.summarise(base[m], ev.song[m]) for k, m in sets.items()}, "components": {}}

    def drop(hooks):
        return base - ev.logit_difference(ev.logits(model, hooks))

    for c in heads(model) + mlps(model):
        drops = {"mean": drop(mean_ablate([c], means)), "zero": drop(zero_ablate([c])),
                 "random": np.mean([drop(random_shift([c], means, seed=r)) for r in range(RANDOM_DRAWS)], axis=0)}
        cadence = sets["cadence_new"]
        row = {"drop": {kind: {k: stats.summarise(d[m], ev.song[m]) for k, m in sets.items()}
                        for kind, d in drops.items()}}
        for other in ("control_new", "plagal_new"):
            m = sets[other]
            row[f"minus_{other}"] = stats.compare(drops["mean"][cadence], ev.song[cadence],
                                                  drops["mean"][m], ev.song[m])
        row["minus_random"] = stats.summarise((drops["mean"] - drops["random"])[cadence], ev.song[cadence])
        out["components"][label(c)] = row

    names = [label(c) for c in heads(model)]
    for kind in ("mean", "zero"):
        adjusted = stats.holm([out["components"][n]["drop"][kind]["cadence_new"]["p"] for n in names])
        for n, p in zip(names, adjusted):
            out["components"][n]["drop"][kind]["cadence_new"]["p_holm"] = p
    return out


def main(split="val"):
    result = {"split": split, "seeds": {s: ablate_everything(common.model(s), common.means(s), common.events(split))
                                         for s in common.SEEDS}}
    common.save("02_head_ablation", split, result)
    for s, r in result["seeds"].items():
        print(f"seed {s}: LD at new cadences {r['baseline']['cadence_new']['mean']:.2f}")
        for n, row in r["components"].items():
            d = row["drop"]["mean"]["cadence_new"]
            print(f"   {n}: mean {d['mean']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}] holm {d.get('p_holm', float('nan')):.3f}"
                  f"  zero {row['drop']['zero']['cadence_new']['mean']:+.3f}"
                  f"  vs control {row['minus_control_new']['mean']:+.3f}  vs plagal {row['minus_plagal_new']['mean']:+.3f}"
                  f"  vs random {row['minus_random']['mean']:+.3f}")


if __name__ == "__main__":
    main()
