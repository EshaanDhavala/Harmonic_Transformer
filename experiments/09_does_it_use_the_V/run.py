"""H7: how much of the I prediction is due to V itself, and does one head carry that part?"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np                                                            # noqa: E402

from experiments import common                                                # noqa: E402
from src.data.tokenizer import split_token                                    # noqa: E402
from src.interp import stats                                                  # noqa: E402
from src.interp.components import heads, label, mean_ablate, mean_outputs, mlps   # noqa: E402
from src.interp.pairs import DegreePairs, swap_current                        # noqa: E402


def v_effect(model, means, ev) -> dict:
    """The effect of the last chord, and what is left or restored per part, at cadences and at other new moves."""
    sets, edit = ev.sets(), swap_current(ev, common.followers())
    chords = np.array([split_token(a) is not None and split_token(b) is not None for a, b in zip(ev.current, ev.target)])
    groups = {label(c): [c] for c in heads(model) + mlps(model)}
    groups["all heads"], groups["all MLPs"] = heads(model), mlps(model)
    out, brought_back = {}, {}
    for name in ("cadence_new", "control_new"):
        pairs = DegreePairs(ev, sets[name] & chords, edit)
        clean, swapped = pairs.gap(model)
        effect = clean - swapped
        out[name] = {"pairs": len(pairs), "clean": stats.summarise(clean, pairs.song),
                     "swapped": stats.summarise(swapped, pairs.song), "effect": stats.summarise(effect, pairs.song),
                     "restored": {}, "kept_without": {}, "lost_without": {}}
        for part, components in groups.items():
            back = pairs.patched(model, components) - swapped
            brought_back[name, part] = back, pairs.song
            out[name]["restored"][part] = stats.ratio(back, effect, pairs.song)
            a, b = pairs.gap(model, mean_ablate(components, means))
            out[name]["kept_without"][part] = stats.ratio(a - b, effect, pairs.song)
            out[name]["lost_without"][part] = stats.summarise(effect - (a - b), pairs.song)

    names = [label(c) for c in heads(model)]
    lost = out["cadence_new"]["lost_without"]
    adjusted = dict(zip(names, stats.holm([lost[n]["p"] for n in names])))
    size, out["heads"] = out["cadence_new"]["effect"]["mean"], {}
    for n in names:
        restored = out["cadence_new"]["restored"][n]
        versus = stats.compare(*brought_back["cadence_new", n], *brought_back["control_new", n])
        checks = {"i_restores": restored["mean"] >= 0.2 and restored["low"] > 0.1,
                  "ii_needed": lost[n]["mean"] >= 0.1 * size and adjusted[n] < 0.05,
                  "iii_beats_control": versus["low"] > 0}
        out["heads"][n] = {"checks": checks, "carries_V": all(checks.values()), "p_holm": adjusted[n],
                           "minus_control": versus}
    out["carriers"] = [n for n in names if out["heads"][n]["carries_V"]]
    return out


def main(split="val"):
    ev = common.events(split)
    seeds = {s: v_effect(common.model(s), common.means(s), ev) for s in common.SEEDS}
    uses = {s: r["cadence_new"]["effect"]["mean"] >= 0.5 and r["cadence_new"]["effect"]["low"] > 0 for s, r in seeds.items()}
    kept = {s: r["cadence_new"]["kept_without"]["all heads"] for s, r in seeds.items()}
    verdict = {"H7a": uses, "H7b": {s: bool(r["carriers"]) for s, r in seeds.items()},
               "H7c": {s: k["mean"] >= 0.5 and k["low"] > 0.5 for s, k in kept.items()}}
    result = {"split": split, "seeds": seeds,
              "verdict": {h: {"per_seed": v, "passed": sum(v.values()) >= 4} for h, v in verdict.items()}}

    if split == "val":                                     # the positive control: plant a head and find it
        plant = common.experiment("04_is_it_a_cadence_head/positive_control.py")
        planted, name, _ = plant.planted_model(1.0)
        found = v_effect(planted, mean_outputs(planted, common.songs("train")), ev)
        result["positive_control"] = {"planted_head": name, "found": found["carriers"], "passed": found["carriers"] == [name],
                                      "row": found["heads"][name], "restored": found["cadence_new"]["restored"][name]}
        print("planted", name, "found", found["carriers"])
    common.save("09_does_it_use_the_V", split, result)

    for s, r in seeds.items():
        c = r["cadence_new"]
        print(f"seed {s}: V effect {c['effect']['mean']:.2f} [{c['effect']['low']:.2f}, {c['effect']['high']:.2f}]"
              f"  ({c['clean']['mean']:.2f} -> {c['swapped']['mean']:.2f}), at control moves {r['control_new']['effect']['mean']:.2f}, carriers {r['carriers'] or 'none'}")
        for part in c["restored"]:
            x, k, l = c["restored"][part], c["kept_without"][part], c["lost_without"][part]
            print(f"   {part:9s} restores {x['mean']:+.0%} [{x['low']:+.0%}, {x['high']:+.0%}]   without it {k['mean']:.0%}"
                  f" [{k['low']:.0%}, {k['high']:.0%}] is left" + (f"   holm {r['heads'][part]['p_holm']:.3f}" if part in r["heads"] else ""))
    print({h: (v["per_seed"], v["passed"]) for h, v in result["verdict"].items()})


if __name__ == "__main__":
    main()
