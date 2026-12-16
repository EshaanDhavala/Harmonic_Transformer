"""H1 E: on pairs that differ only in the final chord, which parts carry "this is V"?"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np                                                            # noqa: E402

from experiments import common                                                # noqa: E402
from src.data.tokenizer import split_token                                    # noqa: E402
from src.interp import stats                                                  # noqa: E402
from src.interp.components import heads, label, mlps                          # noqa: E402
from src.interp.pairs import Pairs, swap_current                              # noqa: E402


def one_seed(seed: int, split: str) -> dict:
    model, ev = common.model(seed), common.events(split)
    edit = swap_current(ev, common.followers())
    sets = ev.sets()
    has_family = np.array([split_token(t) is not None for t in ev.current]) &                  np.array([split_token(t) is not None for t in ev.target])
    groups = {label(c): [c] for c in heads(model) + mlps(model)}
    groups["all heads"], groups["all MLPs"] = heads(model), mlps(model)
    out = {}
    for name in ("cadence_new", "control_new"):
        pairs = Pairs(ev, sets[name] & has_family, edit)
        clean, corrupt = pairs.gap(model)
        gap = clean - corrupt
        out[name] = {"pairs": len(pairs), "clean": stats.summarise(clean, pairs.song),
                     "corrupt": stats.summarise(corrupt, pairs.song), "gap": stats.summarise(gap, pairs.song),
                     "denoise": {}, "noise": {}}
        for part, components in groups.items():
            out[name]["denoise"][part] = stats.ratio(pairs.patched(model, components) - corrupt, gap, pairs.song)
            out[name]["noise"][part] = stats.ratio(clean - pairs.patched(model, components, "noise"), gap, pairs.song)
    return out


def main(split="val"):
    result = {"split": split, "seeds": {s: one_seed(s, split) for s in common.SEEDS}}
    common.save("03_patching", split, result)
    for s, r in result["seeds"].items():
        c = r["cadence_new"]
        print(f"seed {s}: {c['pairs']} pairs, LD {c['clean']['mean']:.2f} -> {c['corrupt']['mean']:.2f}")
        for part, d in c["denoise"].items():
            print(f"   {part:9s} restores {d['mean']:+.2f} [{d['low']:+.2f}, {d['high']:+.2f}]"
                  f"   noising removes {c['noise'][part]['mean']:+.2f}"
                  f"   at control {r['control_new']['denoise'][part]['mean']:+.2f}")


if __name__ == "__main__":
    main()
