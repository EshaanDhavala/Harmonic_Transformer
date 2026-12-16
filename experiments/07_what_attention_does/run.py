"""H5: is attention a copying machine? Find induction heads, remove them, and edit what they copy."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np                                                            # noqa: E402
import torch                                                                  # noqa: E402

from experiments import common                                                # noqa: E402
from src.data.cadence import is_dominant                                      # noqa: E402
from src.data.tokenizer import BOS, split_token                               # noqa: E402
from src.interp import stats                                                  # noqa: E402
from src.interp.components import heads, label, mean_ablate                   # noqa: E402
from src.interp.hooks import run_with_cache                                   # noqa: E402
from src.interp.pairs import Pairs                                            # noqa: E402

INDUCTION_THRESHOLD = 0.3
BLOCK, N_SEQUENCES = 25, 200


def attention_scores(model) -> dict:
    """On random chords played twice: attention to the chord after the earlier copy, and to the chord before."""
    common_chords = [t for t in common.followers().common if t > BOS and split_token(t)][:60]
    rng = np.random.default_rng(0)
    block = np.array([rng.choice(common_chords, BLOCK, replace=False) for _ in range(N_SEQUENCES)])
    x = torch.as_tensor(np.concatenate([np.full((N_SEQUENCES, 1), BOS), block, block], axis=1))
    names = [f"blocks.{l}.attn.pattern" for l in range(model.cfg.n_layers)]
    _, cache = run_with_cache(model, x, names)
    second = torch.arange(BLOCK + 1, 2 * BLOCK)              # second pass, where the next chord was heard before
    out = {}
    for c in heads(model):
        p = cache[names[c[1]]][:, c[2]]
        out[label(c)] = {"induction": float(p[:, second, second - BLOCK + 1].mean()),
                         "same_chord": float(p[:, second, second - BLOCK].mean()),
                         "previous": float(p[:, second, second - 1].mean()),
                         "current": float(p[:, second, second].mean())}
    return out


def change_earlier_resolutions(ev):
    """Edit: wherever an earlier V went to a chord on I, send it to the usual rival (IV) instead."""
    def edit(history, e):
        changed = list(history)
        for j in range(len(history) - 2):
            if is_dominant(history[j]) and split_token(history[j + 1]) and split_token(history[j + 1])[0] == 0:
                changed[j + 1] = int(ev.rivals[e][0])
        return None if changed == list(history) else changed
    return edit


def one_seed(seed, split) -> dict:
    model, means, ev = common.model(seed), common.means(seed), common.events(split)
    scores = attention_scores(model)
    induction = [c for c in heads(model) if scores[label(c)]["induction"] >= INDUCTION_THRESHOLD]
    others = [c for c in heads(model) if c not in induction]
    out = {"attention": scores, "induction_heads": [label(c) for c in induction]}
    if not induction:
        return out

    # H5b: what does removing them cost, on moves heard before and on new moves?
    base = ev.log_prob(ev.logits(model))
    for name, parts in (("induction heads", induction), ("all other heads", others)):
        cost = base - ev.log_prob(ev.logits(model, mean_ablate(parts, means)))
        rep, new = ev.earlier_same, ~ev.earlier_same
        out[f"cost_of_removing_{name.replace(' ', '_')}"] = {
            "repeated": stats.summarise(cost[rep], ev.song[rep]), "new": stats.summarise(cost[new], ev.song[new]),
            "difference": stats.compare(cost[rep], ev.song[rep], cost[new], ev.song[new])}

    # H5c: same current V, same recent chords, different history
    pairs = Pairs(ev, ev.sets()["cadence_repeated"], change_earlier_resolutions(ev))
    clean, corrupt = pairs.gap(model)
    gap = clean - corrupt
    out["edit_history"] = {
        "pairs": len(pairs), "clean": stats.summarise(clean, pairs.song), "corrupt": stats.summarise(corrupt, pairs.song),
        "gap": stats.summarise(gap, pairs.song),
        "restored": {name: stats.ratio(pairs.patched(model, parts) - corrupt, gap, pairs.song)
                     for name, parts in [("induction heads", induction), ("all other heads", others),
                                         ("all heads", heads(model))] + [(label(c), [c]) for c in heads(model)] if parts}}
    return out


def main(split="val"):
    seeds = {s: one_seed(s, split) for s in common.SEEDS}
    h5a = {s: bool(r["induction_heads"]) for s, r in seeds.items()}
    h5b, h5c = {}, {}
    for s, r in seeds.items():
        if not h5a[s]:
            h5b[s] = h5c[s] = False
            continue
        cost = r["cost_of_removing_induction_heads"]
        h5b[s] = cost["repeated"]["low"] > 0 and cost["repeated"]["mean"] >= 3 * cost["new"]["mean"]
        h5c[s] = r["edit_history"]["gap"]["low"] > 0 and r["edit_history"]["restored"]["induction heads"]["mean"] >= 0.5
    verdict = {"H5a": {"per_seed": h5a, "passed": all(h5a.values())},
               "H5b": {"per_seed": h5b, "passed": sum(h5b.values()) >= 4},
               "H5c": {"per_seed": h5c, "passed": sum(h5c.values()) >= 4}}
    common.save("07_what_attention_does", split, {"split": split, "seeds": seeds, "verdict": verdict})
    for s, r in seeds.items():
        print(f"seed {s}: " + "  ".join(f"{n} {v['induction']:.2f}/{v['previous']:.2f}" for n, v in r["attention"].items()))
        if h5a[s]:
            c = r["cost_of_removing_induction_heads"]
            print(f"   {r['induction_heads']}: cost repeated {c['repeated']['mean']:.2f}, new {c['new']['mean']:.2f};"
                  f" edited history {r['edit_history']['clean']['mean']:.2f} -> {r['edit_history']['corrupt']['mean']:.2f},"
                  f" restored {r['edit_history']['restored']['induction heads']['mean']:.0%}")
    print({h: v["passed"] for h, v in verdict.items()})


if __name__ == "__main__":
    main()
