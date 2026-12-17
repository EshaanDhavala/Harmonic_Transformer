"""Added after the results, validation songs only: is H4a just copying again?

H4a drops V chords after an earlier V to I, but keeps ones after an earlier V to somewhere else, which a
copying model can use to say "not I". Here the comparison is split by whether any V came earlier, and
repeated with the copying heads removed.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np                                                            # noqa: E402

from experiments import common                                                # noqa: E402
from src.data.cadence import is_dominant                                      # noqa: E402
from src.interp.components import heads, label, mean_ablate                   # noqa: E402
from src.train.baselines import fit_all                                       # noqa: E402


def main():
    six, ev = common.experiment("06_is_it_just_a_bigram"), common.events("val")
    trigram = fit_all(common.songs("train"), common.songs("val"))["trigram"]
    copying = common.load("07_what_attention_does")["seeds"]
    heard = np.zeros(len(ev), bool)
    for s in np.unique(ev.song):
        index = np.flatnonzero(ev.song == s)
        heard[index] = np.concatenate([[False], np.cumsum(ev.label[index] == "authentic")[:-1] > 0])
    pool = np.array([is_dominant(t) for t in ev.current]) & ~heard & ev.same_key       # the same pool as H4a
    parts = {"first V in the song": pool & ~ev.earlier_source, "V heard before, never to I": pool & ev.earlier_source}
    out = {}
    for name, mask in parts.items():
        index = np.flatnonzero(mask)
        resolves, tri = ev.label[index] == "authentic", six.ngram_tonic_prob(trigram, ev, index)
        row = {"events": len(index), "resolving": int(resolves.sum()), "trigram": six.auc(tri, resolves), "seeds": {}}
        for seed in common.SEEDS:
            model = common.model(seed)
            cut = mean_ablate([c for c in heads(model) if label(c) in copying[str(seed)]["induction_heads"]], common.means(seed))
            p = lambda fns: ev.logits(model, fns)[index].softmax(-1)[:, six.TONICS].sum(1).numpy()
            full = p(None)
            row["seeds"][seed] = {"model": six.auc(full, resolves), "without copying heads": six.auc(p(cut), resolves),
                                  "minus_trigram": six.auc_difference(full, tri, resolves, ev.song[index])}
        out[name] = row
        print(name, row["events"], row["resolving"], "trigram", round(row["trigram"], 2))
        for s, r in row["seeds"].items():
            d = r["minus_trigram"]
            print(f"   seed {s}: model {r['model']:.2f} [{d['low']:+.2f}, {d['high']:+.2f} vs trigram], without copying heads {r['without copying heads']:.2f}")
    common.save("06_first_V_check", "val", out)


if __name__ == "__main__":
    main()
