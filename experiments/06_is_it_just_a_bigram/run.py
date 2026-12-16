"""H3, H4: does V -> I need attention, and does the model know more about it than a lookup table?"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np                                                            # noqa: E402
import torch                                                                  # noqa: E402

from experiments import common                                                # noqa: E402
from src.data.cadence import is_dominant                                      # noqa: E402
from src.data.tokenizer import VOCAB_SIZE, split_token                        # noqa: E402
from src.interp import stats                                                  # noqa: E402
from src.interp.components import heads, mean_ablate, mlps                    # noqa: E402
from src.interp.pairs import Pairs, swap_current, unlikely_source             # noqa: E402
from src.train.baselines import fit_all                                       # noqa: E402

TONICS = [t for t in range(VOCAB_SIZE) if (split_token(t) or (None,))[0] == 0]


def auc(score, positive) -> float:
    """Chance that a random positive scores above a random negative (ties count half)."""
    p, n = score[positive], score[~positive]
    return float(((p[:, None] > n).sum() + 0.5 * (p[:, None] == n).sum()) / (len(p) * len(n)))


def auc_difference(a, b, positive, songs, n_boot=2000) -> dict:
    """AUC(a) - AUC(b), resampling songs."""
    rng, unique = np.random.default_rng(0), np.unique(songs)
    members = {s: np.flatnonzero(songs == s) for s in unique}
    boot = []
    for _ in range(n_boot):
        pick = np.concatenate([members[s] for s in rng.choice(unique, len(unique))])
        if 0 < positive[pick].sum() < len(pick):
            boot.append(auc(a[pick], positive[pick]) - auc(b[pick], positive[pick]))
    low, high = np.percentile(boot, [2.5, 97.5])
    return {"mean": auc(a, positive) - auc(b, positive), "low": float(low), "high": float(high)}


def ngram_tonic_prob(ngram, ev, index) -> np.ndarray:
    """Probability the n-gram puts on any chord on I, at each event."""
    return np.array([ngram.prob(ev.songs[ev.song[e]]["ids"][:ev.position[e] + 1])[TONICS].sum() for e in index])


def swap_previous(ev, followers):
    """Edit: keep V and change the chord before it."""
    def edit(history, e):
        before = history[-2]
        if split_token(before) is None:
            return None
        # same rule as for the final chord: same family, not in the song, rarely leads on to this V
        new = unlikely_source(followers, before, history[-1], history)
        return None if new is None else history[:-2] + [new, history[-1]]
    return edit


def one_seed(seed, split, ngrams) -> dict:
    model, means, ev, followers = common.model(seed), common.means(seed), common.events(split), common.followers()
    sets = ev.sets()
    base_logits = ev.logits(model)
    base = ev.logit_difference(base_logits)
    out = {"without": {}}

    # H3: remove all attention, or all MLPs
    for name, parts in (("all heads", heads(model)), ("all MLPs", mlps(model))):
        cut_logits = ev.logits(model, mean_ablate(parts, means))
        cut = ev.logit_difference(cut_logits)
        out["without"][name] = {
            k: {"share_kept": stats.ratio(cut[m], base[m], ev.song[m]),
                "log_prob_change": stats.summarise((ev.log_prob(cut_logits) - ev.log_prob(base_logits))[m], ev.song[m])}
            for k, m in sets.items()}

    # H4a: among dominants with no earlier V -> I, who can tell which ones resolve?
    dominant = np.array([is_dominant(t) for t in ev.current])
    heard = np.zeros(len(ev), bool)                      # an authentic cadence was already heard in this song
    for s in np.unique(ev.song):
        index = np.flatnonzero(ev.song == s)
        cadence = ev.label[index] == "authentic"
        heard[index] = np.concatenate([[False], np.cumsum(cadence)[:-1] > 0])
    pool = np.flatnonzero(dominant & ~heard & ev.same_key)
    resolves = ev.label[pool] == "authentic"
    p_model = base_logits[pool].softmax(-1)[:, TONICS].sum(1).numpy()
    p_tri, p_bi = (ngram_tonic_prob(ngrams[n], ev, pool) for n in ("trigram", "bigram"))
    out["resolves"] = {
        "events": len(pool), "songs": len(np.unique(ev.song[pool])), "share_resolving": float(resolves.mean()),
        "auc": {"model": auc(p_model, resolves), "trigram": auc(p_tri, resolves), "bigram": auc(p_bi, resolves)},
        "model_minus_trigram": auc_difference(p_model, p_tri, resolves, ev.song[pool]),
        "model_minus_bigram": auc_difference(p_model, p_bi, resolves, ev.song[pool]),
        "mean_prob_of_I": {"model": float(p_model.mean()), "bigram": float(p_bi.mean())}}

    # H4b: change the chord before V, against changing V itself
    previous = Pairs(ev, sets["cadence_new"], swap_previous(ev, followers))
    clean, corrupt = previous.gap(model)
    shift = clean - corrupt
    final = Pairs(ev, sets["cadence_new"], swap_current(ev, followers))
    clean_f, corrupt_f = final.gap(model)
    size = float(np.mean(clean_f - corrupt_f))
    out["approach"] = {"shift": stats.summarise(shift, previous.song), "swap_V_gap": size,
                       "share": float(shift.mean() / size)}
    return out


def main(split="val"):
    ngrams = fit_all(common.songs("train"), common.songs("val"))
    seeds = {s: one_seed(s, split, ngrams) for s in common.SEEDS}
    kept = {s: r["without"]["all heads"]["cadence_new"]["share_kept"] for s, r in seeds.items()}
    verdict = {
        "H3": {s: k["mean"] >= 0.5 and k["low"] > 0.5 for s, k in kept.items()},
        "H4a": {s: r["resolves"]["model_minus_trigram"]["low"] > 0 for s, r in seeds.items()},
        "H4b": {s: r["approach"]["shift"]["low"] > 0 and r["approach"]["share"] >= 0.1 for s, r in seeds.items()}}
    verdict = {h: {"per_seed": v, "passed": sum(v.values()) >= 4} for h, v in verdict.items()}
    common.save("06_is_it_just_a_bigram", split, {"split": split, "seeds": seeds, "verdict": verdict})
    for s, r in seeds.items():
        w = {p: {k: round(r["without"][p][k]["share_kept"]["mean"], 2) for k in ("cadence_new", "cadence_repeated", "control_new")}
             for p in r["without"]}
        a = r["resolves"]
        print(f"seed {s}: LD kept {w}\n   AUC {({k: round(v, 3) for k, v in a['auc'].items()})} diff {a['model_minus_trigram']}"
              f"\n   approach shift {r['approach']['shift']['mean']:+.2f} [{r['approach']['shift']['low']:+.2f},"
              f" {r['approach']['shift']['high']:+.2f}] = {r['approach']['share']:.0%} of swapping V")
    print({h: v["passed"] for h, v in verdict.items()})


if __name__ == "__main__":
    main()
