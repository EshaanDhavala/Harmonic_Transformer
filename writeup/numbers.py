"""Every number the paper, README and outcome notes may use, by name, read from results/.

Validation numbers have plain names; the same numbers on the locked test songs start with `t_`.
Names ending in `_range` run from the lowest to the highest of the five seeds.
"""

from __future__ import annotations

import json

from experiments.common import ROOT, load

NEW, HEARD, NEW_CHORD = "move is new to the song", "move heard earlier", "current chord is new to the song"
MINUS = "\u2212"


def f(x, digits=2) -> str:
    return f"{round(x, digits) + 0.0:.{digits}f}".replace("-", MINUS)


def pct(x, digits=0) -> str:
    return f"{round(100 * x, digits) + 0.0:.{digits}f}%".replace("-", MINUS)


def span(values, show) -> str:
    low, high = show(min(values)), show(max(values))
    return low if low == high else f"{low} to {high}"


def interval(d, show=f) -> str:
    return f"{show(d['mean'])} [{show(d['low'])}, {show(d['high'])}]"


def yes(x) -> str:
    return "yes" if x else "no"


def of_five(per_seed) -> str:
    return f"{sum(per_seed.values())} of {len(per_seed)}"


def split_numbers(split: str) -> dict:
    v = {}
    table, diff = (load("01_model_vs_baselines", split)[k] for k in ("table", "difference"))
    short = {"unigram": "uni", "bigram": "bi", "trigram": "tri", "copy": "copy", "trigram + copy": "tricopy",
             "transformer (5 seeds)": "model"}
    for name, key in short.items():
        for subset, tag in (("all", ""), (NEW, "_new"), (HEARD, "_heard"), (NEW_CHORD, "_newchord")):
            row = table[name][subset]
            v[f"ppl_{key}{tag}"], v[f"acc_{key}{tag}"] = f(row["perplexity"]), pct(row["accuracy"])
            v[f"loss_{key}{tag}"] = f(row["loss"]["mean"])
            v[f"n_chords{tag}"] = f"{row['chords']:,}"
    for name in ("bigram", "trigram", "trigram + copy"):
        for subset, tag in (("all", ""), (NEW, "_new"), (HEARD, "_heard")):
            v[f"diff_{short[name]}{tag}"] = interval(diff["mean"][name][subset])
    v["H0"] = yes(load("01_model_vs_baselines", split)["H0"]["passed"])

    ablation, patching = load("02_head_ablation", split)["seeds"], load("03_patching", split)["seeds"]
    checks = load("04_is_it_a_cadence_head", split)["seeds"]
    sets = ablation["0"]["baseline"]
    v |= {"n_cadence_new": sets["cadence_new"]["events"], "n_cadence_new_songs": sets["cadence_new"]["songs"],
          "n_cadence_repeated": sets["cadence_repeated"]["events"], "n_control_new": sets["control_new"]["events"],
          "n_plagal_new": sets["plagal_new"]["events"], "n_first_V": sets["cadence_first_V"]["events"]}
    v["ld_range"] = span([r["baseline"]["cadence_new"]["mean"] for r in ablation.values()], f)
    v["ld_control_range"] = span([r["baseline"]["control_new"]["mean"] for r in ablation.values()], f)
    rows = [(s, n, h) for s, r in checks.items() for n, h in r["heads"].items()]
    v["n_heads"], v["n_heads_all"] = len(checks["0"]["heads"]), len(rows)
    v["n_cadence_heads"] = sum(h["cadence_head"] for _, _, h in rows)
    v["seed0_heads"] = ", ".join(checks["0"]["cadence_heads"]) or "none"
    v["seeds_with_head"] = of_five({s: bool(r["cadence_heads"]) for s, r in checks.items()})
    for c in "ABCDEF":
        v[f"pass_{c}"] = sum(next(ok for k, ok in h["checks"].items() if k[0] == c) for _, _, h in rows)
    s, n, h = max(rows, key=lambda r: r[2]["drop_share"])
    v |= {"max_drop": pct(h["drop_share"]), "max_drop_head": f"seed {s}, {n}", "max_drop_restored": pct(h["restored"])}
    s, n, h = max(rows, key=lambda r: r[2]["restored"])
    v |= {"max_restored": pct(h["restored"]), "max_restored_head": f"seed {s}, {n}"}
    s, n, h = max(rows, key=lambda r: (r[2]["passed"], r[2]["drop_share"]))
    v |= {"most_checks": h["passed"], "most_checks_head": f"seed {s}, {n}"}
    v["seed0_max_drop"] = pct(max(h["drop_share"] for h in checks["0"]["heads"].values()))

    v["n_pairs"] = patching["0"]["cadence_new"]["pairs"]
    v["pair_clean_range"] = span([r["cadence_new"]["clean"]["mean"] for r in patching.values()], f)
    v["pair_corrupt_range"] = span([r["cadence_new"]["corrupt"]["mean"] for r in patching.values()], f)
    v["pair_share_lost_range"] = span([1 - r["cadence_new"]["corrupt"]["mean"] / r["cadence_new"]["clean"]["mean"]
                                      for r in patching.values()], pct)
    for part, key in (("all heads", "heads"), ("all MLPs", "mlps")):
        for way in ("denoise", "noise"):
            v[f"patch_{key}_{way}_range"] = span([r["cadence_new"][way][part]["mean"] for r in patching.values()], pct)
    layers = sorted({n for n in patching["0"]["cadence_new"]["denoise"] if n.startswith("MLP")})
    for n in layers:
        v[f"patch_{n}_range"] = span([r["cadence_new"]["denoise"][n]["mean"] for r in patching.values()], pct)

    v["H2"] = yes(load("05_other_seeds", split)["passed"])
    bigram = load("06_is_it_just_a_bigram", split)
    seeds = bigram["seeds"].values()
    for part, key in (("all heads", "heads"), ("all MLPs", "mlps")):
        for k in ("cadence_new", "cadence_repeated", "cadence_first_V", "control_new", "control_repeated", "plagal_new"):
            v[f"kept_no_{key}_{k}_range"] = span([r["without"][part][k]["share_kept"]["mean"] for r in seeds], pct)
            v[f"logp_no_{key}_{k}_range"] = span([r["without"][part][k]["log_prob_change"]["mean"] for r in seeds], f)
    v["kept_no_heads_seed0"] = interval(bigram["seeds"]["0"]["without"]["all heads"]["cadence_new"]["share_kept"], pct)
    v["kept_no_heads_lowest_end"] = pct(min(r["without"]["all heads"]["cadence_new"]["share_kept"]["low"] for r in seeds))
    resolve = bigram["seeds"]["0"]["resolves"]
    v |= {"n_dominants": resolve["events"], "share_resolving": pct(resolve["share_resolving"]),
          "auc_tri": f(resolve["auc"]["trigram"]), "auc_bi": f(resolve["auc"]["bigram"]),
          "auc_model_range": span([r["resolves"]["auc"]["model"] for r in seeds], f),
          "auc_diff_range": span([r["resolves"]["model_minus_trigram"]["mean"] for r in seeds], f),
          "auc_diff_seed0": interval(resolve["model_minus_trigram"]),
          "approach_range": span([r["approach"]["shift"]["mean"] for r in seeds], f),
          "approach_share_range": span([r["approach"]["share"] for r in seeds], pct),
          "approach_seed0": interval(bigram["seeds"]["0"]["approach"]["shift"])}
    for h, r in bigram["verdict"].items():
        v[h], v[f"{h}_seeds"] = yes(r["passed"]), of_five(r["per_seed"])

    copying = load("07_what_attention_does", split)
    for h, r in copying["verdict"].items():
        v[h], v[f"{h}_seeds"] = yes(r["passed"]), of_five(r["per_seed"])
    seeds = copying["seeds"].values()
    v["induction_best_range"] = span([max(a["induction"] for a in r["attention"].values()) for r in seeds], f)
    v["previous_best_range"] = span([max(a["previous"] for a in r["attention"].values()) for r in seeds], f)
    v["induction_list"] = "; ".join(f"seed {s}: {', '.join(r['induction_heads']) or 'none'}" for s, r in copying["seeds"].items())
    have = [r for r in seeds if r["induction_heads"]]
    if have:
        cost = [r["cost_of_removing_induction_heads"] for r in have]
        v["copy_cost_heard_range"] = span([c["repeated"]["mean"] for c in cost], f)
        v["copy_cost_new_range"] = span([c["new"]["mean"] for c in cost], f)
        v["copy_gain_new_range"] = span([-c["new"]["mean"] for c in cost], f)
        v["history_clean_range"] = span([r["edit_history"]["clean"]["mean"] for r in have], f)
        v["history_corrupt_range"] = span([r["edit_history"]["corrupt"]["mean"] for r in have], f)
        for k in ("clean", "corrupt"):
            v[f"history_{k}_mean"] = f(sum(r["edit_history"][k]["mean"] for r in have) / len(have))
        v["history_restored_range"] = span([r["edit_history"]["restored"]["induction heads"]["mean"] for r in have], pct)
        v["history_restored_all_range"] = span([r["edit_history"]["restored"]["all heads"]["mean"] for r in have], pct)
        v["n_history_pairs"] = have[0]["edit_history"]["pairs"]
    v["n_induction_heads"] = sum(len(r["induction_heads"]) for r in seeds)
    v["n_middle_induction"] = sum(h.startswith("L1") for r in seeds for h in r["induction_heads"])

    follow = load("09_does_it_use_the_V", split)
    seeds = follow["seeds"].values()
    for h, r in follow["verdict"].items():
        v[h], v[f"{h}_seeds"] = yes(r["passed"]), of_five(r["per_seed"])
    at = lambda name, key, part=None: [r[name][key][part]["mean"] if part else r[name][key]["mean"] for r in seeds]
    v["V_effect_range"], v["V_effect_control_range"] = span(at("cadence_new", "effect"), f), span(at("control_new", "effect"), f)
    v["V_effect_lowest_end"] = f(min(r["cadence_new"]["effect"]["low"] for r in seeds))
    for part, key in (("all heads", "heads"), ("all MLPs", "mlps"), ("MLP0", "mlp0"), ("MLP1", "mlp1"), ("MLP2", "mlp2")):
        v[f"V_restored_{key}_range"] = span(at("cadence_new", "restored", part), pct)
        v[f"V_kept_no_{key}_range"] = span(at("cadence_new", "kept_without", part), pct)
    v["V_kept_no_heads_lowest_end"] = pct(min(r["cadence_new"]["kept_without"]["all heads"]["low"] for r in seeds))
    rows = [(s, n, r["cadence_new"]["restored"][n]) for s, r in follow["seeds"].items() for n in r["heads"]]
    s, n, d = max(rows, key=lambda x: x[2]["mean"])
    v |= {"V_best_head": f"seed {s}, {n}", "V_best_head_restored": interval(d, pct)}
    v["V_second_head_restored"] = pct(sorted(x[2]["mean"] for x in rows)[-2])
    v["n_V_heads"] = sum(len(r["carriers"]) for r in seeds)
    if "positive_control" in follow:
        v["V_control"], v["V_control_restored"] = yes(follow["positive_control"]["passed"]), pct(follow["positive_control"]["restored"]["mean"])
    return v


def numbers() -> dict:
    read = lambda name: json.loads((ROOT / "results" / name).read_text())
    data, training, control, repeat = (read(n) for n in ("dataset.json", "training.json", "04_positive_control.json",
                                                         "repeat_check.json"))
    chosen, finals, recipe = training["chosen"], training["final"], training["recipe"]
    v = {"entries": data["entries"], "distinct_songs": data["distinct_songs"], "title_groups": data["title_groups"],
         "chord_changes": f"{data['chord_changes']:,}", "vocab": data["vocab_size"],
         "key_change_songs": data["songs_with_key_change"]}
    for name, row in data["splits"].items():
        v[f"{name}_songs"], v[f"{name}_chords"] = row["songs"], f"{row['chord_changes']:,}"
    v |= {"layers": chosen["n_layers"], "width": chosen["d_model"], "dropout": chosen["dropout"],
          "position": chosen["position"], "share_transposed": pct(chosen["share_transposed"]),
          "embed_std": chosen["embed_std"], "parameters": f"{finals[0]['n_parameters']:,}",
          "epochs": finals[0]["hyper"]["epochs"], "n_settings": len(training["sweep"]),
          "val_loss_range": span([r["val_loss"] for r in finals], f),
          "recipe_full": f(recipe["full recipe"]), "recipe_small_embed": f(recipe["small embeddings"]),
          "recipe_no_transpose": f(recipe["no transposed songs"]),
          "recipe_neither": f(recipe["small embeddings, no transposed songs"]),
          "copying_epoch": training["recipe_epoch_below_1.5"]["full recipe"],
          "copying_epoch_small_embed": training["recipe_epoch_below_1.5"]["small embeddings"],
          "repeat_on_tempo": pct(repeat["share_on_tempo_expanded"]), "repeat_songs": repeat["songs"]}
    v["planted_head"], v["positive_control"] = control["planted_head"], yes(control["passed"])
    hit = [float(s) for s, r in control["sizes"].items() if r["found"] == [control["planted_head"]]]
    v["smallest_found"] = f"{min(hit):g}" if hit else "none"
    v["planted_baseline"] = f(control["baseline_LD"])
    v |= split_numbers("val")
    first = json.loads((ROOT / "results/06_first_V_check.json").read_text())
    for name, key in (("first V in the song", "first"), ("V heard before, never to I", "later")):
        row, runs = first[name], first[name]["seeds"].values()
        v |= {f"{key}_events": row["events"], f"{key}_resolving": row["resolving"], f"{key}_auc_tri": f(row["trigram"]),
              f"{key}_auc_model_range": span([r["model"] for r in runs], f),
              f"{key}_auc_cut_range": span([r["without copying heads"] for r in runs], f)}
    if (ROOT / "results/test/08_locked_test.json").exists():
        v |= {f"t_{k}": x for k, x in split_numbers("test").items()}
        locked = json.loads((ROOT / "results/test/08_locked_test.json").read_text())
        v["t_all_same"] = yes(locked["all_same"])
        v["t_changed"] = ", ".join(h for h, r in locked["claims"].items() if not r["same"]) or "none"
    return v


if __name__ == "__main__":
    for name, value in numbers().items():
        print(f"{name:40s} {value}")
