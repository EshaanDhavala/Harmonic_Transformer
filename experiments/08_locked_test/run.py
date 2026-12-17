"""H6: the same experiments, once, on the locked test songs. Refuses to run a second time."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments import common                                                # noqa: E402

STEPS = ("01_model_vs_baselines", "02_head_ablation", "03_patching", "04_is_it_a_cadence_head",
         "05_other_seeds", "06_is_it_just_a_bigram", "07_what_attention_does", "09_does_it_use_the_V")


def verdicts(split: str) -> dict:
    """One true/false per claim, read from the saved results of a split."""
    per_seed = common.load("04_is_it_a_cadence_head", split)["seeds"]
    out = {"H0 beats bigram and trigram": common.load("01_model_vs_baselines", split)["H0"]["passed"],
           "H1 seed 0 has a cadence head": bool(per_seed["0"]["cadence_heads"]),
           "H2 other seeds agree": common.load("05_other_seeds", split)["passed"]}
    for name in ("06_is_it_just_a_bigram", "07_what_attention_does", "09_does_it_use_the_V"):
        out.update({h: v["passed"] for h, v in common.load(name, split)["verdict"].items()})
    return out


def main(again: bool = False):
    if common.result_path("01_model_vs_baselines", "test").exists() and not again:
        raise SystemExit("The test songs have already been used. Pass --again only to reproduce the saved numbers.")
    for step in STEPS:
        print(f"\n===== {step} (test) =====")
        common.experiment(step).main("test")
    val, test = verdicts("val"), verdicts("test")
    table = {h: {"validation": val[h], "test": test[h], "same": val[h] == test[h]} for h in val}
    common.save("08_locked_test", "test", {"claims": table, "all_same": all(r["same"] for r in table.values())})
    for h, r in table.items():
        print(f"{h:32s} validation {r['validation']!s:6s} test {r['test']!s:6s} {'' if r['same'] else '<- CHANGED'}")


if __name__ == "__main__":
    main(again="--again" in sys.argv)
