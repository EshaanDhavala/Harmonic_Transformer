"""H1: apply all six pass marks to every head, from the saved results of 02 and 03."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments import common                                                # noqa: E402

CHECKS = ("A_needed", "B_zero_agrees", "C_beats_control", "D_beats_random", "E_patching", "F_beats_plagal")


def check_heads(ablation: dict, patching: dict) -> dict:
    """The pass marks of H1 for every head of one model. Inputs: its results from 02 and 03."""
    base = ablation["baseline"]["cadence_new"]["mean"]
    rows = {}
    for name, row in ablation["components"].items():
        if not name.startswith("L"):                       # skip the MLPs
            continue
        mean, zero = row["drop"]["mean"]["cadence_new"], row["drop"]["zero"]["cadence_new"]
        patch = patching["cadence_new"]["denoise"][name]
        checks = {
            "A_needed": mean["mean"] >= 0.1 * base and mean["p_holm"] < 0.05,
            "B_zero_agrees": zero["low"] > 0,
            "C_beats_control": row["minus_control_new"]["low"] > 0,
            "D_beats_random": row["minus_random"]["low"] > 0,
            "E_patching": patch["mean"] >= 0.2 and patch["low"] > 0.1,
            "F_beats_plagal": row["minus_plagal_new"]["low"] > 0,
        }
        rows[name] = {"checks": checks, "passed": sum(checks.values()), "cadence_head": all(checks.values()),
                      "drop_share": mean["mean"] / base, "restored": patch["mean"]}
    return {"heads": rows, "cadence_heads": [n for n, r in rows.items() if r["cadence_head"]]}


def main(split="val"):
    ablation, patching = common.load("02_head_ablation", split), common.load("03_patching", split)
    out = {"split": split, "seeds": {}}
    for s in map(str, common.SEEDS):
        out["seeds"][s] = check_heads(ablation["seeds"][s], patching["seeds"][s])
        print(f"seed {s}: cadence heads {out['seeds'][s]['cadence_heads'] or 'none'}")
        for n, r in out["seeds"][s]["heads"].items():
            print(f"   {n}: " + " ".join(k[0] if r["checks"][k] else "-" for k in CHECKS)
                  + f"   drop {r['drop_share']:+.0%}  restored {r['restored']:+.0%}")
    common.save("04_is_it_a_cadence_head", split, out)


if __name__ == "__main__":
    main()
