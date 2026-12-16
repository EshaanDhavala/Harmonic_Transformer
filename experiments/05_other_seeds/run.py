"""H2: is the answer to H1 the same in at least 4 of 5 independently trained models?"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments import common                                                # noqa: E402


def main(split="val"):
    verdicts = common.load("04_is_it_a_cadence_head", split)["seeds"]
    found = {s: bool(r["cadence_heads"]) for s, r in verdicts.items()}
    agree = sum(v == found["0"] for v in found.values())
    best = {s: max(((r["passed"], r["drop_share"], n) for n, r in v["heads"].items()))[2]
            for s, v in verdicts.items()}
    out = {"split": split, "has_cadence_head": found, "agree_with_seed_0": agree, "passed": agree >= 4,
           "closest_head": {s: {"head": n, **verdicts[s]["heads"][n]} for s, n in best.items()}}
    common.save("05_other_seeds", split, out)
    print("cadence head found:", found, "| agree:", agree, "| H2 passed:", out["passed"])


if __name__ == "__main__":
    main()
