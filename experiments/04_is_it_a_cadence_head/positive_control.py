"""Would the checks find a cadence head if there were one? Plant one and see.

One head in the last layer of the seed-0 model is made to push "I" whenever the current chord is V or
V7. The push is scaled so the logit difference at new cadences rises by a chosen amount on average.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import copy                                                                   # noqa: E402

import torch                                                                  # noqa: E402

from experiments import common                                                # noqa: E402
from src.data.cadence import is_dominant                                      # noqa: E402
from src.data.tokenizer import NAME_TO_ID, VOCAB_SIZE                         # noqa: E402
from src.interp.components import mean_outputs                                # noqa: E402

SIZES = (0.25, 0.5, 1.0, 2.0)
HEAD = 0
DOMINANT = torch.tensor([is_dominant(t) for t in range(VOCAB_SIZE)])


def plant(model, strength: float):
    """A copy of the model whose last-layer head HEAD also writes strength x (I minus rivals) after V."""
    planted = copy.deepcopy(model)
    W = planted.unembed.weight
    direction = W[NAME_TO_ID["I"]] - W[[NAME_TO_ID[n] for n in ("IV", "vi", "ii")]].mean(0)
    direction = direction / direction.norm()
    seen = {}
    planted.token_embedding.register_forward_hook(lambda m, inputs, out: seen.update(tokens=inputs[0]))

    def add(x):
        x = x.clone()
        x[:, :, HEAD] += strength * DOMINANT[seen["tokens"]][:, :, None] * direction
        return x
    planted.blocks[-1].attn.head_out.fns.append(add)      # runs before any ablation hook
    return planted


def planted_model(size: float):
    """Seed 0 with a head planted just strongly enough to add `size` to the LD at new cadences.

    Returns the model, the planted head's name and the LD it actually added."""
    base, ev = common.model(0), common.events("val")
    cadence = ev.sets()["cadence_new"]
    ld = lambda model: ev.logit_difference(ev.logits(model))[cadence].mean()
    start, low, high = ld(base), 0.0, 200.0
    for _ in range(14):                                    # bisection on the strength
        mid = (low + high) / 2
        low, high = (mid, high) if ld(plant(base, mid)) - start < size else (low, mid)
    model = plant(base, high)
    return model, f"L{base.cfg.n_layers - 1}H{HEAD}", float(ld(model) - start)


def main():
    ev = common.events("val")
    cadence = ev.sets()["cadence_new"]
    start = ev.logit_difference(ev.logits(common.model(0)))[cadence].mean()
    ablate, patch = common.experiment("02_head_ablation"), common.experiment("03_patching")
    check = common.experiment("04_is_it_a_cadence_head").check_heads
    out = {"baseline_LD": float(start), "sizes": {}}
    for size in SIZES:
        model, name, added = planted_model(size)
        verdict = check(ablate.ablate_everything(model, mean_outputs(model, common.songs("train")), ev),
                        patch.patch_everything(model, ev))
        out["sizes"][str(size)] = {"added_LD": added, "found": verdict["cadence_heads"], "planted_row": verdict["heads"][name]}
        print(size, out["sizes"][str(size)])
    out["planted_head"] = name
    out["passed"] = all(out["sizes"][str(s)]["found"] == [name] for s in SIZES if s >= 1.0)
    common.save("04_positive_control", "val", out)
    print("positive control passed:", out["passed"])


if __name__ == "__main__":
    main()
