import numpy as np
import pytest
import torch

from src.data.tokenizer import BOS, NAME_TO_ID, VOCAB_SIZE
from src.interp import stats
from src.interp.components import (heads, mean_ablate, mean_outputs, mlps, patch_from, random_shift,
                                   replace, zero_ablate)
from src.interp.events import Events, Followers
from src.interp.hooks import hooked, run, run_with_cache
from src.model.transformer import ChordTransformer, Config
from src.data.cadence import label_song


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = ChordTransformer(Config(n_layers=2, n_heads=2, d_model=32, d_mlp=64, dropout=0.0))
    with torch.no_grad():                       # random but not tiny weights, so edits are visible
        for p in m.parameters():
            p.mul_(5)
    return m.eval()


def tokens(seed=0, b=3, t=12):
    return torch.randint(3, VOCAB_SIZE, (b, t), generator=torch.Generator().manual_seed(seed))


def all_parts(model):
    return heads(model) + mlps(model)


def test_hooks_are_removed_even_after_an_error(model):
    x = tokens()
    before = run(model, x)
    with pytest.raises(RuntimeError):
        with hooked(model, {"embed": lambda v: v * 0}):
            raise RuntimeError
    assert all(not p.fns for p in model.hook_points().values())
    assert torch.equal(before, run(model, x))
    with pytest.raises(KeyError):
        run(model, x, {"nope": lambda v: v})


def test_cache_holds_the_real_activations(model):
    logits, cache = run_with_cache(model, tokens())
    x = cache["blocks.0.resid_pre"] + cache["blocks.0.attn.head_out"].sum(2) + cache["blocks.0.mlp_out"]
    assert torch.allclose(x, cache["blocks.0.resid_post"], atol=1e-5)
    assert torch.allclose(model.unembed(model.norm(cache["blocks.1.resid_post"])), logits, atol=1e-5)


def test_patching_a_run_with_itself_changes_nothing(model):
    x = tokens()
    logits, cache = run_with_cache(model, x)
    for c in all_parts(model):
        assert torch.equal(run(model, x, patch_from([c], cache)), logits)
    assert torch.equal(run(model, x, patch_from(all_parts(model), cache)), logits)


def test_patching_everything_at_the_last_position_gives_the_other_run(model):
    # Inputs that differ only in the last chord: copying every component there must
    # leave only the direct path from the embedding, which we patch as well.
    clean = tokens()
    corrupt = clean.clone()
    corrupt[:, -1] = (corrupt[:, -1] + 5) % VOCAB_SIZE
    logits, cache = run_with_cache(model, clean)
    fns = patch_from(all_parts(model), cache)
    fns["embed"] = lambda v: cache["embed"]
    assert torch.allclose(run(model, corrupt, fns)[:, -1], logits[:, -1], atol=1e-5)


def test_zero_ablating_everything_leaves_only_the_embedding(model):
    x = tokens()
    expected = model.unembed(model.norm(model.token_embedding(x)))
    assert torch.allclose(run(model, x, zero_ablate(all_parts(model))), expected, atol=1e-5)


def test_ablation_touches_only_its_head_and_its_positions(model):
    x = tokens()
    where = torch.zeros_like(x, dtype=torch.bool)
    where[:, 5] = True
    _, plain = run_with_cache(model, x)
    _, cut = run_with_cache(model, x, fns=zero_ablate([("head", 0, 1)], where))
    a, b = plain["blocks.0.attn.head_out"], cut["blocks.0.attn.head_out"]
    assert torch.equal(a[:, :, 0], b[:, :, 0])
    assert (b[:, 5, 1] == 0).all()
    keep = [i for i in range(x.shape[1]) if i != 5]
    assert torch.equal(a[:, keep, 1], b[:, keep, 1])


def test_mean_output_is_the_mean(model):
    songs = [{"ids": [BOS, 5, 9, 14, 5]}, {"ids": [BOS, 7, 9]}]
    means = mean_outputs(model, songs)
    outs = []
    for s in songs:                              # inputs are all but the last chord
        _, cache = run_with_cache(model, torch.tensor([s["ids"][:-1]]))
        outs.append(cache["blocks.1.attn.head_out"][0, :, 1])
    assert torch.allclose(means[("head", 1, 1)], torch.cat(outs).mean(0), atol=1e-5)


def test_random_shift_moves_as_far_as_mean_ablation(model):
    x = tokens()
    c = ("head", 0, 0)
    means = {c: torch.randn(32)}
    _, plain = run_with_cache(model, x)
    _, shifted = run_with_cache(model, x, fns=random_shift([c], means, seed=1))
    before, after = plain["blocks.0.attn.head_out"][:, :, 0], shifted["blocks.0.attn.head_out"][:, :, 0]
    assert torch.allclose((after - before).norm(dim=-1), (before - means[c]).norm(dim=-1), rtol=1e-3)


def test_events_line_up_with_the_songs(model):
    I, IV, V = (NAME_TO_ID[n] for n in ("I", "IV", "V"))
    toks = [{"id": t, "tonic": 0, "phrase": p} for t, p in [(I, 0), (V, 0), (I, 1), (IV, 1), (V, 1), (I, 1)]]
    song = {"song_id": "x", "ids": [BOS] + [t["id"] for t in toks], "transitions": label_song(toks)}
    ev = Events([song], Followers([song]))
    sets = ev.sets()
    assert [(ev.current[i], ev.target[i]) for i in np.flatnonzero(ev.label == "authentic")] == [(V, I)] * 2
    assert sets["cadence_new"].tolist() == [False, True, False, False, False]
    assert sets["cadence_repeated"].tolist() == [False, False, False, False, True]
    logits = ev.logits(model)
    direct = run(model, torch.tensor([song["ids"][:-1]]))[0]
    assert torch.allclose(logits, direct[1:], atol=1e-5)
    i = 1
    expected = direct[2, I] - direct[2, torch.as_tensor(ev.rivals[i])].mean()
    assert ev.logit_difference(logits)[i] == pytest.approx(expected.item(), abs=1e-4)


# ---------- statistics ----------

def test_bootstrap_resamples_songs_not_events():
    # 10 songs, each repeating one value 100 times: 1000 events but only 10 independent ones.
    rng = np.random.default_rng(0)
    per_song = rng.normal(size=10)
    values, songs = np.repeat(per_song, 100), np.repeat(np.arange(10), 100)
    s = stats.summarise(values, songs)
    naive = 2 * 1.96 * values.std() / np.sqrt(len(values))
    assert (s["high"] - s["low"]) > 5 * naive


def test_p_values_behave():
    rng = np.random.default_rng(1)
    songs = np.arange(200)
    assert stats.summarise(rng.normal(1, 1, 200), songs)["p"] < 0.001
    assert stats.summarise(rng.normal(0, 1, 200), songs)["p"] > 0.01


def test_holm_by_hand():
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_ratio_and_compare():
    songs = np.arange(50)
    assert stats.ratio(np.full(50, 1.0), np.full(50, 4.0), songs)["mean"] == 0.25
    d = stats.compare(np.full(50, 3.0), songs, np.full(50, 1.0), songs)
    assert d["mean"] == d["low"] == d["high"] == 2.0


def test_degree_score_is_the_log_odds_by_hand():
    from src.data.tokenizer import NAME_TO_ID, VOCAB_SIZE, split_token
    from src.interp.pairs import DegreePairs
    logits = torch.randn(1, 3, VOCAB_SIZE, generator=torch.Generator().manual_seed(0))
    V, II, I = (NAME_TO_ID[n] for n in ("V", "II", "I"))
    got = DegreePairs.measure(logits, torch.tensor([2]), torch.tensor([I]), torch.tensor([[V, II]]))[0]
    p = logits[0, 2].softmax(-1)
    degree = lambda t: (split_token(t) or (None,))[0]
    top = sum(p[t] for t in range(2, VOCAB_SIZE) if degree(t) == 0)
    rest = sum(p[t] for t in range(2, VOCAB_SIZE) if degree(t) not in (0, 2, 7))
    assert got == pytest.approx(float(torch.log(top / rest)), abs=1e-5)
