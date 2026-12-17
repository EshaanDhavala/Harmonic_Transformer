import math
import re
from pathlib import Path

import pytest
import torch

from src.data.tokenizer import VOCAB_SIZE
from src.model.transformer import ChordTransformer, Config, attention_pattern, rotate, rotary_angles
from src.train.train import learning_rate, token_loss

POSITIONS = ["rotary", "sinusoidal"]


def tiny(position="rotary", **kw):
    torch.manual_seed(0)
    return ChordTransformer(Config(n_layers=2, n_heads=2, d_model=32, d_mlp=64, dropout=0.0, position=position, **kw))


def random_tokens(b=4, t=20, seed=0):
    return torch.randint(3, VOCAB_SIZE, (b, t), generator=torch.Generator().manual_seed(seed))


def test_attention_matches_the_hand_worked_example():
    # Q = K = V = [1,0],[0,1],[1,1] with d_head = 2. Worked on paper:
    # row 2: softmax(0, 1/sqrt2) = .330 .670; row 3: softmax(.707, .707, 1.414) = .248 .248 .503
    q = torch.tensor([[1.0, 0], [0, 1], [1, 1]])
    pattern = attention_pattern(q, q)
    expected = torch.tensor([[1, 0, 0], [0.3302, 0.6698, 0], [0.2483, 0.2483, 0.5035]])
    assert torch.allclose(pattern, expected, atol=1e-3)
    assert torch.allclose(pattern @ q, torch.tensor([[1, 0], [0.330, 0.670], [0.752, 0.752]]), atol=1e-3)


@pytest.mark.parametrize("position", POSITIONS)
def test_cannot_see_the_future(position):
    model = tiny(position).eval()
    a = random_tokens()
    b = a.clone()
    b[:, 10:] = random_tokens(seed=1)[:, 10:]
    la, lb = model(a), model(b)
    assert torch.equal(la[:, :10], lb[:, :10])
    assert not torch.allclose(la[:, 10:], lb[:, 10:])


@pytest.mark.parametrize("position", POSITIONS)
def test_order_matters(position):
    model = tiny(position).eval()
    a = random_tokens(1, 6)
    b = a[:, [1, 0, 2, 3, 4, 5]]
    assert not torch.allclose(model(a)[:, -1], model(b)[:, -1], atol=1e-6)


def test_rotary_depends_only_on_distance():
    q, k = torch.randn(1, 1, 1, 8), torch.randn(1, 1, 1, 8)
    angles = rotary_angles(50, 8)
    dot = lambda i, j: (rotate(q, angles[i:i + 1]) * rotate(k, angles[j:j + 1])).sum()
    assert torch.allclose(dot(7, 3), dot(40, 36), atol=1e-5)
    assert not torch.allclose(dot(7, 3), dot(7, 5), atol=1e-5)


def test_head_outputs_sum_to_the_usual_projection():
    model = tiny().eval()
    attn = model.blocks[0].attn
    x = torch.randn(2, 7, 32)
    q, k, v = (attn.split_heads(W(x)) for W in (attn.W_Q, attn.W_K, attn.W_V))
    z = attention_pattern(rotate(q, attn.angles[:7]), rotate(k, attn.angles[:7])) @ v
    assert torch.allclose(attn(x), attn.W_O(z.transpose(1, 2).reshape(2, 7, 32)), atol=1e-6)


@pytest.mark.parametrize("position", POSITIONS)
def test_initial_loss_is_near_uniform(position):
    torch.manual_seed(1)
    x = random_tokens(16, 40)
    loss = token_loss(ChordTransformer(Config(position=position)).eval()(x[:, :-1]), x[:, 1:])
    assert abs(loss.item() - math.log(VOCAB_SIZE)) < 0.1


@pytest.mark.parametrize("position", POSITIONS)
def test_can_overfit_one_batch(position):
    model = tiny(position)
    x = random_tokens(4, 17)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(300):
        loss = token_loss(model(x[:, :-1]), x[:, 1:])
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.05


def test_padding_does_not_change_the_answer():
    model = tiny().eval()
    a = random_tokens(1, 8)
    padded = torch.cat([a, torch.zeros(1, 5, dtype=torch.long)], dim=1)
    assert torch.allclose(model(a), model(padded)[:, :8], atol=1e-5)


def test_transposed_flag_only_touches_flagged_songs():
    model = tiny().eval()
    a = random_tokens(2, 8)
    plain, flagged = model(a), model(a, torch.tensor([False, True]))
    assert torch.equal(plain[0], flagged[0])
    assert not torch.allclose(plain[1], flagged[1])


def test_learning_rate_schedule():
    assert learning_rate(0, 1.0, 10, 100) == pytest.approx(0.1)
    assert learning_rate(10, 1.0, 10, 100) == pytest.approx(1.0)
    assert learning_rate(100, 1.0, 10, 100) == pytest.approx(0.05)


def test_no_ready_made_attention_anywhere():
    banned = re.compile(r"nn\.Transformer|MultiheadAttention|scaled_dot_product_attention")
    for path in (Path(__file__).resolve().parents[1] / "src").rglob("*.py"):
        assert not banned.search(path.read_text()), path
