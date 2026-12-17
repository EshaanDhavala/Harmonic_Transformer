"""A small decoder-only transformer, written from scratch on nn.Linear / Embedding / LayerNorm / Dropout.

Shapes: B sequences, T positions, D = d_model, H heads, K = D / H, V = vocabulary.

Every quantity the interpretability code reads or edits passes through a HookPoint, which does
nothing until a function is attached to it (see src/interp/hooks.py). Names:
    embed                       (B, T, D)
    blocks.{l}.resid_pre        (B, T, D)
    blocks.{l}.attn.pattern     (B, H, T, T)   attention weights after softmax
    blocks.{l}.attn.head_out    (B, T, H, D)   what each head adds to the residual stream
    blocks.{l}.mlp_out          (B, T, D)
    blocks.{l}.resid_post       (B, T, D)
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn

from src.data.tokenizer import VOCAB_SIZE


@dataclass
class Config:
    vocab_size: int = VOCAB_SIZE
    n_layers: int = 3
    n_heads: int = 4
    d_model: int = 128
    d_mlp: int = 256
    dropout: float = 0.1
    position: str = "rotary"      # "rotary" or "sinusoidal"
    max_len: int = 512
    embed_std: float = 0.2        # starting size of the token vectors; with 0.02 copying forms much later

    def to_dict(self):
        return asdict(self)


class HookPoint(nn.Module):
    """Identity, unless functions are attached. Each function may return a replacement tensor."""

    def __init__(self):
        super().__init__()
        self.fns: list = []

    def forward(self, x):
        for fn in self.fns:
            result = fn(x)
            if result is not None:
                x = result
        return x


def sinusoidal_table(max_len: int, d_model: int) -> torch.Tensor:
    """Fixed position vectors: sines and cosines at geometrically spaced wavelengths."""
    position = torch.arange(max_len).float()[:, None]
    rate = torch.exp(-math.log(10000.0) * torch.arange(0, d_model, 2).float() / d_model)
    table = torch.zeros(max_len, d_model)
    table[:, 0::2] = torch.sin(position * rate)
    table[:, 1::2] = torch.cos(position * rate)
    return table


def rotary_angles(max_len: int, d_head: int) -> torch.Tensor:
    """(max_len, d_head / 2) rotation angles: position x frequency."""
    rate = torch.exp(-math.log(10000.0) * torch.arange(0, d_head, 2).float() / d_head)
    return torch.arange(max_len).float()[:, None] * rate


def rotate(x: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """Rotate consecutive pairs of x (B, H, T, K) by angles (T, K/2).

    After rotating queries and keys this way, q_i . k_j depends on position only through i - j.
    """
    a, b = x[..., 0::2], x[..., 1::2]
    cos, sin = angles.cos(), angles.sin()
    return torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1).flatten(-2)


def attention_pattern(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Causal scaled dot-product weights. q, k: (..., T, K) -> (..., T, T); row i sums to 1 over j <= i."""
    T = q.shape[-2]
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    future = torch.ones(T, T, dtype=torch.bool, device=q.device).triu(1)
    return scores.masked_fill(future, float("-inf")).softmax(dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads, self.d_head = cfg.n_heads, cfg.d_model // cfg.n_heads
        self.W_Q = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.W_K = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.W_V = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.W_O = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)
        self.rotary = cfg.position == "rotary"
        if self.rotary:
            self.register_buffer("angles", rotary_angles(cfg.max_len, self.d_head), persistent=False)
        self.pattern, self.head_out = HookPoint(), HookPoint()

    def split_heads(self, x):                                # (B, T, D) -> (B, H, T, K)
        B, T, _ = x.shape
        return x.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

    def forward(self, x):
        T = x.shape[1]
        q, k, v = (self.split_heads(W(x)) for W in (self.W_Q, self.W_K, self.W_V))
        if self.rotary:
            q, k = rotate(q, self.angles[:T]), rotate(k, self.angles[:T])
        pattern = self.pattern(attention_pattern(q, k))      # (B, H, T, T)
        z = self.drop(pattern) @ v                           # (B, H, T, K)
        # W_O applied head by head, so each head's own contribution (B, T, H, D) can be hooked.
        # Summing over heads gives exactly what W_O(concatenated heads) would.
        W_O = self.W_O.weight.view(-1, self.n_heads, self.d_head)          # (D, H, K)
        per_head = torch.einsum("bhtk,dhk->bthd", z, W_O)
        return self.head_out(per_head).sum(dim=2)


class MLP(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.up, self.down = nn.Linear(cfg.d_model, cfg.d_mlp), nn.Linear(cfg.d_mlp, cfg.d_model)

    def forward(self, x):
        return self.down(torch.nn.functional.gelu(self.up(x)))


class Block(nn.Module):
    """Pre-norm block: x + attention(norm(x)), then x + mlp(norm(x))."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.norm1, self.attn = nn.LayerNorm(cfg.d_model), Attention(cfg)
        self.norm2, self.mlp = nn.LayerNorm(cfg.d_model), MLP(cfg)
        self.drop = nn.Dropout(cfg.dropout)
        self.resid_pre, self.mlp_out, self.resid_post = HookPoint(), HookPoint(), HookPoint()

    def forward(self, x):
        x = self.resid_pre(x)
        x = x + self.drop(self.attn(self.norm1(x)))
        x = x + self.drop(self.mlp_out(self.mlp(self.norm2(x))))
        return self.resid_post(x)


class ChordTransformer(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        if cfg.position == "sinusoidal":
            # scaled to the size of a freshly initialised token embedding, so it does not drown it
            self.register_buffer("positions", cfg.embed_std * math.sqrt(2) * sinusoidal_table(cfg.max_len, cfg.d_model),
                                 persistent=False)
        elif cfg.position != "rotary":
            raise ValueError(f"unknown position encoding {cfg.position!r}")
        # added at every position of a transposed training copy; real songs never use it
        self.transposed = nn.Parameter(torch.empty(cfg.d_model))
        self.embed = HookPoint()
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = nn.LayerNorm(cfg.d_model)
        self.unembed = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)   # not tied to the embedding
        self.apply(self._init)
        nn.init.normal_(self.token_embedding.weight, std=cfg.embed_std)
        nn.init.normal_(self.transposed, std=cfg.embed_std)
        for block in self.blocks:                            # GPT-2 style: shrink residual writes by depth
            for W in (block.attn.W_O, block.mlp.down):
                nn.init.normal_(W.weight, std=0.02 / math.sqrt(2 * cfg.n_layers))

    @staticmethod
    def _init(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)

    def forward(self, tokens: torch.Tensor, transposed: torch.Tensor | None = None) -> torch.Tensor:
        """tokens (B, T) -> logits (B, T, V). Padding is on the right, so the causal mask already hides it.

        transposed: optional (B,) bool, used only in training, marking songs moved out of their key.
        """
        x = self.token_embedding(tokens)
        if transposed is not None:
            x = x + transposed[:, None, None] * self.transposed
        if self.cfg.position == "sinusoidal":
            x = x + self.positions[:tokens.shape[1]]
        x = self.drop(self.embed(x))
        for block in self.blocks:
            x = block(x)
        return self.unembed(self.norm(x))

    def hook_points(self) -> dict[str, HookPoint]:
        return {name: m for name, m in self.named_modules() if isinstance(m, HookPoint)}

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
