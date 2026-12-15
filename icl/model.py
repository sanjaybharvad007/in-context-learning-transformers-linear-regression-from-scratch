"""A decoder-only transformer, written out in full.

The prompt (x_1, y_1, x_2, y_2, ..., x_n, y_n) becomes 2n tokens. Each x is a
vector; each y is a number, placed in the first coordinate of a vector of the
same size. The model predicts y_i at the position of x_i, having seen only
the tokens before it.
"""
import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    dim: int = 8            # size of x
    max_examples: int = 24  # longest prompt, in (x, y) pairs
    width: int = 64
    layers: int = 4
    heads: int = 4


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        assert width % heads == 0
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)

    def forward(self, h, return_weights=False):
        b, t, c = h.shape
        q, k, v = self.qkv(h).view(b, t, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)     # each (b, heads, t, c/heads)
        scores = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
        future = torch.triu(torch.ones(t, t, dtype=torch.bool, device=h.device), diagonal=1)
        weights = scores.masked_fill(future, float("-inf")).softmax(dim=-1)
        out = self.out((weights @ v).transpose(1, 2).reshape(b, t, c))
        return (out, weights) if return_weights else out


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.attention = Attention(width, heads)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, h):
        h = h + self.attention(self.norm1(h))
        return h + self.mlp(self.norm2(h))


class Transformer(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.read_in = nn.Linear(config.dim, config.width)
        self.position = nn.Parameter(0.02 * torch.randn(2 * config.max_examples, config.width))
        self.blocks = nn.ModuleList(Block(config.width, config.heads) for _ in range(config.layers))
        self.norm = nn.LayerNorm(config.width)
        self.read_out = nn.Linear(config.width, 1)

    @staticmethod
    def interleave(x, y):
        """(batch, n, dim) and (batch, n) -> (batch, 2n, dim): x_1, y_1, x_2, y_2, ..."""
        b, n, d = x.shape
        y_tokens = torch.zeros_like(x)
        y_tokens[..., 0] = y
        return torch.stack([x, y_tokens], dim=2).reshape(b, 2 * n, d)

    def hidden_states(self, x, y):
        """The residual stream after the embedding and after every block: a list of (batch, 2n, width)."""
        tokens = self.interleave(x, y)
        h = self.read_in(tokens) + self.position[: tokens.shape[1]]
        states = [h]
        for block in self.blocks:
            h = block(h)
            states.append(h)
        return states

    def forward(self, x, y):
        """Prediction of y_i from x_1, y_1, ..., x_i, for every i: (batch, n)."""
        h = self.hidden_states(x, y)[-1]
        return self.read_out(self.norm(h))[:, 0::2, 0]

    def n_parameters(self):
        return sum(p.numel() for p in self.parameters())

    def save(self, path, **extra):
        torch.save({"config": asdict(self.config), "state": self.state_dict(), **extra}, path)

    @classmethod
    def load(cls, path):
        blob = torch.load(path, map_location="cpu", weights_only=False)
        model = cls(Config(**blob["config"]))
        model.load_state_dict(blob["state"])
        return model.eval(), blob
