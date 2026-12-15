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
