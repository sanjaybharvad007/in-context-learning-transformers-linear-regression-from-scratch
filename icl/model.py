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
