import pytest
import torch
import torch.nn.functional as F

from icl.model import Attention, Config, Transformer
from icl.tasks import LinearRegression
from icl.train import train

torch.manual_seed(0)
CFG = Config(dim=4, max_examples=6, width=32, layers=2, heads=4)
MODEL = Transformer(CFG).eval()
X, Y, _ = LinearRegression(4).sample(5, 6, torch.Generator().manual_seed(0))


def test_output_shape_and_parameter_count():
    assert MODEL(X, Y).shape == (5, 6)
    per_block = 4 * 32 * 32 + 4 * 32 + (32 * 128 + 128) + (128 * 32 + 32) + 4 * 32          # attention, mlp, two norms
    expected = (4 * 32 + 32) + 12 * 32 + 2 * per_block + 2 * 32 + 33
    assert MODEL.n_parameters() == expected


def test_tokens_are_interleaved_with_the_label_in_the_first_coordinate():
    tokens = Transformer.interleave(X, Y)
    assert tokens.shape == (5, 12, 4)
    assert torch.equal(tokens[:, 0::2], X)
    assert torch.equal(tokens[:, 1::2, 0], Y) and (tokens[:, 1::2, 1:] == 0).all()
