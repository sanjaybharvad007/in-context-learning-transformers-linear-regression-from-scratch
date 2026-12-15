import pytest
import torch

from icl.tasks import LinearRegression


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def test_shapes_and_the_linear_relation():
    x, y, w = LinearRegression(6).sample(32, 9, gen())
    assert x.shape == (32, 9, 6) and y.shape == (32, 9) and w.shape == (32, 6)
    assert torch.allclose(y, torch.einsum("bnd,bd->bn", x, w), atol=1e-5)


def test_inputs_and_weights_are_standard_normal():
    x, y, w = LinearRegression(5).sample(4000, 10, gen(1))
    assert x.mean().abs() < 0.02 and x.std() == pytest.approx(1.0, abs=0.02)
    assert w.std() == pytest.approx(1.0, abs=0.03)
    assert (y ** 2).mean() == pytest.approx(5.0, rel=0.06)          # the error of always answering zero


def test_noise_is_added_to_labels_only():
    x, y, w = LinearRegression(5, noise=0.5).sample(4000, 10, gen(2))
    residual = y - torch.einsum("bnd,bd->bn", x, w)
    assert residual.std() == pytest.approx(0.5, rel=0.05) and residual.mean().abs() < 0.02
