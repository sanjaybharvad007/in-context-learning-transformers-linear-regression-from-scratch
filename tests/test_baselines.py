import pytest
import torch

from icl import baselines
from icl.tasks import LinearRegression

G = torch.Generator().manual_seed(0)
X, Y, W = LinearRegression(5).sample(300, 12, G)
XN, YN, WN = LinearRegression(5, noise=0.5).sample(3000, 12, G)


def mse(pred, y=Y):
    return ((pred - y) ** 2).mean(0)


def test_predictions_use_only_earlier_examples():
    for fn in (baselines.least_squares, lambda x, y: baselines.ridge(x, y, 0.1), baselines.averaging, baselines.nearest_neighbours,
               lambda x, y: baselines.gradient_descent(x, y, 3, 1.0)):
        base = fn(X, Y)
        changed_y = Y.clone()
        changed_y[:, 6:] += 5.0
        changed_x = X.clone()
        changed_x[:, 7:] *= -2.0
        assert torch.allclose(fn(X, changed_y)[:, :7], base[:, :7], atol=1e-5)
        assert torch.allclose(fn(changed_x, Y)[:, :7], base[:, :7], atol=1e-5)
        assert (base[:, 0] == 0).all()


def test_least_squares_is_exact_with_enough_noise_free_examples():
    err = mse(baselines.least_squares(X, Y))
    assert err[5:].max() < 1e-6          # five or more examples in five dimensions
    assert err[4] > 0.1                  # four are not enough
