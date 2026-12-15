"""Classical learners to compare the transformer with.

Every function takes x (batch, n, dim) and y (batch, n) and returns
predictions (batch, n): entry i is the prediction for y_i made from
examples 0 .. i-1 only, which is what the transformer sees at that position.
"""
import torch


def _each_prefix(x, y, fit):
    """Apply fit(x_seen, y_seen) -> w (batch, dim) for every prefix and predict the next point."""
    out = torch.zeros_like(y)
    for i in range(1, x.shape[1]):
        w = fit(x[:, :i], y[:, :i])
        out[:, i] = (x[:, i] * w).sum(-1)
    return out


def least_squares(x, y):
    """Minimum-norm least squares. Exact once there are as many noise-free examples as dimensions."""
    return _each_prefix(x, y, lambda xs, ys: (torch.linalg.pinv(xs) @ ys.unsqueeze(-1)).squeeze(-1))
