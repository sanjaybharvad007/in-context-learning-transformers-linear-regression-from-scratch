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


def ridge(x, y, lam: float):
    """Least squares with an L2 penalty. With lam = noise variance and a standard
    normal w, this is the Bayes-optimal predictor."""
    eye = lam * torch.eye(x.shape[-1])

    def fit(xs, ys):
        return torch.linalg.solve(xs.transpose(1, 2) @ xs + eye, (xs.transpose(1, 2) @ ys.unsqueeze(-1))).squeeze(-1)
    return _each_prefix(x, y, fit)


def averaging(x, y, scale: float = 1.0):
    """w = scale * mean(y_i x_i): one step of gradient descent from zero with step size `scale`."""
    return _each_prefix(x, y, lambda xs, ys: scale * (xs * ys.unsqueeze(-1)).mean(1))


def gradient_descent(x, y, steps: int, lr: float, normalise: bool = True):
    """Full-batch gradient descent on squared error, starting from w = 0.

    With normalise=True the step is lr divided by the largest eigenvalue of
    the examples' covariance, so any lr below 2 is stable for every prompt.
    """
