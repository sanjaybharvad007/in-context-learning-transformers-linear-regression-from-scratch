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
    def fit(xs, ys):
        w = torch.zeros(xs.shape[0], xs.shape[2])
        step = torch.full((xs.shape[0], 1), lr)
        if normalise:
            step = step / torch.linalg.matrix_norm(xs, ord=2).pow(2).div(xs.shape[1]).unsqueeze(-1)
        for _ in range(steps):
            residual = (xs * w.unsqueeze(1)).sum(-1) - ys
            w = w - step * (xs * residual.unsqueeze(-1)).mean(1)
        return w
    return _each_prefix(x, y, fit)


def nearest_neighbours(x, y, k: int = 3):
    """Average the labels of the k closest earlier examples."""
    out = torch.zeros_like(y)
    for i in range(1, x.shape[1]):
        dist = (x[:, :i] - x[:, i:i + 1]).norm(dim=-1)
        idx = dist.topk(min(k, i), largest=False).indices
        out[:, i] = y[:, :i].gather(1, idx).mean(1)
    return out


def pool_posterior(x, y, pool, noise: float):
    """Bayes-optimal prediction when w is known to be one of the vectors in `pool`
    (uniform prior): a posterior-weighted vote. This is what a model that has
    memorised its training tasks should compute."""
    out = torch.zeros_like(y)
    fitted = torch.einsum("bnd,kd->bnk", x, pool)                    # what each candidate predicts everywhere
    sq = (fitted - y.unsqueeze(-1)) ** 2
    out[:, 0] = fitted[:, 0].mean(-1)
    for i in range(1, x.shape[1]):
        post = torch.softmax(-sq[:, :i].sum(1) / (2 * noise ** 2), dim=-1)
        out[:, i] = (post * fitted[:, i]).sum(-1)
    return out


def best_scale(x, y, predictor, grid=None):
    """The scale in `grid` that minimises the error of predictor(x, y, scale)."""
    grid = grid if grid is not None else torch.linspace(0.1, 3.0, 30)
    errors = torch.stack([((predictor(x, y, float(s)) - y) ** 2)[:, 1:].mean() for s in grid])
    return float(grid[int(errors.argmin())])
