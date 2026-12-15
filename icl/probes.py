"""Linear probes: can the hidden function be read off the model's activations?"""
import torch


@torch.no_grad()
def fit_linear(features, targets, lam: float = 1e-3):
    """Ridge regression with an intercept. Returns a function that predicts targets."""
    mean_f, mean_t = features.mean(0), targets.mean(0)
    f, t = features - mean_f, targets - mean_t
    weights = torch.linalg.solve(f.T @ f + lam * len(f) * torch.eye(f.shape[1]), f.T @ t)
    return lambda new: (new - mean_f) @ weights + mean_t


def r_squared(pred, target):
    """Share of the variance of the targets that is explained, pooled over their coordinates."""
    return float(1.0 - ((pred - target) ** 2).sum() / ((target - target.mean(0)) ** 2).sum())
