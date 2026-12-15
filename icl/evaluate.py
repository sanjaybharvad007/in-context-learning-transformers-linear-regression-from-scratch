"""Measuring in-context learning: error as a function of the number of examples seen."""
import torch

from . import baselines


@torch.no_grad()
def error_curve(predict, task, n: int, prompts: int = 4000, seed: int = 123, normalise: bool = True):
    """Mean squared error of predict(x, y) at each position. Entry i is the error
    after seeing i examples. Divided by the task dimension (the error of always
    answering zero when w and x are standard normal) unless normalise=False."""
    x, y, _ = task.sample(prompts, n, torch.Generator().manual_seed(seed))
    err = ((predict(x, y) - y) ** 2).mean(0)
    return (err / task.dim if normalise else err).tolist()


@torch.no_grad()
def agreement(model, task, others: dict, n: int, prompts: int = 4000, seed: int = 321):
    """Mean squared difference between the model's predictions and each other
    predictor's, per position, in the same units as error_curve."""
    x, y, _ = task.sample(prompts, n, torch.Generator().manual_seed(seed))
    mine = model(x, y)
    return {name: (((mine - fn(x, y)) ** 2).mean(0) / task.dim).tolist() for name, fn in others.items()}


@torch.no_grad()
def order_sensitivity(model, task, n: int, prompts: int = 500, shuffles: int = 20, seed: int = 7):
    """How much the prediction for the last point changes when the earlier examples
    are shuffled. Returns (variance across orders, mean squared error), both
    divided by the dimension. A learner that treats its examples as a set scores 0."""
    g = torch.Generator().manual_seed(seed)
    x, y, _ = task.sample(prompts, n, g)
    preds = []
    for _ in range(shuffles):
        perm = torch.cat([torch.randperm(n - 1, generator=g), torch.tensor([n - 1])])
        preds.append(model(x[:, perm], y[:, perm])[:, -1])
    preds = torch.stack(preds)
    return float(preds.var(0).mean() / task.dim), float(((preds - y[:, -1]) ** 2).mean() / task.dim)
