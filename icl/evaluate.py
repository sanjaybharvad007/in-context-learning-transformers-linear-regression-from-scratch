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
