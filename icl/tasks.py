"""Prompt distributions. A prompt is n examples (x_i, y_i) of one function,
drawn fresh for every prompt; the model must work out the function from the examples."""
from dataclasses import dataclass

import torch


@dataclass
class LinearRegression:
    """y = w.x + noise, with w and x standard normal in `dim` dimensions.

    n_tasks: if set, w is drawn from a fixed pool of that many vectors instead
        of afresh, which lets a model memorise the pool.
    x_scale, w_scale, skew, orthant: shifts used at test time only.
    """
    dim: int = 8
    noise: float = 0.0
    n_tasks: int = None
    x_scale: float = 1.0
    w_scale: float = 1.0
    skew: bool = False        # x coordinates get standard deviations 1, 1/2, 1/3, ... (rescaled to the same total variance)
    orthant: bool = False     # every x in a prompt lies in one random orthant
    pool_seed: int = 0
