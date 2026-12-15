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

    def __post_init__(self):
        self.pool = None
        if self.n_tasks is not None:
            g = torch.Generator().manual_seed(self.pool_seed)
            self.pool = self._fresh_w(self.n_tasks, g)

    def _fresh_w(self, n, g):
        return torch.randn(n, self.dim, generator=g)

    def sample_w(self, batch, g):
        if self.pool is not None:
            return self.pool[torch.randint(len(self.pool), (batch,), generator=g)] * self.w_scale
        return self._fresh_w(batch, g) * self.w_scale
