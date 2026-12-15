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


def test_least_squares_error_before_that_is_the_unseen_share():
    """With i examples in d dimensions, the min-norm solution misses a (d - i)/d share of w."""
    x, y, _ = LinearRegression(5).sample(20000, 6, torch.Generator().manual_seed(1))
    err = mse(baselines.least_squares(x, y), y) / 5
    for i in range(5):
        assert err[i] == pytest.approx((5 - i) / 5, abs=0.04)


def test_ridge_equals_the_closed_form():
    lam, i = 0.3, 7
    xs, ys = XN[0, :i], YN[0, :i]
    w = torch.linalg.solve(xs.T @ xs + lam * torch.eye(5), xs.T @ ys)
    assert baselines.ridge(XN, YN, lam)[0, i] == pytest.approx(float(XN[0, i] @ w), abs=1e-4)


def test_ridge_with_the_noise_variance_is_better_than_any_other_penalty():
    errors = {lam: float(mse(baselines.ridge(XN, YN, lam), YN)[1:].mean()) for lam in (0.01, 0.05, 0.25, 1.0, 4.0)}
    assert min(errors, key=errors.get) == 0.25
    assert errors[0.25] < float(mse(baselines.least_squares(XN, YN), YN)[1:].mean())


def test_least_squares_blows_up_when_examples_equal_dimensions_under_noise():
    err = mse(baselines.least_squares(XN, YN), YN)
    assert err[5] > 3 * err[10] and err[5] > 3 * mse(baselines.ridge(XN, YN, 0.25), YN)[5]


def test_small_ridge_penalty_approaches_least_squares():
    assert torch.allclose(baselines.ridge(X, Y, 1e-6)[:, 6:], baselines.least_squares(X, Y)[:, 6:], atol=1e-2)


def test_one_gradient_step_is_scaled_averaging():
    assert torch.allclose(baselines.gradient_descent(X, Y, 1, 0.7, normalise=False), baselines.averaging(X, Y, 0.7), atol=1e-5)


def test_gradient_descent_converges_to_least_squares():
    assert torch.allclose(baselines.gradient_descent(X, Y, 2000, 1.0)[:, 9:], baselines.least_squares(X, Y)[:, 9:], atol=5e-2)
    errors = [float(mse(baselines.gradient_descent(X, Y, k, 1.0))[1:].mean()) for k in (1, 5, 25)]
    assert errors == sorted(errors, reverse=True)


def test_normalised_gradient_descent_never_diverges():
    x, y, _ = LinearRegression(5, x_scale=4.0).sample(500, 12, torch.Generator().manual_seed(3))
    for lr in (0.5, 1.0, 1.9):
        assert mse(baselines.gradient_descent(x, y, 30, lr), y).max() < 1.05 * (y ** 2).mean()


def test_nearest_neighbours_with_one_neighbour_copies_its_label():
    x = torch.tensor([[[0.0, 0.0], [5.0, 5.0], [0.1, 0.0], [4.9, 5.2]]])
    y = torch.tensor([[1.0, 9.0, 0.0, 0.0]])
    assert baselines.nearest_neighbours(x, y, k=1)[0].tolist() == [0.0, 1.0, 1.0, 9.0]
    assert baselines.nearest_neighbours(x, y, k=3)[0, 3] == pytest.approx(10 / 3)


def test_pool_posterior_identifies_the_task():
    task = LinearRegression(5, noise=0.5, n_tasks=8)
    x, y, w = task.sample(2000, 12, torch.Generator().manual_seed(2))
    err = mse(baselines.pool_posterior(x, y, task.pool, 0.5), y)
    assert err[-1] == pytest.approx(0.25, rel=0.15)                 # only the label noise is left
    assert err[-1] < 0.6 * mse(baselines.ridge(x, y, 0.25), y)[-1]
    assert err[0] > 2.0


def test_pool_posterior_is_wrong_for_tasks_outside_the_pool():
    pool = LinearRegression(5, n_tasks=8).pool
    err = mse(baselines.pool_posterior(XN, YN, pool, 0.5), YN)
    assert err[-1] > 2 * mse(baselines.ridge(XN, YN, 0.25), YN)[-1]


def test_best_scale_finds_the_minimum_of_a_known_curve():
    target = lambda x, y, s: y * (1 - abs(s - 1.3))
    assert baselines.best_scale(X, Y, target) == pytest.approx(1.3, abs=0.06)
