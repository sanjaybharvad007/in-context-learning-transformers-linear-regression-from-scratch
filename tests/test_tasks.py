import pytest
import torch

from icl.tasks import LinearRegression


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def test_shapes_and_the_linear_relation():
    x, y, w = LinearRegression(6).sample(32, 9, gen())
    assert x.shape == (32, 9, 6) and y.shape == (32, 9) and w.shape == (32, 6)
    assert torch.allclose(y, torch.einsum("bnd,bd->bn", x, w), atol=1e-5)


def test_inputs_and_weights_are_standard_normal():
    x, y, w = LinearRegression(5).sample(4000, 10, gen(1))
    assert x.mean().abs() < 0.02 and x.std() == pytest.approx(1.0, abs=0.02)
    assert w.std() == pytest.approx(1.0, abs=0.03)
    assert (y ** 2).mean() == pytest.approx(5.0, rel=0.06)          # the error of always answering zero


def test_noise_is_added_to_labels_only():
    x, y, w = LinearRegression(5, noise=0.5).sample(4000, 10, gen(2))
    residual = y - torch.einsum("bnd,bd->bn", x, w)
    assert residual.std() == pytest.approx(0.5, rel=0.05) and residual.mean().abs() < 0.02


def test_same_generator_state_gives_the_same_prompts():
    a, b = LinearRegression(4).sample(8, 5, gen(3)), LinearRegression(4).sample(8, 5, gen(3))
    assert all(torch.equal(p, q) for p, q in zip(a, b))


def test_a_task_pool_limits_the_weight_vectors():
    task = LinearRegression(5, n_tasks=7)
    _, _, w = task.sample(500, 4, gen(4))
    distinct = {tuple(row.tolist()) for row in w}
    assert len(distinct) == 7 and task.pool.shape == (7, 5)
    assert torch.equal(LinearRegression(5, n_tasks=7).pool, task.pool)              # the pool is fixed by its seed
    assert not torch.equal(LinearRegression(5, n_tasks=7, pool_seed=1).pool, task.pool)


def test_scale_shifts():
    x, _, w = LinearRegression(5, x_scale=3.0, w_scale=0.5).sample(3000, 6, gen(5))
    assert x.std() == pytest.approx(3.0, rel=0.05) and w.std() == pytest.approx(0.5, rel=0.05)


def test_skewed_inputs_keep_their_total_variance():
    x, _, _ = LinearRegression(5, skew=True).sample(6000, 6, gen(6))
    per_dim = x.reshape(-1, 5).var(0)
    assert per_dim.sum() == pytest.approx(5.0, rel=0.05)
    assert per_dim[0] > 10 * per_dim[4]


def test_orthant_inputs_share_signs_within_a_prompt():
    x, _, _ = LinearRegression(5, orthant=True).sample(200, 8, gen(7))
    signs = torch.sign(x)
    assert (signs == signs[:, :1]).all()
    assert len({tuple(s.tolist()) for s in signs[:, 0]}) > 10
