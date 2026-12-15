import pytest
import torch

from icl import baselines, evaluate, probes
from icl.model import Config, Transformer
from icl.tasks import LinearRegression

TASK = LinearRegression(4)
torch.manual_seed(0)
MODEL = Transformer(Config(dim=4, max_examples=8, width=32, layers=2, heads=4)).eval()


def test_error_curve_of_least_squares_and_of_answering_zero():
    ols = evaluate.error_curve(baselines.least_squares, TASK, 8, prompts=3000)
    assert ols[0] == pytest.approx(1.0, abs=0.08) and max(ols[4:]) < 1e-6
    zero = evaluate.error_curve(lambda x, y: torch.zeros_like(y), TASK, 8, prompts=3000)
    assert all(v == pytest.approx(1.0, abs=0.08) for v in zero)
    raw = evaluate.error_curve(lambda x, y: torch.zeros_like(y), TASK, 8, prompts=3000, normalise=False)
    assert raw[3] == pytest.approx(4.0, abs=0.3)


def test_agreement_is_zero_with_itself_and_positive_with_others():
    wrapped = lambda x, y: MODEL(x, y)
    out = evaluate.agreement(MODEL, TASK, {"self": wrapped, "ols": baselines.least_squares}, 8, prompts=200)
    assert max(out["self"]) < 1e-10 and min(out["ols"][1:]) > 0.01


def test_order_sensitivity_is_zero_for_a_learner_that_ignores_order():
    var, err = evaluate.order_sensitivity(baselines.least_squares, TASK, 8, prompts=100, shuffles=5)
    assert var < 1e-8 and err < 1e-8
    var, _ = evaluate.order_sensitivity(MODEL, TASK, 8, prompts=100, shuffles=5)
    assert var > 1e-6                    # an untrained transformer has positional embeddings, so order matters


def test_an_outlier_wrecks_least_squares():
    out = evaluate.outlier_response(MODEL, TASK, 8, prompts=500)
    clean, dirty = out["least squares"]
    assert clean < 1e-6 and dirty > 1.0
    assert set(out) == {"transformer", "least squares"}


def test_linear_fit_recovers_a_linear_map():
    g = torch.Generator().manual_seed(1)
    f = torch.randn(500, 6, generator=g)
    t = f @ torch.randn(6, 3, generator=g) + 2.0
    probe = probes.fit_linear(f[:400], t[:400], lam=1e-8)
    assert probes.r_squared(probe(f[400:]), t[400:]) > 0.9999
    assert probes.r_squared(torch.zeros(100, 3) + t[400:].mean(0), t[400:]) == pytest.approx(0.0, abs=1e-5)


def test_weight_probe_shape_and_the_information_bound():
    r2 = probes.weight_probe(MODEL, TASK, 8, train_prompts=600, test_prompts=300)
    assert len(r2) == 3 and all(len(row) == 8 for row in r2)
    assert max(r2[0]) < 0.05             # the embedding of an x token alone says nothing about w
    assert r2[0][0] < 0.05 and r2[2][0] < 0.05          # and neither does anything at the first token
    at_labels = probes.weight_probe(MODEL, TASK, 8, train_prompts=600, test_prompts=300, at="labels")
    assert len(at_labels) == 3 and at_labels != r2


def test_attention_shares_are_fractions():
    shares = probes.attention_to_labels(MODEL, TASK, 8, prompts=50)
    assert len(shares) == 2 and all(0.0 < s < 1.0 for s in shares)
