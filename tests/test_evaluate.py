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
