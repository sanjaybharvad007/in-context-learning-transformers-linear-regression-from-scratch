import pytest
import torch
import torch.nn.functional as F

from icl.model import Attention, Config, Transformer
from icl.tasks import LinearRegression
from icl.train import train

torch.manual_seed(0)
CFG = Config(dim=4, max_examples=6, width=32, layers=2, heads=4)
MODEL = Transformer(CFG).eval()
X, Y, _ = LinearRegression(4).sample(5, 6, torch.Generator().manual_seed(0))


def test_output_shape_and_parameter_count():
    assert MODEL(X, Y).shape == (5, 6)
    per_block = 4 * 32 * 32 + 4 * 32 + (32 * 128 + 128) + (128 * 32 + 32) + 4 * 32          # attention, mlp, two norms
    expected = (4 * 32 + 32) + 12 * 32 + 2 * per_block + 2 * 32 + 33
    assert MODEL.n_parameters() == expected


def test_tokens_are_interleaved_with_the_label_in_the_first_coordinate():
    tokens = Transformer.interleave(X, Y)
    assert tokens.shape == (5, 12, 4)
    assert torch.equal(tokens[:, 0::2], X)
    assert torch.equal(tokens[:, 1::2, 0], Y) and (tokens[:, 1::2, 1:] == 0).all()


def test_a_prediction_cannot_see_its_own_label_or_anything_later():
    base = MODEL(X, Y)
    for i in range(6):
        y2, x2 = Y.clone(), X.clone()
        y2[:, i:] += 3.0                 # the label of example i and everything after
        x2[:, i + 1:] *= -1.0            # every later input
        assert torch.allclose(MODEL(X, y2)[:, : i + 1], base[:, : i + 1], atol=1e-5)
        assert torch.allclose(MODEL(x2, Y)[:, : i + 1], base[:, : i + 1], atol=1e-5)


def test_a_prediction_does_depend_on_earlier_labels():
    y2 = Y.clone()
    y2[:, 0] += 3.0
    assert (MODEL(X, y2)[:, 1:] - MODEL(X, Y)[:, 1:]).abs().max() > 1e-3


def test_attention_equals_the_library_implementation():
    att = Attention(32, 4)
    h = torch.randn(3, 10, 32)
    q, k, v = att.qkv(h).view(3, 10, 3, 4, 8).permute(2, 0, 3, 1, 4)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    ref = att.out(ref.transpose(1, 2).reshape(3, 10, 32))
    out, weights = att(h, return_weights=True)
    assert torch.allclose(out, ref, atol=1e-5)
    assert torch.allclose(weights.sum(-1), torch.ones(3, 4, 10), atol=1e-5)
    assert (weights.triu(1) == 0).all()


def test_hidden_states_has_one_entry_per_layer_plus_the_embedding():
    states = MODEL.hidden_states(X, Y)
    assert len(states) == 3 and all(s.shape == (5, 12, 32) for s in states)


def test_shorter_prompts_give_the_same_predictions_as_a_prefix():
    assert torch.allclose(MODEL(X[:, :3], Y[:, :3]), MODEL(X, Y)[:, :3], atol=1e-5)


def test_save_and_load_round_trip(tmp_path):
    MODEL.save(tmp_path / "m.pt", note="hello")
    again, blob = Transformer.load(tmp_path / "m.pt")
    assert blob["note"] == "hello" and again.config == CFG
    assert torch.equal(again(X, Y), MODEL(X, Y))


def test_training_reduces_the_loss():
    task = LinearRegression(3)
    cfg = Config(dim=3, max_examples=6, width=32, layers=2, heads=2)
    model, log = train(task, cfg, 1000, batch=32, log_every=200)
    assert log[-1]["loss"] < 0.9 * log[0]["loss"] and [e["step"] for e in log] == [200, 400, 600, 800, 1000]
    assert not model.training


def test_training_is_reproducible():
    task = LinearRegression(3)
    cfg = Config(dim=3, max_examples=6, width=16, layers=1, heads=2)
    (_, a), (_, b), (_, c) = (train(task, cfg, 60, batch=16, log_every=30, seed=s) for s in (0, 0, 1))
    assert a[-1]["loss"] == pytest.approx(b[-1]["loss"], rel=1e-5) and a[-1]["loss"] != c[-1]["loss"]


def test_curriculum_starts_with_an_easier_problem():
    task = LinearRegression(6)
    cfg = Config(dim=6, max_examples=10, width=16, layers=1, heads=2)
    _, plain = train(task, cfg, 40, batch=32, log_every=10)
    _, easy = train(task, cfg, 40, batch=32, log_every=10, curriculum=True)
    assert easy[0]["loss"] < 0.6 * plain[0]["loss"]          # two live dimensions instead of six
