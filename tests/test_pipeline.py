"""The whole pipeline at toy size: train every model briefly, evaluate, check the output."""
import json
import math
import subprocess
import sys

import pytest

from experiments import train_models

ROOT = train_models.ROOT


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    work = tmp_path_factory.mktemp("pipeline")
    for script, extra in (("train_models.py", ["--out", str(work)]), ("run_all.py", ["--checkpoints", str(work), "--out", str(work / "r.json")])):
        done = subprocess.run([sys.executable, str(ROOT / "experiments" / script), "--quick", *extra], capture_output=True, text=True)
        assert done.returncode == 0, done.stderr[-2000:]
    return work, json.loads((work / "r.json").read_text())


def test_every_configured_model_is_trained(results):
    work, _ = results
    assert {p.stem for p in work.glob("*.pt")} == set(train_models.RUNS)
    assert set(f"pool{m}" for m in train_models.POOLS) <= set(train_models.RUNS)


def test_results_have_every_section_and_finite_numbers(results):
    _, r = results
    for key in ("clean", "noisy", "noisy_agreement", "shift", "depth", "diversity", "probe", "probe_labels", "probe_ceiling", "attention_to_labels", "order", "outlier", "models"):
        assert key in r, key
    n = train_models.EXAMPLES
    assert all(len(curve) == n for curve in r["clean"].values())
    assert all(math.isfinite(v) for curve in r["clean"].values() for v in curve)
    assert len(r["diversity"]) == len(train_models.POOLS) and len(r["shift"]) == 9


def test_known_values_do_not_depend_on_the_model(results):
    _, r = results
    d = train_models.DIM
    ols = r["clean"]["least squares"]
    assert max(ols[d:]) < 1e-6 and ols[1] == pytest.approx((d - 1) / d, abs=0.15)
    assert r["noisy"]["noise_floor"] == pytest.approx(train_models.NOISE ** 2 / d)
    assert r["probe_ceiling"][d] == pytest.approx(1.0, abs=1e-4)
    assert all(row["least squares"] < 1e-6 for row in r["shift"])


def test_shipped_checkpoints_match_the_configuration():
    from icl.model import Transformer
    for name, (_, model_kw, steps, _) in train_models.RUNS.items():
        path = ROOT / "results" / "checkpoints" / f"{name}.pt"
        assert path.exists(), name
        model, blob = Transformer.load(path)
        assert model.config.layers == model_kw["layers"] and model.config.width == model_kw["width"] and blob["steps"] == steps
        assert model.config.dim == train_models.DIM and model.config.max_examples == train_models.EXAMPLES
