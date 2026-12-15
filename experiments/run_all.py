"""Evaluate the trained models and write results/results.json.

    python3 experiments/run_all.py            # about two minutes; needs results/checkpoints
    python3 experiments/run_all.py --quick    # small sample sizes, for CI

Train the models first with experiments/train_models.py.
"""
import argparse
import json
import pathlib
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from icl import baselines, evaluate, probes  # noqa: E402
from icl.model import Transformer  # noqa: E402
from icl.tasks import LinearRegression  # noqa: E402
from experiments.train_models import DIM, EXAMPLES, NOISE, POOLS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--checkpoints", default=str(ROOT / "results" / "checkpoints"))
    ap.add_argument("--out", default=str(ROOT / "results" / "results.json"))
    args = ap.parse_args()
    torch.set_num_threads(2)
    P = 400 if args.quick else 8000
    ckpt = pathlib.Path(args.checkpoints)
    load = lambda name: Transformer.load(ckpt / f"{name}.pt")
    t0 = time.time()
    clean, noisy = LinearRegression(DIM), LinearRegression(DIM, noise=NOISE)
    res = {"dim": DIM, "examples": EXAMPLES, "noise": NOISE, "prompts": P, "models": {}}

    def record(name, model, blob):
        res["models"][name] = {"parameters": model.n_parameters(), "steps": blob["steps"], "layers": model.config.layers, "width": model.config.width,
                               "train_seconds": blob["log"][-1]["seconds"], "log": [[e["step"], e["loss"]] for e in blob["log"]]}

    # 1. noise-free regression: the model against classical learners
    main_model, blob = load("main")
    record("main", main_model, blob)
    x, y, _ = clean.sample(2000, EXAMPLES, torch.Generator().manual_seed(1))
    step = baselines.best_scale(x, y, baselines.averaging)
    res["gd1_step"] = step
    learners = {
        "transformer": main_model,
        "least squares": baselines.least_squares,
        "ridge 0.1": lambda a, b: baselines.ridge(a, b, 0.1),
        "3 nearest neighbours": baselines.nearest_neighbours,
        "1 gradient step": lambda a, b: baselines.averaging(a, b, step),
        "5 gradient steps": lambda a, b: baselines.gradient_descent(a, b, 5, 1.0),
    }
    res["clean"] = {k: evaluate.error_curve(fn, clean, EXAMPLES, P) for k, fn in learners.items()}

    # 2. noisy regression: least squares is no longer the right answer
    noisy_model, blob = load("noisy")
    record("noisy", noisy_model, blob)
    floor = NOISE ** 2 / DIM
    res["noisy"] = {"noise_floor": floor,
                    "transformer": evaluate.error_curve(noisy_model, noisy, EXAMPLES, P),
                    "least squares": evaluate.error_curve(baselines.least_squares, noisy, EXAMPLES, P),
                    "ridge (Bayes-optimal)": evaluate.error_curve(lambda a, b: baselines.ridge(a, b, NOISE ** 2), noisy, EXAMPLES, P),
                    "transformer trained without noise": evaluate.error_curve(main_model, noisy, EXAMPLES, P)}
    res["noisy_agreement"] = evaluate.agreement(noisy_model, noisy, {"ridge (Bayes-optimal)": lambda a, b: baselines.ridge(a, b, NOISE ** 2), "least squares": baselines.least_squares}, EXAMPLES, P)

    # 3. prompts unlike the training prompts
    shifts = {"as trained": {}, "inputs x 0.5": {"x_scale": 0.5}, "inputs x 2": {"x_scale": 2.0}, "inputs x 3": {"x_scale": 3.0},
              "weights x 0.5": {"w_scale": 0.5}, "weights x 2": {"w_scale": 2.0}, "weights x 3": {"w_scale": 3.0},
              "unequal input variances": {"skew": True}, "inputs in one orthant": {"orthant": True}}
    res["shift"] = []
    for label, kw in shifts.items():
        task = LinearRegression(DIM, **kw)
        x, y, _ = task.sample(P, EXAMPLES, torch.Generator().manual_seed(2))
        scale = float((y ** 2).mean())                      # error of answering zero under this shift
        with torch.no_grad():
            row = {"shift": label, "transformer": float(((main_model(x, y) - y) ** 2)[:, -1].mean() / scale),
                   "least squares": float(((baselines.least_squares(x, y) - y) ** 2)[:, -1].mean() / scale),
                   "3 nearest neighbours": float(((baselines.nearest_neighbours(x, y) - y) ** 2)[:, -1].mean() / scale)}
        res["shift"].append(row)

    # 4. depth
    res["depth"] = {}
    for name, label in (("depth1", "1 layer"), ("depth2", "2 layers"), ("main", "4 layers")):
        model, blob = load(name)
        record(name, model, blob)
        res["depth"][label] = {"error": evaluate.error_curve(model, clean, EXAMPLES, P),
                               "distance": evaluate.agreement(model, clean, {k: learners[k] for k in ("least squares", "1 gradient step", "5 gradient steps")}, EXAMPLES, P)}

    # 5. how many different training tasks does it take?
    res["diversity"] = []
    ridge = lambda a, b: baselines.ridge(a, b, NOISE ** 2)
    for m in POOLS:
        model, blob = load(f"pool{m}")
        record(f"pool{m}", model, blob)
        seen = LinearRegression(DIM, noise=NOISE, n_tasks=m)
        memoriser = lambda a, b, pool=seen.pool: baselines.pool_posterior(a, b, pool, NOISE)
        tail = slice(EXAMPLES - 4, EXAMPLES)
        mean = lambda curve: float(torch.tensor(curve)[tail].mean())
        res["diversity"].append({
            "tasks": m,
            "new_tasks": {"transformer": mean(evaluate.error_curve(model, noisy, EXAMPLES, P)), "ridge": mean(evaluate.error_curve(ridge, noisy, EXAMPLES, P)),
                          "memoriser": mean(evaluate.error_curve(memoriser, noisy, EXAMPLES, min(P, 2000)))},
            "training_tasks": {"transformer": mean(evaluate.error_curve(model, seen, EXAMPLES, P)), "ridge": mean(evaluate.error_curve(ridge, seen, EXAMPLES, P)),
                               "memoriser": mean(evaluate.error_curve(memoriser, seen, EXAMPLES, min(P, 2000)))},
            "distance_on_new_tasks": {k: float(torch.tensor(v)[tail].mean()) for k, v in evaluate.agreement(model, noisy, {"ridge": ridge, "memoriser": memoriser}, EXAMPLES, min(P, 2000)).items()},
        })

    # 6. what is inside the model
    res["probe"] = probes.weight_probe(main_model, clean, EXAMPLES, min(P, 4000), min(P, 2000) // 2)
    res["probe_labels"] = probes.weight_probe(main_model, clean, EXAMPLES, min(P, 4000), min(P, 2000) // 2, at="labels")
    x, y, w = clean.sample(min(P, 2000), EXAMPLES, torch.Generator().manual_seed(3))
    ols_w = torch.stack([torch.zeros_like(w)] + [(torch.linalg.pinv(x[:, :i]) @ y[:, :i].unsqueeze(-1)).squeeze(-1) for i in range(1, EXAMPLES)], dim=1)
    res["probe_ceiling"] = [probes.r_squared(ols_w[:, i], w) for i in range(EXAMPLES)]            # what least squares itself knows of w
    res["attention_to_labels"] = probes.attention_to_labels(main_model, clean, EXAMPLES, min(P, 500))
    var, err = evaluate.order_sensitivity(main_model, clean, EXAMPLES, min(P, 500))
    res["order"] = {"variance_across_orders": var, "error": err}
    res["outlier"] = {k: list(v) for k, v in evaluate.outlier_response(main_model, clean, EXAMPLES, prompts=min(P, 2000)).items()}

    # 7. curriculum
    for name in ("plain", "curriculum"):
        model, blob = load(name)
        record(name, model, blob)
        res["models"][name]["error"] = evaluate.error_curve(model, clean, EXAMPLES, P)

    res["seconds"] = time.time() - t0
    pathlib.Path(args.out).write_text(json.dumps(res))
    print(f"wrote {args.out} in {res['seconds']:.0f} s")


if __name__ == "__main__":
    main()
