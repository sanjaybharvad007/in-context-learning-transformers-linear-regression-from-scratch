"""Train every model the experiments need and save them under results/checkpoints.

    python3 experiments/train_models.py            # about 35 minutes on two cores
    python3 experiments/train_models.py --quick    # tiny runs, for CI
    python3 experiments/train_models.py --only main noisy
"""
import argparse
import json
import pathlib
import sys
from multiprocessing import Pool

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DIM, EXAMPLES, NOISE = 5, 12, 0.5
POOLS = [4, 32, 256, 2048, 16384]

# name -> (task settings, model settings, steps, training settings)
RUNS = {
    "main": ({}, {"width": 64, "layers": 4}, 20000, {}),
    "noisy": ({"noise": NOISE}, {"width": 64, "layers": 4}, 20000, {}),
    "depth1": ({}, {"width": 64, "layers": 1}, 12000, {}),
    "depth2": ({}, {"width": 64, "layers": 2}, 12000, {}),
    "plain": ({}, {"width": 48, "layers": 3}, 10000, {}),
    "curriculum": ({}, {"width": 48, "layers": 3}, 10000, {"curriculum": True}),
    **{f"pool{m}": ({"noise": NOISE, "n_tasks": m}, {"width": 48, "layers": 3}, 10000, {}) for m in POOLS},
}


def run(job):
    name, quick, out_dir = job
    import torch
    from icl.model import Config
    from icl.tasks import LinearRegression
    from icl.train import train
    torch.set_num_threads(1)
    task_kw, model_kw, steps, train_kw = RUNS[name]
    if quick:
        steps, model_kw = 60, {"width": 16, "layers": 1}
    task = LinearRegression(DIM, **task_kw)
    model, log = train(task, Config(DIM, EXAMPLES, heads=4, **model_kw), steps, log_every=max(1, steps // 40), **train_kw)
    model.save(pathlib.Path(out_dir) / f"{name}.pt", task=task_kw, steps=steps, log=log)
    return name, log[-1]["loss"], log[-1]["seconds"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--out", default=str(ROOT / "results" / "checkpoints"))
    args = ap.parse_args()
    pathlib.Path(args.out).mkdir(parents=True, exist_ok=True)
    names = args.only or list(RUNS)
    with Pool(2) as pool:
        for name, loss, seconds in pool.imap_unordered(run, [(n, args.quick, args.out) for n in names]):
            print(f"{name:12s} final loss {loss:.4f}  {seconds:.0f} s", flush=True)
    print(json.dumps({"trained": names}))


if __name__ == "__main__":
    main()
