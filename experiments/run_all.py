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
